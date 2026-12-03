"""Build the unexecuted, resumable Google Colab deployment notebook."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "segformer" / "final_deployment_colab_template.ipynb"


def markdown(title: str, body: str) -> object:
    return nbf.v4.new_markdown_cell(f"## {title}\n\n{body}")


def code(source: str) -> object:
    return nbf.v4.new_code_cell(source.strip())


notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
    "colab": {"name": "final_deployment_colab_template.ipynb", "provenance": []},
}
notebook["cells"] = [
    nbf.v4.new_markdown_cell(
        "# SegFormer CPU deployment study\n\n"
        "This notebook resumes safely from Google Drive and compares only PyTorch FP32, ONNX FP32, and static ONNX INT8. "
        "It performs no training. FP16 is retained as supplementary inventory but excluded because the target is a small CPU device and INT8 is the relevant optimization."
    ),
    markdown("Mount Drive", "We mount Google Drive so the model files, cached per-image results, and final reports remain available after the Colab session ends. Temporary work can use Colab storage, but the durable evidence is written back to Drive."),
    code("""
from google.colab import drive
drive.mount('/content/drive')
"""),
    markdown("Configuration", "Edit only this cell. `RUN_MODE='debug'` processes eight of the verified 269 pairs; `full` processes all 269. Core measurements are CPU-only."),
    code("""
from pathlib import Path

DRIVE_PROJECT_DIR = Path('/content/drive/MyDrive/EECE490/ML project')
OPENEARTHMAP_ARCHIVE_PATH = Path('/content/drive/MyDrive/EECE490/OpenEarthMap.zip')
DATA_MODE = 'existing_or_download'  # existing_only | existing_or_archive | existing_or_download
DOWNLOAD_IF_MISSING = True
RUN_MODE = 'debug'  # debug | full
DEBUG_COUNT = 8
CALIBRATION_COUNT = 32
CORE_DEVICE = 'cpu'
ORT_PROVIDERS = ['CPUExecutionProvider']
TILE_SIZE = 512
OVERLAP = 96
CHECKPOINT_EVERY_IMAGES = 1

MODEL_DIR = DRIVE_PROJECT_DIR / 'models/satlens-segformer'
DEPLOYMENT_MODEL_DIR = DRIVE_PROJECT_DIR / 'models/deployment'
VALIDATION_DIR = DRIVE_PROJECT_DIR / 'data/openearthmap_validation_full'
CALIBRATION_DIR = DRIVE_PROJECT_DIR / 'data/openearthmap_int8_calibration'
FP32_ONNX = DEPLOYMENT_MODEL_DIR / 'satlens_segformer_512_fp32.onnx'
INT8_ONNX = DEPLOYMENT_MODEL_DIR / 'satlens_segformer_512_int8.onnx'
FP16_SUPPLEMENTARY = DEPLOYMENT_MODEL_DIR / 'satlens_segformer_512_fp16.onnx'
RESULT_ROOT = DRIVE_PROJECT_DIR / 'outputs/deployment_colab' / RUN_MODE
REPORT_DIR = DRIVE_PROJECT_DIR / 'reports/deployment_colab' / RUN_MODE
LIMIT = DEBUG_COUNT if RUN_MODE == 'debug' else 269

assert RUN_MODE in {'debug', 'full'}
assert DATA_MODE in {'existing_only', 'existing_or_archive', 'existing_or_download'}
assert CORE_DEVICE == 'cpu' and ORT_PROVIDERS == ['CPUExecutionProvider']
print({'project': str(DRIVE_PROJECT_DIR), 'mode': RUN_MODE, 'limit': LIMIT, 'results': str(RESULT_ROOT)})
"""),
    markdown("Install and import", "This cell installs only the packages needed for ONNX export, quantization, and CPU inference. Colab's existing PyTorch, Pillow, NumPy, Transformers, and CUDA packages are left unchanged to avoid unnecessary dependency conflicts."),
    code("""
import os, subprocess, sys
assert (DRIVE_PROJECT_DIR / 'requirements-colab.txt').is_file(), 'Upload the complete project folder first.'
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(DRIVE_PROJECT_DIR / 'requirements-colab.txt')], check=True)
os.chdir(DRIVE_PROJECT_DIR)
if str(DRIVE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(DRIVE_PROJECT_DIR))
import PIL, numpy, torch, transformers
print({'Pillow': PIL.__version__, 'NumPy': numpy.__version__, 'Torch': torch.__version__, 'Transformers': transformers.__version__})
"""),
    markdown("Checkpoint", "Use the immutable local snapshot when present. Network download is allowed only when explicitly enabled."),
    code("""
from src.model import WEIGHTS_BYTES, WEIGHTS_SHA256, sha256_file

weights = MODEL_DIR / 'model.safetensors'
if not weights.is_file():
    if not DOWNLOAD_IF_MISSING or DATA_MODE == 'existing_only':
        raise FileNotFoundError(f'Upload the pinned model snapshot to {MODEL_DIR}')
    subprocess.run([sys.executable, 'scripts/download_model.py', '--output', str(MODEL_DIR)], check=True)
assert weights.stat().st_size == WEIGHTS_BYTES
assert sha256_file(weights) == WEIGHTS_SHA256
print({'checkpoint': str(weights), 'sha256': WEIGHTS_SHA256})
"""),
    markdown("Dataset gate", "Before evaluation, we verify the exact 269-image checkpoint-author holdout and the 32 deterministic training-only calibration images. Their manifests and hashes are recorded, and the gate confirms that no calibration image appears in validation."),
    code("""
from src.colab_deployment import verify_dataset_gate

try:
    dataset_gate = verify_dataset_gate(VALIDATION_DIR, CALIBRATION_DIR, calibration_count=CALIBRATION_COUNT)
except (FileNotFoundError, ValueError) as error:
    if DATA_MODE == 'existing_only' or not DOWNLOAD_IF_MISSING:
        raise RuntimeError('Dataset incomplete; upload verified folders or enable acquisition.') from error
    command = [sys.executable, 'scripts/download_deployment_data.py', '--validation-dir', str(VALIDATION_DIR), '--calibration-dir', str(CALIBRATION_DIR), '--calibration-per-region', '4']
    if OPENEARTHMAP_ARCHIVE_PATH.is_file() and DATA_MODE in {'existing_or_archive', 'existing_or_download'}:
        command.extend(['--archive-path', str(OPENEARTHMAP_ARCHIVE_PATH)])
    elif DATA_MODE == 'existing_or_archive':
        raise FileNotFoundError(OPENEARTHMAP_ARCHIVE_PATH)
    subprocess.run(command, check=True)
    dataset_gate = verify_dataset_gate(VALIDATION_DIR, CALIBRATION_DIR, calibration_count=CALIBRATION_COUNT)
print(dataset_gate)
"""),
    markdown("ONNX FP32", "The pretrained SegFormer is exported with a fixed 1×3×512×512 input and full-resolution 1×9×512×512 logits. ONNX's structural checker must pass before the exported model is accepted for evaluation."),
    code("""
import json
from src.export import export_fp32, file_sha256, validate_onnx
from src.colab_deployment import atomic_write_json

DEPLOYMENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
if FP32_ONNX.is_file():
    fp32_report = validate_onnx(FP32_ONNX, expect_fp16=False)
    fp32_report.update({'variant': 'onnx_fp32', 'bytes': FP32_ONNX.stat().st_size, 'sha256': file_sha256(FP32_ONNX), 'reused': True})
else:
    fp32_report = export_fp32(MODEL_DIR, FP32_ONNX, device='cpu')
atomic_write_json(DEPLOYMENT_MODEL_DIR / 'fp32_colab_report.json', fp32_report)
print(fp32_report)
"""),
    markdown("FP32 parity", "We compare ONNX FP32 with the unchanged PyTorch checkpoint on the same tiles. Logit error and pixel-label agreement are recorded so portability is verified before quantization or benchmarking."),
    code("""
from src.model_parity import parity

parity_path = DEPLOYMENT_MODEL_DIR / 'fp32_parity_colab.json'
parity_report = json.loads(parity_path.read_text(encoding='utf-8')) if parity_path.is_file() else {}
if parity_report.get('onnx_sha256') != file_sha256(FP32_ONNX) or parity_report.get('checkpoint_sha256') != WEIGHTS_SHA256:
    parity_report = parity(VALIDATION_DIR, MODEL_DIR, FP32_ONNX, sample_count=8, provider=ORT_PROVIDERS[0])
    parity_report.update({'onnx_sha256': file_sha256(FP32_ONNX), 'checkpoint_sha256': WEIGHTS_SHA256})
    atomic_write_json(parity_path, parity_report)
assert parity_report['mask_agreement'] >= 0.999
print(parity_report)
"""),
    markdown("Static INT8", "Static QDQ INT8 quantization is calibrated directly from the accepted FP32 model using exactly 32 training-only images. Validation images are never used for calibration, which keeps the final accuracy evaluation independent."),
    code("""
import onnx
from transformers import SegformerImageProcessor
from src.quantize import quantize

int8_report_path = DEPLOYMENT_MODEL_DIR / 'int8_report.json'
reuse_int8 = False
if INT8_ONNX.is_file() and int8_report_path.is_file():
    int8_report = json.loads(int8_report_path.read_text(encoding='utf-8'))
    reuse_int8 = (int8_report.get('source_sha256') == file_sha256(FP32_ONNX)
                  and int8_report.get('sha256') == file_sha256(INT8_ONNX)
                  and int8_report.get('calibration_sample_count') == CALIBRATION_COUNT)
    if reuse_int8:
        onnx.checker.check_model(onnx.load(INT8_ONNX), full_check=True)
if not reuse_int8:
    processor = SegformerImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    int8_report = quantize(FP32_ONNX, INT8_ONNX, CALIBRATION_DIR, processor, calibration_limit=CALIBRATION_COUNT)
    atomic_write_json(int8_report_path, int8_report)
print({'reused': reuse_int8, **int8_report})
"""),
    markdown("PyTorch FP32", "Run first. A mask and JSON record are committed to Drive after every image; reruns validate and skip completed records."),
    code("""
from src.colab_deployment import run_resumable_variant

pytorch_metrics = run_resumable_variant(
    VALIDATION_DIR, RESULT_ROOT / 'pytorch_fp32', variant='pytorch_fp32', model_path=MODEL_DIR,
    artifact_path=weights, provider='PyTorch CPU', tile_size=TILE_SIZE, overlap=OVERLAP, limit=LIMIT,
)
print(pytorch_metrics['foreground_metrics'])
"""),
    markdown("ONNX FP32", "Run after the PyTorch cache exists. Agreement is calculated against the cached PyTorch mask for the same image."),
    code("""
onnx_fp32_metrics = run_resumable_variant(
    VALIDATION_DIR, RESULT_ROOT / 'onnx_fp32', variant='onnx_fp32', model_path=MODEL_DIR,
    artifact_path=FP32_ONNX, provider=ORT_PROVIDERS[0], reference_dir=RESULT_ROOT / 'pytorch_fp32',
    tile_size=TILE_SIZE, overlap=OVERLAP, limit=LIMIT,
)
print(onnx_fp32_metrics['foreground_metrics'])
"""),
    markdown("ONNX INT8", "Run last with the identical CPU provider, image order, tiling, preprocessing, timing scope, and reference masks."),
    code("""
onnx_int8_metrics = run_resumable_variant(
    VALIDATION_DIR, RESULT_ROOT / 'onnx_int8', variant='onnx_int8', model_path=MODEL_DIR,
    artifact_path=INT8_ONNX, provider=ORT_PROVIDERS[0], reference_dir=RESULT_ROOT / 'pytorch_fp32',
    tile_size=TILE_SIZE, overlap=OVERLAP, limit=LIMIT,
)
print(onnx_int8_metrics['foreground_metrics'])
"""),
    markdown("Three-way report", "The final comparison reports model size, median and p95 latency, peak memory, mIoU and F1 changes, per-class behavior, and agreement with PyTorch FP32. Only the complete 269-image run is treated as final evidence; debug results are used solely to check the pipeline."),
    code("""
import datetime, platform
import psutil, torch, onnxruntime as ort
from src.deployment_compare import aggregate

REPORT_DIR.mkdir(parents=True, exist_ok=True)
rows = aggregate(RESULT_ROOT, REPORT_DIR)
experiment_log = {
    'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'run_mode': RUN_MODE,
    'sample_count': LIMIT, 'core_device': CORE_DEVICE, 'providers': ORT_PROVIDERS,
    'tile_size': TILE_SIZE, 'overlap': OVERLAP, 'batch_size': 1,
    'python': platform.python_version(), 'platform': platform.platform(), 'processor': platform.processor(),
    'logical_cpu_count': psutil.cpu_count(), 'ram_bytes': psutil.virtual_memory().total,
    'torch': torch.__version__, 'onnxruntime': ort.__version__, 'available_providers': ort.get_available_providers(),
    'dataset_gate': dataset_gate, 'results': str(RESULT_ROOT), 'reports': str(REPORT_DIR),
}
atomic_write_json(REPORT_DIR / 'experiment_log.json', experiment_log)
print(rows)
"""),
    markdown("Supplementary FP16 inventory", "FP16 is preserved but is not a core row and is not evaluated here because the deployment target is CPU and INT8 is the relevant optimization."),
    code("""
fp16_inventory = {'path': str(FP16_SUPPLEMENTARY), 'present': FP16_SUPPLEMENTARY.is_file()}
if FP16_SUPPLEMENTARY.is_file():
    fp16_inventory.update({'bytes': FP16_SUPPLEMENTARY.stat().st_size, 'sha256': file_sha256(FP16_SUPPLEMENTARY)})
print(fp16_inventory)
"""),
    markdown("Optional GPU check", "Optional and separate from the CPU comparison. Start a fresh GPU runtime, install the matching `onnxruntime-gpu` wheel instead of CPU ORT, and require `CUDAExecutionProvider`; do not merge these timings into the three-row table."),
    code("""
RUN_OPTIONAL_GPU_CHECK = False
if RUN_OPTIONAL_GPU_CHECK:
    assert torch.cuda.is_available(), 'Select a Colab GPU runtime first.'
    assert 'CUDAExecutionProvider' in ort.get_available_providers(), 'Install onnxruntime-gpu in a fresh runtime.'
    print({'torch_gpu': torch.cuda.get_device_name(0), 'ort_providers': ort.get_available_providers()})
else:
    print('Optional GPU check skipped; core evidence remains CPU-only.')
"""),
    markdown("Result inventory", "Confirm that all evidence is stored on Drive before ending the runtime."),
    code("""
required = [REPORT_DIR / 'deployment_comparison.json', REPORT_DIR / 'deployment_comparison.csv',
            REPORT_DIR / 'deployment_comparison.md', REPORT_DIR / 'deployment_comparison.png',
            REPORT_DIR / 'experiment_log.json']
for path in required:
    print(path, path.is_file(), path.stat().st_size if path.is_file() else None)
assert all(path.is_file() for path in required)
"""),
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(OUTPUT)
