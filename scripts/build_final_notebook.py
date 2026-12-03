"""Build the professor-facing deployment notebook with reproducible code cells."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


def build(path: Path) -> None:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10+"}}
    notebook["cells"] = [
        markdown("""
# SatLens SegFormer deployment study

This notebook compares the unchanged pinned PyTorch FP32 checkpoint with fixed-shape ONNX FP32 and statically calibrated ONNX INT8. All final accuracy numbers come from the exact 269-image validation holdout reconstructed from the checkpoint author's notebook. The 32 INT8 calibration images come only from its training partition and never enter evaluation. No fine-tuning is performed.
"""),
        markdown("""
## Reproducible setup

The repository pins every dependency and model revision. Run this cell from the project root after downloading the model and deployment data. Large images and model binaries stay outside Git; their manifests contain published and per-file checksums.
"""),
        code("""
from pathlib import Path
import json

ROOT = Path.cwd()
MODEL = ROOT / "models" / "satlens-segformer"
VALIDATION = ROOT / "data" / "openearthmap_validation_full"
CALIBRATION = ROOT / "data" / "openearthmap_int8_calibration"
DEPLOYMENT = ROOT / "models" / "deployment"
RESULTS = ROOT / "outputs" / "deployment_final"

validation_manifest = json.loads((VALIDATION / "manifest.json").read_text())
calibration_manifest = json.loads((CALIBRATION / "manifest.json").read_text())
print("validation:", validation_manifest["sample_count"])
print("calibration:", calibration_manifest["sample_count"])
print("disjoint:", calibration_manifest["disjoint_from_validation"])
"""),
        markdown("""
## 1. PyTorch FP32 reference

This is the scientific reference: the original pinned weights, Hugging Face normalization, 512×512 overlapping tiles, edge padding, and Hann-weighted logit blending. We cache every full-resolution class mask so later runtimes can be compared pixel for pixel without rerunning the reference.
"""),
        code("""
!python -m src.deployment_evaluate data/openearthmap_validation_full \
  --output-dir outputs/deployment_final/pytorch_fp32 \
  --variant pytorch_fp32 --model-path models/satlens-segformer \
  --tile-size 512 --overlap 96
"""),
        markdown("""
## 2. ONNX FP32 export and parity

The export accepts a fixed `1×3×512×512` normalized tensor and returns full-resolution `1×9×512×512` logits. The structural checker verifies graph shapes and dtypes. Tile parity is measured before the expensive full-holdout evaluation; this catches export errors that an aggregate mIoU could hide.
"""),
        code("""
!python -m src.export --model-path models/satlens-segformer --output-dir models/deployment
!python -m src.model_parity data/openearthmap_validation_subset \
  --model-path models/satlens-segformer \
  --onnx-path models/deployment/satlens_segformer_512_fp32.onnx \
  --sample-count 20 --output outputs/deployment_debug/fp32_parity.json
"""),
        markdown("""
The full ONNX FP32 run uses the same tiler and compares each output mask with the cached PyTorch mask. Only the model runtime changes.
"""),
        code("""
!python -m src.deployment_evaluate data/openearthmap_validation_full \
  --output-dir outputs/deployment_final/onnx_fp32 --variant onnx_fp32 \
  --model-path models/satlens-segformer \
  --artifact-path models/deployment/satlens_segformer_512_fp32.onnx \
  --provider CPUExecutionProvider \
  --reference-cache outputs/deployment_final/pytorch_fp32/predictions
"""),
        markdown("""
## Supplementary ONNX FP16 graph

FP16 is not part of the core small-CPU comparison because common CPUs do not provide the intended half-precision acceleration. We still convert and structurally validate the graph, and we record 20-tile local CPU parity as supplementary evidence. The graph keeps a float input and contains FP16 internal tensors and weights.
"""),
        code("""
export_report = json.loads((DEPLOYMENT / "export_report.json").read_text())
fp16 = export_report["fp16"]
print("checker:", fp16["checker"])
print("FP16 tensors:", fp16["fp16_tensor_count"])
print("size MiB:", fp16["bytes"] / 2**20)
print(json.loads((ROOT / "outputs/deployment_debug/fp16_local_parity.json").read_text())["mask_agreement"])
"""),
        markdown("""
### Optional Colab GPU check

This cell is intentionally separate. On a Colab GPU runtime, install `onnxruntime-gpu`, upload or mount the FP16 graph, and request `CUDAExecutionProvider`. The provider assertion prevents a silent CPU fallback. Do not copy GPU numbers into the report unless this cell actually runs on CUDA.
"""),
        code("""
# Colab only:
# !pip uninstall -y onnxruntime
# !pip install -q onnxruntime-gpu==1.24.4
import onnxruntime as ort

assert "CUDAExecutionProvider" in ort.get_available_providers(), ort.get_available_providers()
gpu_session = ort.InferenceSession(
    "models/deployment/satlens_segformer_512_fp16.onnx",
    providers=["CUDAExecutionProvider"],
)
assert gpu_session.get_providers()[0] == "CUDAExecutionProvider"
print(gpu_session.get_providers())
"""),
        markdown("""
## 3. Static ONNX INT8 calibration and CPU evaluation

The final INT8 model is quantized directly from ONNX FP32. MinMax calibration uses 32 training-partition center crops from eight geographic regions; the manifest proves they are disjoint from all 269 validation images. QDQ nodes target convolution, matrix multiplication, and GEMM operations with per-channel signed weights.
"""),
        code("""
!python -m src.quantize \
  --fp32-path models/deployment/satlens_segformer_512_fp32.onnx \
  --int8-path models/deployment/satlens_segformer_512_int8.onnx \
  --calibration-dir data/openearthmap_int8_calibration \
  --model-path models/satlens-segformer \
  --report models/deployment/int8_report.json
"""),
        markdown("""
The final INT8 evaluation uses the exact same validation images, labels, tile geometry, overlap, and CPU provider as ONNX FP32. Pixel agreement is calculated against cached PyTorch predictions.
"""),
        code("""
!python -m src.deployment_evaluate data/openearthmap_validation_full \
  --output-dir outputs/deployment_final/onnx_int8 --variant onnx_int8 \
  --model-path models/satlens-segformer \
  --artifact-path models/deployment/satlens_segformer_512_int8.onnx \
  --provider CPUExecutionProvider \
  --reference-cache outputs/deployment_final/pytorch_fp32/predictions
"""),
        markdown("""
## 4. Three-way deployment comparison

This table is generated only after all three core variants finish on all 269 labels. It reports size, accuracy, agreement, latency, and memory on identical inputs. Negative deltas are preserved rather than rounded away.
"""),
        code("""
!python -m src.deployment_compare \
  --result-root outputs/deployment_final --output-dir reports/deployment

comparison = json.loads((ROOT / "reports/deployment/deployment_comparison.json").read_text())
for row in comparison["rows"]:
    print(row["variant"], "mIoU=", row.get("miou"), "median=", row.get("latency_median_seconds"))
"""),
        markdown("""
## 5. Clean SegFormer interface

Application code should call one interface that accepts RGB bytes and returns the exact source-sized class-ID mask plus class counts and fractions. Vehicle detection is deliberately absent; Sarah's integration remains pending explicit user approval.
"""),
        code("""
import numpy as np
from PIL import Image
from src.deployment_api import build_predictor, segment_rgb

sample = VALIDATION / validation_manifest["samples"][0]["image"]
rgb = np.asarray(Image.open(sample).convert("RGB"), dtype=np.uint8)
predictor = build_predictor(
    "onnx_int8", MODEL,
    DEPLOYMENT / "satlens_segformer_512_int8.onnx",
)
mask, statistics = segment_rgb(rgb, predictor)
print(rgb.shape, mask.shape)
print(statistics["classes"])
"""),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, path)


if __name__ == "__main__":
    build(Path("notebooks/final_demo.ipynb"))
