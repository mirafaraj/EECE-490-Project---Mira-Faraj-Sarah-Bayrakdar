from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "segformer" / "final_deployment_colab_template.ipynb"


def test_notebook_is_unexecuted_and_explained():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    cells = notebook.cells
    assert cells and cells[0].cell_type == "markdown"
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            assert index > 0 and cells[index - 1].cell_type == "markdown"
            assert cell.execution_count is None
            assert cell.outputs == []


def test_notebook_has_required_resume_and_evidence_contract():
    text = NOTEBOOK.read_text(encoding="utf-8")
    required = [
        "drive.mount", "DRIVE_PROJECT_DIR", "OPENEARTHMAP_ARCHIVE_PATH", "DATA_MODE",
        "CALIBRATION_COUNT = 32", "RUN_MODE", "verify_dataset_gate",
        "run_resumable_variant", "pytorch_fp32", "onnx_fp32", "onnx_int8",
        "CPUExecutionProvider", "complete 269-image run", "deployment_comparison.csv",
        "experiment_log.json", "FP16_SUPPLEMENTARY", "fp16_inventory",
    ]
    for token in required:
        assert token in text
    assert "Sarah" not in text
    assert "YOLO" not in text


def test_colab_requirements_are_exactly_pinned():
    lines = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8").splitlines()
    packages = [line for line in lines if line and not line.startswith("#")]
    assert packages
    assert all("==" in package for package in packages)
