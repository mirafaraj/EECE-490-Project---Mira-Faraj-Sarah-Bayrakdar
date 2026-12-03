# Colab deployment run

The reproducible run template is
`notebooks/segformer/final_deployment_colab_template.ipynb`. It is intentionally
unexecuted: the expensive deployment study runs in Google Colab and checkpoints
every image to Google Drive. The completed 269-image evidence notebook is kept
separately at `notebooks/segformer/final_deployment_colab.ipynb`; do not rebuild
over it.

## Required Drive layout

Upload this complete project folder to:

`/content/drive/MyDrive/EECE490/ML project`

The upload must include `src/`, `scripts/`, `configs/`, `requirements-colab.txt`, and the notebook. Also provide one of these data options:

1. Preferred: upload the already verified `data/openearthmap_validation_full` and `data/openearthmap_int8_calibration` folders, including both manifests.
2. Archive: upload the published `OpenEarthMap.zip` to `/content/drive/MyDrive/EECE490/OpenEarthMap.zip`.
3. Network: leave the archive absent and set `DATA_MODE='existing_or_download'` plus `DOWNLOAD_IF_MISSING=True`. The notebook retrieves missing members from the published Zenodo archive and verifies every file.

Upload the pinned checkpoint folder to `models/satlens-segformer`, or allow the notebook to retrieve immutable revision `19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6`. Uploading the existing `models/deployment` folder avoids repeating FP32 export and INT8 calibration; each artifact is still structurally and cryptographically checked. The supplementary FP16 file may remain in that folder, but the notebook does no further FP16 work.

Large data and model files remain ignored by Git. Google Drive is the durable store.

## Run order

Use a standard Colab CPU runtime, with High-RAM if available. Open the notebook from Drive and run cells from top to bottom:

1. Mount Drive and review the configuration cell.
2. Install the pinned environment.
3. Verify or acquire the pinned checkpoint, exact 269 validation pairs, and 32 disjoint training-only calibration images.
4. Reuse or export fixed-shape ONNX FP32.
5. Reuse or create static QDQ INT8 directly from FP32.
6. Run PyTorch FP32, ONNX FP32, then ONNX INT8.
7. Generate the three-row comparison and evidence package.

Start with `RUN_MODE='debug'`. This validates the full 269/32 dataset gate but evaluates only eight validation images. Delete or keep its separate debug directory as desired. Then change to `RUN_MODE='full'` and run the same cells for the final 269-image evidence.

Each variant stores one prediction PNG and one integrity-bound JSON record after each image. Rerunning a cell checks the dataset hashes, model hash, prediction hash, shape, and record before skipping it. An interrupted runtime therefore resumes at the first unfinished or invalid sample. PyTorch must finish before either ONNX variant because its masks are the agreement reference.

## Paths and outputs

- Dataset: `data/openearthmap_validation_full` and `data/openearthmap_int8_calibration`
- Models: `models/satlens-segformer` and `models/deployment`
- Debug results: `outputs/deployment_colab/debug/<variant>`
- Final results: `outputs/deployment_colab/full/<variant>`
- Final report: `reports/deployment_colab/full`

Each variant directory contains `predictions/`, `records/`, `progress.json`, `metrics.json`, confusion-matrix CSV/PNG files, and deterministic qualitative panels. The report directory contains JSON, CSV, Markdown, and PNG comparison outputs plus `experiment_log.json`.

## CPU and GPU guidance

The defensible core comparison is CPU-only: `CORE_DEVICE='cpu'`, `ORT_PROVIDERS=['CPUExecutionProvider']`, batch size 1, 512-pixel tiles, and 96-pixel overlap. Keep other heavy Colab work stopped while timing. Runtime varies with the assigned CPU and image dimensions; budget several hours for all three 269-image variants. The per-image cache makes this safe across multiple Colab sessions.

The optional GPU cell only checks that CUDA is genuinely available. For an optional GPU experiment, start a fresh GPU runtime and install `onnxruntime-gpu==1.24.4` instead of CPU ONNX Runtime. Keep any GPU timing separate from the three-row CPU table. FP16 is not a required row because the intended target is a small CPU device and INT8 is the relevant deployment trade-off.

## Report completion

The completed notebook already contains concise explanations of the final results. Do not describe debug metrics as final results, and do not claim local-domain fine-tuning, vehicle integration, or FP16 deployment evidence from this notebook.
