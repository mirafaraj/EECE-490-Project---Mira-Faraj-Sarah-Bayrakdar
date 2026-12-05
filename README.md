# Satellite landmark detection and edge deployment

EECE 490 project by Mira Faraj and Sarah Bayrakdar. The system combines land-cover semantic segmentation with aerial vehicle detection and studies deployment on a small CPU machine.

## Run the completed shared demo

Start with [the shared tutorial and completed run](shared_demo/README.md). The [executed notebook](shared_demo/EECE490_Shared_Setup_and_Demo_Executed.ipynb) shows both original INT8 models running on the same images. The [assets ZIP](shared_demo/EECE490_Shared_Assets.zip) includes the required model exports, two sample images and both component reports. Download it, then follow the notebook in Colab CPU. No training, calibration or private Drive access is needed. [Clean demo outputs](shared_demo/EECE490_Clean_Demo_Outputs.zip) preserve masks, predictions, overlays and model/image hashes. These qualitative outputs do not measure combined accuracy or combined benchmark latency.

## Submission report and complete source packages

The [merged Word report](reports/final/EECE490_Combined_Project_Report.docx) is the final written account. The older component PDFs inside `shared_demo/EECE490_Shared_Assets.zip` are retained as component references and predate the merged report and clean joint-run update.

The shared demo is self-contained on GitHub. The extended standalone tutorials in the report use two source packages supplied separately with the submission:

- `Mira_Land_Cover_Source.zip`: `source_code/demo/run_unet.py`, `requirements-demo.txt`, evaluation/PTQ helpers, original U-Net checkpoint and FP32/INT8 exports, SegFormer artifacts and experiment evidence.
- `Sarah_Vehicle_Detection_Report_and_Run_Kit.zip`: final `vehicle.pt`, both original OpenVINO exports, prediction tutorial and original training/quantization record.

Those full source packages are not committed to this repository. The report identifies when a command belongs to one of them. Use `shared_demo/` for the public CPU demonstration without those separate packages.

## Project components

- **SatLens SegFormer-B0:** pretrained OpenEarthMap land-cover segmentation with overlap-tiled inference, GeoTIFF support, ONNX export, and static INT8 post-training quantization.
- **U-Net/ResNet-18:** team-trained seven-class LoveDA segmentation baseline, exported to ONNX and quantized with static INT8 PTQ.
- **YOLO11n-OBB:** oriented vehicle detector trained on VEDAI in Sarah's notebook.

Absolute mIoUs from LoveDA and OpenEarthMap are not compared because their data, labels, and evaluation protocols differ. Cross-model analysis is limited to within-model quantization retention, size reduction, and speedup.

## Headline deployment results

| Model and variant | Dataset | mIoU | Size | Median CPU latency | Quantization result |
|---|---|---:|---:|---:|---|
| U-Net/ResNet-18 PyTorch FP32 | LoveDA | 49.74% | 54.77 MiB | 3300 ms | Reference |
| U-Net/ResNet-18 ONNX INT8 | LoveDA | 47.98% | 13.84 MiB | 1931 ms | 96.47% mIoU retained; 74.73% smaller |
| SegFormer PyTorch FP32 | OpenEarthMap | 56.14% | 14.20 MiB | 7312 ms | Reference |
| SegFormer ONNX FP32 | OpenEarthMap | 56.14% | 14.34 MiB | 4546 ms | Accuracy preserved; 1.61x faster |
| SegFormer ONNX INT8 | OpenEarthMap | 49.83% | 4.17 MiB | 4163 ms | 88.76% mIoU retained; 70.66% smaller |

U-Net mIoU averages seven LoveDA classes. SegFormer mIoU in this table averages eight foreground OpenEarthMap classes.

The preferred SegFormer deployment is ONNX FP32 because INT8 caused a 6.31-point mIoU loss. The CNN tolerated INT8 PTQ substantially better, losing 1.76 points while becoming about one quarter of its original size.

## Repository layout

```text
assets/                 Small reproducible sample input
configs/                SegFormer evaluation/deployment configuration
docs/                   Run instructions, artifact manifest and labelled historical log
figures/                Selected report-ready qualitative examples
notebooks/
  cnn_loveda/           CNN training, analysis, and PTQ notebooks
  comparison/           Final CNN-versus-SegFormer deployment comparison
  segformer/            Executed full SegFormer deployment notebook
  vehicle/              VEDAI vehicle-detection notebook
shared_demo/            Runnable and executed shared INT8 tutorial, models and clean outputs
reports/
  cnn_loveda/           Training, error-analysis and locked-test evidence
  vehicle/              Matched vehicle export results
  final/                Final combined Word report with tutorials
  comparison/           Final cross-model CSV/JSON/Markdown/SVG package
  segformer/             Checkpoint evidence and Phase 3 evaluation
scripts/                 Reproducible download, export, evaluation, and notebook builders
src/                     SegFormer inference, ONNX, quantization, and reporting code
tests/                   Automated tests
```

Large datasets and most experimental model artifacts remain outside Git; their locations and hashes are recorded in `docs/EXTERNAL_ARTIFACTS.md`. The self-contained `shared_demo/` assets and clean outputs ZIPs are included so the submitted demonstration can run without private Drive access.

## Reproducing the SegFormer code

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m scripts.download_model
.\.venv\Scripts\python.exe -m pytest -q
```

The pinned checkpoint is `boehnen/satlens-segformer` revision `19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6`. See `reports/segformer/phase3/checkpoint_manifest.json` and `docs/COLAB_RUN_INSTRUCTIONS.md` for full reproducibility details.

## Final evidence

- `notebooks/segformer/final_deployment_colab.ipynb` contains the completed 269-image SegFormer evaluation.
- `notebooks/segformer/final_deployment_colab_template.ipynb` is the clean, unexecuted reproducibility template generated by `scripts/build_colab_deployment_notebook.py`.
- `notebooks/cnn_loveda/05_UNet_ResNet18_ONNX_INT8_PTQ.ipynb` contains the completed CNN PTQ study.
- `reports/comparison/comparison_summary.md` and `reports/comparison/final_comparison.json` provide the consolidated results.
- `notebooks/comparison/05_Final_CNN_PTQ_and_SegFormer_Comparison.ipynb` is the presentation-oriented comparison notebook; its short qualitative appendix does not repeat the 1,000-image evaluation.

## Notebook guide

The numbered CNN notebooks are separate experiment stages, not duplicate versions:

| Notebook | Role | Status |
|---|---|---|
| `00_Start_Here_Data_Setup.ipynb` | LoveDA setup and locked split | Supporting |
| `01_UNet_ResNet18_baseline.ipynb` | Epoch-14 U-Net/ResNet-18 baseline | Completed baseline |
| `02_UNet_ResNet18_multiscale_v2.ipynb` | Final epoch-32 CNN training | Adopted CNN |
| `03_OpenEarthMap_pretrain_LoveDA_finetune.ipynb` | Alternative transfer-learning experiment | Not adopted |
| `04_CPU_error_analysis_multiscale_v2.ipynb` | Error analysis of the adopted CNN | Supporting analysis |
| `05_UNet_ResNet18_ONNX_INT8_PTQ.ipynb` | PyTorch/ONNX FP32/ONNX INT8 evaluation | Final CNN deployment study |
| `comparison/05_Final_CNN_PTQ_and_SegFormer_Comparison.ipynb` | Presentation-ready cross-model summary | Final comparison |
| `segformer/final_deployment_colab.ipynb` | Completed 269-image SegFormer evaluation | Final SegFormer evidence |
| `segformer/final_deployment_colab_template.ipynb` | Clean rerunnable SegFormer template | Reproducibility only |

## Third-party sources

See [NOTICE.md](NOTICE.md) for dataset attribution and upstream model/software license references. Historical development notes are labelled under `docs/historical/`.
