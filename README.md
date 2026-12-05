# EECE 490: land-cover segmentation and vehicle detection

Mira Faraj and Sarah Bayrakdar

## Start here

- [Final combined report](reports/final/EECE490_Combined_Project_Report.docx): methods, results, limitations and practical tutorials.
- [Shared demo and setup instructions](shared_demo/README.md): run both original quantized models on the same images in Colab CPU.
- [Executed demo notebook](shared_demo/EECE490_Shared_Setup_and_Demo_Executed.ipynb): inspect the completed clean run.
- [Dataset sources and exact downloads](DATASETS.md): LoveDA, OpenEarthMap and VEDAI, with split and calibration details.

For the public demonstration, download the clean notebook and assets ZIP from shared_demo, open the notebook in Colab and upload the ZIP once. Models and sample images are included. No training, recalibration or private Drive access is needed. The outputs are independent predictions displayed together as an overlay. Combined accuracy and repeated combined latency were not measured.

## Completed work

- U-Net/ResNet-18: team-trained seven-class LoveDA model, recipe comparison, error analysis, locked-test evaluation and ONNX INT8 quantization.
- YOLO11n-OBB: VEDAI vehicle training, annotation checks and matched FP32/mixed-INT8 OpenVINO evaluation.
- SegFormer-B0: separate deployment study using an unchanged public pretrained checkpoint, tiled inference and optional georeferenced outputs.

| Model | Evaluation | FP32 score | INT8 score | Export size FP32 / INT8 |
| --- | --- | ---: | ---: | ---: |
| U-Net/ResNet-18 | 1,000 locked LoveDA images, seven-class mIoU | 49.74% | 47.98% | ONNX 54.67 / 13.84 MiB |
| YOLO11n-OBB | 121 VEDAI test images, mAP50 | 95.53% | 95.70% | OpenVINO 11.21 / 3.67 MB |
| Pretrained SegFormer-B0 | 269 OpenEarthMap images, eight-foreground-class mIoU | 56.14% | 49.83% | ONNX 14.34 / 4.17 MiB |

The metrics use different tasks and datasets. Comparisons concern each model's own FP32/INT8 trade-off. CPU results and their different timing scopes are documented in the report. Physical edge-device performance remains unmeasured.

## Repository layout

```text
shared_demo/       Runnable and executed shared tutorial, original INT8 assets and clean outputs
notebooks/         Training, analysis and deployment evidence, grouped by component
src/               SegFormer inference, tiling, export, quantization and evaluation code
scripts/           Data/model acquisition and reproducible notebook builders
configs/           Saved split and deployment configuration
reports/final/     Current combined report
reports/cnn_loveda/ CNN histories, diagnostics and locked-test records
reports/vehicle/   Matched vehicle export records
reports/segformer/ Full deployment results and preliminary provenance/mapping records
reports/comparison/ Derived comparison tables and figures
figures/           Selected qualitative results and confusion plots
assets/            Synthetic input used by code checks
tests/             Source-code and notebook checks
docs/              Colab instructions and external-artifact details
```

## Notebook guide

Each notebook supports a different experiment or reproduction step. Start with shared_demo rather than running every notebook.

| Notebook | Purpose |
| --- | --- |
| cnn_loveda/00_Start_Here_Data_Setup | Prepare LoveDA and its saved split |
| cnn_loveda/01_UNet_ResNet18_baseline | Epoch-14 baseline evidence |
| cnn_loveda/02_UNet_ResNet18_multiscale_v2 | Selected epoch-32 training recipe |
| cnn_loveda/03_OpenEarthMap_pretrain_LoveDA_finetune | Reported alternative that did not improve tuning mIoU |
| cnn_loveda/04_CPU_error_analysis_multiscale_v2 | Supporting analysis; final saved domain-gap output is incomplete |
| cnn_loveda/05_UNet_ResNet18_ONNX_INT8_PTQ | Completed CNN deployment evaluation |
| comparison/05_Final_CNN_PTQ_and_SegFormer_Comparison | Read preserved comparison results |
| vehicle/Sarah_VEDAI_YOLO11n_OBB | Original vehicle training and quantization record |
| segformer/final_deployment_colab | Completed 269-image deployment evaluation |
| segformer/final_deployment_colab_template | Clean rerunnable template used by the guide, builder and tests |

Paths in this table are under notebooks/ and end in .ipynb. The shared tutorial also has a clean copy for execution and an executed copy as evidence.

## Complete source artifacts

The public shared demo is self-contained. The extended standalone tutorials in the report use two full source packages supplied separately with the submission:

- Mira_Land_Cover_Source.zip: inference/evaluation/PTQ helpers, original U-Net checkpoint and FP32/INT8 exports, SegFormer artifacts and experiment evidence.
- Sarah_Vehicle_Detection_Report_and_Run_Kit.zip: final vehicle.pt, both original OpenVINO exports, standalone prediction tutorial and original experiment record.

See [artifact identities and access](docs/EXTERNAL_ARTIFACTS.md). Private Drive paths record original locations and do not grant access. The separate PDFs inside the fixed shared assets ZIP predate the combined report; use reports/final for the final written account.

## SegFormer source-code setup

Use Python 3.10–3.13 in a fresh environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q -m "not integration"
```

Model integration tests require the pinned checkpoint and explicit opt-in. [Colab instructions](docs/COLAB_RUN_INSTRUCTIONS.md) explain full deployment reproduction. [scripts/download_model.py](scripts/download_model.py) obtains the pinned checkpoint. The quick shared demo uses its own documented packages.

See [NOTICE.md](NOTICE.md) for third-party attribution and upstream conditions.
