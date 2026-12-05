# EECE 490 shared setup and clean demonstration

Mira Faraj and Sarah Bayrakdar

## Start here

Open [EECE490_Shared_Setup_and_Demo_Executed.ipynb](EECE490_Shared_Setup_and_Demo_Executed.ipynb) to see the completed clean run and tutorial. It ran on Colab CPU with both original quantized exports. No training, calibration or new export was performed.

To reproduce, open [EECE490_Shared_Setup_and_Demo.ipynb](EECE490_Shared_Setup_and_Demo.ipynb) in Google Colab, use a CPU runtime and run the cells in order. Upload [EECE490_Shared_Assets.zip](EECE490_Shared_Assets.zip) once when prompted. Download this ZIP from GitHub as a file; do not upload a GitHub HTML preview. It contains the original models, sample inputs, helpers, provenance and both unchanged component reports. No Drive access or separate image upload is needed.

[EECE490_Clean_Demo_Outputs.zip](EECE490_Clean_Demo_Outputs.zip) contains the saved masks, vehicle predictions, comparisons, combined overlays and run audit. The models and image hashes in the audit match the original supplied assets.

## What was executed

| Input | Source split | Full-image vehicle predictions | Enlarged-crop predictions |
| --- | --- | ---: | ---: |
| LoveDA 4117 | 669-image tuning-validation split | 0 | 110 |
| VEDAI 00000302 | VEDAI test split | 11 | 5 |

Both images were processed by Mira's INT8 ONNX U-Net and Sarah's original mixed-INT8 OpenVINO YOLO11n-OBB export. Outputs are independently predicted masks and boxes composed in a shared overlay. Detection counts are not accuracy scores. Crop enlargement is exploratory and does not consistently outperform full-image detection. No combined accuracy or repeated combined latency benchmark was measured.

Mira's separate saved 1,000-image locked-test evaluation remains 49.74% FP32 / 47.98% INT8 mIoU. Sarah's separate matched export test remains 95.53% FP32 / 95.70% INT8 mAP50. These results do not score the joint overlay.

## Complete source submission

Retain Mira_Land_Cover_Source.zip and Sarah_Vehicle_Detection_Report_and_Run_Kit.zip with the full submission. This folder is the entry tutorial and clean shared demo; it does not replace the original training records or complete source packages. The reports inside the assets ZIP remain separate named component reports.

Dataset attribution and usage conditions remain those described in the included reports. Original detector metadata retains the Ultralytics license information.
