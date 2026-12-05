# External artifacts

The public `shared_demo/EECE490_Shared_Assets.zip` includes the exact U-Net INT8 and vehicle mixed-INT8 exports needed for the shared tutorial. `shared_demo/EECE490_Clean_Demo_Outputs.zip` preserves its clean run. The complete source packages are supplied separately with the submission; raw datasets and most other model artifacts remain outside Git.

## SegFormer

- Hugging Face checkpoint: `boehnen/satlens-segformer`
- Revision: `19cdd879e535d76e7fcbbd1e8b54dac9c1da90d6`
- `model.safetensors` SHA-256: `68f1c70396d3e1b5a9b752408cadbafa90c655da816564ce7d9646b112392ac0`
- ONNX FP32 SHA-256: `dfdef36917c0df6df3e52c29ece6c588471bd8fe17f9fa43906547c8a379e26e`
- ONNX INT8 SHA-256: `413251a9ab4ee3c6a87e4a66dd301df5cf45f5504c2d86da5859bf3fff033484`
- Durable Drive project: `/content/drive/MyDrive/EECE490/ML project`
- Full reports: `/content/drive/MyDrive/EECE490/ML project/reports/deployment_colab/full`
- Full prediction caches: `/content/drive/MyDrive/EECE490/ML project/outputs/deployment_colab/full`
- Dataset: OpenEarthMap; 269 checkpoint-author validation pairs plus 32 disjoint training-only calibration images.

## U-Net/ResNet-18

- Architecture: `segmentation_models_pytorch.Unet` with ResNet-18 encoder and seven-class segmentation head.
- Best checkpoint: epoch 32.
- Checkpoint SHA-256: `8bb028301cdbc7da1c99b5aab0a1be538ab443127e5569cee8bf6a03dc98571a`
- Durable Drive results: `/content/drive/MyDrive/EECE490_Project/unet_resnet18_int8_ptq_v1`
- Dataset: LoveDA; 1,000-image locked evaluation split plus 100 disjoint training-only calibration images.
- Source paths and authoritative result files are listed in `reports/comparison/source_result_manifest.csv`.

## Vehicle detector

- Model: YOLO11n-OBB fine-tuned on VEDAI.
- The final export source is the dated continued-run checkpoint under `VEDAI_vehicle_backup/continued_20261201_163848/best.pt`. The older shared-root backup is historical.
- The full submitted run kit includes this checkpoint as `models/vehicle.pt`, SHA-256 `0d3e078f483e0059c533c6ec5ed2356357334fbe635b0a4762233bbfbda5e79b`.
- The public demo includes the original mixed-INT8 OpenVINO export. The checkpoint and FP32 export are supplied separately in Sarah’s run kit.

## Artifact access and integrity

Private Drive paths above document original experiment locations. They are not public download links. A recipient can run the public shared demo using its bundled original INT8 models and sample images. Full checkpoint/FP32 reproduction uses `Mira_Land_Cover_Source.zip` and `Sarah_Vehicle_Detection_Report_and_Run_Kit.zip`, provided separately with the submission.

Keep the source and export hashes with their original manifests. The two shared-demo ZIPs are intentional repository exceptions to the general model/archive ignore rules. Raw datasets remain at their official sources.

## Submitted source ZIP integrity

The following two files are submitted alongside the report, outside Git. Both ZIPs passed a complete CRC integrity check on 5 December 2026.

| Archive | Bytes | SHA-256 | Verified contents |
|---|---:|---|---|
| Mira_Land_Cover_Source.zip | 179686287 | d63c18bf5ddb1edd0b0b92c3d0f36fb92a9d6da04e3deb256f7810fa1fd07119 | source_code/demo/run_unet.py, demo/evaluate_unet.py, demo/reproduce_unet_ptq.py, requirements-demo.txt, complete FP32 and INT8 ONNX models, checkpoint, notebooks and evidence |
| Sarah_Vehicle_Detection_Report_and_Run_Kit.zip | 23471677 | 0b6aebd75d77c77dddc2b12dd8368e0da3547cb2b6d51d55645044f7ad9a2e37 | Run_Sarah_Vehicle_Model.ipynb, models/vehicle.pt, original FP32 and mixed-INT8 OpenVINO exports, split/calibration manifests and result records |

For Mira's package, the demo, requirements and model paths are relative to the extracted source_code directory.
