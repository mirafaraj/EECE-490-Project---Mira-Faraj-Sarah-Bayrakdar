# Deployment comparison summary

## Team-trained CNN baseline: U-Net with ResNet-18 encoder

The complete trained model is a seven-class `segmentation_models_pytorch.Unet` with a ResNet-18 encoder, a five-stage U-Net decoder with channels 256, 128, 64, 32 and 16, skip connections, and a 3×3 seven-channel segmentation head. It has 14,329,079 parameters. The frozen checkpoint is epoch 32 with SHA-256 `8bb028301cdbc7da1c99b5aab0a1be538ab443127e5569cee8bf6a03dc98571a`.

| Variant | mIoU | Δ mIoU vs PyTorch | Macro F1 | Pixel accuracy | Agreement vs PyTorch | Size (MiB) | Median / p95 CPU latency (ms) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.4974 | 0.0000 | 0.6594 | 0.6755 | 100.00% | 54.77 | 3300 / 4297 | 1.00× |
| ONNX FP32 | 0.4974 | +0.0000 | 0.6594 | 0.6755 | 100.00% | 54.67 | 2264 / 2970 | 1.46× |
| ONNX INT8 | 0.4798 | −0.0176 | 0.6446 | 0.6618 | 93.33% | 13.84 | 1931 / 2783 | 1.71× |

Static QDQ INT8 used MinMax calibration with 100 training-only LoveDA images, split evenly between Urban and Rural. Calibration had no overlap with tuning validation or the 1,000-image locked evaluation set. INT8 retained 96.47% of FP32 mIoU while reducing checkpoint size by 74.73%. The original checkpoint hash was unchanged after the experiment.

The strongest class-level retention was Building (+0.0166 IoU) and Forest (+0.0061). The largest loss was Water (−0.0803 IoU). This is a meaningful but not catastrophic PTQ loss. No QAT was performed; further training is stopped for review.

## Cross-model deployment comparison

| Model | Dataset | INT8 mIoU retention | INT8 agreement | Size reduction | INT8 CPU speedup |
|---|---|---:|---:|---:|---:|
| U-Net/ResNet-18 | LoveDA | 96.47% | 93.33% | 74.73% | 1.71× |
| SegFormer | OpenEarthMap | 88.76% | 87.09% | 70.66% | 1.76× |

The CNN retained more of its own FP32 segmentation quality after PTQ, while both models achieved a similar CPU speedup and substantial size reduction. Absolute mIoUs are **not directly comparable** because the models were evaluated on different datasets, class definitions, image pipelines and evaluation splits. This table compares within-model quantization behavior only.

## Evidence locations

The authoritative U-Net run saved its model, architecture, parity, operator audit, metrics, latency samples and confusion matrices under `/content/drive/MyDrive/EECE490_Project/unet_resnet18_int8_ptq_v1`. The authoritative SegFormer run saved its reports under `/content/drive/MyDrive/EECE490/ML project/reports/deployment_colab/full`.
