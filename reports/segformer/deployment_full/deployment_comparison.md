| Variant | Provider | Size MiB | mIoU | ΔmIoU | Macro F1 | Pixel acc. | Agreement | Median s | p95 s | Speedup | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pytorch_fp32 | CPU / PyTorch CPU | 14.20 | 0.5614 | +0.0000 | 0.7111 | 0.7320 | 1.0000 | 7.312 | 8.331 | 1.00× | 807.4 |
| onnx_fp32 | CPU / CPUExecutionProvider | 14.34 | 0.5614 | -0.0000 | 0.7111 | 0.7320 | 1.0000 | 4.546 | 5.736 | 1.61× | 1119.1 |
| onnx_int8 | CPU / CPUExecutionProvider | 4.17 | 0.4983 | -0.0631 | 0.6533 | 0.6986 | 0.8709 | 4.163 | 5.453 | 1.76× | 981.7 |
