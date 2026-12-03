from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
COLORS = {"pytorch_fp32": "#345995", "onnx_fp32": "#2a9d8f", "onnx_int8": "#e76f51"}


def save_cnn_overview():
    frame = pd.read_csv(HERE / "cnn_unet_results.csv")
    labels = ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    colors = [COLORS[name] for name in frame["variant"]]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    specs = [
        ("miou", "LoveDA mIoU", (0.44, 0.51), "{:.3f}"),
        ("model_size_mib", "Model size (MiB)", (0, 60), "{:.1f}"),
        ("median_cpu_latency_ms", "Median CPU latency (ms)", (0, 3600), "{:.0f}"),
    ]
    for axis, (column, title, ylim, fmt) in zip(axes, specs):
        bars = axis.bar(labels, frame[column], color=colors)
        axis.set_title(title)
        axis.set_ylim(*ylim)
        axis.grid(axis="y", alpha=0.2)
        axis.tick_params(axis="x", rotation=20)
        for bar, value in zip(bars, frame[column]):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value),
                      ha="center", va="bottom", fontsize=9)
    fig.suptitle("Team-trained U-Net/ResNet-18: FP32 to INT8 deployment trade-off")
    fig.tight_layout()
    fig.savefig(HERE / "cnn_deployment_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_per_class():
    frame = pd.read_csv(HERE / "cnn_unet_per_class.csv")
    x = np.arange(len(frame))
    width = 0.38
    fig, axis = plt.subplots(figsize=(11, 4.8))
    axis.bar(x - width / 2, frame["pytorch_fp32_iou"], width,
             label="PyTorch FP32", color=COLORS["pytorch_fp32"])
    axis.bar(x + width / 2, frame["onnx_int8_iou"], width,
             label="ONNX INT8", color=COLORS["onnx_int8"])
    axis.axhline(0, color="black", linewidth=0.7)
    axis.set_xticks(x, frame["class"], rotation=25, ha="right")
    axis.set_ylim(0, 0.72)
    axis.set_ylabel("IoU")
    axis.set_title("LoveDA per-class IoU before and after INT8 PTQ")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "cnn_per_class_iou.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_cross_model():
    frame = pd.read_csv(HERE / "cross_model_quantization_comparison.csv")
    labels = frame["model"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1))
    specs = [
        ("relative_miou_retention_percent", "FP32 mIoU retained (%)", (80, 100), "{:.1f}%"),
        ("size_reduction_percent", "Size reduction (%)", (0, 82), "{:.1f}%"),
        ("int8_speedup_vs_pytorch", "INT8 speedup vs PyTorch", (0, 2.0), "{:.2f}×"),
    ]
    for axis, (column, title, ylim, fmt) in zip(axes, specs):
        bars = axis.bar(x, frame[column], color=["#345995", "#8f5ba6"])
        axis.set_xticks(x, labels, rotation=12)
        axis.set_ylim(*ylim)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        for bar, value in zip(bars, frame[column]):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value),
                      ha="center", va="bottom", fontsize=9)
    fig.suptitle("Within-model quantization behavior (different datasets)")
    fig.text(0.5, -0.01,
             "Absolute mIoUs are not compared: U-Net uses LoveDA; SegFormer uses OpenEarthMap.",
             ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "cross_model_quantization_retention.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    save_cnn_overview()
    save_per_class()
    save_cross_model()
    print("Saved three comparison plots to", HERE)
