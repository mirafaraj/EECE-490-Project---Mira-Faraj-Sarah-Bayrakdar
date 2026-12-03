"""Aggregate identical-dataset deployment results into four-row evidence tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw


ORDER = ("pytorch_fp32", "onnx_fp32", "onnx_int8")


def _plot(path: Path, rows: list[dict]) -> None:
    width, height = 1100, 620
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    colors = ((55, 126, 184), (77, 175, 74), (228, 26, 28))
    panels = (("mIoU", "miou", 1.0), ("Median latency (s)", "latency_median_seconds", max(row["latency_median_seconds"] for row in rows)), ("Artifact size (MiB)", "artifact_mib", max(row["artifact_mib"] for row in rows)))
    for panel_index, (title, key, scale) in enumerate(panels):
        left = 35 + panel_index * 355
        top, bottom = 70, 535
        draw.text((left, 25), title, fill="black")
        draw.line((left, bottom, left + 310, bottom), fill="black", width=2)
        for index, row in enumerate(rows):
            value = row[key]
            bar_height = int(390 * value / scale) if scale else 0
            x0 = left + 25 + index * 95
            draw.rectangle((x0, bottom - bar_height, x0 + 62, bottom), fill=colors[index])
            draw.text((x0, bottom - bar_height - 22), f"{value:.3f}", fill="black")
            draw.text((x0, bottom + 12), row["variant"].replace("_", "\n"), fill="black")
    draw.text((35, 595), "Identical holdout and timing scope; lower latency/size is better, higher mIoU is better.", fill="black")
    image.save(path)


def aggregate(result_root: Path, output_dir: Path) -> list[dict]:
    results = {}
    for variant in ORDER:
        path = result_root / variant / "metrics.json"
        if path.is_file():
            results[variant] = json.loads(path.read_text(encoding="utf-8"))
        else:
            results[variant] = {"variant": variant, "status": "not_run", "reason": "No compatible local execution result"}
    reference = results["pytorch_fp32"]
    if reference.get("status") != "ran":
        raise ValueError("PyTorch reference result is required")
    ref_metrics = reference["foreground_metrics"]
    ref_pixel_accuracy = reference["all_class_metrics"]["pixel_accuracy"]
    rows = []
    for variant in ORDER:
        result = results[variant]
        row = {"variant": variant, "status": result.get("status")}
        if result.get("status") == "ran":
            metrics = result["foreground_metrics"]
            row.update({
                "device_provider": f"{result['device']} / {result['provider']}",
                "artifact_bytes": result["artifact_bytes"],
                "artifact_mib": result["artifact_bytes"] / (1024 * 1024),
                "size_reduction_vs_pytorch": 1 - result["artifact_bytes"] / reference["artifact_bytes"],
                "miou": metrics["miou"],
                "miou_delta": metrics["miou"] - ref_metrics["miou"],
                "macro_f1": metrics["macro_f1"],
                "macro_f1_delta": metrics["macro_f1"] - ref_metrics["macro_f1"],
                "pixel_accuracy": result["all_class_metrics"]["pixel_accuracy"],
                "pixel_accuracy_delta": result["all_class_metrics"]["pixel_accuracy"] - ref_pixel_accuracy,
                "pixel_agreement_vs_pytorch": result["pixel_agreement_vs_pytorch"],
                "latency_median_seconds": result["latency_median_seconds"],
                "latency_p95_seconds": result["latency_p95_seconds"],
                "latency_speedup_vs_pytorch": reference["latency_median_seconds"] / result["latency_median_seconds"],
                "peak_rss_bytes": result["peak_rss_bytes"],
                "peak_rss_delta_bytes": result["peak_rss_delta_bytes"],
            })
            for item in metrics["per_class"]:
                row[f"{item['label']}_iou"] = item["iou"]
                row[f"{item['label']}_f1"] = item["f1"]
        else:
            row["reason"] = result.get("reason", result.get("error", "not runnable"))
        rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "deployment_comparison.json").write_text(json.dumps({"dataset_manifest_sha256": reference["dataset_manifest_sha256"], "sample_count": reference["sample_count"], "rows": rows, "raw_results": results}, indent=2), encoding="utf-8")
    fields = sorted({key for row in rows for key in row}, key=lambda key: (key not in ("variant", "status", "device_provider"), key))
    with (output_dir / "deployment_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Variant | Provider | Size MiB | mIoU | ΔmIoU | Macro F1 | Pixel acc. | Agreement | Median s | p95 s | Speedup | Peak RSS MiB |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["status"] == "ran":
            lines.append(f"| {row['variant']} | {row['device_provider']} | {row['artifact_mib']:.2f} | {row['miou']:.4f} | {row['miou_delta']:+.4f} | {row['macro_f1']:.4f} | {row['pixel_accuracy']:.4f} | {row['pixel_agreement_vs_pytorch']:.4f} | {row['latency_median_seconds']:.3f} | {row['latency_p95_seconds']:.3f} | {row['latency_speedup_vs_pytorch']:.2f}× | {row['peak_rss_bytes']/(1024*1024):.1f} |")
        else:
            lines.append(f"| {row['variant']} | not run | — | — | — | — | — | — | — | — | — | — |")
    (output_dir / "deployment_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plot(output_dir / "deployment_comparison.png", rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/deployment"))
    args = parser.parse_args()
    print(json.dumps(aggregate(args.result_root, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
