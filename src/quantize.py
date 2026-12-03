"""Static QDQ INT8 quantization for the fixed 512x512 SegFormer ONNX graph."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _center_tile(path: Path, size: int = 512) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    if height >= size and width >= size:
        row = (height - size) // 2
        col = (width - size) // 2
        return rgb[row : row + size, col : col + size]
    return np.pad(rgb, ((0, max(0, size - height)), (0, max(0, size - width)), (0, 0)), mode="edge")[:size, :size]


class SegformerCalibrationReader:
    def __init__(self, dataset_dir: Path, processor, *, limit: int | None = None) -> None:
        from onnxruntime.quantization import CalibrationDataReader

        if not isinstance(self, CalibrationDataReader):
            # ORT uses duck typing; this branch documents the intended protocol.
            pass
        manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        samples = manifest["samples"][:limit]
        self.items = [dataset_dir / sample["image"] for sample in samples]
        self.processor = processor
        self.index = 0

    def get_next(self):
        if self.index >= len(self.items):
            return None
        tile = _center_tile(self.items[self.index])
        self.index += 1
        values = self.processor(images=[tile], return_tensors="np")["pixel_values"]
        return {"pixel_values": np.asarray(values, dtype=np.float32)}

    def rewind(self):
        self.index = 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantize(fp32_path: Path, int8_path: Path, calibration_dir: Path, processor, *, calibration_limit: int | None = None) -> dict:
    import onnx
    from onnx import TensorProto
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    reader = SegformerCalibrationReader(calibration_dir, processor, limit=calibration_limit)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        str(fp32_path),
        str(int8_path),
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
        reduce_range=False,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    model = onnx.load(int8_path)
    onnx.checker.check_model(model, full_check=True)
    node_types: dict[str, int] = {}
    for node in model.graph.node:
        node_types[node.op_type] = node_types.get(node.op_type, 0) + 1
    initializer_types: dict[str, int] = {}
    for initializer in model.graph.initializer:
        name = TensorProto.DataType.Name(initializer.data_type)
        initializer_types[name] = initializer_types.get(name, 0) + 1
    qdq_nodes = node_types.get("QuantizeLinear", 0) + node_types.get("DequantizeLinear", 0)
    if qdq_nodes == 0 or not (initializer_types.get("INT8", 0) or initializer_types.get("UINT8", 0)):
        raise ValueError("Quantized graph contains no QDQ nodes or integer initializers")
    manifest = json.loads((calibration_dir / "manifest.json").read_text(encoding="utf-8"))
    calibration_samples = manifest["samples"][:calibration_limit]
    return {
        "checker": "passed",
        "format": "QDQ static INT8",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "calibration_method": "MinMax",
        "per_channel": True,
        "op_types": ["Conv", "MatMul", "Gemm"],
        "node_types": node_types,
        "initializer_dtypes": initializer_types,
        "calibration_dataset": str(calibration_dir),
        "calibration_sample_count": len(calibration_samples),
        "calibration_ids": [sample["id"] for sample in calibration_samples],
        "bytes": int8_path.stat().st_size,
        "sha256": _sha256(int8_path),
        "source_sha256": _sha256(fp32_path),
    }


def main() -> None:
    from .model import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-path", type=Path, required=True)
    parser.add_argument("--int8-path", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--calibration-limit", type=int)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    _, processor = load_model("cpu", args.model_path)
    report = quantize(args.fp32_path, args.int8_path, args.calibration_dir, processor, calibration_limit=args.calibration_limit)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
