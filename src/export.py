"""Fixed-shape ONNX export and structural validation for pinned SegFormer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .model import load_model


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_fp32(model_path: Path, output_path: Path, *, device: str = "cpu") -> dict:
    import torch
    import torch.nn.functional as functional

    model, _ = load_model(device, model_path)

    class ExportWrapper(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, pixel_values):
            logits = self.wrapped(pixel_values=pixel_values).logits
            return functional.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False)

    wrapper = ExportWrapper(model).eval().to(device)
    example = torch.zeros((1, 3, 512, 512), dtype=torch.float32, device=device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        example,
        output_path,
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    report = validate_onnx(output_path, expect_fp16=False)
    report.update({"variant": "onnx_fp32", "bytes": output_path.stat().st_size, "sha256": file_sha256(output_path), "opset": 17, "fixed_spatial_shape": [512, 512]})
    return report


def convert_fp16(fp32_path: Path, fp16_path: Path) -> dict:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(fp32_path)
    converted = float16.convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=False)
    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(converted, fp16_path)
    report = validate_onnx(fp16_path, expect_fp16=True)
    report.update({"variant": "onnx_fp16", "bytes": fp16_path.stat().st_size, "sha256": file_sha256(fp16_path), "source_sha256": file_sha256(fp32_path), "keep_io_types": True})
    return report


def validate_onnx(path: Path, *, expect_fp16: bool) -> dict:
    import onnx
    from onnx import TensorProto

    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model)
    input_tensor = inferred.graph.input[0]
    output_tensor = inferred.graph.output[0]
    input_dims = [dimension.dim_value or dimension.dim_param for dimension in input_tensor.type.tensor_type.shape.dim]
    output_dims = [dimension.dim_value or dimension.dim_param for dimension in output_tensor.type.tensor_type.shape.dim]
    initializer_types: dict[str, int] = {}
    for initializer in inferred.graph.initializer:
        name = TensorProto.DataType.Name(initializer.data_type)
        initializer_types[name] = initializer_types.get(name, 0) + 1
    value_types: dict[str, int] = {}
    for value in list(inferred.graph.value_info) + list(inferred.graph.output):
        if value.type.HasField("tensor_type"):
            name = TensorProto.DataType.Name(value.type.tensor_type.elem_type)
            value_types[name] = value_types.get(name, 0) + 1
    if input_dims[-2:] != [512, 512] or output_dims[-3:] != [9, 512, 512]:
        raise ValueError(f"Unexpected ONNX shapes: input={input_dims}, output={output_dims}")
    fp16_count = initializer_types.get("FLOAT16", 0) + value_types.get("FLOAT16", 0)
    if expect_fp16 and fp16_count == 0:
        raise ValueError("FP16 graph contains no FLOAT16 tensors")
    if not expect_fp16 and initializer_types.get("FLOAT16", 0):
        raise ValueError("FP32 graph unexpectedly contains FLOAT16 initializers")
    return {
        "checker": "passed",
        "input_name": input_tensor.name,
        "input_shape": input_dims,
        "input_dtype": TensorProto.DataType.Name(input_tensor.type.tensor_type.elem_type),
        "output_name": output_tensor.name,
        "output_shape": output_dims,
        "output_dtype": TensorProto.DataType.Name(output_tensor.type.tensor_type.elem_type),
        "node_count": len(inferred.graph.node),
        "initializer_dtypes": initializer_types,
        "inferred_value_dtypes": value_types,
        "fp16_tensor_count": fp16_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/deployment"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    fp32_path = args.output_dir / "satlens_segformer_512_fp32.onnx"
    fp16_path = args.output_dir / "satlens_segformer_512_fp16.onnx"
    report = {"fp32": export_fp32(args.model_path, fp32_path, device=args.device), "fp16": convert_fp16(fp32_path, fp16_path)}
    report_path = args.output_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
