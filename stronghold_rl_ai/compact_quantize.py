"""Pack V8 ONNX weights as INT8 constants. Activations and I/O stay FP32."""
from __future__ import annotations

import argparse
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def _output_axis(name, rank, users):
    """Trace a shared initializer through transposes back to its channel axis."""
    axes = set()
    for node, slot in users[name]:
        attrs = {a.name: a for a in node.attribute}
        if node.op_type == "MatMul" and slot == 1:
            axis = rank - 1
        elif node.op_type == "Gemm" and slot == 1 and rank == 2:
            axis = 0 if "transB" in attrs and attrs["transB"].i else 1
        elif node.op_type == "Transpose":
            perm = attrs["perm"].ints if "perm" in attrs else range(rank - 1, -1, -1)
            dest_axis = _output_axis(node.output[0], rank, users)
            if dest_axis is None:
                return None
            axis = perm[dest_axis]
        elif node.op_type in ("Add", "Expand") and rank == 3:
            # V8 position, type and register tensors have shape [1, tokens, width].
            axis = 1
        elif node.op_type == "Gather" and slot == 0 and rank == 2:
            axis = attrs["axis"].i % rank if "axis" in attrs else 0
        else:
            return None
        axes.add(axis)
    return axes.pop() if len(axes) == 1 else None


def _pack(weight: np.ndarray, axis: int):
    """Per-channel affine INT8 with an exact zero, also for constant channels."""
    if not np.isfinite(weight).all():
        raise ValueError("Cannot quantize a non-finite weight")
    reduce = tuple(i for i in range(weight.ndim) if i != axis)
    lo = np.minimum(weight.min(axis=reduce, keepdims=True), 0.0)
    hi = np.maximum(weight.max(axis=reduce, keepdims=True), 0.0)
    scale = (hi - lo) / 255.0
    scale[scale == 0] = 1.0
    zero = np.clip(np.rint(-lo / scale) - 128, -128, 127)
    packed = np.clip(np.rint(weight / scale) + zero, -128, 127).astype(np.int8)
    return packed, scale.reshape(-1).astype(np.float32), zero.reshape(-1).astype(np.int8)


def quantize(source: Path, dest: Path) -> Path:
    """Write a self-contained ONNX file, preserving the original public signature."""
    import onnx
    from onnx import helper, numpy_helper

    source, dest = Path(source), Path(dest)
    if source.resolve() == dest.resolve():
        raise ValueError("Specify a different file for the packed model")
    model = onnx.load(source)
    if not any(x.domain in ("", "ai.onnx") and x.version >= 13 for x in model.opset_import):
        raise ValueError("Per-channel DequantizeLinear requires ONNX opset >= 13")
    graph = model.graph
    users = defaultdict(list)
    for node in graph.node:
        for slot, name in enumerate(node.input):
            users[name].append((node, slot))
    inputs = {x.name for x in graph.input}
    dequant = []
    for idx, tensor in enumerate(list(graph.initializer)):
        # Leave layer norms, biases and overridable inputs untouched.
        name = tensor.name
        if name in inputs or tensor.data_type != onnx.TensorProto.FLOAT or len(tensor.dims) not in (2, 3):
            continue
        axis = _output_axis(name, len(tensor.dims), users)
        if axis is None:
            continue
        packed, scale, zero = _pack(numpy_helper.to_array(tensor), axis)
        names = [f"v8_int8_{idx}_{part}" for part in ("weight", "scale", "zero")]
        tensor.CopyFrom(numpy_helper.from_array(packed, names[0]))
        graph.initializer.extend([numpy_helper.from_array(scale, names[1]),
                                  numpy_helper.from_array(zero, names[2])])
        dequant.append(helper.make_node("DequantizeLinear", names, [name], axis=axis))
    if not dequant:
        raise ValueError("No compatible FP32 weights found")
    # Reuse the initializer's original name as the output seen by all its consumers.
    for node in reversed(dequant):
        graph.node.insert(0, node)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        candidate = Path(tmp) / dest.name
        onnx.save(model, candidate)
        onnx.checker.check_model(str(candidate))
        candidate.replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    result = quantize(args.source, args.dest)
    print(f"{result} ({result.stat().st_size:,} bytes)")
