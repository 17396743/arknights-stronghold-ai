"""Create weight-free encoder templates. Build dependency: onnx 1.23.2.

The 3 templates contain ONNX constants and typed holes for the existing
economic weights. No model is loaded during this build. Only the economic
transformer changes activation. Projection and scoring stay in Rust.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, checker, helper as H, numpy_helper as N

ARCHES = ((128, 4, 3, "gelu"), (128, 4, 6, "gelu"), (192, 6, 4, "relu"))
SIZE = 128


def build(d, heads, layers, activation):
    if (d, heads, layers, activation) not in ARCHES:
        raise ValueError("Unexpected encoder architecture")
    kind = f"{d}-{heads}-{layers}-{activation}"
    nodes, constants, holes = [], [], []

    def param(x):
        name = "c" + str(len(constants))
        constants.append(N.from_array(np.asarray(x), name))
        return name

    def weight(key, shape, part=None):
        # Insert fixed-length placeholders. Removing the raw_data fields
        # leaves all enclosing protobuf lengths intact for exact reassembly.
        shape = list(shape)
        out = list(shape)
        if part is not None:
            out[0] //= 3
        prefix = hashlib.sha256(f"{kind}:{len(holes)}".encode()).digest()
        x = np.zeros(out[::-1], dtype="<f4")
        x.view("u1").ravel()[:len(prefix)] = np.frombuffer(prefix, "u1")
        holes.append((prefix, x.nbytes, path + key, shape, part))
        return param(x)

    def op(t, *args, **attr):
        name = "n" + str(len(nodes))
        nodes.append(H.make_node(t, list(args), [name], **attr))
        return name

    def linear(x, key, n_in=d, n_out=d, part=None):
        size = 3 * n_out if part is not None else n_out
        w = weight(key + "weight", [size, n_in], part)
        return op("Add", op("MatMul", x, w), weight(key + "bias", [size], part))

    def norm(x, key):
        return op("LayerNormalization", x, weight(key + ".weight", [d]),
                  weight(key + ".bias", [d]), epsilon=1e-5)

    def activate(y):
        if activation == "relu":
            return op("Relu", y)
        erf = op("Erf", op("Mul", y, param(np.float32(2 ** -.5))))
        return op("Mul", op("Mul", y, param(np.float32(.5))), op("Add", param(np.float32(1)), erf))

    x = "x"
    for layer in range(layers):
        path = f"enc.layers.{layer}."
        a = norm(x, "norm1")
        q, k, v = [
            op("Transpose", op("Reshape", linear(a, "self_attn.in_proj_", part=i),
                               param([1, SIZE, heads, d // heads])), perm=perm)
            for i, perm in enumerate(([0, 2, 1, 3], [0, 2, 3, 1], [0, 2, 1, 3]))
        ]
        score = op("Mul", op("MatMul", q, k), param(np.float32((d // heads) ** -.5)))
        att = op("Softmax", op("Add", score, "bias"), axis=-1)
        ctx = op("Reshape", op("Transpose", op("MatMul", att, v), perm=[0, 2, 1, 3]), param([1, SIZE, d]))
        x = op("Add", x, linear(ctx, "self_attn.out_proj."))
        y = linear(norm(x, "norm2"), "linear1.", d, 4 * d)
        x = op("Add", x, linear(activate(y), "linear2.", 4 * d, d))

    def info(name, shape):
        return H.make_tensor_value_info(name, T.FLOAT, shape)

    g = H.make_graph(nodes, kind, [info("x", [1, SIZE, d]), info("bias", [1, 1, 1, SIZE])],
                     [info(x, [1, SIZE, d])], constants)
    model = H.make_model(g, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
    checker.check_model(model)
    raw = model.SerializeToString(deterministic=True)
    pos, chunks = 0, []
    for marker, size, key, shape, part in holes:
        start = raw.index(marker, pos)
        if raw[start + len(marker):start + size].strip(b"\0"):
            raise ValueError("Unexpected protobuf layout")
        chunks.append([base64.b64encode(raw[pos:start]).decode("ascii"), key, shape, part])
        pos = start + size
    template = dict(chunks=chunks, tail=base64.b64encode(raw[pos:]).decode("ascii"))
    return kind, json.dumps(template, separators=(",", ":")).encode("ascii")


def export(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for arch in ARCHES:
        name, data = build(*arch)
        (dest / (name + ".json")).write_bytes(data)
        print(name, hashlib.sha256(data).hexdigest(), len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / "gpu" / "encoders")
    export(parser.parse_args().dest)
