"""将 garrison-rl v0.1 的 sp3 经济策略转换为纯 ONNX。仅供离线构建环境使用。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import types

AUTHOR_CODE = "0e9f505e628ea17a3081f7f2f5f92a492c29e78f44c58c9155df8b335133c9e8"
CHECKPOINT = "36f3f951c3b32fadf8b42dd566257f1650242ebe99051ec7bcf565be762a4860"
SHAPES = {
    "g": (17,), "run": (99,), "unit_op": (20,), "unit_f": (20, 6), "unit_items": (20, 2),
    "shop": (26,), "offer": (3,), "hand": (5,), "hand_adv": (5,), "item": (1,), "cov": (26, 5),
    "kind": (128,), "ptr": (128, 2), "amask": (128,), "level": (1,), "want": (156, 2),
    "plan_g": (4,), "plan_cov": (26, 1), "preview": (12,),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-py", type=Path, required=True, help="CarlosDJY/garrison-rl v0.1 的 python/garrison_rl/model.py")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    source = args.model_py.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != AUTHOR_CODE or hashlib.sha256(args.weights.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("仅支持经核对的 v0.1 官方定义文件与 sp3 权重")
    if args.output.exists():
        raise FileExistsError(args.output)
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    # v0.1 的作者代码只在隔离的转换环境内加载，实机安装包只使用校验过的 ONNX 图。
    mod = types.ModuleType("garrison_v01")
    exec(compile(source, "garrison_v01.py", "exec"), mod.__dict__)
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    spec = types.SimpleNamespace(n_ops=155, n_cov=26, n_items=65, p_len=12, r_feats=99,
                                 op_static=weights["op_static"].numpy(), spec={"kinds": list(range(11))},
                                 layout=mod.Layout(26))
    policy = mod.Policy(spec)
    policy.load_state_dict(weights, strict=True)
    policy.eval()

    class Export(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = policy

        def forward(self, *values):
            return self.policy(dict(zip(SHAPES, values)))

    net = Export().eval()
    def sample(n):
        x = {}
        for name, shape in SHAPES.items():
            dims = (1,) + shape
            if name in {"unit_op", "unit_items", "shop", "offer", "hand", "item"}:
                x[name] = torch.randint(-1, 30, dims)
                x[name][:, n:] = -1
            elif name in {"kind", "ptr"}:
                x[name] = torch.randint(0, 11 if name == "kind" else 80, dims)
            elif name == "amask":
                x[name] = torch.arange(128).reshape(1, 128) < max(1, n * 4)
            else:
                x[name] = torch.rand(dims)
        return x

    args.output.parent.mkdir(exist_ok=True, parents=True)
    sample0 = sample(4)
    with torch.no_grad():
        torch.onnx.export(net, tuple(sample0.values()), str(args.output), opset_version=17, dynamo=False,
                          input_names=list(SHAPES), output_names=["logits", "value"])
    onnx.checker.check_model(str(args.output))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.output), opts, providers=["CPUExecutionProvider"])
    peak = 0.0
    for n in (0, 1, 2, 5, 12, 18, 20):
        x = sample(n)
        with torch.no_grad():
            a, b = net(*x.values())
        out = session.run(None, {k: v.numpy() for k, v in x.items()})
        for want, got in zip((a, b), out):
            peak = max(peak, float(np.abs(want.numpy() - got).max()))
            np.testing.assert_allclose(want.numpy(), got, atol=5e-5, rtol=1e-5)
        if int(torch.argmax(a)) != int(np.argmax(out[0])):
            raise ValueError("导出的动作首选与原版不同")
    print(json.dumps({"sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "samples": 7, "max_error": peak}))


if __name__ == "__main__":
    main()
