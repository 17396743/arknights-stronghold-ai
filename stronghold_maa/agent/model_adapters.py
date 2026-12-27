"""Validate a complete staged package using the same contracts as the live runners."""
from __future__ import annotations

import json
from pathlib import Path

from .model_catalog import ModelError, require


def _native(root: Path, key: str, files: dict) -> None:
    from . import alphaark_runtime as engine
    from .alphaark_rain import check_rain

    directory = root / key
    meta = json.loads((directory / "manifest.json").read_bytes())
    # The inner manifest is read by the CPU engine. Check every path before
    # invoking even its file validator. Keep the original bytes unchanged.
    require(all(files.get(key + "/" + name) == sha and isinstance(sha, str)
                for name, sha in meta["sha256"].items()), "原生模型清单与发布内容不一致")
    if key in ("alphaark_carry_v2", "alphaark_carry_v23"):
        engine._check_native_carry_install(directory, key, force=True)
    else:
        check = {
            "alphaark": engine._check_install,
            "alphaark_stable": engine._check_stable_install,
            "alphaark_bloodwolf": engine._check_bloodwolf_install,
            "unified_metav3": engine._check_unified_metav3_install,
            "alphaark_rain_hs5": check_rain,
        }[key]
        check(root=directory, force=True)


def _onnx(root: Path, key: str, files: dict) -> None:
    import numpy as np
    import onnxruntime as ort

    path = root / (key + ".onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    # Byte loading also excludes graphs relying on unlisted external data.
    session = ort.InferenceSession(path.read_bytes(), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    require([(x.name, x.type) for x in inputs] == [
        ("obs", "tensor(float)"), ("action_mask", "tensor(bool)")],
        "需要 obs 和 action_mask 两个输入")
    require([(x.name, x.type) for x in outputs] == [
        ("logits", "tensor(float)"), ("value", "tensor(float)")],
        "需要依次输出 logits 和 value")
    require(all(len(x.shape) == 2 for x in inputs), "输入需要批次维度")
    obs, actions = (x.shape[1] for x in inputs)
    require((obs, actions) in {(879, 28), (1227, 56), (2119, 56)},
            f"不兼容的输入和动作维度 {obs}/{actions}")
    logits, value = session.run(None, {
        "obs": np.zeros((1, obs), dtype=np.float32),
        "action_mask": np.ones((1, actions), dtype=np.bool_),
    })
    require(logits.shape == (1, actions) and value.shape == (1,)
            and np.isfinite(logits).all() and np.isfinite(value).all(), "离线推理结果异常")
    facing = path.with_suffix(".facing.npz")
    if facing.name in files:
        from facing_policy import FacingPolicy
        require(actions == 56, "自主朝向需要逐格选位模型")
        FacingPolicy.load(facing, base_path=path)
    item = path.with_suffix(".item.npz")
    if item.name in files:
        from item_head import ItemHead
        require(obs == 2119, "检索采购需要 V8 模型")
        ItemHead.load(item, base_path=path, facing_path=facing)


ADAPTERS = {"alphaark": _native, "onnx": _onnx}


def validate(root: Path, key: str, item: dict) -> None:
    try:
        ADAPTERS[item["adapter"]](root, key, item["files"])
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(f"{key} 适配检查失败（{type(exc).__name__}）") from exc
