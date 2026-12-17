"""item_head.py 与 train_items.py 的合成数据离线单测与端到端 CPU 烟测。"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import item_head  # noqa: E402
from item_head import ITEMS, ItemHead, extract_features  # noqa: E402
import train_items  # noqa: E402


def _make_bound_files(tmp_path: Path) -> tuple[Path, Path]:
    base = tmp_path / "dummy_base.onnx"
    facing = tmp_path / "dummy_duel.facing.npz"
    base.write_bytes(b"FAKE-ONNX-MODEL-BYTES-V1")
    facing.write_bytes(b"FAKE-FACING-NPZ-BYTES-V1")
    return base, facing


def _write_synthetic_jsonl(
    path: Path,
    *,
    n_seeds: int = 320,
    seed_offset: int = 900000,
    hr_count: int = 18,
    rng_seed: int = 2026,
) -> list[dict]:
    rng = random.Random(rng_seed)
    rows: list[dict] = []

    for i in range(n_seeds):
        game_seed = seed_offset + i
        # 简易通讯机：大部分对局出现，高余额+低盟约人数倾向正向 R14，低余额+满盟约倾向负向 R14
        if i % 5 != 0:
            money = rng.choice([2, 3, 4, 7, 9, 11, 13])
            price = 2
            count = rng.choice([3, 4, 5, 6])
            rnd = rng.choice([7, 8, 9, 11, 12, 13])
            level = 3 if rnd <= 9 else 4
            action = rng.choice([7, 7, 7, 22, 23, 24])
            good = (money >= 7 and count < 6)
            bad = (money <= 3 and count >= 6)
            if good:
                base_r14, other_r14 = (0, 1) if rng.random() < 0.75 else (1, 1)
            elif bad:
                base_r14, other_r14 = (1, 0) if rng.random() < 0.75 else (0, 0)
            else:
                v = 1 if rng.random() < 0.5 else 0
                base_r14, other_r14 = v, v
            base_r15 = 1 if (base_r14 == 1 and rng.random() < 0.4) else 0
            other_r15 = 1 if (other_r14 == 1 and rng.random() < (0.65 if good else 0.3)) else 0
            base_dmg = 1.0 if base_r14 else round(rng.uniform(0.3, 0.85), 4)
            other_dmg = 1.0 if other_r14 else round(min(0.95, max(0.05, base_dmg + (0.12 if good else -0.10))), 4)
            other = {"r14": other_r14, "r15": other_r15, "r14_dmg": other_dmg, "end": 15 if other_r14 else 14}
            rows.append(
                {
                    "seed": game_seed,
                    "event": {
                        "item": "简易通讯机",
                        "step": 80 + i,
                        "prefix": f"deadbeef{i:08x}",
                        "rnd": rnd,
                        "level": level,
                        "money": money,
                        "price": price,
                        "bond": "维多利亚",
                        "count": count,
                        "target": "水灯心",
                        "action": action,
                        "buy": 4,
                        "alternative": other,
                    },
                    "base": {"r14": base_r14, "r15": base_r15, "r14_dmg": base_dmg, "end": 15 if base_r14 else 14},
                    "other": other,
                }
            )

        # 寻呼模块：约一半对局出现，余额宽裕且刷新前更有收益
        if i % 2 == 0:
            money = rng.choice([4, 5, 7, 10, 12])
            price = 4
            count = rng.choice([4, 5, 6])
            rnd = rng.choice([11, 12, 13, 14])
            level = 4
            action = rng.choice([7, 7, 22, 24])
            good = (money >= 10 and rnd <= 13)
            bad = (money <= 5 and action == 7)
            if good:
                base_r14, other_r14 = (0, 1) if rng.random() < 0.65 else (1, 1)
            elif bad:
                base_r14, other_r14 = (1, 0) if rng.random() < 0.65 else (0, 0)
            else:
                v = 1 if rng.random() < 0.5 else 0
                base_r14, other_r14 = v, v
            base_r15 = 1 if (base_r14 == 1 and rng.random() < 0.4) else 0
            other_r15 = 1 if (other_r14 == 1 and rng.random() < (0.6 if good else 0.3)) else 0
            base_dmg = 1.0 if base_r14 else round(rng.uniform(0.4, 0.85), 4)
            other_dmg = 1.0 if other_r14 else round(min(0.95, max(0.05, base_dmg + (0.10 if good else -0.10))), 4)
            other = {"r14": other_r14, "r15": other_r15, "r14_dmg": other_dmg, "end": 15 if other_r14 else 14}
            rows.append(
                {
                    "seed": game_seed,
                    "event": {
                        "item": "寻呼模块",
                        "step": 150 + i,
                        "prefix": f"cafebabe{i:08x}",
                        "rnd": rnd,
                        "level": level,
                        "money": money,
                        "price": price,
                        "bond": "叙拉古",
                        "count": count,
                        "target": "伺夜",
                        "action": action,
                        "buy": 5,
                        "alternative": other,
                    },
                    "base": {"r14": base_r14, "r15": base_r15, "r14_dmg": base_dmg, "end": 15 if base_r14 else 14},
                    "other": other,
                }
            )

        # 人事部记录：极少样本 (< 80)，故意给全 +1 R14 信号以验证低样本门控仍输出 0.0
        if i < hr_count:
            other = {"r14": 1, "r15": 1, "r14_dmg": 1.0, "end": 15}
            rows.append(
                {
                    "seed": game_seed,
                    "event": {
                        "item": "人事部记录",
                        "step": 200 + i,
                        "prefix": f"feedface{i:08x}",
                        "rnd": 14,
                        "level": 5,
                        "money": 6,
                        "price": 3,
                        "bond": "炎",
                        "count": 6,
                        "target": "仇白",
                        "action": 7,
                        "buy": 5,
                        "alternative": other,
                    },
                    "base": {"r14": 0, "r15": 0, "r14_dmg": 0.2, "end": 14},
                    "other": other,
                }
            )

    # 故意打乱行顺序，验证按 seed 整局切分不受行顺序影响
    rng.shuffle(rows)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def _imported_top_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def test_script_dependency_isolation():
    head_mods = _imported_top_modules(HERE / "item_head.py")
    assert "numpy" in head_mods
    for forbidden in ("torch", "sklearn", "env", "recruitment", "facing_policy", "facing_rollout", "decide"):
        assert forbidden not in head_mods

    train_mods = _imported_top_modules(HERE / "train_items.py")
    assert {"numpy", "torch", "item_head"}.issubset(train_mods)
    for forbidden in ("sklearn", "env", "recruitment", "facing_policy", "facing_rollout", "decide"):
        assert forbidden not in train_mods


def test_whitelist_extraction_ignores_forbidden_fields():
    base_ev = {
        "item": "简易通讯机",
        "rnd": 12,
        "level": 4,
        "money": 9,
        "price": 2,
        "count": 4,
        "action": 7,
    }
    polluted_a = dict(
        base_ev,
        seed=111,
        step=10,
        prefix="0000",
        bond="维多利亚",
        target="水灯心",
        buy=3,
        alternative={"r14": 1, "r15": 1, "r14_dmg": 1.0},
        secret_future="win",
    )
    polluted_b = dict(
        base_ev,
        seed=999999,
        step=999,
        prefix="ffff",
        bond="叙拉古",
        target="拉普兰德",
        buy=5,
        alternative={"r14": 0, "r15": 0, "r14_dmg": 0.0},
        secret_future="lose",
    )
    x0, i0 = extract_features(base_ev)
    xa, ia = extract_features(polluted_a)
    xb, ib = extract_features(polluted_b)
    assert i0 == ia == ib == 0
    assert np.array_equal(x0, xa)
    assert np.array_equal(x0, xb)


def test_train_export_reload_and_decision_parity_cpu(tmp_path: Path):
    base, facing = _make_bound_files(tmp_path)
    data_path = tmp_path / "train_items.jsonl"
    out_dir = tmp_path / "item_heads"
    rows = _write_synthetic_jsonl(data_path, n_seeds=320, hr_count=18)

    cmd = [
        sys.executable,
        str(HERE / "train_items.py"),
        "--data",
        str(data_path),
        "--base",
        str(base),
        "--facing",
        str(facing),
        "--out",
        str(out_dir),
        "--device",
        "cpu",
        "--epochs",
        "60",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "linear_r14" in proc.stdout
    assert "mlp_r14" in proc.stdout
    assert "mlp_aux" in proc.stdout

    report = json.loads((out_dir / "training.json").read_text(encoding="utf-8"))
    meta = report["meta"]
    assert meta["input_rows"] == len(rows)
    assert meta["seed_overlap"] == 0
    assert meta["device"] == "cpu"
    assert meta["item_active"]["简易通讯机"] is True
    assert meta["item_active"]["寻呼模块"] is True
    assert meta["item_active"]["人事部记录"] is False
    assert meta["item_train_counts"]["人事部记录"] < 80

    expected_cands = ("linear_r14", "mlp_r14", "mlp_aux")
    assert tuple(report["candidates"].keys()) == expected_cands

    rich_comm = {
        "item": "简易通讯机",
        "rnd": 12,
        "level": 4,
        "money": 12,
        "price": 2,
        "count": 4,
        "action": 7,
        "alternative": {"r14": 0, "r15": 0, "r14_dmg": 0.0},
    }
    poor_comm = {
        "item": "简易通讯机",
        "rnd": 12,
        "level": 4,
        "money": 2,
        "price": 2,
        "count": 6,
        "action": 7,
        "alternative": {"r14": 1, "r15": 1, "r14_dmg": 1.0},
    }
    hr_ev = {
        "item": "人事部记录",
        "rnd": 14,
        "level": 5,
        "money": 6,
        "price": 3,
        "count": 6,
        "action": 7,
    }

    for name in expected_cands:
        cand = report["candidates"][name]
        npz_path = out_dir / f"{name}.item.npz"
        assert npz_path.is_file()
        assert cand["file"] == npz_path.name
        assert cand["parameters"] > 0
        assert cand["export"]["sha256"] == item_head.sha256_file(npz_path)
        assert cand["export"]["decision_mismatches"] == 0
        assert cand["export"]["max_abs_diff"] < 1e-4
        assert cand["export"]["any_nan"] is False
        assert cand["val_stats"]["net_r14"] > 0.0
        assert cand["val_stats"]["by_item"]["人事部记录"]["buy_rate"] == 0.0

        # 无 pickle 直接加载验证
        with np.load(npz_path, allow_pickle=False) as z:
            assert z["schema"].item() == item_head.SCHEMA

        # 统一接口加载与行为校验
        head = ItemHead.load(npz_path, base_path=base, facing_path=facing)
        s_rich = head.score(rich_comm)
        s_poor = head.score(poor_comm)
        assert isinstance(s_rich, float) and math.isfinite(s_rich)
        assert isinstance(s_poor, float) and math.isfinite(s_poor)
        assert s_rich > 0.0
        assert s_poor < 0.0

        # 篡改非白名单字段（含 alternative）必须零变化
        rich_mut = dict(rich_comm, alternative={"r14": 1, "r15": 1, "r14_dmg": 1.0}, prefix="xyz", step=999)
        assert head.score(rich_mut) == s_rich

        # 少于 80 训练样本的道具输出中性分 0.0
        assert head.score(hr_ev) == 0.0
        # 未知道具或非刷新/结束动作返回中性分 0.0
        assert head.score(dict(rich_comm, item="未知道具")) == 0.0
        assert head.score(dict(rich_comm, action=0)) == 0.0


def test_alternative_cannot_leak_into_trained_model(tmp_path: Path):
    base, facing = _make_bound_files(tmp_path)
    data_path = tmp_path / "alt_leak.jsonl"
    out_dir = tmp_path / "out_leak"

    # 7 个白名单字段完全恒定，仅 alternative 与标签 100% 相关
    with data_path.open("w", encoding="utf-8") as f:
        for i in range(200):
            label = i % 2
            other = {"r14": label, "r15": label, "r14_dmg": float(label)}
            row = {
                "seed": 1000 + i,
                "event": {
                    "item": "简易通讯机",
                    "rnd": 10,
                    "level": 3,
                    "money": 6,
                    "price": 2,
                    "count": 4,
                    "action": 7,
                    "alternative": other,
                    "prefix": f"label_{label}_{i}",
                    "step": label * 100,
                },
                "base": {"r14": 1 - label, "r15": 1 - label, "r14_dmg": float(1 - label)},
                "other": other,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    args = train_items.parse_args(
        ["--data", str(data_path), "--base", str(base), "--facing", str(facing), "--out", str(out_dir), "--device", "cpu", "--epochs", "30"]
    )
    train_items.train(args)

    ev_win = {"item": "简易通讯机", "rnd": 10, "level": 3, "money": 6, "price": 2, "count": 4, "action": 7, "alternative": {"r14": 1, "r15": 1, "r14_dmg": 1.0}}
    ev_lose = {"item": "简易通讯机", "rnd": 10, "level": 3, "money": 6, "price": 2, "count": 4, "action": 7, "alternative": {"r14": 0, "r15": 0, "r14_dmg": 0.0}}
    for name in ("linear_r14", "mlp_r14", "mlp_aux"):
        head = ItemHead.load(out_dir / f"{name}.item.npz", base_path=base, facing_path=facing)
        assert head.score(ev_win) == head.score(ev_lose)


def test_seed_split_zero_overlap_with_shuffled_multi_item_seeds():
    seeds = np.array([10, 5, 10, 1, 8, 5, 2, 8, 3, 4, 6, 7, 9, 1], dtype=np.int64)
    train_mask, val_mask, train_seeds, val_seeds = train_items.split_by_seed(seeds, 0.25)
    assert train_mask.sum() + val_mask.sum() == len(seeds)
    assert set(seeds[train_mask].tolist()).isdisjoint(set(seeds[val_mask].tolist()))
    assert set(train_seeds.tolist()).isdisjoint(set(val_seeds.tolist()))
    assert max(train_seeds.tolist()) < min(val_seeds.tolist())


def test_sha_binding_and_archive_validation_errors(tmp_path: Path):
    base, facing = _make_bound_files(tmp_path)
    other_base = tmp_path / "other.onnx"
    other_facing = tmp_path / "other.facing.npz"
    other_base.write_bytes(b"DIFFERENT-ONNX")
    other_facing.write_bytes(b"DIFFERENT-FACING")

    head = ItemHead(
        arch="linear",
        candidate="linear_r14",
        weights={
            "w1": np.zeros((item_head.N_FEATURES, 1), dtype=np.float32),
            "b1": np.zeros((1,), dtype=np.float32),
        },
        feat_mean=np.zeros((item_head.N_FEATURES,), dtype=np.float32),
        feat_std=np.ones((item_head.N_FEATURES,), dtype=np.float32),
        item_bias=np.array([0.05, 0.0, 0.0], dtype=np.float32),
        item_active=np.array([1, 0, 0], dtype=np.uint8),
        item_train_counts=np.array([120, 40, 10], dtype=np.int64),
    )
    dst = tmp_path / "linear_r14.item.npz"
    head.save(dst, base_path=base, facing_path=facing)

    # 正常加载成功
    loaded = ItemHead.load(dst, base_path=base, facing_path=facing)
    assert loaded.candidate == "linear_r14"

    # 主模型或朝向文件 SHA 不匹配均报错
    with pytest.raises(ValueError, match="base ONNX"):
        ItemHead.load(dst, base_path=other_base, facing_path=facing)
    with pytest.raises(ValueError, match="facing policy"):
        ItemHead.load(dst, base_path=base, facing_path=other_facing)
    with pytest.raises(FileNotFoundError):
        ItemHead.load(dst, base_path=tmp_path / "missing.onnx", facing_path=facing)

    # 篡改 schema / 额外键 / NaN 权重 / pickle 对象数组均被拒绝
    with np.load(dst, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}

    bad_schema = tmp_path / "bad_schema.item.npz"
    np.savez_compressed(bad_schema, **{**raw, "schema": np.array("wrong.v0")})
    with pytest.raises(ValueError, match="schema"):
        ItemHead.load(bad_schema, base_path=base, facing_path=facing)

    extra_key = tmp_path / "extra_key.item.npz"
    np.savez_compressed(extra_key, **{**raw, "unexpected": np.array([1], dtype=np.int64)})
    with pytest.raises(ValueError, match="archive keys"):
        ItemHead.load(extra_key, base_path=base, facing_path=facing)

    nan_w = raw["w1"].copy()
    nan_w[0, 0] = np.nan
    bad_nan = tmp_path / "bad_nan.item.npz"
    np.savez_compressed(bad_nan, **{**raw, "w1": nan_w})
    with pytest.raises(ValueError, match="Non-finite"):
        ItemHead.load(bad_nan, base_path=base, facing_path=facing)

    pickled = tmp_path / "pickled.item.npz"
    np.savez(pickled, **{**raw, "candidate": np.array({"bad": "object"}, dtype=object)})
    with pytest.raises(ValueError):
        ItemHead.load(pickled, base_path=base, facing_path=facing)


def test_invalid_and_extreme_event_inputs_never_return_nan():
    head = ItemHead(
        arch="linear",
        candidate="linear_r14",
        weights={
            "w1": np.full((item_head.N_FEATURES, 1), 0.1, dtype=np.float32),
            "b1": np.array([0.02], dtype=np.float32),
        },
        feat_mean=np.zeros((item_head.N_FEATURES,), dtype=np.float32),
        feat_std=np.ones((item_head.N_FEATURES,), dtype=np.float32),
        item_bias=np.array([0.01, 0.01, 0.0], dtype=np.float32),
        item_active=np.array([1, 1, 0], dtype=np.uint8),
        item_train_counts=np.array([200, 100, 5], dtype=np.int64),
    )

    # 非法/缺失/NaN 数值必须抛 ValueError，绝不返回 NaN
    with pytest.raises(ValueError):
        head.score({"item": "简易通讯机", "rnd": 10, "level": 3, "money": float("nan"), "price": 2, "count": 4, "action": 7})
    with pytest.raises(ValueError):
        head.score({"item": "简易通讯机", "rnd": float("inf"), "level": 3, "money": 5, "price": 2, "count": 4, "action": 7})
    with pytest.raises(ValueError):
        head.score({"item": "简易通讯机", "rnd": 10, "level": 3, "money": 5, "price": 2, "action": 7})
    with pytest.raises(ValueError):
        head.score({"item": "简易通讯机", "rnd": 10, "level": 3, "money": 5, "price": 2, "count": 4, "action": True})

    # 极端但有限的数值被特征裁剪保护，必须返回有限 float
    extreme = head.score(
        {"item": "简易通讯机", "rnd": 999, "level": 99, "money": 1e9, "price": -100, "count": 999, "action": 22}
    )
    assert isinstance(extreme, float) and math.isfinite(extreme)


def test_all_items_below_threshold_outputs_neutral(tmp_path: Path):
    base, facing = _make_bound_files(tmp_path)
    data_path = tmp_path / "tiny.jsonl"
    out_dir = tmp_path / "tiny_out"
    _write_synthetic_jsonl(data_path, n_seeds=30, hr_count=5)

    args = train_items.parse_args(
        ["--data", str(data_path), "--base", str(base), "--facing", str(facing), "--out", str(out_dir), "--device", "cpu", "--epochs", "10"]
    )
    report = train_items.train(args)
    assert all(not active for active in report["meta"]["item_active"].values())

    ev = {"item": "简易通讯机", "rnd": 12, "level": 4, "money": 10, "price": 2, "count": 4, "action": 7}
    for name in ("linear_r14", "mlp_r14", "mlp_aux"):
        head = ItemHead.load(out_dir / f"{name}.item.npz", base_path=base, facing_path=facing)
        assert head.score(ev) == 0.0
