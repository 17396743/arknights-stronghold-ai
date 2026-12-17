"""招募道具辅助网络训练与导出脚本（PyTorch CUDA/CPU 训练 -> 纯 NumPy .item.npz 部署）。

用法：
python train_items.py --data train_items.jsonl --base path.onnx --facing duel.facing.npz --out item_heads --device cuda

特点：
- 仅依赖 Python 标准库、numpy、torch 与同目录 item_head.py；
- 严格 7 字段白名单，绝不使用 event["alternative"] / seed / prefix / step / bond / target / buy；
- 按 seed 整局切分训练/验证集，确保零跨局泄漏；
- 固定超参输出 3 个有区分度候选：linear_r14、mlp_r14、mlp_aux；
- 训练样本少于 80 的道具自动置为未激活，推理固定输出中性分 0.0（保持原模型动作）。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import nn

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from item_head import (  # noqa: E402
    ITEMS,
    MIN_ITEM_SAMPLES_DEFAULT,
    N_FEATURES,
    N_ITEMS,
    SCHEMA,
    WHITELIST_FIELDS,
    ItemHead,
    extract_features,
    sanitize_event,
    sha256_file,
)


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    arch: str
    hidden: int
    dropout: float
    w_r14: float
    w_r15: float
    w_dmg: float
    shrinkage_kappa: float
    l2: float
    lr: float


CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        name="linear_r14",
        arch="linear",
        hidden=0,
        dropout=0.0,
        w_r14=1.0,
        w_r15=0.0,
        w_dmg=0.0,
        shrinkage_kappa=150.0,
        l2=0.50,
        lr=0.01,
    ),
    CandidateSpec(
        name="mlp_r14",
        arch="mlp",
        hidden=16,
        dropout=0.15,
        w_r14=1.0,
        w_r15=0.0,
        w_dmg=0.0,
        shrinkage_kappa=150.0,
        l2=0.03,
        lr=0.005,
    ),
    CandidateSpec(
        name="mlp_aux",
        arch="mlp",
        hidden=16,
        dropout=0.15,
        w_r14=1.0,
        w_r15=0.15,
        w_dmg=0.10,
        shrinkage_kappa=150.0,
        l2=0.03,
        lr=0.005,
    ),
)


def _finite_outcome(mapping: Any, key: str, line_no: int, side: str) -> float:
    if not isinstance(mapping, dict) or key not in mapping:
        raise ValueError(f"Line {line_no}: missing {side}.{key}")
    raw = mapping[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Line {line_no}: {side}.{key} must be numeric")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Line {line_no}: {side}.{key} is non-finite")
    return val


def read_jsonl(path: Path) -> dict[str, Any]:
    """读取 UTF-8 JSONL，严格通过白名单解析特征并计算配对差值信号。"""
    if not path.is_file():
        raise FileNotFoundError(f"Training data not found: {path}")

    seeds: list[int] = []
    feats: list[np.ndarray] = []
    item_indices: list[int] = []
    dr14_list: list[float] = []
    dr15_list: list[float] = []
    ddmg_list: list[float] = []
    raw_events: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()
    dup_pairs = 0
    input_rows = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            input_rows += 1
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_no}: JSON row must be an object")
            for req in ("seed", "event", "base", "other"):
                if req not in row:
                    raise ValueError(f"Line {line_no}: missing required key {req!r}")

            seed = row["seed"]
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"Line {line_no}: seed must be int")

            raw_ev = row["event"]
            if not isinstance(raw_ev, dict):
                raise ValueError(f"Line {line_no}: event must be an object")

            # 先白名单清洗再提取特征，物理隔绝 alternative 等字段
            clean_ev = sanitize_event(raw_ev)
            x, item_idx = extract_features(clean_ev)

            base = row["base"]
            other = row["other"]
            b_r14 = _finite_outcome(base, "r14", line_no, "base")
            o_r14 = _finite_outcome(other, "r14", line_no, "other")
            b_r15 = _finite_outcome(base, "r15", line_no, "base")
            o_r15 = _finite_outcome(other, "r15", line_no, "other")
            b_dmg = _finite_outcome(base, "r14_dmg", line_no, "base")
            o_dmg = _finite_outcome(other, "r14_dmg", line_no, "other")

            pair = (seed, item_idx)
            if pair in seen_pairs:
                dup_pairs += 1
            else:
                seen_pairs.add(pair)

            seeds.append(seed)
            feats.append(x)
            item_indices.append(item_idx)
            dr14_list.append(o_r14 - b_r14)
            dr15_list.append(o_r15 - b_r15)
            ddmg_list.append(float(np.clip(o_dmg - b_dmg, -1.0, 1.0)))
            raw_events.append(raw_ev)

    if input_rows == 0:
        raise ValueError("Input JSONL contains no rows")

    return {
        "input_rows": input_rows,
        "duplicate_seed_item_pairs": dup_pairs,
        "seed": np.asarray(seeds, dtype=np.int64),
        "x": np.stack(feats, axis=0).astype(np.float32),
        "item_idx": np.asarray(item_indices, dtype=np.int64),
        "dr14": np.asarray(dr14_list, dtype=np.float32),
        "dr15": np.asarray(dr15_list, dtype=np.float32),
        "ddmg": np.asarray(ddmg_list, dtype=np.float32),
        "raw_events": raw_events,
    }


def split_by_seed(seeds: np.ndarray, val_ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按唯一 seed 排序后切分整局训练/验证掩码，确保同一局所有道具同侧无泄漏。"""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    unique_seeds = np.unique(seeds)
    if len(unique_seeds) < 2:
        raise ValueError("Need at least 2 distinct seeds to create train/validation split")
    n_val = max(1, min(len(unique_seeds) - 1, int(round(len(unique_seeds) * val_ratio))))
    train_seeds = unique_seeds[:-n_val]
    val_seeds = unique_seeds[-n_val:]
    train_mask = np.isin(seeds, train_seeds)
    val_mask = ~train_mask
    if np.intersect1d(seeds[train_mask], seeds[val_mask]).size != 0:
        raise RuntimeError("Seed leakage detected between train and validation splits")
    return train_mask, val_mask, train_seeds, val_seeds


class ResidualNet(nn.Module):
    """线性或单隐层 Tanh 小 MLP 残差网络。"""

    def __init__(self, spec: CandidateSpec) -> None:
        super().__init__()
        self.spec = spec
        if spec.arch == "linear":
            self.fc1 = nn.Linear(N_FEATURES, 1)
            self.drop = None
            self.fc2 = None
            nn.init.zeros_(self.fc1.weight)
            nn.init.zeros_(self.fc1.bias)
        elif spec.arch == "mlp":
            self.fc1 = nn.Linear(N_FEATURES, spec.hidden)
            self.drop = nn.Dropout(spec.dropout) if spec.dropout > 0.0 else nn.Identity()
            self.fc2 = nn.Linear(spec.hidden, 1)
            nn.init.xavier_uniform_(self.fc1.weight, gain=0.5)
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        else:
            raise ValueError(f"Unsupported arch: {spec.arch!r}")

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.fc2 is None:
            return self.fc1(z).squeeze(-1)
        h = torch.tanh(self.fc1(z))
        h = self.drop(h)
        return self.fc2(h).squeeze(-1)

    def export_weights(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "w1": self.fc1.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
            "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32, copy=True),
        }
        if self.fc2 is not None:
            out["w2"] = self.fc2.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
            out["b2"] = self.fc2.bias.detach().cpu().numpy().astype(np.float32, copy=True)
        return out


def _eval_split(
    scores: np.ndarray,
    item_idx: np.ndarray,
    dr14: np.ndarray,
    dr15: np.ndarray,
    ddmg: np.ndarray,
    item_active: np.ndarray,
) -> dict[str, Any]:
    """统计真实配对决策数、按道具买入比例及配对净增 R14/R15/伤害（不估算假胜率）。"""
    bought = scores > 0.0
    n = int(len(scores))
    buy_n = int(bought.sum())
    by_item: dict[str, Any] = {}
    for k, name in enumerate(ITEMS):
        m = item_idx == k
        mb = m & bought
        kn = int(m.sum())
        kb = int(mb.sum())
        d14_k = dr14[mb]
        by_item[name] = {
            "decisions": kn,
            "active": bool(item_active[k]),
            "buy_count": kb,
            "buy_rate": round(kb / kn, 6) if kn > 0 else 0.0,
            "net_r14": round(float(d14_k.sum()), 6),
            "r14_gained": int((d14_k > 0.0).sum()),
            "r14_lost": int((d14_k < 0.0).sum()),
            "net_r15": round(float(dr15[mb].sum()), 6),
            "net_r14_dmg": round(float(ddmg[mb].sum()), 6),
        }
    d14_all = dr14[bought]
    return {
        "decisions": n,
        "buy_count": buy_n,
        "buy_rate": round(buy_n / n, 6) if n > 0 else 0.0,
        "net_r14": round(float(d14_all.sum()), 6),
        "r14_gained": int((d14_all > 0.0).sum()),
        "r14_lost": int((d14_all < 0.0).sum()),
        "net_r15": round(float(dr15[bought].sum()), 6),
        "net_r14_dmg": round(float(ddmg[bought].sum()), 6),
        "by_item": by_item,
    }


def _train_candidate(
    spec: CandidateSpec,
    *,
    z_train: np.ndarray,
    z_val: np.ndarray,
    x_train: np.ndarray,
    x_val: np.ndarray,
    item_train: np.ndarray,
    item_val: np.ndarray,
    dr14_train: np.ndarray,
    dr15_train: np.ndarray,
    ddmg_train: np.ndarray,
    dr14_val: np.ndarray,
    dr15_val: np.ndarray,
    ddmg_val: np.ndarray,
    raw_events_val: list[dict[str, Any]],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    item_active: np.ndarray,
    item_train_counts: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    out_dir: Path,
    base_path: Path,
    facing_path: Path,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # 复合配对目标：以 R14 为主，按候选配置加入少量辅信号
    y_train = (
        spec.w_r14 * dr14_train
        + spec.w_r15 * dr15_train
        + spec.w_dmg * ddmg_train
    ).astype(np.float32)

    # 经验贝叶斯统计收缩先验（严格仅使用训练集）
    item_bias = np.zeros((N_ITEMS,), dtype=np.float32)
    for k in range(N_ITEMS):
        if item_active[k] == 1:
            n_k = int(item_train_counts[k])
            mean_k = float(y_train[item_train == k].mean())
            shrink = n_k / (n_k + spec.shrinkage_kappa)
            item_bias[k] = np.float32(shrink * mean_k)

    active_train_mask = item_active[item_train] == 1
    model = ResidualNet(spec).to(device)
    param_count = int(sum(p.numel() for p in model.parameters()))
    final_loss = 0.0

    if bool(active_train_mask.any()):
        z_t = torch.as_tensor(z_train[active_train_mask], dtype=torch.float32, device=device)
        resid_np = (y_train - item_bias[item_train])[active_train_mask].astype(np.float32)
        resid_t = torch.as_tensor(resid_np, dtype=torch.float32, device=device)

        opt = torch.optim.Adam(model.parameters(), lr=spec.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=spec.lr * 0.1)
        gen = torch.Generator(device=device).manual_seed(seed + 17)
        n_active = int(len(z_t))

        for _ in range(epochs):
            model.train()
            epoch_loss = 0.0
            steps = 0
            perm = torch.randperm(n_active, device=device, generator=gen)
            for idx in perm.split(batch_size):
                pred = model(z_t[idx])
                mse = torch.mean((pred - resid_t[idx]) ** 2)
                reg = sum((p * p).sum() for p in model.parameters())
                loss = mse + spec.l2 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                epoch_loss += float(loss.detach().item())
                steps += 1
            sched.step()
            final_loss = epoch_loss / max(steps, 1)

    model.eval()
    with torch.no_grad():
        z_val_t = torch.as_tensor(z_val, dtype=torch.float32, device=device)
        resid_val_ref = model(z_val_t).detach().cpu().numpy().astype(np.float32)
        raw_val_ref = item_bias[item_val] + resid_val_ref
        ref_val_scores = np.where(item_active[item_val] == 1, raw_val_ref, np.float32(0.0)).astype(np.float32)

    weights = model.export_weights()
    head = ItemHead(
        arch=spec.arch,
        candidate=spec.name,
        weights=weights,
        feat_mean=feat_mean,
        feat_std=feat_std,
        item_bias=item_bias,
        item_active=item_active,
        item_train_counts=item_train_counts,
    )
    dst = out_dir / f"{spec.name}.item.npz"
    head.save(dst, base_path=base_path, facing_path=facing_path)

    # 无 pickle 回读 + 逐条原始事件决策一致性核对
    reloaded = ItemHead.load(dst, base_path=base_path, facing_path=facing_path)
    np_val_batch = reloaded.score_batch(x_val, item_val)
    np_val_single = np.asarray([reloaded.score(ev) for ev in raw_events_val], dtype=np.float32)
    if not np.isfinite(np_val_batch).all() or not np.isfinite(np_val_single).all():
        raise FloatingPointError(f"Non-finite exported score for candidate {spec.name}")

    max_diff_torch = float(np.abs(ref_val_scores - np_val_single).max()) if len(ref_val_scores) else 0.0
    max_diff_batch = float(np.abs(np_val_batch - np_val_single).max()) if len(np_val_batch) else 0.0
    if not np.allclose(ref_val_scores, np_val_single, rtol=1e-4, atol=1e-4):
        raise ValueError(f"Exported scores diverged from PyTorch for {spec.name}: max_diff={max_diff_torch}")
    if not np.allclose(np_val_batch, np_val_single, rtol=1e-6, atol=1e-6):
        raise ValueError(f"Batch vs single score diverged for {spec.name}: max_diff={max_diff_batch}")

    decision_mismatches = int(((ref_val_scores > 0.0) != (np_val_single > 0.0)).sum())
    np_train_scores = reloaded.score_batch(x_train, item_train)

    train_stats = _eval_split(np_train_scores, item_train, dr14_train, dr15_train, ddmg_train, item_active)
    val_stats = _eval_split(np_val_single, item_val, dr14_val, dr15_val, ddmg_val, item_active)

    return {
        "name": spec.name,
        "file": dst.name,
        "arch": spec.arch,
        "parameters": param_count,
        "hyperparams": {
            "arch": spec.arch,
            "hidden": spec.hidden,
            "dropout": spec.dropout,
            "l2": spec.l2,
            "lr": spec.lr,
            "epochs": epochs,
            "batch": batch_size,
            "shrinkage_kappa": spec.shrinkage_kappa,
            "target_weights": {
                "r14": spec.w_r14,
                "r15": spec.w_r15,
                "r14_dmg": spec.w_dmg,
            },
        },
        "item_bias": {ITEMS[k]: round(float(item_bias[k]), 6) for k in range(N_ITEMS)},
        "final_train_loss": round(float(final_loss), 6),
        "train_stats": train_stats,
        "val_stats": val_stats,
        "export": {
            "file": dst.name,
            "sha256": sha256_file(dst),
            "checked_decisions": int(len(ref_val_scores)),
            "max_abs_diff": round(max_diff_torch, 8),
            "batch_single_max_diff": round(max_diff_batch, 8),
            "decision_mismatches": decision_mismatches,
            "any_nan": False,
        },
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but torch.cuda.is_available() is False")
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False

    base_sha = sha256_file(args.base)
    facing_sha = sha256_file(args.facing)
    data_sha = sha256_file(args.data)

    ds = read_jsonl(args.data)
    train_mask, val_mask, train_seeds, val_seeds = split_by_seed(ds["seed"], args.val_ratio)

    x_train = ds["x"][train_mask]
    x_val = ds["x"][val_mask]
    item_train = ds["item_idx"][train_mask]
    item_val = ds["item_idx"][val_mask]
    dr14_train, dr14_val = ds["dr14"][train_mask], ds["dr14"][val_mask]
    dr15_train, dr15_val = ds["dr15"][train_mask], ds["dr15"][val_mask]
    ddmg_train, ddmg_val = ds["ddmg"][train_mask], ds["ddmg"][val_mask]
    raw_events_val = [ev for ev, is_val in zip(ds["raw_events"], val_mask.tolist()) if is_val]

    # 仅按训练集计算特征标准化参数与样本阈值
    feat_mean = x_train.mean(axis=0).astype(np.float32)
    raw_std = x_train.std(axis=0).astype(np.float32)
    feat_std = np.where(raw_std < 0.05, 1.0, raw_std).astype(np.float32)
    z_train = ((x_train - feat_mean) / feat_std).astype(np.float32)
    z_val = ((x_val - feat_mean) / feat_std).astype(np.float32)

    item_train_counts = np.array(
        [int((item_train == k).sum()) for k in range(N_ITEMS)],
        dtype=np.int64,
    )
    item_val_counts = np.array(
        [int((item_val == k).sum()) for k in range(N_ITEMS)],
        dtype=np.int64,
    )
    item_active = (item_train_counts >= args.min_item_samples).astype(np.uint8)

    args.out.mkdir(parents=True, exist_ok=True)

    device_label = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device)
    )
    meta = {
        "schema": SCHEMA,
        "device": device_label,
        "device_arg": args.device,
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "seed": args.seed,
        "data_path": str(args.data),
        "data_sha256": data_sha,
        "base_path": str(args.base),
        "base_sha256": base_sha,
        "facing_path": str(args.facing),
        "facing_sha256": facing_sha,
        "train_script_sha256": sha256_file(Path(__file__)),
        "item_head_sha256": sha256_file(_HERE / "item_head.py"),
        "input_rows": ds["input_rows"],
        "duplicate_seed_item_pairs": ds["duplicate_seed_item_pairs"],
        "unique_seeds": int(len(train_seeds) + len(val_seeds)),
        "train_seeds": int(len(train_seeds)),
        "val_seeds": int(len(val_seeds)),
        "train_seed_range": [int(train_seeds[0]), int(train_seeds[-1])],
        "val_seed_range": [int(val_seeds[0]), int(val_seeds[-1])],
        "seed_overlap": 0,
        "train_rows": int(train_mask.sum()),
        "val_rows": int(val_mask.sum()),
        "min_item_samples": args.min_item_samples,
        "item_train_counts": {ITEMS[k]: int(item_train_counts[k]) for k in range(N_ITEMS)},
        "item_val_counts": {ITEMS[k]: int(item_val_counts[k]) for k in range(N_ITEMS)},
        "item_active": {ITEMS[k]: bool(item_active[k]) for k in range(N_ITEMS)},
        "whitelist_fields": list(WHITELIST_FIELDS),
        "n_features": N_FEATURES,
        "hyperparams_global": {
            "val_ratio": args.val_ratio,
            "min_item_samples": args.min_item_samples,
            "epochs": args.epochs,
            "batch": args.batch,
            "seed": args.seed,
        },
    }

    # 参考基线：仅用于对照观察（对所有激活道具全买时的真实配对净增）
    always_buy_train = _eval_split(
        item_active[item_train].astype(np.float32),
        item_train,
        dr14_train,
        dr15_train,
        ddmg_train,
        item_active,
    )
    always_buy_val = _eval_split(
        item_active[item_val].astype(np.float32),
        item_val,
        dr14_val,
        dr15_val,
        ddmg_val,
        item_active,
    )

    print(
        json.dumps(
            {
                "device": meta["device"],
                "input_rows": meta["input_rows"],
                "train_rows": meta["train_rows"],
                "val_rows": meta["val_rows"],
                "item_train_counts": meta["item_train_counts"],
                "item_active": meta["item_active"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    candidates_log: dict[str, Any] = {}
    for idx, spec in enumerate(CANDIDATES):
        cand_res = _train_candidate(
            spec,
            z_train=z_train,
            z_val=z_val,
            x_train=x_train,
            x_val=x_val,
            item_train=item_train,
            item_val=item_val,
            dr14_train=dr14_train,
            dr15_train=dr15_train,
            ddmg_train=ddmg_train,
            dr14_val=dr14_val,
            dr15_val=dr15_val,
            ddmg_val=ddmg_val,
            raw_events_val=raw_events_val,
            feat_mean=feat_mean,
            feat_std=feat_std,
            item_active=item_active,
            item_train_counts=item_train_counts,
            device=device,
            seed=args.seed + idx * 1009,
            epochs=args.epochs,
            batch_size=args.batch,
            out_dir=args.out,
            base_path=args.base,
            facing_path=args.facing,
        )
        candidates_log[spec.name] = cand_res
        val_s = cand_res["val_stats"]
        buy_rates = {k: v["buy_rate"] for k, v in val_s["by_item"].items()}
        print(
            json.dumps(
                {
                    "candidate": spec.name,
                    "params": cand_res["parameters"],
                    "val_decisions": val_s["decisions"],
                    "val_buy_rates": buy_rates,
                    "val_net_r14": val_s["net_r14"],
                    "val_net_r15": val_s["net_r15"],
                    "export_sha256": cand_res["export"]["sha256"][:16],
                    "decision_mismatches": cand_res["export"]["decision_mismatches"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    report = {
        "meta": meta,
        "reference_always_buy_active": {
            "train": always_buy_train,
            "val": always_buy_val,
        },
        "candidates": candidates_log,
    }
    _write_json(args.out / "training.json", report)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train compact item purchase heads from paired JSONL data.")
    p.add_argument("--data", type=Path, required=True, help="UTF-8 JSONL training rows path")
    p.add_argument("--base", type=Path, required=True, help="Bound base ONNX model path")
    p.add_argument("--facing", type=Path, required=True, help="Bound facing .npz weights path")
    p.add_argument("--out", type=Path, required=True, help="Output directory for *.item.npz and training.json")
    p.add_argument("--device", default="cuda", help="PyTorch device (e.g. cuda or cpu)")
    p.add_argument("--seed", type=int, default=19231, help="Random seed")
    p.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of unique seeds held out for validation")
    p.add_argument(
        "--min-item-samples",
        type=int,
        default=MIN_ITEM_SAMPLES_DEFAULT,
        help="Minimum training samples per item to activate scoring (default: 80)",
    )
    p.add_argument("--epochs", type=int, default=120, help="Fixed training epochs per candidate")
    p.add_argument("--batch", type=int, default=256, help="Mini-batch size")
    args = p.parse_args(argv)
    if args.epochs < 1 or args.batch < 1 or args.min_item_samples < 1:
        p.error("epochs, batch, and min-item-samples must be positive")
    if not (0.0 < args.val_ratio < 1.0):
        p.error("val-ratio must be in (0, 1)")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
