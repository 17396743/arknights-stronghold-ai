"""独立招募道具辅助决策头（纯 NumPy 推理，无 pickle，SHA-256 绑定主模型与朝向权重）。

仅使用离线与实机均可得的 7 个白名单字段：
item, rnd, level, money, price, count, action。
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA = "stronghold.item_head.v1"
ITEMS: tuple[str, ...] = ("简易通讯机", "寻呼模块", "人事部记录")
ITEM_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(ITEMS)}
N_ITEMS = len(ITEMS)

REFRESH_ACTION = 7
END_ACTIONS: tuple[int, ...] = (22, 23, 24)
VALID_ACTIONS: frozenset[int] = frozenset((REFRESH_ACTION, *END_ACTIONS))
WHITELIST_FIELDS: tuple[str, ...] = (
    "item",
    "rnd",
    "level",
    "money",
    "price",
    "count",
    "action",
)
FEATURE_NAMES: tuple[str, ...] = (
    "item_comm",
    "item_pager",
    "item_hr",
    "rnd_norm",
    "rnd_ge_12",
    "rnd_ge_14",
    "level_norm",
    "level_ge_4",
    "money_norm",
    "price_norm",
    "rem_norm",
    "cost_ratio",
    "rem_ge_2",
    "rem_le_0",
    "count_norm",
    "count_lt_6",
    "count_4_or_5",
    "action_is_refresh",
)
N_FEATURES = len(FEATURE_NAMES)
MIN_ITEM_SAMPLES_DEFAULT = 80
MAX_HIDDEN = 64

_BASE_ARCHIVE_KEYS = frozenset(
    {
        "schema",
        "arch",
        "candidate",
        "base_sha256",
        "facing_sha256",
        "feat_mean",
        "feat_std",
        "item_bias",
        "item_active",
        "item_train_counts",
    }
)
_LINEAR_WEIGHT_KEYS = frozenset({"w1", "b1"})
_MLP_WEIGHT_KEYS = frozenset({"w1", "b1", "w2", "b2"})


def sha256_file(path: str | Path) -> str:
    """流式计算文件 SHA-256 十六进制摘要。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Required bound file not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _as_finite_float(event: Mapping[str, Any], key: str) -> float:
    if key not in event:
        raise ValueError(f"Missing required event field: {key!r}")
    raw = event[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float, np.number)):
        raise ValueError(f"Event field {key!r} must be numeric, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Event field {key!r} is non-finite: {raw!r}")
    return val


def _as_action_int(event: Mapping[str, Any]) -> int:
    if "action" not in event:
        raise ValueError("Missing required event field: 'action'")
    raw = event["action"]
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"Event field 'action' must be int, got {type(raw).__name__}")
    return int(raw)


def sanitize_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """严格按 7 字段白名单提取事件副本，彻底剔除 alternative/step/prefix 等字段。"""
    if not isinstance(event, Mapping):
        raise ValueError(f"Event must be a mapping, got {type(event).__name__}")
    return {k: event[k] for k in WHITELIST_FIELDS if k in event}


def extract_features(event: Mapping[str, Any]) -> tuple[np.ndarray, int]:
    """仅从 7 个白名单字段构建归一化、有界特征向量，返回 (x[18], item_idx)。"""
    if not isinstance(event, Mapping):
        raise ValueError(f"Event must be a mapping, got {type(event).__name__}")

    item = event.get("item")
    if not isinstance(item, str) or item not in ITEM_TO_IDX:
        raise ValueError(f"Unsupported item: {item!r}")
    item_idx = ITEM_TO_IDX[item]

    action = _as_action_int(event)
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unsupported action: {action!r}")

    rnd = _as_finite_float(event, "rnd")
    level = _as_finite_float(event, "level")
    money = _as_finite_float(event, "money")
    price = _as_finite_float(event, "price")
    count = _as_finite_float(event, "count")

    rnd_c = min(max(rnd, 1.0), 15.0)
    level_c = min(max(level, 1.0), 6.0)
    money_c = min(max(money, 0.0), 30.0)
    price_c = min(max(price, 0.0), 12.0)
    rem = money - price
    rem_c = min(max(rem, -6.0), 24.0)
    cost_ratio = min(max(price_c / max(money_c, 1.0), 0.0), 1.5)
    count_c = min(max(count, 0.0), 9.0)

    x = np.array(
        [
            1.0 if item_idx == 0 else 0.0,
            1.0 if item_idx == 1 else 0.0,
            1.0 if item_idx == 2 else 0.0,
            rnd_c / 15.0,
            1.0 if rnd_c >= 12.0 else 0.0,
            1.0 if rnd_c >= 14.0 else 0.0,
            level_c / 6.0,
            1.0 if level_c >= 4.0 else 0.0,
            money_c / 15.0,
            price_c / 6.0,
            rem_c / 12.0,
            cost_ratio,
            1.0 if rem >= 2.0 else 0.0,
            1.0 if rem <= 0.0 else 0.0,
            count_c / 6.0,
            1.0 if count_c < 6.0 else 0.0,
            1.0 if (3.5 <= count_c <= 5.5) else 0.0,
            1.0 if action == REFRESH_ACTION else 0.0,
        ],
        dtype=np.float32,
    )
    return x, item_idx


def _check_array(arr: np.ndarray, name: str, dtype: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype != dtype:
        raise ValueError(f"Invalid dtype for {name}: expected {dtype}, got {a.dtype}")
    if shape is not None and a.shape != shape:
        raise ValueError(f"Invalid shape for {name}: expected {shape}, got {a.shape}")
    if np.issubdtype(a.dtype, np.floating) and not np.isfinite(a).all():
        raise ValueError(f"Non-finite values in {name}")
    return a.copy()


class ItemHead:
    """招募道具买入/跳过二元评分头（纯 NumPy）。

    score(event) > 0 表示建议买入，<= 0 表示保持原模型动作（刷新/结束）。
    训练样本不足阈值（默认 80）的道具或未知道具/非刷新结束动作一律返回中性分 0.0。
    """

    def __init__(
        self,
        *,
        arch: str,
        candidate: str,
        weights: Mapping[str, np.ndarray],
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        item_bias: np.ndarray,
        item_active: np.ndarray,
        item_train_counts: np.ndarray,
    ) -> None:
        if arch not in ("linear", "mlp"):
            raise ValueError(f"Unsupported arch: {arch!r}")
        if not isinstance(candidate, str) or not candidate:
            raise ValueError("Candidate name must be a non-empty string")

        self.arch = arch
        self.candidate = candidate
        self.feat_mean = _check_array(feat_mean, "feat_mean", np.float32, (N_FEATURES,))
        self.feat_std = _check_array(feat_std, "feat_std", np.float32, (N_FEATURES,))
        if (self.feat_std <= 0.0).any():
            raise ValueError("feat_std must be strictly positive")

        self.item_bias = _check_array(item_bias, "item_bias", np.float32, (N_ITEMS,))
        self.item_active = _check_array(item_active, "item_active", np.uint8, (N_ITEMS,))
        if not np.isin(self.item_active, (0, 1)).all():
            raise ValueError("item_active must contain only 0 or 1")
        self.item_train_counts = _check_array(item_train_counts, "item_train_counts", np.int64, (N_ITEMS,))
        if (self.item_train_counts < 0).any():
            raise ValueError("item_train_counts must be non-negative")

        # 未激活道具（训练样本不足）强制保持零先验偏置
        for idx in range(N_ITEMS):
            if self.item_active[idx] == 0 and self.item_bias[idx] != 0.0:
                raise ValueError(f"Inactive item {ITEMS[idx]!r} must have zero bias")

        keys = set(weights.keys())
        validated: dict[str, np.ndarray] = {}
        if arch == "linear":
            if keys != _LINEAR_WEIGHT_KEYS:
                raise ValueError(f"Unexpected linear weight keys: {sorted(keys)}")
            validated["w1"] = _check_array(weights["w1"], "w1", np.float32, (N_FEATURES, 1))
            validated["b1"] = _check_array(weights["b1"], "b1", np.float32, (1,))
            self.hidden = 0
        else:
            if keys != _MLP_WEIGHT_KEYS:
                raise ValueError(f"Unexpected mlp weight keys: {sorted(keys)}")
            w1 = _check_array(weights["w1"], "w1", np.float32)
            if w1.ndim != 2 or w1.shape[0] != N_FEATURES or not (1 <= w1.shape[1] <= MAX_HIDDEN):
                raise ValueError(f"Invalid mlp w1 shape: {w1.shape}")
            h = int(w1.shape[1])
            validated["w1"] = w1
            validated["b1"] = _check_array(weights["b1"], "b1", np.float32, (h,))
            validated["w2"] = _check_array(weights["w2"], "w2", np.float32, (h, 1))
            validated["b2"] = _check_array(weights["b2"], "b2", np.float32, (1,))
            self.hidden = h
        self.weights = validated

    def save(
        self,
        path: str | Path,
        *,
        base_path: str | Path,
        facing_path: str | Path,
    ) -> None:
        """导出为无 pickle 的压缩 npz，并写入主模型与朝向文件的 SHA-256 绑定摘要。"""
        base_sha = sha256_file(base_path)
        facing_sha = sha256_file(facing_path)
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as f:
            np.savez_compressed(
                f,
                schema=np.array(SCHEMA),
                arch=np.array(self.arch),
                candidate=np.array(self.candidate),
                base_sha256=np.array(base_sha),
                facing_sha256=np.array(facing_sha),
                feat_mean=self.feat_mean,
                feat_std=self.feat_std,
                item_bias=self.item_bias,
                item_active=self.item_active,
                item_train_counts=self.item_train_counts,
                **self.weights,
            )

    @classmethod
    def load(
        cls,
        path: str | Path,
        base_path: str | Path,
        facing_path: str | Path,
    ) -> ItemHead:
        """无 pickle 加载权重并严格校验主模型 ONNX 与朝向文件 SHA-256。"""
        expected_base = sha256_file(base_path)
        expected_facing = sha256_file(facing_path)

        try:
            archive = np.load(Path(path), allow_pickle=False)
        except ValueError as exc:
            raise ValueError(f"Failed to load item head without pickle: {exc}") from exc

        with archive as data:
            files = set(data.files)
            if "schema" not in files or "arch" not in files:
                raise ValueError("Missing schema or arch in item head archive")
            schema = str(data["schema"].item())
            if schema != SCHEMA:
                raise ValueError(f"Unknown item head schema: {schema!r}")
            arch = str(data["arch"].item())
            if arch == "linear":
                expected_keys = _BASE_ARCHIVE_KEYS | _LINEAR_WEIGHT_KEYS
                weight_keys = _LINEAR_WEIGHT_KEYS
            elif arch == "mlp":
                expected_keys = _BASE_ARCHIVE_KEYS | _MLP_WEIGHT_KEYS
                weight_keys = _MLP_WEIGHT_KEYS
            else:
                raise ValueError(f"Unknown item head arch: {arch!r}")

            if files != expected_keys:
                raise ValueError(f"Unexpected item head archive keys: {sorted(files)}")

            if str(data["base_sha256"].item()) != expected_base:
                raise ValueError("Item head belongs to a different base ONNX model")
            if str(data["facing_sha256"].item()) != expected_facing:
                raise ValueError("Item head belongs to a different facing policy")

            return cls(
                arch=arch,
                candidate=str(data["candidate"].item()),
                weights={k: data[k] for k in weight_keys},
                feat_mean=data["feat_mean"],
                feat_std=data["feat_std"],
                item_bias=data["item_bias"],
                item_active=data["item_active"],
                item_train_counts=data["item_train_counts"],
            )

    def score_batch(self, x: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
        """批量前向评分，返回 shape=(N,) float32；未激活道具固定输出 0.0。"""
        x_arr = np.asarray(x, dtype=np.float32)
        idx_arr = np.asarray(item_indices, dtype=np.int64)
        if x_arr.ndim != 2 or x_arr.shape[1] != N_FEATURES or not np.isfinite(x_arr).all():
            raise ValueError("Invalid feature batch")
        if idx_arr.ndim != 1 or idx_arr.shape[0] != x_arr.shape[0]:
            raise ValueError("Invalid item index batch")
        if len(x_arr) == 0:
            return np.zeros((0,), dtype=np.float32)
        if ((idx_arr < 0) | (idx_arr >= N_ITEMS)).any():
            raise ValueError("Item index out of range")

        z = (x_arr - self.feat_mean) / self.feat_std
        w = self.weights
        if self.arch == "linear":
            resid = (z @ w["w1"] + w["b1"]).reshape(-1)
        else:
            h = np.tanh(z @ w["w1"] + w["b1"])
            resid = (h @ w["w2"] + w["b2"]).reshape(-1)

        raw = self.item_bias[idx_arr] + resid
        active = self.item_active[idx_arr].astype(np.bool_)
        out = np.where(active, raw, np.float32(0.0)).astype(np.float32)
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite item head score")
        return out

    def score(self, event: Mapping[str, Any]) -> float:
        """单条事件评分：>0 买入，<=0 保持原动作，严禁输出 NaN。"""
        if not isinstance(event, Mapping):
            raise ValueError(f"Event must be a mapping, got {type(event).__name__}")

        item = event.get("item")
        if not isinstance(item, str) or item not in ITEM_TO_IDX:
            return 0.0
        item_idx = ITEM_TO_IDX[item]
        if self.item_active[item_idx] == 0:
            return 0.0

        action = event.get("action")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"Event field 'action' must be int, got {type(action).__name__}")
        if int(action) not in VALID_ACTIONS:
            return 0.0

        x, _ = extract_features(event)
        val = float(self.score_batch(x.reshape(1, N_FEATURES), np.array([item_idx], dtype=np.int64))[0])
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite item head score: {val!r}")
        return val
