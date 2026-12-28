"""Local AlphaArk end-of-purchase review. The runner still owns the ranking."""
from __future__ import annotations

import math

# A saved percentage from earlier releases never constitutes consent to opt in.
DEFAULT_READY_REVIEW_PCT = 60
REVIEW_ACTIONS = ("buy", "refresh", "level", "freeze", "field", "equip", "link", "bench", "sell")
REVIEW_KEYS = {"ready_review_enabled", "ready_review_pct", "ready_review_actions"}


def normalize_ready_review_pct(value: object) -> int:
    return value if type(value) is int and 1 <= value <= 100 else DEFAULT_READY_REVIEW_PCT


def ready_review_settings(raw: dict | None = None) -> dict:
    """Read settings shared by the web process and both live control paths."""
    raw = raw or {}
    pct = raw.get("ready_review_pct", DEFAULT_READY_REVIEW_PCT)
    picked = raw.get("ready_review_actions", REVIEW_ACTIONS)
    if not isinstance(picked, (list, tuple)):
        picked = ()
    return {
        "ready_review_enabled": (raw.get("ready_review_enabled") is True
                                 and type(pct) is int and 1 <= pct <= 100),
        "ready_review_pct": normalize_ready_review_pct(pct),
        "ready_review_actions": [kind for kind in REVIEW_ACTIONS if kind in picked],
    }


def apply_ready_review_patch(current: dict, patch: dict) -> dict:
    """Reject invalid writes, including a malformed allowlist, without broadening it."""
    values = {**current, **{key: patch[key] for key in REVIEW_KEYS if key in patch}}
    if type(values.get("ready_review_enabled")) is not bool:
        raise ValueError("请明确选择是否开启准备门槛")
    pct = values.get("ready_review_pct")
    if type(pct) is not int or not 0 <= pct <= 100:
        raise ValueError("准备门槛必须是 1 到 100 的整数")
    if pct == 0:  # Pre-upgrade UI sent 0 for off. Keep the last useful value.
        values.update(ready_review_enabled=False, ready_review_pct=current["ready_review_pct"])
    kinds = values.get("ready_review_actions")
    if not isinstance(kinds, list) or any(k not in REVIEW_ACTIONS for k in kinds):
        raise ValueError("可放行动作列表包含不支持的动作")
    return ready_review_settings(values)


def live_ready_threshold(control: dict) -> int:
    if (control.get("paused") or control.get("pending_commands")
            or control.get("control_unavailable") or control.get("ready_review_enabled") is not True):
        return 0
    pct = control.get("ready_review_pct", DEFAULT_READY_REVIEW_PCT)
    return pct if type(pct) is int and 1 <= pct <= 100 else 0


def ranked_probabilities(ranked: list[dict]) -> tuple[float, ...] | None:
    """Stable T=1 softmax over a descending ranking or its ordered eligible subset."""
    if not ranked:
        return None
    try:
        scores = [float(row["logit"]) for row in ranked]
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    if (not all(math.isfinite(s) for s in scores)
            or any(a < b for a, b in zip(scores, scores[1:]))):
        return None
    weights = [math.exp(s - scores[0]) for s in scores]
    total = math.fsum(weights)
    return tuple(w / total for w in weights)
