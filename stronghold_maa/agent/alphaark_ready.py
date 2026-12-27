"""Local AlphaArk end-of-purchase review. The runner still owns the ranking."""
from __future__ import annotations

import math

DEFAULT_READY_REVIEW_PCT = 60
READY_REVIEW_LEVELS = (0, 30, 40, 50, 60, 70)


def normalize_ready_review_pct(value: object) -> int:
    if type(value) is int and value in READY_REVIEW_LEVELS:
        return value
    return DEFAULT_READY_REVIEW_PCT


def live_ready_threshold(control: dict) -> int:
    """Use the whole rest phase. Only manual control can suppress a live review."""
    if (control.get("paused") or control.get("pending_commands")
            or control.get("control_unavailable")):
        return 0
    return normalize_ready_review_pct(control.get("ready_review_pct", 0))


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
