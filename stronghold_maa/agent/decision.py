"""Decision routing and strict inference, shared by live play and the workbench.

In model mode the only permitted transformations are representing the model's
action space and excluding actions that cannot be executed. No teacher, score
bonus, fallback action, or invented observation belongs here.
"""
from __future__ import annotations

from typing import Any
import numpy as np

MODEL = "model"
ASSISTED = "assisted"
DECISION_LABELS = {MODEL: "AI 原始决策", ASSISTED: "规则辅助"}


class DecisionUnavailable(ValueError):
    """The selected model cannot produce an actionable decision on this frame."""


def decision_mode(value: Any, *, pivot: bool = False) -> str:
    # Existing explicit pivot IDs denote the hybrid teacher + specialist engine.
    if value is None:
        return ASSISTED if pivot else MODEL
    if not isinstance(value, str) or value not in DECISION_LABELS:
        raise ValueError("无效的决策模式，请选择 AI 原始决策或规则辅助")
    if pivot and value != ASSISTED:
        raise ValueError("转型接力需要规则等核。请切换到规则辅助或选择独立 ONNX 模型")
    return value


def infer_legal(session: Any, obs: np.ndarray, raw_mask: np.ndarray, size: int,
                *, blocked=(), stage: str = "采购") -> tuple[int, float]:
    """Select the exact highest-scoring available action, or fail closed."""
    if session is None:
        raise DecisionUnavailable(f"{stage}模型未加载，请检查权重或切换决策模式")
    mask = np.zeros(size, dtype=np.bool_)
    count = min(len(raw_mask), size)
    mask[:count] = raw_mask[:count]
    for action in blocked:
        if 0 <= action < size:
            mask[action] = False
    legal = np.flatnonzero(mask)
    if not legal.size:
        raise DecisionUnavailable(f"{stage}没有可执行的合法动作，请核对识别结果")
    try:
        logits, value = session.run(None, {"obs": obs[None, :], "action_mask": mask[None, :]})
        scores = np.asarray(logits)
        if scores.shape != (1, size) or np.size(value) != 1:
            raise ValueError(f"输出维度异常 {scores.shape} / {np.shape(value)}")
        candidates = scores[0, legal]
        score = float(np.asarray(value).item())
        if not np.isfinite(score) or not np.isfinite(candidates).all() or candidates.max() <= -1e8:
            raise ValueError("合法动作分数或价值无效")
        return int(legal[np.argmax(candidates)]), score
    except Exception as exc:
        raise DecisionUnavailable(f"{stage}模型推理失败，未改用规则动作。{exc}") from exc
