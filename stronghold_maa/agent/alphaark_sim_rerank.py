"""Current-round battle-simulation scoring helpers for AlphaArk layout candidates."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Mapping

from .coop_support import COOP_SKIP_REPOSITION_REMAINING_SEC, coop_turn_prep_limit_sec


DEFAULT_LAYOUT_SEARCH_EVALS = 400
DEFAULT_LAYOUT_SEARCH_SECONDS = 10.0
DEFAULT_LAYOUT_SEARCH_ROUNDS = 2
DEFAULT_LAYOUT_VALIDATION_SEEDS = 3
DEFAULT_LAYOUT_VALIDATION_TOP_K = 3
COOP_LAYOUT_SECONDS = 1.0
COOP_LAYOUT_EVALS = 40
LEVEL_LABELS = {"auto": "自动", "fast": "快速", "balanced": "均衡", "deep": "深入"}


def normalize_battle_sim_level(value: Any) -> str:
    return value if isinstance(value, str) and value in LEVEL_LABELS else "auto"


@dataclass
class LayoutControl:
    """Per-observation controls. Never send callbacks or timestamps to the runner."""

    read_control: Callable[[], Mapping[str, Any]] | None = None
    is_coop: bool = False
    turn_started: float | None = None
    stopped: Callable[[], bool] | None = None
    level: str = field(default="auto", init=False)
    _next_check: float = field(default=0.0, init=False)
    _interrupted: bool = field(default=False, init=False)

    def interrupted(self, *, force: bool = False) -> bool:
        if self.stopped is not None and self.stopped():
            return True
        if self.read_control is None:
            return False
        now = time.monotonic()
        if force or now >= self._next_check:
            self._next_check = now + 0.1
            control = self.read_control()
            if force:
                # Freeze the budget for this layout only. Pause/disable still take effect mid-search.
                self.level = normalize_battle_sim_level(control.get("battle_sim_level"))
            self._interrupted = bool(
                control.get("paused") or control.get("pending_commands")
                or control.get("battle_sim_rerank", True) is not True
            )
        return self._interrupted

    def search_limits(self) -> tuple[int, float]:
        # Without a reliable round clock keep the short cooperative budget.
        if self.level == "fast" or (self.is_coop and (self.level == "auto" or self.turn_started is None)):
            return COOP_LAYOUT_EVALS, COOP_LAYOUT_SECONDS
        if self.level == "balanced":
            return 160, 4.0
        return DEFAULT_LAYOUT_SEARCH_EVALS, DEFAULT_LAYOUT_SEARCH_SECONDS

    def deadline(self, round_num: int, started: float, seconds: float) -> float:
        # Include the initial engine request. Stop starting new predictions a
        # little early because a combat already running cannot be interrupted.
        budget = min(self.search_limits()[1], seconds)
        limit = started + budget - min(0.1, budget * 0.1)
        if not self.is_coop:
            return limit
        if self.turn_started is not None:
            reserve_at = self.turn_started + coop_turn_prep_limit_sec(round_num) - COOP_SKIP_REPOSITION_REMAINING_SEC
            limit = min(limit, reserve_at)
        return limit


def _outcome_averages(pred: Any) -> tuple[float, float]:
    outcomes = list(getattr(pred, "wave_outcomes", ()) or ())
    if not outcomes:
        return 0.0, 0.0
    boss_hp = 0.0
    kill_ratio = 0.0
    for item in outcomes:
        boss_hp += float(getattr(item, "boss_hp_remaining", 0.0) or 0.0)
        total = max(1, int(getattr(item, "total_enemies", 0) or 0))
        kill_ratio += float(getattr(item, "killed", 0) or 0) / total
    count = float(len(outcomes))
    return boss_hp / count, kill_ratio / count


def prediction_score(pred: Any) -> tuple[float, float, float, float, float, float]:
    """Higher is better. Only the current round simulator result is considered."""
    boss_hp, kill_ratio = _outcome_averages(pred)
    return (
        # win_prob already requires zero leaks (and a boss kill on boss waves).
        round(float(getattr(pred, "win_prob", 0.0) or 0.0), 4),
        -round(float(getattr(pred, "expected_leaks", 0.0) or 0.0), 4),
        -round(float(getattr(pred, "expected_hp_loss", 0.0) or 0.0), 2),
        -round(boss_hp, 3),
        -round(float(getattr(pred, "expected_operator_deaths", 0.0) or 0.0), 4),
        round(kill_ratio, 4),
    )


def prediction_metrics(pred: Any) -> dict[str, Any]:
    boss_hp, kill_ratio = _outcome_averages(pred)
    ci_low = getattr(pred, "win_prob_ci_low", None)
    ci_high = getattr(pred, "win_prob_ci_high", None)
    assumptions = [str(item) for item in (getattr(pred, "assumptions", ()) or ())]
    top_leaks = [
        item.to_dict() if hasattr(item, "to_dict") else dict(item)
        for item in (getattr(pred, "top_leaks", ()) or ())
    ]
    operator_risks = [
        item.to_dict() if hasattr(item, "to_dict") else dict(item)
        for item in (getattr(pred, "operator_risks", ()) or ())
    ]
    return {
        "win_prob": round(float(getattr(pred, "win_prob", 0.0) or 0.0), 4),
        "expected_leaks": round(float(getattr(pred, "expected_leaks", 0.0) or 0.0), 4),
        "expected_hp_loss": round(float(getattr(pred, "expected_hp_loss", 0.0) or 0.0), 2),
        "boss_hp_remaining": round(boss_hp, 2),
        "operator_deaths": round(float(getattr(pred, "expected_operator_deaths", 0.0) or 0.0), 4),
        "kill_ratio": round(kill_ratio, 4),
        "sim_basis": str(getattr(pred, "sim_basis", "") or ""),
        "wave_match": str(getattr(pred, "wave_match", "") or ""),
        "seed_count": int(getattr(pred, "seed_count", 1) or 1),
        "win_prob_ci": (
            [round(float(ci_low), 4), round(float(ci_high), 4)]
            if ci_low is not None and ci_high is not None
            else None
        ),
        "assumptions": assumptions,
        "top_leaks": top_leaks,
        "operator_risks": operator_risks,
    }


def format_layout_rerank_note(layout: Mapping[str, Any] | None) -> str:
    """Human-readable log line for the packet/OCR layout callers."""
    if not isinstance(layout, Mapping):
        return ""
    meta = layout.get("sim_rerank")
    if not isinstance(meta, Mapping):
        return ""
    if not meta.get("used"):
        reason = str(meta.get("reason") or "").strip()
        if reason == "current_only":
            return "[AlphaArk 战斗推演] 推演预算已用完，保留当前阵型"
        if reason == "engine_time":
            return "[AlphaArk 战斗推演] 生成候选已用完推演预算，沿用引擎摆位"
        if reason == "coop_reserve":
            return "[AlphaArk 战斗推演] 联机整备时间不足，跳过推演并预留就绪时间"
        if reason and reason not in {"no_candidates", "disabled", "interrupted"}:
            detail = str(meta.get("error") or "").strip()
            suffix = f"（{detail[:160]}）" if detail else ""
            return f"[AlphaArk 战斗推演] 重排未启用：{reason}{suffix}"
        return ""
    if not any(key in meta for key in ("current_included", "search_before", "search")):
        # Backward-compatible rendering for older round records.
        original = meta.get("original") if isinstance(meta.get("original"), Mapping) else {}
        picked = meta.get("picked") if isinstance(meta.get("picked"), Mapping) else {}

        def _fmt_old(metrics: Mapping[str, Any]) -> str:
            return (
                f"胜率 {100.0 * float(metrics.get('win_prob', 0.0) or 0.0):.0f}%"
                f"/漏怪 {float(metrics.get('expected_leaks', 0.0) or 0.0):.2f}"
                f"/掉血 {float(metrics.get('expected_hp_loss', 0.0) or 0.0):.2f}"
                f"/首领血 {float(metrics.get('boss_hp_remaining', 0.0) or 0.0):.1f}"
                f"/阵亡 {float(metrics.get('operator_deaths', 0.0) or 0.0):.2f}"
            )

        try:
            evaluated = int(meta.get("candidates", 0))
        except (TypeError, ValueError):
            evaluated = 0
        if meta.get("changed"):
            action = f"换用候选 #{meta.get('picked_candidate', '?')}"
        else:
            action = f"保留原阵（候选 #{meta.get('original_candidate', '?')}）"
        return f"[AlphaArk 战斗推演] 评估 {evaluated} 组，{action}；{_fmt_old(original)} → {_fmt_old(picked)}"

    original = meta.get("original") if isinstance(meta.get("original"), Mapping) else {}
    current = meta.get("current") if isinstance(meta.get("current"), Mapping) else None
    before = meta.get("search_before") if isinstance(meta.get("search_before"), Mapping) else original
    picked = meta.get("picked") if isinstance(meta.get("picked"), Mapping) else {}
    search = meta.get("search") if isinstance(meta.get("search"), Mapping) else {}

    def _fmt(metrics: Mapping[str, Any]) -> str:
        return (
            f"胜率 {100.0 * float(metrics.get('win_prob', 0.0) or 0.0):.0f}%"
            f"/漏怪 {float(metrics.get('expected_leaks', 0.0) or 0.0):.2f}"
            f"/掉血 {float(metrics.get('expected_hp_loss', 0.0) or 0.0):.2f}"
            f"/首领血 {float(metrics.get('boss_hp_remaining', 0.0) or 0.0):.1f}"
            f"/阵亡 {float(metrics.get('operator_deaths', 0.0) or 0.0):.2f}"
        )

    try:
        evaluated = int(meta.get("candidates", 0))
    except (TypeError, ValueError):
        evaluated = 0
    try:
        search_evals = int(search.get("evals", 0) or 0)
    except (TypeError, ValueError):
        search_evals = 0
    try:
        search_rounds = int(search.get("rounds", 1) or 1)
    except (TypeError, ValueError):
        search_rounds = 1
    picked_source = str(meta.get("picked_source") or "")
    baseline_source = str(meta.get("baseline_source") or "")
    if meta.get("changed"):
        if picked_source == "local_search":
            action = "换用搜索改进"
        else:
            action = f"换用候选 #{meta.get('picked_candidate', '?')}"
    elif baseline_source == "current_board":
        action = "保留当前阵"
    else:
        action = f"保留原阵（候选 #{meta.get('original_candidate', '?')}）"
    head = f"[AlphaArk 战斗推演] 评估 {evaluated} 组"
    if meta.get("current_included"):
        head += "（含当前阵）"
    if search_evals:
        head += f"，局部搜索 {search_evals} 次"
        if search_rounds > 1:
            head += f"（{search_rounds} 轮）"
    if isinstance(meta.get("eval_limit"), int):
        label = LEVEL_LABELS[normalize_battle_sim_level(meta.get("level"))]
        head += f"，{label}档上限 {meta['eval_limit']} 次"
    if isinstance(meta.get("elapsed_ms"), int):
        head += f"，推演用时 {meta['elapsed_ms']} 毫秒"
    validation = meta.get("validation") if isinstance(meta.get("validation"), Mapping) else None
    if validation and validation.get("seed_count"):
        head += f"，终选 {int(validation.get('seed_count') or 1)} 种子复核"
    steps = []
    if current is not None:
        steps.append("当前阵 " + _fmt(current))
    steps.append("搜索前最优 " + _fmt(before))
    first = meta.get("first_search") if isinstance(meta.get("first_search"), Mapping) else None
    if first is not None and first != picked:
        steps.append("首轮最优 " + _fmt(first))
    steps.append("最终 " + _fmt(picked))
    note = f"{head}；{' → '.join(steps)}；{action}"
    assumptions = picked.get("assumptions") if isinstance(picked, Mapping) else None
    if isinstance(assumptions, list) and assumptions:
        note += "；假设：" + "；".join(str(item) for item in assumptions[:2])
    return note
