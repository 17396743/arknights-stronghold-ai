"""Current-round battle-simulation scoring helpers for AlphaArk layout candidates."""
from __future__ import annotations

from typing import Any, Mapping


DEFAULT_LAYOUT_SEARCH_EVALS = 400
DEFAULT_LAYOUT_SEARCH_SECONDS = 10.0
DEFAULT_LAYOUT_SEARCH_ROUNDS = 2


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
    return {
        "win_prob": round(float(getattr(pred, "win_prob", 0.0) or 0.0), 4),
        "expected_leaks": round(float(getattr(pred, "expected_leaks", 0.0) or 0.0), 4),
        "expected_hp_loss": round(float(getattr(pred, "expected_hp_loss", 0.0) or 0.0), 2),
        "boss_hp_remaining": round(boss_hp, 2),
        "operator_deaths": round(float(getattr(pred, "expected_operator_deaths", 0.0) or 0.0), 4),
        "kill_ratio": round(kill_ratio, 4),
        "sim_basis": str(getattr(pred, "sim_basis", "") or ""),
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
        if reason and reason != "no_candidates":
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
    steps = []
    if current is not None:
        steps.append("当前阵 " + _fmt(current))
    steps.append("搜索前最优 " + _fmt(before))
    first = meta.get("first_search") if isinstance(meta.get("first_search"), Mapping) else None
    if first is not None and first != picked:
        steps.append("首轮最优 " + _fmt(first))
    steps.append("最终 " + _fmt(picked))
    return f"{head}；{' → '.join(steps)}；{action}"
