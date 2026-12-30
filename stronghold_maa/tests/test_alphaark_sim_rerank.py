"""Unit tests for the AlphaArk current-round battle-simulation reranker."""
from types import SimpleNamespace

from agent.alphaark_sim_rerank import (
    DEFAULT_LAYOUT_SEARCH_EVALS,
    DEFAULT_LAYOUT_SEARCH_ROUNDS,
    DEFAULT_LAYOUT_SEARCH_SECONDS,
    DEFAULT_LAYOUT_VALIDATION_SEEDS,
    DEFAULT_LAYOUT_VALIDATION_TOP_K,
    format_layout_rerank_note,
    format_layout_source,
    prediction_metrics,
    prediction_score,
)


def test_layout_search_defaults_use_one_shared_long_budget():
    assert DEFAULT_LAYOUT_SEARCH_EVALS == 400
    assert DEFAULT_LAYOUT_SEARCH_SECONDS == 10.0
    assert DEFAULT_LAYOUT_SEARCH_ROUNDS == 2
    assert DEFAULT_LAYOUT_VALIDATION_SEEDS == 3
    assert DEFAULT_LAYOUT_VALIDATION_TOP_K == 3


def _pred(*, win=0.5, leaks=1.0, hp_loss=2.0, boss=0.5, deaths=0.5, killed=8, total=10):
    return SimpleNamespace(
        win_prob=win,
        expected_leaks=leaks,
        expected_hp_loss=hp_loss,
        expected_operator_deaths=deaths,
        sim_basis="round_forecast_ensemble",
        wave_outcomes=[SimpleNamespace(
            boss_hp_remaining=boss,
            killed=killed,
            total_enemies=total,
            leaks=leaks,
            operator_deaths=deaths,
        )],
    )


def test_prediction_score_is_lexicographic_by_current_round_metrics():
    base = _pred()
    assert prediction_score(_pred(win=0.75)) > prediction_score(base)
    assert prediction_score(_pred(leaks=0.0)) > prediction_score(base)
    assert prediction_score(_pred(hp_loss=1.0)) > prediction_score(base)
    assert prediction_score(_pred(boss=0.0)) > prediction_score(base)
    assert prediction_score(_pred(deaths=0.0)) > prediction_score(base)
    assert prediction_score(_pred(killed=10)) > prediction_score(base)
    # A higher clear probability wins even if all secondary values are worse.
    assert prediction_score(_pred(win=0.75, leaks=2.0, hp_loss=4.0)) > prediction_score(base)


def test_prediction_metrics_round_trip_fields():
    metrics = prediction_metrics(_pred(boss=0.25))
    assert metrics["win_prob"] == 0.5
    assert metrics["expected_leaks"] == 1.0
    assert metrics["expected_hp_loss"] == 2.0
    assert metrics["boss_hp_remaining"] == 0.25
    assert metrics["operator_deaths"] == 0.5
    assert metrics["kill_ratio"] == 0.8
    assert metrics["sim_basis"] == "round_forecast_ensemble"


def test_layout_numbers_describe_only_the_observations_available():
    meta = dict(used=True, rc2=True, reason="owner_lock", changed=True,
                validation=dict(unique=22, seed_count=3), total_evals=66)
    layout = {"source": "D2", "scored": 0, "sim_rerank": meta}
    assert format_layout_source(layout) == "D2"
    text = format_layout_rerank_note(layout)
    assert "22 组朝向" in text and "每组复核 3 次" in text and "共模拟 66 次" in text
    assert "调整朝向" in text and "胜率" not in text and "评估 0" not in text
    meta.update(changed=False, total_evals=None, validation=None)
    text = format_layout_rerank_note(layout)
    assert "保留当前朝向" in text and "次" not in text
    meta.update(used=False)
    assert "未完成朝向复核" in format_layout_rerank_note(layout)
    meta.update(reason="interrupted_or_reserve")
    assert "预留操作时间" in format_layout_rerank_note(layout)
    assert "原始候选评分 3 组" in format_layout_source({"scored": 3})
    for extra in ({}, {"current_included": True}):
        text = format_layout_rerank_note({"sim_rerank": {
            **extra, "used": True, "original": {"win_prob": None},
            "picked": {"win_prob": 0, "expected_hp_loss": 2.5},
        }})
        assert text.count("胜率 0%") == 1 and "掉血 2.50" in text
        assert "评估 0 组" not in text and "无统计" in text


def test_format_layout_rerank_note():
    assert format_layout_rerank_note({"sim_rerank": {"used": False, "reason": "no_candidates"}}) == ""
    error = format_layout_rerank_note({
        "sim_rerank": {"used": False, "reason": "prediction_failed", "error": "RuntimeError: broken"},
    })
    assert "重排未启用" in error and "RuntimeError: broken" in error
    base = prediction_metrics(_pred())
    best = prediction_metrics(_pred(win=1.0, leaks=0.0, hp_loss=0.0, boss=0.0, deaths=0.0))
    layout = {"sim_rerank": {
        "used": True,
        "candidates": 16,
        "original_candidate": 3,
        "picked_candidate": 5,
        "changed": True,
        "original": base,
        "picked": best,
    }}
    note = format_layout_rerank_note(layout)
    assert "评估 16 组" in note and "换用候选 #5" in note
    assert "漏怪 1.00" in note and "漏怪 0.00" in note
    layout["sim_rerank"].update(changed=False, picked_candidate=3)
    assert "保留原阵" in format_layout_rerank_note(layout)


def test_format_layout_rerank_note_shows_current_before_and_after_search():
    current = prediction_metrics(_pred(win=0.0, leaks=2.0, hp_loss=2.0))
    before = prediction_metrics(_pred(win=0.0, leaks=1.5, hp_loss=1.5))
    final = prediction_metrics(_pred(win=1.0, leaks=0.0, hp_loss=0.0, boss=0.0, deaths=0.0))
    note = format_layout_rerank_note({"sim_rerank": {
        "used": True,
        "candidates": 18,
        "current_included": True,
        "baseline_source": "current_board",
        "original_candidate": 18,
        "picked_candidate": 19,
        "picked_source": "local_search",
        "changed": True,
        "current": current,
        "search_before": before,
        "picked": final,
        "search": {"used": True, "evals": 51, "improved": True, "reason": "eval_limit"},
    }})
    assert "评估 18 组（含当前阵）" in note
    assert "局部搜索 51 次" in note
    assert "当前阵" in note and "搜索前最优" in note and "最终" in note
    assert "换用搜索改进" in note
    assert "漏怪 2.00" in note and "漏怪 1.50" in note and "漏怪 0.00" in note


def test_format_layout_rerank_note_keeps_current_board():
    metrics = prediction_metrics(_pred())
    note = format_layout_rerank_note({"sim_rerank": {
        "used": True,
        "candidates": 18,
        "current_included": True,
        "baseline_source": "current_board",
        "original_candidate": 18,
        "picked_candidate": 18,
        "picked_source": "current_board",
        "changed": False,
        "current": metrics,
        "search_before": metrics,
        "picked": metrics,
        "search": {"used": True, "evals": 0, "improved": False, "reason": "local_optimum"},
    }})
    assert "保留当前阵" in note
    assert "搜索前最优" in note and "最终" in note


def test_format_layout_rerank_note_shows_recursive_rounds_and_first_search():
    base = prediction_metrics(_pred(win=0.0, leaks=2.0, hp_loss=2.0))
    first = prediction_metrics(_pred(win=0.0, leaks=1.0, hp_loss=1.0))
    final = prediction_metrics(_pred(win=1.0, leaks=0.0, hp_loss=0.0, boss=0.0, deaths=0.0))
    note = format_layout_rerank_note({"sim_rerank": {
        "used": True,
        "candidates": 35,
        "current_included": True,
        "baseline_source": "current_board",
        "original_candidate": 18,
        "picked_candidate": 20,
        "picked_source": "local_search",
        "changed": True,
        "current": base,
        "search_before": base,
        "first_search": first,
        "picked": final,
        "search": {
            "used": True, "evals": 260, "improved": True,
            "reason": "time_limit", "rounds": 2,
        },
    }})
    assert "评估 35 组（含当前阵）" in note
    assert "局部搜索 260 次（2 轮）" in note
    assert "首轮最优" in note
    assert "漏怪 1.00" in note and "漏怪 0.00" in note


def test_prediction_metrics_and_note_include_assumptions_and_diagnostics():
    pred = SimpleNamespace(
        win_prob=0.5,
        expected_leaks=1.0,
        expected_hp_loss=2.0,
        expected_operator_deaths=0.5,
        sim_basis="exact_wave",
        wave_match="enemy_counts",
        seed_count=3,
        win_prob_ci_low=0.1,
        win_prob_ci_high=0.9,
        assumptions=("未拿到完整真实波次，按主力敌人键匹配候选波次估算",),
        top_leaks=(),
        operator_risks=(),
        wave_outcomes=[SimpleNamespace(
            boss_hp_remaining=0.25, killed=8, total_enemies=10,
            leaks=1.0, operator_deaths=0.5,
        )],
    )
    metrics = prediction_metrics(pred)
    assert metrics["wave_match"] == "enemy_counts"
    assert metrics["seed_count"] == 3
    assert metrics["win_prob_ci"] == [0.1, 0.9]
    assert metrics["assumptions"] == ["未拿到完整真实波次，按主力敌人键匹配候选波次估算"]
    layout = {"sim_rerank": {
        "used": True,
        "candidates": 18,
        "current_included": True,
        "baseline_source": "current_board",
        "original_candidate": 18,
        "picked_candidate": 18,
        "picked_source": "current_board",
        "changed": False,
        "current": metrics,
        "search_before": metrics,
        "picked": metrics,
        "search": {"used": True, "evals": 0, "improved": False, "reason": "local_optimum"},
    }}
    note = format_layout_rerank_note(layout)
    assert "假设：" in note and "未拿到完整真实波次" in note
