"""Unit tests for the AlphaArk current-round battle-simulation reranker."""
from types import SimpleNamespace

from agent.alphaark_sim_rerank import (
    format_layout_rerank_note,
    prediction_metrics,
    prediction_score,
)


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
