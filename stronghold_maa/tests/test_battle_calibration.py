"""预测-实战校准账本回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from agent.battle_calibration import (
    BattleCalibrationLedger,
    format_summary,
    load_records,
    summarize_records,
    wilson_interval,
)


def _pred(leaks: float, hp_loss: float, win_prob: float, seed_count: int, wave_match: str = "enemy_counts"):
    return SimpleNamespace(
        to_dict=lambda: {
            "expected_leaks": leaks,
            "expected_hp_loss": hp_loss,
            "win_prob": win_prob,
            "seed_count": seed_count,
            "wave_match": wave_match,
        }
    )


def test_calibration_ledger_freezes_one_prediction_and_settles_actual(tmp_path: Path) -> None:
    path = tmp_path / "calibration.jsonl"
    ledger = BattleCalibrationLedger(path, session_id="test-session")
    assert ledger.observe_prediction(
        match_epoch=0,
        round_num=3,
        state_digest="digest-a",
        prediction=_pred(2.0, 1.0, 0.5, 3),
        meta={"engine": "rule"},
    )
    # 战斗开始的棋盘指纹不一致：丢弃旧预测，不能把旧阵型的预测记到新阵型上。
    assert ledger.freeze(match_epoch=0, round_num=3, state_digest="digest-b") is False
    assert ledger.observe_prediction(
        match_epoch=0,
        round_num=3,
        state_digest="digest-b",
        prediction=_pred(1.0, 0.0, 1.0, 3),
        meta={"engine": "rule"},
    )
    assert ledger.freeze(match_epoch=0, round_num=3, state_digest="digest-b") is True
    # 冻结之后不能让同回合的后续预测覆写它。
    assert ledger.observe_prediction(
        match_epoch=0,
        round_num=3,
        state_digest="digest-b",
        prediction=_pred(0.0, 0.0, 1.0, 3),
    ) is False
    record = ledger.settle(
        match_epoch=0,
        result={"round_num": 3, "leaks": 1, "kills": 11, "hp_loss": 1, "hp": 24, "source_msg": 311},
    )
    assert record is not None
    assert record["prediction"]["expected_leaks"] == 1.0
    assert record["actual"]["leaks"] == 1 and record["actual"]["cleared"] is False
    assert ledger.settle(
        match_epoch=0,
        result={"round_num": 3, "leaks": 1, "kills": 11, "hp_loss": 1, "hp": 24},
    ) is None
    rows = load_records(path)
    assert len(rows) == 1
    assert rows[0]["session_id"] == "test-session"
    assert rows[0]["frozen_at"] and rows[0]["settled_at"]


def test_calibration_summary_metrics_bins_and_stage() -> None:
    rows = [
        {
            "prediction": {"expected_leaks": 2.0, "expected_hp_loss": 1.0, "win_prob": 0.5, "seed_count": 3, "wave_match": "enemy_counts"},
            "actual": {"leaks": 1, "hp_loss": 1, "cleared": False},
        },
        {
            "prediction": {"expected_leaks": 0.5, "expected_hp_loss": 0.0, "win_prob": 1.0, "seed_count": 3, "wave_match": "enemy_counts"},
            "actual": {"leaks": 0, "hp_loss": 0, "cleared": True},
        },
        {
            "prediction": {"expected_leaks": 5.0, "expected_hp_loss": 4.0, "win_prob": 0.0, "seed_count": 1, "wave_match": "primary_key"},
            "actual": {"leaks": 4, "hp_loss": 3, "cleared": False},
        },
    ]
    summary = summarize_records(rows)
    assert summary["samples"] == 3
    assert summary["stage"] == "smoke"
    assert summary["leaks"]["mae"] == 0.8333
    assert summary["leaks"]["bias"] == 0.8333
    assert summary["hp_loss"]["mae"] == 0.3333
    assert summary["clear"]["probability_n"] == 2
    assert summary["clear"]["brier"] == 0.125
    assert summary["clear"]["brier_skill"] == 0.5
    assert summary["clear"]["actual_rate"] == 0.3333
    assert summary["clear"]["actual_rate_wilson"] is not None
    assert summary["by_wave_match"]["enemy_counts"]["n"] == 2
    assert summary["by_wave_match"]["primary_key"]["n"] == 1
    text = format_summary(summary)
    assert "已结算 3 条" in text and "Brier skill 0.5" in text and "按波次来源分组" in text


def test_wilson_interval_bounds() -> None:
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(0, 10)
    assert 0.0 <= low < high < 0.4
    low2, high2 = wilson_interval(10, 10)
    assert 0.6 < low2 < high2 <= 1.0
