"""真实录包同口径回归基线测试。"""

from __future__ import annotations

import json
from pathlib import Path

from agent.battle_sim_regression import (
    build_baseline,
    compare_baselines,
    discover_sources,
    format_comparison,
)


def test_discover_sources_finds_recordings_and_skips_duplicates(tmp_path: Path) -> None:
    (tmp_path / "a.pcapng").write_bytes(b"x")
    (tmp_path / "b.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("x", encoding="utf-8")
    found = discover_sources([tmp_path, tmp_path / "a.pcapng"])
    assert [p.name for p in found] == ["a.pcapng", "b.jsonl"]


def _record(source_id: str, round_num: int, leaks: float, actual_leaks: int = 0) -> dict:
    return {
        "source_id": source_id,
        "round_num": round_num,
        "prediction": {
            "win_prob": 1.0, "expected_leaks": leaks, "expected_hp_loss": 0.0,
            "projected_hp_after": 25.0, "projected_clear_prob": 1.0,
            "combat_power_score": 50.0, "expected_operator_deaths": 0.0,
            "seed_count": 3, "sim_basis": "exact_wave", "wave_match": "enemy_counts",
            "win_prob_ci": [0.1, 1.0], "assumptions": [],
            "top_leaks": [], "operator_risks": [],
        },
        "actual": {"leaks": actual_leaks, "kills": 5, "hp_loss": 0, "cleared": actual_leaks == 0},
    }


def test_compare_baselines_detects_drift_missing_and_extra() -> None:
    base = {"records": [_record("src", 1, 1.0), _record("src", 2, 2.0)]}
    same = {"records": [_record("src", 1, 1.0), _record("src", 2, 2.0)]}
    ok = compare_baselines(base, same)
    assert ok["ok"] is True and ok["compared"] == 2 and not ok["diffs"]

    drifted = {"records": [_record("src", 1, 1.25), _record("src", 2, 2.0), _record("src", 3, 0.0)]}
    bad = compare_baselines(base, drifted)
    assert bad["ok"] is False and bad["compared"] == 2
    assert bad["diffs"][0]["field"] == "prediction.expected_leaks"
    assert bad["missing"] == []
    assert bad["extra"] == [{"source_id": "src", "round_num": 3}]
    assert "未通过" in format_comparison(bad)

    with_extra = {"records": [_record("src", 1, 1.0)]}
    extra = compare_baselines(with_extra, same)
    assert extra["extra"] == [{"source_id": "src", "round_num": 2}]


def test_build_baseline_from_jsonl_replay_extracts_prediction_and_actual(tmp_path: Path) -> None:
    rows = [
        {
            "kind": "round_sync",
            "ts": 1.0,
            "payload": {
                "round": 1,
                "money": 4,
                "level": 1,
                "hp": 25,
                "map_id": "m01",
                "is_rest_phase": True,
                "wave_enemy_key": "enemy_10083_hlbird",
                "wave_enemies": [
                    {"id": "enemy_1007_slime", "count": 2},
                    {"id": "enemy_10083_hlbird", "count": 2},
                ],
                "units": [{"col": 3, "row": 1, "name": "折光", "elite": False, "facing": "right"}],
            },
        },
        {"kind": "battle_start", "ts": 2.0, "payload": {"round": 1}},
        {
            "kind": "battle_result",
            "ts": 3.0,
            "payload": {"round": 1, "leaks": 1, "kills": 3, "hp_loss": 1, "hp": 24, "source_msg": 311},
        },
    ]
    path = tmp_path / "replay.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    baseline = build_baseline([path], seeds=1)
    assert baseline["errors"] == []
    assert len(baseline["records"]) == 1
    record = baseline["records"][0]
    assert record["source_id"]
    assert record["round_num"] == 1
    assert record["actual"]["leaks"] == 1
    assert record["actual"]["cleared"] is False
    assert record["prediction"]["seed_count"] == 1
    assert record["prediction"]["expected_leaks"] is not None
    assert record["wave_enemies"] == [
        {"id": "enemy_1007_slime", "count": 2},
        {"id": "enemy_10083_hlbird", "count": 2},
    ]
    assert compare_baselines(baseline, baseline)["ok"] is True


def test_replay_late_hp_followup_and_duplicate_reports(tmp_path: Path) -> None:
    rows = []
    def emit(kind, rnd, hp, **extra):
        rows.append({"kind": kind, "ts": float(len(rows) + 1), "payload": {"round": rnd, "hp": hp, **extra}})
    for rnd, hp, loss in ((6, 18, 0), (7, 18, 1), (9, 17, 6), (10, 11, None)):
        emit("round_sync", rnd, hp, is_rest_phase=True, map_id="m01", level=2)
        emit("battle_start", rnd, hp)
        for _ in range(2):
            emit("battle_result", rnd, hp, leaks=loss if loss is not None else 3, kills=19, hp_loss=0, source_msg=311)
        emit("round_sync", rnd, hp, source_msg=310, is_rest_phase=False)
        if loss is not None:
            emit("round_sync", rnd, hp - loss, source_msg=310, is_rest_phase=False)
    path = tmp_path / "late.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in rows), encoding="utf-8")
    data = build_baseline([path], seeds=1)
    assert data["errors"] == []
    assert [r["actual"]["hp_loss"] for r in data["records"]] == [0, 1, 6, None]
    assert [r["actual"]["hp_after"] for r in data["records"]] == [18, 17, 11, None]


def test_empty_or_failed_replay_cannot_pass_or_replace_baseline(tmp_path: Path) -> None:
    from agent.battle_sim_regression import main
    import pytest

    empty = {"records": []}
    assert not compare_baselines(empty, empty)["ok"]
    row = {"records": [_record("one", 1, 0)], "errors": [{"error": "bad capture"}]}
    assert not compare_baselines(row, row)["ok"]
    path = tmp_path / "saved.json"
    path.write_text("original", encoding="utf-8")
    assert main([str(tmp_path), "--write-baseline", str(path)]) != 0
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--write-baseline", str(path), "--compare", str(path)])
    assert path.read_text(encoding="utf-8") == "original"
