"""Offline coverage for the workbench's ordinary (non-Astra) placement search."""
from dataclasses import replace

import pytest

from agent import onnx_brain as brain_module
from agent.onnx_brain import OnnxStrongholdBrain, TacticalPlacer, UnitInst


@pytest.fixture
def deployment():
    brain = OnnxStrongholdBrain(brain_mode="rule")
    env = brain.env
    env.map_data = env.catalog.maps["m05"]
    env.round_num = 14
    brain._refresh_wave_preview(14)
    env.board = [
        UnitInst(env.catalog.operators[n], elite=False)
        for n in ("慕斯", "凯瑟琳", "水灯心", "白铁", "涤火杰西卡")
    ]
    env.bench = []
    brain._override_locked_fields.update(("board", "bench"))
    seed = brain.plan_board_deployment("boss_push", enable_lookahead=False)
    assert len(seed) == len(env.board)
    return brain, seed


def refine(brain, seed, **kw):
    return brain._maybe_refine_with_lookahead(
        seed, posture="boss_push", locked_board=kw.get("locks"),
        enable_lookahead=kw.get("enabled"), lookahead_trials=kw.get("trials"),
    )


def change_facing(seed):
    facing = "left" if seed[0].facing != "left" else "right"
    return (replace(seed[0], facing=facing), *seed[1:])


def test_real_r14_forecast_reaches_public_plan(deployment, monkeypatch):
    brain, seed = deployment
    original = brain_module.search_lookahead_placement
    results = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(brain_module, "search_lookahead_placement", record)
    board, bench = brain.env.board, brain.env.bench
    actual = brain.plan_board_deployment("boss_push", enable_lookahead=True, lookahead_trials=16)
    (best, meta), = results
    assert meta["improved"]
    assert actual == best.placed and actual != seed
    assert "前瞻摆位优化" in brain.last_lookahead_note
    assert brain.env.board is board and brain.env.bench is bench
    assert brain.plan_board_deployment("boss_push", enable_lookahead=False) == seed
    assert not brain.last_lookahead_note


@pytest.mark.parametrize("round_num", [14, 15])
def test_onnx_boss_facing_uses_forecast_and_preserves_original_map(deployment, round_num):
    brain, _ = deployment
    env = brain.env
    env.round_num = round_num
    brain._refresh_wave_preview(round_num)
    base = env.map_data = env.catalog.maps["m01"]
    # The boss_push path uses the standard placer even for an ONNX policy.
    brain.session = object()
    brain.is_v7_tile_model = True
    expected_map = base.for_wave(env.catalog.waves.forecast_wave(round_num, None)[0])
    assert expected_map.leader_cells and not base.leader_cells

    def plan(map_data):
        return TacticalPlacer.place(
            map_data, env._build_buffed_combat_units(), posture="boss_push",
            has_flying=env.current_preview.has_flying,
        ).placed

    expected = plan(expected_map)
    assert expected != plan(base)
    assert brain.plan_board_deployment("boss_push", enable_lookahead=False) == expected
    assert env.map_data is base and not base.leader_cells


def test_onnx_preview_honours_recognized_boss_and_restores_map_on_error(deployment, monkeypatch):
    brain, _ = deployment
    env = brain.env
    brain.session = object()
    brain.is_v7_tile_model = True
    base = env.map_data
    # A roaming boss has no stationary target cells. The generic R14 forecast does.
    candidates = env.catalog.waves.groups_by_round[14]
    key = next(
        act["enemy"] for _, actions, _ in candidates for act in actions
        if not base.for_wave(env.catalog.waves.forecast_wave(14, act["enemy"])[0]).leader_cells
    )
    brain._refresh_wave_preview(14, key)
    assert brain._enemy_preview_known and not base.for_wave(env.current_spawns).leader_cells
    seen = []

    def fail(*args, **kwargs):
        seen.append(env.map_data.leader_cells)
        raise RuntimeError("preview cancelled")

    monkeypatch.setattr(brain, "_plan_board_deployment", fail)
    with pytest.raises(RuntimeError, match="preview cancelled"):
        brain.plan_board_deployment("boss_push")
    assert seen == [frozenset()] and env.map_data is base
    env.round_num = 15
    brain._refresh_wave_preview(15)
    with pytest.raises(RuntimeError, match="preview cancelled"):
        brain.plan_board_deployment("boss_push")
    assert seen[-1] == base.for_wave(env.current_spawns).leader_cells and seen[-1]
    assert env.map_data is base


@pytest.mark.parametrize("key", ["improved", "improved_over_seed"])
def test_accepts_improvement_without_elapsed_metadata(deployment, monkeypatch, key):
    brain, seed = deployment
    target = change_facing(seed)
    locked = seed[-1].col, seed[-1].row

    def search(map_data, units, spawns, **kwargs):
        assert kwargs["locked_cells"] == {locked}
        assert kwargs["n_trials"] == 5
        assert kwargs["seed_placement"].placed == seed
        meta = {key: True, "cleared": True, "evals_used": 3, "hp_damage": 0, "dmg_ratio": 1.0}
        return TacticalPlacer.summarize_placements(map_data, target), meta

    monkeypatch.setattr(brain_module, "search_lookahead_placement", search)
    assert refine(brain, seed, locks={locked: seed[-1].unit.name}, trials=5) == target
    note = brain.last_lookahead_note
    assert "R14" in note and "3次" in note and "ms" in note and "100.0%" in note


def test_disabled_zero_budget_and_fully_locked_skip_search(deployment, monkeypatch):
    brain, seed = deployment
    monkeypatch.setattr(brain_module, "search_lookahead_placement", lambda *a, **kw: pytest.fail("unexpected search"))
    brain.last_lookahead_note = "stale"
    assert refine(brain, seed, enabled=False) == seed
    assert not brain.last_lookahead_note
    assert refine(brain, seed, trials=0) == seed
    assert refine(brain, seed, locks={(p.col, p.row): p.unit.name for p in seed}) == seed


@pytest.mark.parametrize("variant", ["tied", "missing", "lock_changed", "duplicate", "error"])
def test_rejects_worse_or_invalid_result(deployment, monkeypatch, variant):
    brain, seed = deployment
    target = change_facing(seed)

    def search(map_data, *args, **kwargs):
        if variant == "error":
            raise RuntimeError("search unavailable")
        placed = target[:-1] if variant == "missing" else target
        if variant == "duplicate":
            placed = (target[1], *target[1:])
        better = variant != "tied"
        return TacticalPlacer.summarize_placements(map_data, placed), {
            "improved": better, "improved_over_seed": better, "evals_used": 2,
            "cleared": False, "dmg_ratio": 0.2, "hp_damage": 3, "elapsed_ms": 1,
        }

    monkeypatch.setattr(brain_module, "search_lookahead_placement", search)
    locks = {(seed[0].col, seed[0].row): seed[0].unit.name} if variant == "lock_changed" else None
    assert refine(brain, seed, locks=locks) == seed
    assert "前瞻摆位优化" not in brain.last_lookahead_note
