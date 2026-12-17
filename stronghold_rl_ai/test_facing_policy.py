"""End-to-end facing contracts, including rotated range and the public rollout."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from combat_sim import FACINGS, PlacedUnit, TacticalPlacer, compute_attack_cells
from env import ACT_END_BALANCED, ACT_PLACE_START, StrongholdRLEnv, UnitInst
from facing_policy import FacingPolicy, N_FEATURES, _shapes, features, refacing
from facing_rollout import FacingRolloutEnv, SETTINGS


def force_direction(direction):
    params = {key: np.zeros(shape, dtype=np.float32) for key, shape in _shapes().items()}
    params["w1"][36+FACINGS.index(direction), 0] = 1.
    params["w2"][0, 0] = params["w3"][0, 0] = 1.
    return FacingPolicy(params)


def new_round(**kwargs):
    e = FacingRolloutEnv(**SETTINGS, **kwargs)
    e.reset(seed=734)
    e.in_strategy_pick = False
    e.strategy_id = "band_amiya"
    e.board = [UnitInst(e.catalog.operators[n]) for n in ("银灰", "伊桑", "阿米娅")]
    e.bench = []
    return e


def complete(e):
    e.step(ACT_END_BALANCED)
    assert e.in_placement_phase
    while e.in_placement_phase:
        tile = np.flatnonzero(e.action_mask()[ACT_PLACE_START:])[0]
        obs, reward, _, _, _ = e.step(int(tile + ACT_PLACE_START))
        assert obs.shape == (2119,) and np.isfinite(reward)
    return e.last_placement


@pytest.mark.parametrize("direction", FACINGS)
def test_orient_all_directions_and_lock(direction):
    e = new_round()
    team = complete(e).placed
    assert len(team) >= 2
    p = replace(team[1], unit=replace(team[1].unit, range_offsets=((1,0),),
                                    skill_range_offsets=((1,0),(2,0),(0,1))))
    team = (team[0], p)
    args = dict(round_num=2, has_flying=False)
    policy = force_direction(direction)
    a = policy.orient(e.map_data, team, locked_cells={(team[0].col, team[0].row)}, **args)
    assert a[0] is team[0] and a[1].unit is p.unit
    assert (p.col,p.row) == (a[1].col,a[1].row)
    assert a[1].facing == direction
    assert a[1].attack_cells == compute_attack_cells(p.col,p.row,p.unit.range_offsets,direction)
    assert a[1].skill_attack_cells == compute_attack_cells(p.col,p.row,p.unit.skill_range_offsets,direction)
    assert policy.orient(e.map_data, (), **args) == ()


def test_independent_of_rule_direction_and_unit_order():
    e = new_round()
    team = complete(e).placed
    a = features(e.map_data, team, round_num=3, has_flying=True)
    b = features(e.map_data, [refacing(p, "up") for p in reversed(team)], round_num=3, has_flying=True)
    assert a.shape == (len(team), 4, N_FEATURES) and np.array_equal(a, b[::-1])
    assert np.isfinite(a).all()
    with pytest.raises(ValueError):
        refacing(team[0], "other")


def test_model_is_called_once_before_battle_and_never_changes_tiles():
    policy = force_direction("left")
    e = new_round(facing_policy=policy)
    with patch.object(policy, "orient", wraps=policy.orient) as cb:
        summary = complete(e)
    assert cb.call_count == 1 and all(p.facing == "left" for p in summary.placed)
    other = complete(new_round())
    assert [(p.col, p.row, p.unit.name) for p in summary.placed] == [
        (p.col, p.row, p.unit.name) for p in other.placed]
    assert summary == TacticalPlacer.summarize_placements(e.map_data, summary.placed)
    assert len(e.action_mask()) == 56
    with pytest.raises(ValueError):
        StrongholdRLEnv(facing_policy=policy)


def test_replays_have_no_side_effects_and_do_not_change_rng():
    paired = new_round(collect=True)
    plain = new_round()
    assert complete(paired) == complete(plain)
    assert paired.last_combat == plain.last_combat
    assert paired.replays > 0 and plain.replays == 0
    assert paired.replays == sum(x[3] for x in paired.samples)*3
    assert np.array_equal(paired.get_obs(), plain.get_obs())
    for k in ("rng", "_episode_rng", "_wave_rng", "_combat_rng", "_equipment_rng"):
        assert getattr(paired,k).getstate() == getattr(plain,k).getstate()


def test_public_projection_does_not_expose_sampled_wave():
    p = force_direction("down")
    e = new_round(facing_policy=p)
    m = e.catalog.maps[e.map_data.map_id]
    rnd = e.round_num
    spawns, forecast = e.catalog.waves.forecast_wave(rnd, None)
    assert e.current_spawns == spawns and e.current_preview == forecast
    true_spawns = e._actual[0]
    with patch.object(p, "orient", wraps=p.orient) as cb, patch.object(
            e, "_run_wave_combat", wraps=e._run_wave_combat) as sim:
        complete(e)
    assert not cb.call_args.args[0].leader_cells
    assert cb.call_args.kwargs["has_flying"] == forecast.has_flying
    assert sim.call_count == 1
    assert e.last_combat.total_enemies == len(true_spawns)
    assert e.map_data.map_id == m.map_id


def test_archive_validation_and_invalid_logits(tmp_path):
    base = tmp_path/"actor.onnx"
    base.write_bytes(b"base")
    head = base.with_suffix(".facing.npz")
    p = force_direction("up")
    p.save(head, base_path=base)
    unit = FacingPolicy.load(head, base_path=base)
    assert all(np.array_equal(v,unit.weights[k]) for k,v in p.weights.items())
    base.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="different ONNX"):
        FacingPolicy.load(head, base_path=base)
    with pytest.raises(ValueError, match="weight"):
        FacingPolicy({**p.weights, "b1": np.full_like(p.weights["b1"],np.nan)})
    with pytest.raises(ValueError):
        unit.logits(np.full((3,4,N_FEATURES), np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        unit.logits(np.ones((2,3,N_FEATURES),dtype=np.float32))
    np.savez(head,schema="other")
    with pytest.raises(ValueError):
        FacingPolicy.load(head,base_path=base)
