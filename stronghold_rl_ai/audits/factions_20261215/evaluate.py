"""Offline solo-20 specialist evaluation. Keep each intervention in this process."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
RL = HERE.parents[1]
sys.path.insert(0, str(RL))
import env

FACTIONS = {"victoria": "维多利亚", "siracusa": "叙拉古", "yan": "炎", "kjerag": "谢拉格"}
POOLS = {
    "victoria": "band_victoria,band_smith,band_amedic,band_pith,band_ioleta,band_weakness,band_amiya",
    "siracusa": "band_siracusa,band_amedic,band_pith,band_ioleta,band_weakness,band_bonus,band_amiya",
}
LIMITS = (45, 45, 55, 55, 55, 70, 85, 85, 95, 95, 115, 115, 115)
CONFIG = dict(enable_v8_obs=True, enable_tile_placement=True, difficulty_mode="mode_single_20",
              stack_boss_reward=False, negative_hp_penalty=False, r14_primary_clear=True,
              boss_hp_scale=1., stage2_focus_weight=0.6, smooth_boss_reward=True, upgrade_elite_gate=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(slug, pool):
    return dict(CONFIG, focus_faction=FACTIONS[slug],
                allowed_strategies=POOLS[slug].split(",") if pool == "seven" else None)


def model_path(slug):
    return RL.parent / "stronghold_maa" / "models" / (slug + "_v7_grid.onnx")


@lru_cache(maxsize=2)
def get_session(slug, expected):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    model = model_path(slug).read_bytes()
    if hashlib.sha256(model).hexdigest() != expected:
        raise RuntimeError("Model changed")
    return ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])


def get_record(game, fac, args, kw, result):
    placements, spawns = args[1:3]
    vals = [p.unit for p in placements if fac in p.unit.unit_covs]
    s = game._covenant_counts()
    b = [u for u in game.board if fac in u.effective_covenants()]
    return dict(
        rnd=game.round_num, hp=game.hp, level=game.level, n=s.get(fac, 0),
        lay=game.layers.get(fac, 0), elites=sum(u.elite for u in b),
        equip=sum(len(u.equips) for u in b), gold=sum(e.elite for u in b for e in u.equips),
        hammer=game._victoria_hammers_given, swaps=sum(p.unit.victoria_share_dur > 0 for p in placements),
        mult=round(max((u.dmg_deal_mult for u in vals), default=1), 4),
        true=round(result.siracusa_true_aoe_dmg, 1),
        boss=next((s.enemy.key for s in spawns if s.enemy.is_boss), ""),
        hp_loss=result.hp_damage, duration=result.duration_sec, deaths=result.operator_deaths,
        roster=[u.spec.name + ("*" if u.elite else "") for u in game.board],
        items=[[u.spec.name, eq.spec.name + ("*" if eq.elite else "")] for u in game.board for eq in u.equips],
    )


def run_batch(slug, pool, mode, seeds, expected):
    sess = get_session(slug, expected)
    fac, config = FACTIONS[slug], settings(slug, pool)
    games = [env.StrongholdRLEnv(seed=s, **config) for s in seeds]
    states = [e.reset(seed=s)[0] for e, s in zip(games, seeds)]
    rows = [dict(seed=s, choices=e.strategy_candidates[:], waves=[], steps=0, actions=[])
            for s, e in zip(seeds, games)]
    original = env.simulate_wave_combat
    settle = env.StrongholdRLEnv._finalize_round_after_placement
    if mode == "front":
        from variants import restrict_suzuran
        settle = restrict_suzuran()
    elif mode == "own":
        from variants import direct_only

    def combat(*args, **kw):
        if mode == "time" and game.round_num <= len(LIMITS):
            kw["max_time"] = LIMITS[game.round_num - 1]
        result = original(*args, **kw)
        if mode == "own":
            result = direct_only(args[1], result)
        wave = get_record(game, fac, args, kw, result)
        if mode == "time" and game.round_num <= len(LIMITS):
            wave["unspawned"] = sum(s.spawn_time > kw["max_time"] for s in args[2])
        row["waves"].append(wave)
        return result

    with patch.object(env, "simulate_wave_combat", combat), \
            patch.object(env.StrongholdRLEnv, "_finalize_round_after_placement", settle):
        while active := [i for i, e in enumerate(games) if not e.done]:
            obs = np.stack([states[i] for i in active])
            mask = np.stack([games[i].action_mask() for i in active])
            logits, = sess.run(["logits"], {"obs": obs, "action_mask": mask})
            if not mask.any(axis=1).all() or not np.isfinite(logits[mask]).all():
                raise ValueError("Empty mask or non-finite policy")
            for i, action in zip(active, np.where(mask, logits, -np.inf).argmax(axis=1)):
                game, row = games[i], rows[i]
                row["actions"].append(int(action))
                states[i], _, done, trunc, info = game.step(int(action))
                row["steps"] += 1
                if trunc or row["steps"] > 3000:
                    raise RuntimeError(f"Unfinished seed {seeds[i]}")
                if done:
                    row.update(clear=bool(info["cleared"]), r14=bool(info["r14_boss_cleared"]),
                               r15=bool(info["r15_boss_cleared"]), final=game.round_num,
                               map=info["map_id"], strategy=game.strategy_id, focus=info["focus_stage"],
                               dmg=round(float(info["r14_boss_dmg_ratio"]), 5))
                    if row["clear"] != bool(info["real_r14_cleared"]) or len(row["waves"]) != game.round_num:
                        raise RuntimeError(f"Settlement mismatch for seed {seeds[i]}")
    for r in rows:
        r["actions"] = base64.b64encode(bytes(r["actions"])).decode("ascii")
    return rows


def compact(r):
    """Retain per-seed endpoints. Detailed round data are optional."""
    final = r["waves"][min(len(r["waves"]), 14) - 1]
    return {**{k: v for k, v in r.items() if k not in ("waves", "choices", "actions")},
            **{k: final[k] for k in ("n", "lay", "equip", "gold", "boss", "hp", "true")}}


def summarize(rows):
    return dict(games=len(rows), clear=sum(r["clear"] for r in rows),
                survived_to_14=sum(r["final"] >= 14 for r in rows), r14=sum(r["r14"] for r in rows),
                r15=sum(r["r15"] for r in rows), six=sum(r["focus"] >= 2 for r in rows),
                strategies=dict(Counter(r["strategy"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factions", nargs="+", choices=FACTIONS, default=["victoria", "siracusa"])
    parser.add_argument("--pool", choices=["all", "seven"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[90000, 202600])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=["base", "time", "capture", "front", "own"], default="base")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detail", action="store_true")
    a = parser.parse_args()
    seeds = [s for start in a.seeds for s in range(start, start + a.count)]
    if min(a.count, a.batch, a.workers) < 1 or len(set(seeds)) != len(seeds):
        parser.error("Require positive counts, non-overlapping ranges")
    if a.pool == "seven" and any(f not in POOLS for f in a.factions):
        parser.error("No specialist pool for requested control")
    a.output.mkdir(exist_ok=True, parents=True)
    begin = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as workers:
        for slug in a.factions:
            sha = digest(model_path(slug))
            report = dict(model_sha256=sha, model=model_path(slug).name, config=settings(slug, a.pool),
                          mode=a.mode, pool=a.pool, python=sys.version.split()[0], ort=ort.__version__,
                          numpy=np.__version__, hashseed=os.environ.get("PYTHONHASHSEED"), batch=a.batch,
                          code={f: digest(RL / f) for f in ["combat_sim.py", "env.py"]})
            jobs = [workers.submit(run_batch, slug, a.pool, a.mode, seeds[i:i+a.batch], sha)
                    for i in range(0, len(seeds), a.batch)]
            rows = []
            for job in jobs:
                block = job.result()
                rows.extend(block)
                if a.mode == "capture":
                    part = [dict(seed=r["seed"], actions=r["actions"], clear=r["clear"],
                                 r15=r["r15"], dmg=r["dmg"], final=r["final"]) for r in block]
                    path = a.output / f"{slug}-{a.pool}-{block[0]['seed']}.json"
                    path.write_text(json.dumps(part, separators=(",", ":")) + "\n", "utf8")
                print(slug, a.pool, a.mode, len(rows), sum(r["clear"] for r in rows),
                      round(time.monotonic()-begin, 1), flush=True)
            if [r["seed"] for r in rows] != seeds:
                raise RuntimeError("Missing or duplicate seeds")
            report["summary"] = summarize(rows)
            print(report["summary"], flush=True)
            report["rows"] = [compact(r) for r in rows]
            name = f"{slug}-{a.pool}-{a.mode}"
            (a.output / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False) + "\n", "utf8")
            if a.detail:
                (a.output / f"{name}.detail.json").write_text(json.dumps(rows, ensure_ascii=False), "utf8")


if __name__ == "__main__":
    main()
