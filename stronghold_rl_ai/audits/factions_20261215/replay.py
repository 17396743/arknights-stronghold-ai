"""Force original actions up to R14; change exactly one battle with no policy feedback."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

from evaluate import FACTIONS, LIMITS, env, settings
from variants import COMMON, IMMUNE, SIR, VIC, direct_only, replay, settlement_probe


def clear14(hp, r):
    assert r.boss_total == 1 and r.boss_leaks + r.boss_killed == 1
    return r.boss_killed == 1 and hp > r.hp_damage


def summary14(hp, r, trace):
    when = trace["time"]
    assert (when is not None) == (r.boss_killed == 1)
    late = max((when or 0.) - 120., 0.)
    remaining = hp - r.hp_damage
    return dict(clear=clear14(hp, r), kill=bool(r.boss_killed), loss=r.hp_damage,
                kill_at=when, peak=round(trace["peak"], 1),
                overtime=bool(r.boss_killed and remaining > math.floor(late)),
                overtime_ceil=bool(r.boss_killed and remaining > math.ceil(late)),
                dmg=round(1. - r.boss_hp_remaining/r.boss_hp_total, 5),
                true=round(r.siracusa_true_aoe_dmg, 2), deaths=r.operator_deaths, duration=r.duration_sec)


def examine_wave(game, args, kw, r, row, slug):
    rnd = game.round_num
    placed = args[1]
    if rnd < 14:
        # Measure opportunities; do not sum these as realized permanent layer gains.
        for i, p in enumerate(placed):
            u = p.unit
            if u.name == "伺夜" or (u.name == "荒芜拉普兰德" and not u.elite):
                if kw["siracusa_stage"] < 1:
                    continue
                witness, own = r.unit_kill_witness[i], r.unit_direct_kills[i]
                if witness != own:
                    row["claims"].append([rnd, u.name, int(u.elite), witness, own])
        limit = LIMITS[rnd-1]
        if r.duration_sec > limit:
            # Change one wave in isolation. Do not forward its state to the next round.
            late_spawns = [s for s in args[2] if s.spawn_time > limit]
            late_loss = sum(s.enemy.life_points for s in late_spawns)
            alt = env_original(*args, **{**kw, "max_time": float(limit)})
            def loss(raw):
                return env.cap_round_hp_damage(rnd, raw, is_boss_round=False)
            row["overtime"].append([rnd, loss(r.hp_damage), loss(alt.hp_damage),
                                    len(late_spawns), loss(max(0, alt.hp_damage - late_loss))])
        return
    assert rnd == 14
    b, = (s.enemy for s in args[2] if s.enemy.is_boss)
    assert b.key in IMMUNE
    row["boss"] = b.key
    row["hp"] = game.hp
    row["stage"] = game._covenant_counts().get(FACTIONS[slug], 0)
    out = row["outcomes"]
    for label, flags in {**COMMON, **(VIC if slug == "victoria" else SIR)}.items():
        trace = {"time": None, "peak": 0.}
        alt = replay(flags, args, kw, trace)
        if label == "identical":
            if alt != r:
                raise AssertionError("Identical R14 replay drifted")
            label = "base"
        out[label] = summary14(game.hp, alt, trace)


env_original = env.simulate_wave_combat


def replay_match(slug, pool, sample, mode="base", inspect14=None):
    seed = sample["seed"]
    game = env.StrongholdRLEnv(seed=seed, **settings(slug, pool))
    game.reset(seed=seed)
    row = dict(seed=seed, outcomes={}, claims=[], front=[], overtime=[], credits=[])
    original = env.simulate_wave_combat

    def combat(*args, **kw):
        if mode == "time" and game.round_num <= len(LIMITS):
            kw["max_time"] = LIMITS[game.round_num-1]
        result = original(*args, **kw)
        if mode == "base":
            examine_wave(game, args, kw, result, row, slug)
        elif game.round_num == 14:
            trace = {"time":None, "peak":0.}
            if replay((), args, kw, trace) != result:
                raise AssertionError("Unchanged R14 replay drifted")
            row["outcomes"]["base"] = summary14(game.hp, result, trace)
            row["hp"] = game.hp
            if inspect14 is not None:
                inspect14(slug, game, row, args, kw)
        if mode == "own":
            result = direct_only(args[1], result)
        return result

    game._credits, game._fox = row["credits"], row["front"]
    settle = env.StrongholdRLEnv._finalize_round_after_placement
    if mode == "front":
        settle = settlement_probe("front")
    elif mode == "base" and slug == "siracusa":
        settle = settlement_probe("measure")
    with patch.object(env, "simulate_wave_combat", combat), \
            patch.object(env.StrongholdRLEnv, "_finalize_round_after_placement", settle):
        for action in base64.b64decode(sample["actions"], validate=True):
            if not game.action_mask()[action]:
                raise AssertionError(f"Illegal action in trace {seed}")
            _, _, done, trunc, info = game.step(action)
            if trunc:
                raise AssertionError("Unexpected truncation")
            if done or game.round_num == 15:
                break
        row["strategy"] = game.strategy_id
        if info["real_r14_cleared"] != sample["clear"] or info["r14_boss_dmg_ratio"] != sample["dmg"]:
            raise AssertionError(f"Original action replay diverged for {seed}")
        if row["outcomes"] and row["outcomes"]["base"]["clear"] != sample["clear"]:
            raise AssertionError("Replayed survival disagrees with env")
        if bool(row["outcomes"]) != (sample["final"] >= 14):
            raise AssertionError("Original trajectory length changed")
    return row


def block(name, samples, output):
    slug, pool, _ = Path(name).stem.split("-")
    rows = [replay_match(slug, pool, r) for r in samples]
    dest = output / name
    dest.write_text(json.dumps(rows, ensure_ascii=False), "utf8")
    return len(rows), Counter(k for r in rows for k, v in r["outcomes"].items() if v["clear"])


def parts(traces, slug, pool):
    if traces.is_dir():
        for f in sorted(traces.glob(f"{slug}-{pool}-[0-9]*.json")):
            yield f.name, json.loads(f.read_bytes())
    else:
        for line in traces.read_text("utf8").splitlines():
            batch = json.loads(line)
            if batch["faction"] == slug and batch["pool"] == pool:
                yield f"{slug}-{pool}-{int(batch['rows'][0]['seed'])}.json", batch["rows"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--factions", nargs="+", choices=("victoria", "siracusa"), default=["victoria","siracusa"])
    ap.add_argument("--pool", choices=("seven", "all"), default="seven")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.output.resolve() == args.traces.resolve():
        ap.error("Keep traces and results separate")
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for slug in args.factions:
            batches = list(parts(args.traces, slug, args.pool))
            if not batches:
                print(f"No samples for {slug} in {args.traces}", flush=True)
                continue
            jobs = [executor.submit(block, name, rows, args.output) for name, rows in batches
                    if not (args.resume and (args.output / name).exists())]
            total, counts = 0, Counter()
            for job in jobs:
                n, c = job.result()
                total += n
                counts.update(c)
                print(slug, total, counts, round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    main()
