"""Re-evaluate the archived seeds with the repaired production simulator, offline.

Set PYTHONHASHSEED=0. Model files, policy, mode and pre-repair results are
checked against results.json. No training, action replay or live game control.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
from unittest.mock import patch

import evaluate as ev
import combat_sim as cs


def checked_inputs():
    audit = json.loads((ev.HERE / "results.json").read_bytes())
    versions = dict(python=sys.version.split()[0], ort=ev.ort.__version__, numpy=ev.np.__version__,
                    hashseed=os.environ.get("PYTHONHASHSEED"), batch=10)
    if versions["hashseed"] != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before launching Python")
    if ev.CONFIG != audit["config"] or ev.POOLS != audit["pools"]:
        raise ValueError("Unexpected change to evaluation settings")
    for file, sha in audit["models"].items():
        if ev.digest(ev.model_path(file.split("_")[0])) != sha:
            raise ValueError(f"Unexpected model {file}")
    for file in ("games.csv", "holdout.csv", "evaluate.py"):
        if ev.digest(ev.HERE / file) != (audit["exports"] | audit["scripts"])[file]:
            raise ValueError(f"Archived input changed: {file}")
    for file, old_sha in audit["local_inputs"].items():
        if file != "garrison_spawns.json" and ev.digest(ev.RL / "data" / file) != old_sha:
            raise ValueError(f"Unrelated game input changed: {file}")
    return audit, versions


def sources():
    return {f: ev.digest(ev.RL / f) for f in ("env.py", "combat_sim.py", "data/garrison_spawns.json")}


def read_seeds(pool, slug):
    rows = {}
    for name in (("games", "holdout") if pool == "seven" else ("games",)):
        with (ev.HERE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if (row["faction"], row["pool"], row["mode"]) != (slug, pool, "base"):
                    continue
                seed = int(row["seed"])
                if seed in rows:
                    raise ValueError(f"Duplicate {slug} seed {seed}")
                rows[seed] = dict(sample=name, old_clear=int(row["clear"]), old_last=int(row["last"]),
                                  old_strategy=row["strategy"], old_boss=row["boss"], old_hp=row["hp"])
    if len(rows) != (300 if pool == "seven" else 200):
        raise ValueError("Incomplete seed list")
    return rows


def placement_control(args, kw, simulate):
    """Replay one fixed R14 without feeding the result back to the policy."""
    arena, positions, spawns = args[:3]
    if not arena.leader_cells or kw.get("rng_seed") is None:
        raise ValueError("Missing fixed-leader metadata or combat seed")

    def coverage(p):
        return arena.leader_coverage(p.unit, p.attack_cells, p.skill_attack_cells or p.attack_cells)

    def best(p):
        u = p.unit
        return max(arena.leader_coverage(
            u, cs.compute_attack_cells(p.col, p.row, u.range_offsets, facing),
            cs.compute_attack_cells(p.col, p.row, u.skill_range_offsets or u.range_offsets, facing))
            for facing in ("left", "right", "up", "down"))

    missed = sum(coverage(p) < best(p) for p in positions)
    proposal = cs.TacticalPlacer.place(arena, [p.unit for p in positions], posture="boss_push",
                                       has_flying=any(s.enemy.flying for s in spawns))
    # Preserve the original order (target priority, ally triggers and RNG).
    by_unit = defaultdict(deque)
    for p in proposal.placed:
        by_unit[id(p.unit)].append(p)
    if Counter(id(p.unit) for p in positions) != Counter(id(p.unit) for p in proposal.placed):
        return {"missed_facing": missed}
    alternate = tuple(by_unit[id(p.unit)].popleft() for p in positions)
    if len(set((p.col, p.row) for p in alternate)) != len(positions):
        raise ValueError("Duplicate position in placement control")
    result = simulate(arena, alternate, spawns, **kw)
    return dict(missed_facing=missed, alt_reach=sum(coverage(p) > 0 for p in alternate),
                alt_clear=int(result.boss_kill_sec is not None and result.hp_damage < kw["target_hp"]),
                alt_damage=round(1. - result.boss_hp_remaining / max(1., result.boss_hp_total), 4))


def run(slug, pool, seeds, expected):
    original = ev.get_record
    simulate = ev.env.simulate_wave_combat

    def record(game, fac, args, kw, result):
        row = original(game, fac, args, kw, result)
        if game.round_num >= 14:
            leader, = (s.enemy for s in args[2] if s.enemy.is_boss)
            if result.boss_leaks or not leader.leader_route:
                raise ValueError("Leader route missing or leaking")
            reach = [p for p in args[1] if not p.unit.is_healer or p.unit.incantation_medic]
            fixed = bool(leader.giant_cells)
            row.update(kill_sec=result.boss_kill_sec, ot=result.overtime_damage,
                       leaks=result.leaks, route="fixed" if fixed else "patrol",
                       hitters=len(reach), in_range=sum(args[0].leader_coverage(
                           p.unit, p.attack_cells, p.skill_attack_cells or p.attack_cells) > 0
                           for p in reach) if fixed else "")
            if fixed and game.round_num == 14:
                row.update(placement_control(args, kw, simulate))
        return row

    # Only observe completed waves. ev.run_batch("base") calls unmodified combat.
    with patch.object(ev, "get_record", record):
        games = ev.run_batch(slug, pool, "base", seeds, expected)
    summaries = []
    for game in games:
        wave = next((r for r in game["waves"] if r["rnd"] == 14), {})
        if game["clear"] != bool(wave and wave["kill_sec"] is not None and wave["hp_loss"] < wave["hp"]):
            raise ValueError(f"Survival/kill mismatch in {slug}, seed {game['seed']}")
        row = dict(faction=slug, pool=pool, seed=game["seed"], map=game["map"],
                   strategy=game["strategy"], last=game["final"], clear=int(game["clear"]),
                   kill14=int(game["r14"]), kill15=int(game["r15"]), fraction14=game["dmg"])
        row.update({key: wave.get(key, "") for key in
                    ("boss", "route", "hp", "hp_loss", "leaks", "kill_sec", "ot",
                     "n", "lay", "true", "duration", "hitters", "in_range",
                     "missed_facing", "alt_reach", "alt_clear", "alt_damage")})
        summaries.append(row)
    return summaries


def summarize(rows):
    def count(group):
        return dict(n=len(group), old_wins=sum(x["old_clear"] for x in group),
                    wins=sum(x["clear"] for x in group),
                    old_reach14=sum(x["old_last"] >= 14 for x in group),
                    reach14=sum(x["last"] >= 14 for x in group),
                    old_only=sum(x["old_clear"] > x["clear"] for x in group),
                    new_only=sum(x["old_clear"] < x["clear"] for x in group),
                    overtime=sum(bool(x["ot"]) for x in group),
                    overtime_wins=sum(x["clear"] for x in group if x["ot"]),
                    deaths_before_14=dict(sorted(Counter(x["last"] for x in group if x["last"] < 14).items())))
    summary = count(rows)
    summary["by_sample"] = {key: count([x for x in rows if x["sample"] == key])
                            for key in sorted({x["sample"] for x in rows})}
    summary["by_route_new"] = {key: dict(n=len(group), wins=sum(x["clear"] for x in group))
                               for key in ("fixed", "patrol")
                               if (group := [x for x in rows if x["route"] == key])}
    fixed = [x for x in rows if x["route"] == "fixed" and x["alt_clear"] != ""]
    if fixed:
        summary["placement_control"] = dict(
            n=len(fixed), chosen_wins=sum(x["clear"] for x in fixed),
            alternative_wins=sum(x["alt_clear"] for x in fixed),
            chosen_only=sum(x["clear"] > x["alt_clear"] for x in fixed),
            alternative_only=sum(x["clear"] < x["alt_clear"] for x in fixed),
            chosen_reach=round(sum(x["in_range"] for x in fixed) / len(fixed), 3),
            alternative_reach=round(sum(x["alt_reach"] for x in fixed) / len(fixed), 3),
            missed_facing=sum(x["missed_facing"] for x in fixed))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pool", choices=["seven", "all"], default="seven")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit, versions = checked_inputs()
    code = sources()
    args.output.mkdir(exist_ok=True, parents=True)
    summary = dict(models=audit["models"], versions=versions, baseline_versions=audit["versions"],
                   config=ev.CONFIG, pool=args.pool, code=code, audit_sha256=ev.digest(ev.HERE / "results.json"),
                   verifier_sha256=ev.digest(Path(__file__)), factions={})
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for slug in ev.POOLS:
            old = read_seeds(args.pool, slug)
            seeds = list(old)
            batch = versions["batch"]
            sha = audit["models"][ev.model_path(slug).name]
            jobs = [executor.submit(run, slug, args.pool, seeds[i:i + batch], sha)
                    for i in range(0, len(seeds), batch)]
            done = {}
            for job in as_completed(jobs):
                for row in job.result():
                    seed = row["seed"]
                    done[seed] = {**row, **old[seed]}
                print(slug, args.pool, len(done), "wins", sum(x["clear"] for x in done.values()), flush=True)
            combined = [done[s] for s in seeds]
            summary["factions"][slug] = summarize(combined)
            results.extend(combined)
    if sources() != code:
        raise RuntimeError("The simulator changed during evaluation")
    path = args.output / f"{args.pool}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary["csv_sha256"] = ev.digest(path)
    path.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
