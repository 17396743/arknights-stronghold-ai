"""Measure dependence on intended bonuses. Removing a bonus is NOT a proposed rule correction."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from functools import lru_cache
import inspect
import json
from pathlib import Path
import textwrap

from evaluate import env
from replay import parts, replay_match, summary14
from variants import cs, simulator, source_edit


@lru_cache(None)
def builder(kind):
    fn = env.StrongholdRLEnv._build_buffed_combat_units
    src = textwrap.dedent(inspect.getsource(fn))
    if kind == "growth":
        src = source_edit(src, "dmg_mult *= (1.25 + 0.008 * lay)", "dmg_mult *= 1.25")
    elif kind == "equipment":
        src = source_edit(src, "atk_add += sum(0.80 if eq.elite else 0.40 for eq in u.equips)", "pass")
    else:
        raise ValueError(kind)
    scope = dict(vars(env))
    exec(compile(src, "<Victoria bonus>", "exec"), scope)
    return scope[fn.__name__]


@lru_cache(None)
def flat_speed():
    src = inspect.getsource(simulator_source)
    src = source_edit(src, "sira_aspd = (25.0 + 0.8 * sira_eff_lay)", "sira_aspd = 25.0")
    src = source_edit(src, "max_time: float = 165.0,", "max_time: float = 165.0,\n    _trace=None,")
    src = source_edit(src, "boss_killed += 1", 'boss_killed += 1\n            _trace["time"] = t')
    namespace = dict(vars(cs))
    exec(compile(src, "<Siracusa speed>", "exec"), namespace)
    return namespace["simulate_wave_combat"]


simulator_source = cs.simulate_wave_combat


def probe(slug, game, row, args, kw):
    base = simulator(())
    row["boss"], = (s.enemy.key for s in args[2] if s.enemy.is_boss)
    row["n"] = game._covenant_counts().get("维多利亚" if slug == "victoria" else "叙拉古", 0)
    def evaluate(key, fn, battle, settings):
        trace = dict(time=None, peak=0.)
        r = fn(*battle, **settings, _trace=trace)
        row["outcomes"][key] = summary14(game.hp, r, trace)
    if slug == "victoria":
        # Match only exact original stats. Never change placement, facing or timing.
        originals = game._build_buffed_combat_units()
        slots = []
        for p in args[1]:
            ids = [i for i,u in enumerate(originals) if u == p.unit and i not in slots]
            if not ids:
                raise AssertionError(f"Rebuilding {p.unit.name} failed, seed {row['seed']}")
            slots.append(ids[0])
        for kind in ("growth", "equipment"):
            updated = builder(kind)(game)
            assert len(originals) == len(updated)
            new = tuple(replace(p, unit=updated[i]) for p, i in zip(args[1], slots))
            evaluate(kind, base, (args[0], new, args[2]), kw)
    else:
        # Hold duration and damage magnitude fixed in the speed test. Keep AS in the six test.
        evaluate("growth", flat_speed(), args, kw)
        evaluate("six", base, args, dict(kw, siracusa_stage=min(1, kw["siracusa_stage"]), band_siracusa_6=False))


def run_block(slug, rows, path):
    out = []
    for sample in rows:
        r = replay_match(slug, "seven", sample, mode="power", inspect14=probe)
        d = r["outcomes"]
        out.append(dict(faction=slug, seed=sample["seed"], strategy=r["strategy"],
                        n=r.get("n", ""), boss=r.get("boss", ""), base=int(sample["clear"]),
                        flat_growth=int(d.get("growth", {}).get("clear", False)),
                        no_equipment_atk_or_six=int(d.get("equipment" if slug=="victoria" else "six", {}).get("clear", False))))
    path.write_text(json.dumps(out, ensure_ascii=False), "utf8")
    return sum(r["base"] for r in out)


def collect(root, output):
    rows = []
    for slug in ("victoria","siracusa"):
        data = [r for p in sorted(root.glob(slug+"-seven-[0-9]*.json")) for r in json.loads(p.read_bytes())]
        if sorted(r["seed"] for r in data) != list(range(90000,90100))+list(range(202600,202700)):
            raise ValueError(f"Incomplete outputs for {slug}")
        rows.extend(sorted(data, key=lambda r:r["seed"]))
        print(slug, Counter((r["base"],r["flat_growth"]) for r in data),
              Counter((r["base"], r["no_equipment_atk_or_six"]) for r in data))
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.cache.resolve()==args.traces.resolve():
        ap.error("Keep the input and cache separate")
    args.cache.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for slug in ("victoria", "siracusa"):
            todo = []
            for name,samples in parts(args.traces, slug, "seven"):
                dst = args.cache / name
                if args.resume and dst.exists():
                    continue
                todo.append(executor.submit(run_block, slug, samples, dst))
            for i,job in enumerate(todo,1):
                n = job.result()
                print(slug, i, "baseline wins", n, flush=True)
    if args.output:
        collect(args.cache, args.output)


if __name__ == "__main__":
    main()
