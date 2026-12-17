"""Separate the ordinary clock from the old spawner counting future enemies as leaks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

from evaluate import digest, env, model_path, run_batch
from summarize import TARGETS, alternate_clock, clock_test, paired, read_run, save_csv

unmodified = env.simulate_wave_combat


def skip_future(board, placed, spawns, **kwargs):
    cap = kwargs.get("max_time")
    if cap is not None:
        assert cap <= 115 and not any(s.enemy.is_boss for s in spawns)
        spawns = [s for s in spawns if s.spawn_time <= cap]
    return unmodified(board, placed, spawns, **kwargs)


def exposure(sample):
    return sum(w["unspawned"] for w in sample["waves"][:13])


def run(slug, samples, sha):
    # No earlier action or combat result should differ before the first late spawn.
    with patch.object(env, "simulate_wave_combat", skip_future):
        altered = run_batch(slug, "seven", "time", [s["seed"] for s in samples], sha)
        clocks = clock_test(slug, "time", altered)
    result = []
    for a,b,clock in zip(samples, altered, clocks):
        assert a["seed"] == b["seed"] == clock["seed"]
        first = next(i for i,w in enumerate(a["waves"][:13]) if w["unspawned"])
        assert a["strategy"] == b["strategy"]
        assert a["waves"][:first] == b["waves"][:first]
        x,y = a["waves"][first],b["waves"][first]
        assert x["roster"] == y["roster"] and x["items"] == y["items"] and x["hp"] == y["hp"]
        assert x["hp_loss"] >= y["hp_loss"] and x["unspawned"] == y["unspawned"]
        result.append((b,clock))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--factions", nargs="+", choices=TARGETS, default=list(TARGETS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for slug in args.factions:
            _,base = read_run(args.root,slug,"seven","base",None)
            _,time = read_run(args.root,slug,"seven","time",None)
            clocks = alternate_clock(args.root,slug,"time",time,args.workers)
            originals = {r["seed"]:(r,c) for r,c in zip(time,clocks)}
            affected = [r for r in time if exposure(r)]
            sha = digest(model_path(slug))
            print(slug, "affected", len(affected), flush=True)
            jobs = [executor.submit(run,slug,affected[i:i+10],sha) for i in range(0,len(affected),10)]
            for i,job in enumerate(jobs,1):
                for b,clock in job.result():
                    assert exposure(originals[b["seed"]][0])
                    originals[b["seed"]] = b,clock
                print(slug, "rerun", i, "of", len(jobs), flush=True)
            for old,r,t in zip(base,time,clocks):
                b,c = originals[r["seed"]]
                assert old["seed"] == r["seed"] == t["seed"] == b["seed"] == c["seed"]
                rows.append(dict(faction=slug, seed=b["seed"], strategy=b["strategy"],
                    unspawned=exposure(r), base=int(old["clear"]), time=int(r["clear"]), time_ot=t["with_ot"],
                    new_last=b["final"], new_clear=int(b["clear"]), new_with_ot=c["with_ot"],
                    new_kill_at=c["kill_at"], new_hp=b["waves"][13]["hp"] if b["final"]>=14 else "",
                    new_direct_loss=b["waves"][13]["hp_loss"] if b["final"]>=14 else ""))
            group = [x for x in rows if x["faction"]==slug]
            for label in ("time","new_clear","new_with_ot"):
                print(slug, label, paired([x["base"] for x in group],[x[label] for x in group]), flush=True)
    save_csv(args.output,rows)


if __name__ == "__main__":
    main()
