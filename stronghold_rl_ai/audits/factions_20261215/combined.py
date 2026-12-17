"""Run the paired R14 probes on the alternative policy trajectories themselves."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from replay import replay_match, summary14
from summarize import paired, read_run, save_csv
from variants import replay


def compare_last(slug, game, row, args, kw):
    # The two Siracusa treatments apply to mutually exclusive six-member effects.
    flags = ("types", "fear") if slug == "siracusa" else ("add", "brigid")
    trace = dict(time=None, peak=0.)
    alt = replay(flags, args, kw, trace)
    row["outcomes"]["joint"] = summary14(game.hp, alt, trace)
    row["boss"], = (s.enemy.key for s in args[2] if s.enemy.is_boss)


def evaluate_block(slug, pool, mode, batch):
    results = []
    for r in batch:
        sample = replay_match(slug, pool, r, mode if mode == "own" else "joint", compare_last)
        a,b = (sample["outcomes"].get(k,{}) for k in ("base","joint"))
        if a:
            w = r["waves"][13]
            assert (w["boss"], w["duration"], w["hp_loss"], w["hp"]) == (
                sample["boss"], a["duration"], a["loss"], sample["hp"])
        results.append(dict(faction=slug,pool=pool,mode=mode,seed=r["seed"],strategy=sample["strategy"],
            boss=sample.get("boss",""), hp=sample.get("hp",""), clear=int(r["clear"]),
            loss=a.get("loss",""), kill_at=a.get("kill_at",""), with_ot=int(a.get("overtime",False)),
            joint_loss=b.get("loss",""), joint_at=b.get("kill_at",""), joint=int(b.get("clear",False)),
            joint_ot=int(b.get("overtime",False))))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args=ap.parse_args()
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for slug,pool,mode in (("victoria","seven","base"), ("siracusa","seven","own"),
                               ("siracusa","seven","base")):
            if mode == "base":
                _,samples=read_run(args.root/"traces",slug,pool,"capture",None)
            else:
                _,samples=read_run(args.root,slug,pool,mode,None)
            jobs=[workers.submit(evaluate_block,slug,pool,mode,samples[i:i+10]) for i in range(0,len(samples),10)]
            subset=[r for j in jobs for r in j.result()]
            for key in ("with_ot","joint","joint_ot"):
                print(slug, pool, mode, key, paired([x["clear"] for x in subset],[x[key] for x in subset]), flush=True)
            rows.extend(subset)
    save_csv(args.output,rows)


if __name__=="__main__":
    main()
