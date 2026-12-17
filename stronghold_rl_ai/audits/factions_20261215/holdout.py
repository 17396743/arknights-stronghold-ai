"""Robustness check outside both of the project's benchmark intervals."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

from combined import evaluate_block
from evaluate import digest, model_path, run_batch
from summarize import SEEDS, paired, save_csv


def new_seeds():
    values = []
    for i in range(100):
        raw = sha256(f"factions-20261215-f3b708d-{i}".encode("ascii")).digest()
        values.append(100000000 + int.from_bytes(raw[:4], "big") % 1800000000)
    assert len(set(values))==100 and not set(values).intersection(SEEDS)
    return values


def measure(slug, mode, seeds, sha):
    samples = run_batch(slug, "seven", mode, seeds, sha)
    replayed = evaluate_block(slug,"seven",mode,samples)
    for r, record in zip(samples,replayed):
        assert r["seed"]==record["seed"]
        w = r["waves"][13] if r["final"]>=14 else {}
        record.update(last=r["final"],lay=w.get("lay",""),n=w.get("n",""))
    return replayed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--output", type=Path, required=True)
    args=ap.parse_args()
    seeds = new_seeds()
    jobs,groups={},{}
    trials = (("victoria","base"),("siracusa","base"),("siracusa","own"))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        hashes = {slug:digest(model_path(slug)) for slug,mode in trials}
        for i in range(0,100,10):
            for slug,mode in trials:
                f = executor.submit(measure,slug,mode,seeds[i:i+10],hashes[slug])
                jobs[f]=(slug,mode,i)
        for j,task in enumerate(as_completed(jobs),1):
            groups[jobs[task]]=task.result()
            print(j,"of",len(jobs),jobs[task],flush=True)
    rows=[]
    for slug,mode in trials:
        group=[r for i in range(0,100,10) for r in groups[slug,mode,i]]
        assert [r["seed"] for r in group]==seeds
        print(slug,mode,{k:sum(r[k] for r in group) for k in ("clear","with_ot","joint","joint_ot")})
        rows.extend(group)
    assert all(x["strategy"]==y["strategy"] for x,y in zip(rows[100:200],rows[200:]))
    print("direct",paired([r["clear"] for r in rows[100:200]],[r["clear"] for r in rows[200:]]))
    save_csv(args.output,rows)


if __name__=="__main__":
    main()
