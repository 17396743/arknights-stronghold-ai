"""How dependent is the status-gate test on the arbitrary draw of status names?"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from replay import parts, replay_match, summary14
from variants import Distinct, simulator

NUM_STREAMS = 8


def trial(slug, game, row, args, kw):
    assert slug == "siracusa" and kw["band_siracusa_6"] and kw["siracusa_stage"] >= 2
    fn = simulator(("types",))
    row["streams"] = []
    for stream in range(NUM_STREAMS):
        def status(seed):
            return Distinct(seed if stream == 0 else f"{seed}:trial{stream}")
        trace = dict(time=None, peak=0.)
        # The clone's namespace is private to this test process. Change only the
        # labels chosen after successful rolls, with no extra simulator RNG calls.
        with patch.dict(fn.__globals__, Distinct=status):
            result = fn(*args, **kw, _trace=trace)
        row["streams"].append(summary14(game.hp, result, trace))


def sample_block(file, samples, dest):
    original = {r["seed"]:r for r in json.loads(file.read_bytes())}
    rows = []
    for sample in samples:
        orig = original[sample["seed"]]
        if orig["strategy"] != "band_siracusa" or orig.get("stage",0) < 6:
            continue
        r = replay_match("siracusa", "seven", sample, mode="trials", inspect14=trial)
        assert r["streams"][0] == orig["outcomes"]["types"]
        for j, test in enumerate(r["streams"]):
            rows.append(dict(seed=r["seed"], boss=orig["boss"], stream=j, base=int(sample["clear"]),
                             base_true=orig["outcomes"]["base"]["true"], clear=int(test["clear"]),
                             true=test["true"], kill_at=test["kill_at"]))
    dest.write_text(json.dumps(rows), "utf8")
    return len(rows) // NUM_STREAMS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--replays", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.cache.resolve() in (args.traces.resolve(), args.replays.resolve()):
        ap.error("Use a separate cache")
    args.cache.mkdir(parents=True,exist_ok=True)
    files = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = []
        for name, samples in parts(args.traces, "siracusa", "seven"):
            target = args.cache / name
            files.append(target)
            if args.resume and target.exists():
                continue
            if not args.output and not (args.replays/name).exists():
                continue
            jobs.append(executor.submit(sample_block, args.replays/name, samples, target))
        for i,job in enumerate(jobs,1):
            print("batch",i,"eligible matches",job.result(),flush=True)
    if not args.output:
        return
    assert len(files) == 20
    rows = [r for file in files for r in json.loads(file.read_bytes())]
    assert len({(r["stream"],r["seed"]) for r in rows}) == len(rows)
    rows.sort(key=lambda x:(x["stream"],x["seed"]))
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for i in range(NUM_STREAMS):
        x = [r for r in rows if r["stream"] == i]
        print(i, len(x), sum(r["base"] for r in x), sum(r["clear"] for r in x),
              round(mean(r["base_true"] for r in x)), round(mean(r["true"] for r in x)))


if __name__ == "__main__":
    main()
