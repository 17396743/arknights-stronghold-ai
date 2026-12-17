"""Verify published evidence without ONNX Runtime, PyTorch, an account, or a network."""
from base64 import b64decode
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require(value, note):
    if not value:
        raise ValueError(note)


def records(filename):
    with (HERE/filename).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def main():
    result = json.loads((HERE/"results.json").read_bytes())
    manifest = {**result["exports"], **result["scripts"], "reference.json":result["reference_sha256"]}
    for file, expected in manifest.items():
        require(sha256((HERE/file).read_bytes()).hexdigest()==expected, f"File changed: {file}")
    print("Files verified against the local results manifest:", len(manifest))
    games = {(r["faction"],r["pool"],r["mode"],r["seed"]):r for r in records("games.csv")}
    require(len(games)==1600,"Incomplete model trial table")
    n = Counter()
    for (team,pool,mode,seed),r in games.items():
        k = pool if mode=="base" else mode
        n[team,k]+=1
        require(bool(int(r["clear"])) == (int(r["last"])>=14 and int(r["kill14"])==1
                and int(r["hp"])>int(r["hp_loss"])),f"Settlement differs: {team} {seed} {mode}")
    require(all(count==200 for count in n.values()), "Unexpected trial sizes")
    for team,mode in n:
        pool = "all" if mode=="all" else "seven"
        tag = "base" if mode in ("all","seven") else mode
        clear=sum(int(g["clear"]) for (f,p,m,_),g in games.items() if (f,p,m)==(team,pool,tag))
        require(clear==result["factions"][team][mode]["clear"],"Win count mismatch")
    traces=set()
    for line in (HERE/"actions.jsonl").read_text("utf8").splitlines():
        batch = json.loads(line)
        for r in batch["rows"]:
            seq = b64decode(r["actions"], validate=True)
            require(seq and max(seq)<56, "Unexpected action in baseline recording")
            k = batch["faction"],batch["pool"],"base",str(r["seed"])
            g=games[k]
            require(k not in traces and int(g["clear"])==r["clear"] and int(g["last"])==r["final"],
                    f"Duplicate trace or mismatch: {k}")
            traces.add(k)
    require(len(traces)==400,"Incomplete traces")
    keys=set()
    for r in records("battles.csv"):
        k=r["faction"],r["seed"],r["variant"]
        require(k not in keys,"Duplicate battle")
        keys.add(k)
        if r["kill_at"]:
            hp = int(r["hp"])-int(r["loss"])
            late=max(0.,float(r["kill_at"])-120)
            expected = (True,hp>0,hp>math.floor(late),hp>math.ceil(late))
        else:
            expected=(False,False,False,False)
        require(tuple(int(r[x]) for x in ("kill","clear","with_ot","ot_ceil"))==expected,
                f"Clock mismatch: {k}")
    require(len(keys)==4800,"Incomplete battle table")
    holdout=list(records("holdout.csv"))
    new={r["seed"] for r in holdout}
    require(len(holdout)==300 and len(new)==100 and new.isdisjoint({s for _,_,_,s in games}),
            "Separate seed sample mismatch")
    print("Checked 1,600 main games, 400 baseline traces, 4,800 battle rows and 300 further games.")


if __name__ == "__main__":
    main()
