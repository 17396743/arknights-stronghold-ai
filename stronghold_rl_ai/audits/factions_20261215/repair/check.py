"""Check the paired results and R14 settlement offline, using only stdlib."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
RL = AUDIT.parents[1]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def rates(rows):
    n = len(rows)
    old = sum(int(r["old_clear"]) for r in rows)
    new = sum(int(r["clear"]) for r in rows)
    up = sum(int(r["clear"]) > int(r["old_clear"]) for r in rows)
    down = sum(int(r["clear"]) < int(r["old_clear"]) for r in rows)
    return dict(n=n, old_wins=old, wins=new, old_only=down, new_only=up,
                old_reach14=sum(int(r["old_last"]) >= 14 for r in rows),
                reach14=sum(int(r["last"]) >= 14 for r in rows),
                overtime=sum(int(r["ot"] or 0) > 0 for r in rows),
                overtime_wins=sum(int(r["clear"]) for r in rows if int(r["ot"] or 0) > 0),
                deaths_before_14=dict(Counter(r["last"] for r in rows if not r["boss"])))


def check(folder, pool):
    csv_path = folder / f"{pool}.csv"
    report = json.loads(csv_path.with_suffix(".json").read_bytes())
    base = json.loads((AUDIT / "results.json").read_bytes())
    require(digest(csv_path) == report["csv_sha256"], "Changed CSV")
    require(digest(AUDIT / "results.json") == report["audit_sha256"], "Changed baseline")
    require(digest(AUDIT / "verify_repair.py") == report["verifier_sha256"], "Changed evaluator")
    require(report["config"] == base["config"] and report["models"] == base["models"], "Model/setup drift")
    require(report["baseline_versions"] == report["versions"] == base["versions"], "Runtime drift")
    require(report["pool"] == pool, "Unexpected strategy pool")
    baseline = {}
    for sample in (("games", "holdout") if pool == "seven" else ("games",)):
        file = f"{sample}.csv"
        require(digest(AUDIT / file) == base["exports"][file], f"Changed {file}")
        for r in records(AUDIT / file):
            if r["pool"] == pool and r["mode"] == "base":
                baseline[(r["faction"], r["seed"])] = sample, r
    rows = list(records(csv_path))
    require(len(rows) == len(baseline) == (600 if pool == "seven" else 400), "Missing games")
    paired = {}
    for row in rows:
        key = row["faction"], row["seed"]
        sample, old = baseline.pop(key)
        require(row["sample"] == sample and row["pool"] == pool, key)
        for col in ("last", "clear", "strategy", "boss", "hp"):
            require(row["old_" + col] == old[col], (key, col))
        require(all(row[k] in ("0", "1") for k in ("clear", "kill14", "kill15")), key)
        require(row["alt_clear"] in ("", "0", "1"), key)
        played = int(row["last"]) >= 14
        require(played == bool(row["boss"]) == bool(row["route"]), key)
        if not played:
            require(not row["kill_sec"] and row["clear"] == row["kill14"] == "0", key)
            require(not row["alt_clear"] and row["kill15"] == "0", key)
            continue
        if int(old["last"]) >= 14 and row["boss"] == old["boss"]:
            paired[key] = int(old["lay"]), int(row["lay"])
        killed = bool(row["kill_sec"])
        hp, loss, overtime = (int(row[x]) for x in ("hp", "hp_loss", "ot"))
        duration = float(row["duration"])
        require(int(row["kill14"]) == int(killed), key)
        require(int(row["clear"]) == int(killed and hp > loss), key)
        require(hp > 0 and 0 <= overtime <= loss and loss >= overtime + int(row["leaks"]), key)
        require(overtime == max(0, math.floor(duration - 120 + 1e-9)), key)
        require(0 <= float(row["fraction14"]) <= 1, key)
        if killed:
            require(float(row["kill_sec"]) == duration and float(row["fraction14"]) == 1., key)
        else:
            require(loss >= hp, key)
        if row["route"] == "fixed":
            require(0 <= int(row["in_range"]) <= int(row["hitters"]), key)
            require(row["missed_facing"] == "0", ("non-maximal facing", key))
            if row["alt_clear"] != "":
                require(0 <= int(row["alt_reach"]) <= int(row["hitters"]), key)
                require(0 <= float(row["alt_damage"]) <= 1., key)
                if row["alt_clear"] == "1":
                    require(float(row["alt_damage"]) == 1., key)
        else:
            require(row["route"] == "patrol" and not row["alt_clear"], key)
    require(not baseline, "Missing baseline games")
    require(set(report["factions"]) == {"victoria", "siracusa"}, "Missing faction")
    for slug, stats in report["factions"].items():
        group = [r for r in rows if r["faction"] == slug]
        require(all(stats[k] == v for k, v in rates(group).items()), slug)
        require(stats["by_sample"] == {
            key: rates([r for r in group if r["sample"] == key]) for key in {r["sample"] for r in group}
        }, slug)
        by_route = {}
        for route in ("fixed", "patrol"):
            cases = [r for r in group if r["route"] == route]
            if cases:
                by_route[route] = dict(n=len(cases), wins=sum(int(r["clear"]) for r in cases))
        require(stats["by_route_new"] == by_route, slug)
        fixed = [r for r in group if r["alt_clear"] != ""]
        alt = stats["placement_control"]
        require(len(fixed) == alt["n"], slug)
        require(sum(int(r["alt_clear"]) for r in fixed) == alt["alternative_wins"], slug)
        require(sum(int(r["clear"]) for r in fixed) == alt["chosen_wins"], slug)
        require(sum(r["alt_clear"] > r["clear"] for r in fixed) == alt["alternative_only"], slug)
        require(sum(r["alt_clear"] < r["clear"] for r in fixed) == alt["chosen_only"], slug)
        require(alt["missed_facing"] == 0, slug)
        for label, col in (("chosen_reach", "in_range"), ("alternative_reach", "alt_reach")):
            require(round(sum(int(r[col]) for r in fixed) / len(fixed), 3) == alt[label], slug)
        same = [v for (faction, _), v in paired.items() if faction == slug]
        median_layers = [median(values) for values in zip(*same)]
        alternative = sum(int(r["alt_clear"] if r["alt_clear"] != "" else r["clear"]) for r in group)
        print(pool, slug, rates(group))
        print("  Same R14 boss:", len(same), "median layers before/after:", median_layers)
        print("  Fixed placements:", len(fixed), "wins before/after:", alt["chosen_wins"],
              alt["alternative_wins"], "all runs using that alternative:", alternative,
              "R15 kills with original placements:", sum(int(r["kill15"]) for r in group))
    changed = [file for file, sha in report["code"].items() if digest(RL / file) != sha]
    if changed:
        print("Snapshot OK. Current simulator has since changed:", ", ".join(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE)
    parser.add_argument("--pool", choices=("seven", "all"), default="seven")
    args = parser.parse_args()
    check(args.dir, args.pool)
