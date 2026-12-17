"""Join paired trials by seed, cross-check independent runs, and export compact evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
from statistics import mean

from evaluate import CONFIG, LIMITS, POOLS, RL, digest, env, model_path, settings, summarize
from replay import parts, replay_match
from variants import COMMON, SIR, VIC

HERE = Path(__file__).resolve().parent
SEEDS = list(range(90000, 90100)) + list(range(202600, 202700))
TARGETS = ("victoria", "siracusa")


def load(path):
    return json.loads(path.read_bytes())


def avg(xs):
    xs = list(xs)
    return round(mean(xs), 4) if xs else None


def paired(before, after):
    """Report switches in both directions. Never add deltas across interventions."""
    assert len(before) == len(after)
    lost = sum(a and not b for a, b in zip(before, after))
    gained = sum(not a and b for a, b in zip(before, after))
    assert sum(before) - lost + gained == sum(after)
    return dict(n=len(before), before=sum(before), after=sum(after), lost=lost, gained=gained,
                pp=round(100 * (gained-lost) / len(before), 3) if before else None)


def wilson(won, n):
    z = 1.959963984540054
    p, k = won / n, z ** 2 / n
    a = (p + k / 2) / (1 + k)
    d = z * math.sqrt((p * (1 - p) + k / 4) / n) / (1 + k)
    return [round(100*v, 2) for v in (a-d, a+d)]


def baseline_stats(rows):
    by_strategy = {}
    for k in sorted({r["strategy"] for r in rows}):
        sub = [r for r in rows if r["strategy"] == k]
        by_strategy[k] = dict(n=len(sub), clear=sum(r["clear"] for r in sub),
                              reached=sum(r["final"] >= 14 for r in sub))
    waves = [r["waves"][13] for r in rows if r["final"] >= 14]
    items = Counter(x[1].rstrip("*") for w in waves for x in w["items"])
    people = Counter(n for w in waves for n in {u.rstrip("*") for u in w["roster"]})
    summary = summarize(rows)
    return {**summary, "strategies": by_strategy,
            "wilson_pct": wilson(summary["clear"], len(rows)),
            "clear_by_100": [sum(r["clear"] for r in rows[i:i+100]) for i in (0, 100)],
            "six_on_14": sum(w["n"] >= 6 for w in waves),
            "mean_on_14": {k: avg(w[k] for w in waves)
                           for k in ("hp", "lay", "level", "n", "elites", "mult", "equip", "gold",
                                     "true", "hammer", "duration", "hp_loss")},
            "roster_on_14": dict(people.most_common()),
            "gear_on_14": dict(items.most_common(14)),
            "late_wave_wins": sum(r["clear"] and r["waves"][13]["duration"] > 120 for r in rows),
            "unspawned_matches": sum(any(w.get("unspawned", 0) for w in r["waves"][:13]) for r in rows),
            "unspawned_units": sum(w.get("unspawned", 0) for r in rows for w in r["waves"][:13])}


def read_run(root, slug, pool, mode, run_csv):
    src = root / (slug + "-" + pool + "-" + mode)
    header = load(src.with_suffix(".json"))
    rows = load(src.with_suffix(".detail.json"))
    assert header["config"] == settings(slug, pool)
    assert header["batch"] == 10 and header["hashseed"] == "0"
    assert header["mode"] == mode and header["pool"] == pool
    assert header["model_sha256"] == digest(model_path(slug))
    for file, sha in header["code"].items():
        assert sha == digest(RL/file)
    assert [r["seed"] for r in rows] == SEEDS
    assert header["summary"] == summarize(rows)
    for r in rows:
        assert r["final"] == len(r["waves"])
        reached = r["final"] >= 14
        b = r["waves"][13] if reached else {}
        assert r["clear"] == bool(reached and r["r14"] and b["hp"] > b["hp_loss"])
        if run_csv is not None:
            run_csv.append(dict(faction=slug, pool=pool, mode=mode, seed=r["seed"], strategy=r["strategy"],
                                last=r["final"], clear=int(r["clear"]), kill14=int(r["r14"]), kill15=int(r["r15"]),
                                six_end=int(r["focus"] >= 2), fraction14=r["dmg"],
                                **{k: b.get(k, "") for k in ("boss", "hp", "hp_loss", "n", "lay", "equip",
                                                             "gold", "hammer", "duration", "true")},
                                unspawned=sum(w.get("unspawned", 0) for w in r["waves"][:13]),
                                roster14="|".join(b.get("roster", []))))
    return header, rows


def compare_runs(base, variant):
    assert [r["seed"] for r in base] == [r["seed"] for r in variant]
    both = [(a["waves"][13], b["waves"][13]) for a, b in zip(base, variant)
            if min(a["final"], b["final"]) >= 14]
    return dict(survive14=paired([a["clear"] for a in base], [b["clear"] for b in variant]),
                reached14=paired([a["final"] >= 14 for a in base], [b["final"] >= 14 for b in variant]),
                both_reached=len(both),
                same_boss_if_both=sum(a["boss"] == b["boss"] for a, b in both),
                different_strategy=sum(a["strategy"] != b["strategy"] for a, b in zip(base, variant)),
                layers_if_both=[avg(a["lay"] for a, _ in both), avg(b["lay"] for _, b in both)],
                hp_if_both=[avg(a["hp"] for a, _ in both), avg(b["hp"] for _, b in both)],
                layers_reduced_if_both=sum(a["lay"] > b["lay"] for a, b in both),
                layers_increased_if_both=sum(a["lay"] < b["lay"] for a, b in both))


def clock_test(slug, mode, batch):
    out = []
    for trial in batch:
        result = replay_match(slug, "seven", trial, mode)
        if result["outcomes"]:
            b = result["outcomes"]["base"]
            w = trial["waves"][13]
            assert (result["hp"], b["loss"], b["duration"], b["kill"]) == (
                w["hp"], w["hp_loss"], w["duration"], trial["r14"])
        else:
            b = dict(kill_at=None, overtime=False, overtime_ceil=False)
        out.append(dict(seed=trial["seed"], kill_at=b["kill_at"],
                        with_ot=int(b["overtime"]), with_ot_ceil=int(b["overtime_ceil"])))
    return out


def alternate_clock(root, slug, mode, variant, workers=1):
    """Use each full intervention's own policy actions, never add two separate win-rate deltas."""
    assert mode in ("time", "own", "front")
    name = f"{slug}-seven-{mode}"
    key = {p.name:digest(p) for p in [
        root/(name+".detail.json"), RL/"env.py", RL/"combat_sim.py",
        HERE/"variants.py", HERE/"replay.py", HERE/"evaluate.py", HERE/"reference.json"]}
    dest = root/(name+".clock.json")
    report = load(dest) if dest.exists() else {}
    if report.get("key") != key:
        matches = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(clock_test, slug, mode, variant[i:i+10]) for i in range(0,len(variant),10)]
            for i, future in enumerate(futures):
                matches.extend(future.result())
                if (i+1)%5 == 0:
                    print(name, "verified clock", len(matches), flush=True)
        report = dict(key=key, rows=matches)
        dest.write_text(json.dumps(report, ensure_ascii=False), "utf8")
    assert [r["seed"] for r in report["rows"]] == [r["seed"] for r in variant]
    return report["rows"]


def replays_for(slug, root, replay_dir, run, csv_rows, trace_lines, ordinary=None):
    records = {}
    for name, samples in parts(root / "traces", slug, "seven"):
        trace_lines.append(json.dumps(dict(faction=slug, pool="seven", rows=samples), separators=(",", ":")))
        replayed = load(replay_dir / name)
        assert len(samples) == len(replayed) == 10
        for raw, r in zip(samples, replayed):
            seed = r["seed"]
            assert seed == raw["seed"] and seed not in records
            assert raw["clear"] == r["outcomes"].get("base", {}).get("clear", False)
            records[seed] = r
    assert sorted(records) == SEEDS
    rows = [records[seed] for seed in SEEDS]
    labels = ["base"] + [k for k in COMMON if k != "identical"] + list(VIC if slug == "victoria" else SIR)
    for r, trial in zip(rows, run):
        assert r["strategy"] == trial["strategy"] and r["seed"] == trial["seed"]
        assert bool(r["outcomes"]) == (trial["final"] >= 14)
        if ordinary is not None:
            tested = {w[0]:w[1:] for w in r["overtime"]}
            for w, limit in zip(trial["waves"][:13], LIMITS):
                rnd=w["rnd"]
                # duration is incremented after each tick. A 45.5-second return
                # may mean the last action ran exactly at 45.0, within the limit.
                last_tick = max(0.,w["duration"]-.5)
                lost=env.cap_round_hp_damage(rnd,w["hp_loss"],is_boss_round=False)
                assert (rnd in tested)==(w["duration"]>limit)
                original, cutoff, future, adjusted = tested.get(rnd,(lost,lost,0,lost))
                assert original==lost
                if last_tick<=limit:
                    assert original==cutoff==adjusted and not future
                ordinary.append(dict(faction=slug,seed=r["seed"],round=rnd,limit=limit,
                                     last_tick=last_tick,base_loss=original,capped_loss=cutoff,
                                     unspawned=future,excluding_future=adjusted))
        if r["outcomes"]:
            assert set(r["outcomes"]) == set(labels)
            b, w = r["outcomes"]["base"], trial["waves"][13]
            assert (b["duration"], b["loss"], b["clear"], b["kill"]) == (
                w["duration"], w["hp_loss"], trial["clear"], trial["r14"])
            # env._info uses 4 digits, the replay output uses 5. The original
            # 4-digit value is separately required to match exactly in replay.py.
            assert abs(b["dmg"] - trial["dmg"]) <= .000055001
            assert (r["boss"], r["hp"], r["stage"]) == (w["boss"], w["hp"], w["n"])
        else:
            b = {}
        for k in labels:
            x = r["outcomes"].get(k, {})
            csv_rows.append(dict(faction=slug, seed=r["seed"], strategy=r["strategy"],
                                 reached=int(bool(b)), boss=r.get("boss", ""), hp=r.get("hp", ""),
                                 variant=k, clear=int(x.get("clear", False)), with_ot=int(x.get("overtime", False)),
                                 ot_ceil=int(x.get("overtime_ceil", False)), kill=int(x.get("kill", False)),
                                 **{j:x.get(j, "") for j in ("kill_at", "duration", "loss", "dmg", "true", "peak")}))
    return summarize_replays(rows, slug, labels)


def summarize_replays(rows, slug, labels):
    reached = [r for r in rows if r["outcomes"]]
    before = [r["outcomes"].get("base", {}).get("clear", False) for r in rows]
    orig = [r["outcomes"]["base"] for r in reached]

    def contrast(k, field="clear", group=rows):
        return paired([r["outcomes"].get("base", {}).get("clear", False) for r in group],
                      [r["outcomes"].get(k, {}).get(field, False) for r in group])

    effects = {}
    for k in labels:
        pairs = [(r["outcomes"]["base"], r["outcomes"][k]) for r in reached]
        effects[k] = {**contrast(k),
                      "including_ot": contrast(k, "overtime"),
                      "including_ot_ceil": contrast(k, "overtime_ceil")["after"],
                      "changed_battles": sum(a != b for a, b in pairs),
                      "avg_boss_fraction": avg(b["dmg"] for a, b in pairs),
                      "avg_true": avg(b["true"] for a, b in pairs)}
    waves = [(r["seed"], *arr) for r in rows for arr in r["overtime"]]
    claims = [c for r in rows for c in r["claims"]]
    fronts = [(r["seed"], *f) for r in rows for f in r["front"]]
    special = [r for r in reached if r["strategy"] == "band_" + slug and r["stage"] >= 6]
    other = [r for r in reached if r["strategy"] != "band_" + slug and r["stage"] >= 6]
    info = dict(games=len(rows), reached=len(reached), clear=sum(before),
                effects=effects, max_main_hit=max(b["peak"] for b in orig),
                late_kill_wins=sum(b["clear"] and b["kill_at"] > 120 for b in orig),
                late_but_survived=sum(b["overtime"] and b["kill_at"] > 120 for b in orig),
                lost_even_without_leaks=sum(
                    b["clear"] and math.floor(b["kill_at"]-120) >= r["hp"] for r,b in zip(reached,orig)),
                lost_even_with_5s_grace=sum(
                    b["clear"] and math.floor(b["kill_at"]-125) >= r["hp"] - b["loss"] for r,b in zip(reached,orig)),
                exposure_6=dict(special=contrast("base", group=special), ordinary=contrast("base", group=other)),
                ordinary_rounds=dict(screened=len(waves), loss_increased=sum(b > a for _,_,a,b,_,_ in waves),
                    games_affected=len({s for s,_,a,b,_,_ in waves if b > a}),
                    rounds_with_unspawned=sum(n > 0 for _,_,_,_,n,_ in waves),
                    total_added=sum(b-a for _,_,a,b,_,_ in waves),
                    added_excluding_unspawned=sum(c-a for _,_,a,_,_,c in waves),
                    by_round=dict(Counter(r for _,r,a,b,_,_ in waves if b > a))),
                bosses={k:contrast("base", "overtime", [r for r in reached if r["boss"] == k])
                        for k in sorted({r["boss"] for r in reached})})
    if slug == "siracusa":
        credits = [(r["seed"], *c) for r in rows for c in r["credits"]]
        info["awards"] = {name:dict(
            active_rounds=sum(c[2] == name for c in credits),
            affected_games=len({c[0] for c in credits if c[2] == name and c[-2] != c[-1]}),
            witness_layers=sum(c[-2] for c in credits if c[2] == name),
            own_layers=sum(c[-1] for c in credits if c[2] == name),
            changed_rounds=sum(c[2] == name and c[-2] != c[-1] for c in credits))
            for name in ("伺夜", "荒芜拉普兰德")}
        info["claims"] = dict(matches=sum(bool(r["claims"]) for r in rows), unit_rounds=len(claims),
                              witness_over_own=sum(a>b for _,_,_,a,b in claims),
                              own_over_witness=sum(a<b for _,_,_,a,b in claims),
                              by_name=dict(Counter(k for _,k,_,_,_ in claims)))
        info["fox"] = dict(with_targets=len(fronts),
                           not_in_front=sum(Counter(a)!=Counter(b) for _,_,a,b in fronts),
                           matches=len({s for s,_,a,b in fronts if Counter(a)!=Counter(b)}))
        info["band"] = dict(variant=contrast("types", group=special),
                            base_true=avg(r["outcomes"]["base"]["true"] for r in special),
                            distinct_true=avg(r["outcomes"]["types"]["true"] for r in special))
        info["ordinary"] = dict(fear=contrast("fear", group=other), prd=contrast("prd", group=other),
                                base_true=avg(r["outcomes"]["base"]["true"] for r in other),
                                prd_true=avg(r["outcomes"]["prd"]["true"] for r in other))
    return info


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_secondary(dest, out, csv_runs, csv_replays):
    """These two controls are generated separately so their assumptions stay visible."""
    base = {(r["faction"],r["seed"]):r for r in csv_runs if r["mode"]=="base" and r["pool"]=="seven"}
    with (dest/"strength.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(base) == len({(r["faction"],r["seed"]) for r in rows})
    for r in rows:
        a = base[r["faction"],int(r["seed"])]
        assert (a["clear"], a["boss"], a["strategy"]) == (int(r["base"]), r["boss"], r["strategy"])
    for slug in TARGETS:
        known = [r for r in rows if r["faction"]==slug]
        out["factions"][slug]["strength"] = {
            k:paired([bool(int(r["base"])) for r in known], [bool(int(r[k])) for r in known])
            for k in ("flat_growth","no_equipment_atk_or_six")}
    with (dest/"status.csv").open(encoding="utf-8-sig", newline="") as f:
        tests = list(csv.DictReader(f))
    active = {s for (fac,s),r in base.items() if fac=="siracusa" and (r["n"] or 0)>=6
              and r["strategy"]=="band_siracusa"}
    by_seed = {r["seed"]:r for r in csv_replays if r["faction"]=="siracusa" and r["variant"]=="types"}
    assert len(tests)==len(active)*8
    streams = []
    for i in range(8):
        trial = [r for r in tests if int(r["stream"])==i]
        assert {int(r["seed"]) for r in trial} == active
        for r in trial:
            assert base["siracusa",int(r["seed"])]["clear"] == int(r["base"])
            if i==0:
                z = by_seed[int(r["seed"])]
                assert (int(r["clear"]),float(r["true"])) == (z["clear"],z["true"])
        streams.append(dict(stream=i, n=len(trial), base=sum(int(r["base"]) for r in trial),
                            clear=sum(int(r["clear"]) for r in trial), mean_true=avg(float(r["true"]) for r in trial)))
    out["factions"]["siracusa"]["status_streams"] = streams


def verify_others(dest, out, csv_runs, csv_replays):
    games = {(r["faction"],r["mode"],r["seed"]):r for r in csv_runs if r["pool"] == "seven"}
    reps = {(r["seed"],r["variant"]):r for r in csv_replays if r["faction"] == "siracusa"}
    with (dest/"cutoff.csv").open(encoding="utf-8-sig", newline="") as f:
        cut = list(csv.DictReader(f))
    assert len(cut) == 400
    for slug in TARGETS:
        part = sorted([x for x in cut if x["faction"] == slug], key=lambda r:int(r["seed"]))
        assert [int(r["seed"]) for r in part] == SEEDS
        for r in part:
            seed = int(r["seed"])
            a,t = games[slug,"base",seed], games[slug,"time",seed]
            assert (a["clear"],t["clear"],t["with_ot"],t["strategy"],t["unspawned"]) == (
                int(r["base"]),int(r["time"]),int(r["time_ot"]),r["strategy"],int(r["unspawned"]))
            if not t["unspawned"]:
                assert (t["last"],t["clear"],t["with_ot"]) == (
                    int(r["new_last"]),int(r["new_clear"]),int(r["new_with_ot"]))
        old = [bool(int(r["base"])) for r in part]
        out["factions"][slug]["cutoff"] = {
            "rerun": sum(int(r["unspawned"])>0 for r in part),
            "reached": sum(int(r["new_last"])>=14 for r in part),
            "vs_base": paired(old, [bool(int(r["new_clear"])) for r in part]),
            "including_ot": paired(old,[bool(int(r["new_with_ot"])) for r in part]),
            "vs_time": paired([bool(int(r["time"])) for r in part],[bool(int(r["new_clear"])) for r in part])}
    with (dest/"combined.csv").open(encoding="utf-8-sig", newline="") as f:
        extra = list(csv.DictReader(f))
    assert len(extra)==600
    for slug,mode in (("victoria","base"),("siracusa","base"),("siracusa","own")):
        part = [r for r in extra if r["faction"]==slug and r["mode"]==mode]
        assert [int(r["seed"]) for r in part]==SEEDS
        for r in part:
            seed = int(r["seed"])
            a = games[slug,mode,seed]
            assert r["pool"]=="seven" and (a["strategy"],a["boss"],a["clear"],a["with_ot"]) == (
                r["strategy"],r["boss"],int(r["clear"]),int(r["with_ot"]))
            if slug=="siracusa" and mode=="base":
                # For each of these teams, only one of the two branches can run.
                b = reps[seed,"types" if a["strategy"]=="band_siracusa" else "fear"]
                assert (b["clear"],b["with_ot"]) == (int(r["joint"]),int(r["joint_ot"]))
        baseline = [bool(games[slug,"base",s]["clear"]) for s in SEEDS]
        out["factions"][slug].setdefault("combined",{})[mode] = {
            k:paired(baseline,[bool(int(r[k])) for r in part]) for k in ("clear","with_ot","joint","joint_ot")}


def check_holdout(dest,out):
    with (dest/"holdout.csv").open(encoding="utf-8-sig",newline="") as f:
        more = list(csv.DictReader(f))
    assert len(more)==300
    ids=[int(r["seed"]) for r in more[:100]]
    assert len(set(ids))==100 and not set(SEEDS).intersection(ids)
    for slug in TARGETS:
        item={}
        original=[r for r in more if r["faction"]==slug and r["mode"]=="base"]
        before=[bool(int(r["clear"])) for r in original]
        for mode in (("base","own") if slug=="siracusa" else ("base",)):
            part=[r for r in more if r["faction"]==slug and r["mode"]==mode]
            assert [int(r["seed"]) for r in part]==ids and all(r["pool"]=="seven" for r in part)
            assert [r["strategy"] for r in part]==[r["strategy"] for r in original]
            for r in part:
                for stamp,loss,status,ot in (("kill_at","loss","clear","with_ot"),
                                             ("joint_at","joint_loss","joint","joint_ot")):
                    if not r[stamp]:
                        assert int(r[status])==int(r[ot])==0
                        continue
                    left=int(r["hp"])-int(r[loss])
                    assert (left>0)==bool(int(r[status]))
                    assert (left>math.floor(max(0.,float(r[stamp])-120)))==bool(int(r[ot]))
            item[mode]={k:paired(before,[bool(int(r[k])) for r in part])
                        for k in ("clear","with_ot","joint","joint_ot")}
        out["factions"][slug]["holdout"]=item


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--replays", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    root, dest = args.root, args.output
    dest.mkdir(exist_ok=True, parents=True)
    csv_runs, csv_replays, trace_lines, credits, ordinary = [], [], [], [], []
    out = dict(config=CONFIG, pools=POOLS, reference_sha256=digest(HERE/"reference.json"), models={},
               code={f:digest(RL/f) for f in ("env.py", "combat_sim.py")}, factions={})
    for slug in TARGETS:
        metadata, base = read_run(root, slug, "seven", "base", csv_runs)
        out["versions"] = {k:metadata[k] for k in ("python", "ort", "numpy", "hashseed", "batch")}
        out["models"][metadata["model"]] = metadata["model_sha256"]
        _, capture = read_run(root/"traces", slug, "seven", "capture", None)
        assert all({k:v for k,v in row.items() if k != "actions"} ==
                   {k:v for k,v in repeat.items() if k != "actions"} for row, repeat in zip(base, capture))
        stats = dict(seven=baseline_stats(base), matched_repeats=len(capture))
        for mode in ("all", "time") + (("own","front") if slug == "siracusa" else ()):
            pool, name = ("all", "base") if mode == "all" else ("seven", mode)
            _, variant = read_run(root, slug, pool, name, csv_runs)
            stats[mode] = {**baseline_stats(variant), "vs_seven":compare_runs(base, variant)}
            if mode != "all":
                clocks = alternate_clock(root, slug, mode, variant, args.workers)
                stats[mode]["including_ot"] = paired([a["clear"] for a in base], [bool(x["with_ot"]) for x in clocks])
                stats[mode]["including_ot_ceil"] = sum(x["with_ot_ceil"] for x in clocks)
                for line,clock in zip(csv_runs[-len(variant):],clocks):
                    assert line["seed"] == clock["seed"]
                    line.update(clock)
        stats["replay"] = replays_for(slug, root, args.replays, base, csv_replays, trace_lines,ordinary)
        observed=[r for r in ordinary if r["faction"]==slug]
        stats["replay"]["ordinary_rounds"].update(
            total=len(observed),past_limit=sum(r["last_tick"]>r["limit"] for r in observed))
        out["factions"][slug] = stats
    clock_by_seed = {(w["faction"], w["seed"]):w for w in csv_replays if w["variant"] == "base"}
    for line in csv_runs:
        if line["pool"] == "all":
            line.update(kill_at="", with_ot="", with_ot_ceil="")
        elif line["mode"] == "base":
            w = clock_by_seed[line["faction"],line["seed"]]
            line.update(kill_at=w["kill_at"], with_ot=w["with_ot"], with_ot_ceil=w["ot_ceil"])
    for p in sorted(args.replays.glob("siracusa-seven-[0-9]*.json")):
        for r in load(p):
            for rnd, unit, elite, witness, own, old, new in r["credits"]:
                credits.append(dict(seed=r["seed"], round=rnd, operator=unit, elite=elite,
                                    witness=witness, direct=own, granted=old, direct_only=new))
    credits.sort(key=lambda x:(x["seed"], x["round"]))
    save_csv(dest/"credits.csv", credits)
    save_csv(dest/"ordinary.csv", ordinary)
    save_csv(dest/"games.csv", csv_runs)
    save_csv(dest/"battles.csv", csv_replays)
    (dest/"actions.jsonl").write_text("\n".join(trace_lines)+"\n", encoding="utf8", newline="\n")
    verify_secondary(dest, out, csv_runs, csv_replays)
    verify_others(dest, out, csv_runs, csv_replays)
    check_holdout(dest, out)
    out["local_inputs"] = {p.name:digest(p) for p in sorted((RL/"data").glob("*.json"))}
    out["exports"] = {k:digest(dest/k) for k in ("games.csv", "battles.csv", "actions.jsonl", "credits.csv",
                                               "strength.csv", "status.csv","cutoff.csv","combined.csv","holdout.csv",
                                               "ordinary.csv")}
    out["scripts"] = {p.name:digest(p) for p in sorted(HERE.glob("*.py"))}
    (dest/"results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    for key, obj in out["factions"].items():
        print(key, {k:v["clear"] for k,v in obj.items() if isinstance(v, dict) and "clear" in v})


if __name__ == "__main__":
    main()
