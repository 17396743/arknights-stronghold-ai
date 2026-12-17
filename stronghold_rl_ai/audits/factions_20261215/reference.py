"""Extract reproducible numerical facts from the pinned CN client data mirror."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RL = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "regulation_20261215"), str(RL)]
from audit import REF, SOLO, read_pinned
import env

SKILL_HASH = "7703a230943cace0494f7afcca33cb80cf2b33dd06da4ce1f217489f8c90a092"
BONDS = ("victoria", "siracusa")


def parts(bb):
    return {x["key"]: x["valueStr"] if x.get("valueStr") is not None else x["value"]
            for x in bb}


def extract(cache, download):
    previous = HERE.parent / "regulation_20261215"
    hashes = json.loads((previous / "sha256.json").read_text("utf8"))
    hashes.update(json.loads((previous / "wave-sha256.json").read_text("utf8"))["current"])
    hashes["excel/skill_table.json"] = SKILL_HASH
    used = {}

    def read(rel):
        used[rel] = hashes[rel]
        return read_pinned(cache, download, rel, hashes[rel])

    act = read("excel/activity_table.json")
    ch = read("excel/character_table.json")
    skills = read("excel/skill_table.json")
    db = {x["Key"]: x["Value"] for x in read("levels/enemydata/enemy_database.json")["enemies"]}
    v = act["activity"]["AUTOCHESS"]["act3autochess"]["V3_1_1"]
    g = act["autoChessData"]
    e = env.StrongholdRLEnv(seed=7, difficulty_mode=SOLO, enable_v8_obs=True)
    e.reset(seed=7)

    def buffs(key):
        return [dict(action=row["key"], **parts(row["blackboard"]))
                for row in v["effectBuffInfoDataDict"][key]]

    bonds, strategies = {}, {}
    for slug in BONDS:
        key = slug + "Ship"
        bond = v["bondInfoDict"][key]
        sid = "band_" + slug
        strategy = v["bandDataListDict"][sid]
        eid = bond["effectId"]
        bonds[slug] = dict(threshold=bond["activeCount"], base=buffs(eid), alternate=buffs(eid+"_2"))
        strategies[slug] = dict(hp=strategy["totalHp"], effects=buffs(strategy["effectId"]))
    garrisons = {}
    operators = {}
    prof = json.loads((RL/"data/operator_profiles.json").read_text("utf8"))["operators"]
    for item in v["charShopChessDatas"].values():
        a, b = (v["charChessDataDict"][item[k]] for k in ("chessId", "goldenChessId"))
        if (item["chessType"] == "DIY" or item["isHidden"]
                or not any(s + "Ship" in a["bondIds"] for s in BONDS)):
            continue
        char = ch[item["charId"]]
        name = char["name"]
        for gid in a["garrisonIds"] + b["garrisonIds"]:
            effect = v["garrisonDataDict"][gid]
            garrisons[gid] = dict(name=name, action=effect["effectType"],
                                  phase=effect["eventType"], **parts(effect["blackboard"]))
        idx = item["defaultSkillIndex"]
        sid = char["skills"][idx]["skillId"]
        levels = skills[sid]["levels"]
        skill = []
        for form in (a, b):
            rank = form["status"]["skillLevel"]
            level = levels[rank-1]
            skill.append(dict(rank=rank, sp=level["spData"]["spCost"], initial=level["spData"]["initSp"],
                              duration=level["duration"], params=parts(level["blackboard"])))
        op = e.catalog.operators[name]
        operators[name] = dict(id=item["charId"], tier=item["chessLevel"], slots=a["equipSlotNum"],
                               default_id=sid, default_name=levels[3]["name"], default_index=idx,
                               profile_index=prof[name]["skillIndex"], skills=skill,
                               client_status=[s["status"] for s in (a, b)],
                               profile_atk=[prof[name][k]["atk"] for k in ("normalStats", "eliteStats")],
                               sim_atk=[round(op.n_atk, 4), round(op.e_atk, 4)])
    for gid in ["garrison_145_a"]:
        obj = v["garrisonDataDict"][gid]
        garrisons[gid] = dict(action=obj["effectType"], phase=obj["eventType"], **parts(obj["blackboard"]))
    equipment, no_upgrade = {}, []
    for it in v["trapShopChessDatas"].values():
        name = ch[it["trapId"]]["name"]
        local = e.catalog.equipments[name]
        plain = v["trapChessDataDict"][it["itemId"]]
        if not plain["upgradeChessId"] and name not in env.NON_ELITE_EQUIPS:
            no_upgrade.append(name)
        if "维式重锤" not in name and name != "叙拉古正装":
            continue
        keys = [it["itemId"]] + ([it["goldenItemId"]] if it["goldenItemId"] else [])
        equipment[name] = dict(sim_atk=[local.n_atk, local.e_atk], sim_aspd=[local.n_aspd, local.e_aspd],
                               effects=[buffs(v["trapChessDataDict"][k]["effectId"]) for k in keys],
                               client_hidden=it["hideInShop"], local_excluded=local.shop_excluded)
    bosses = {}
    for stage in v["battleDataDict"][SOLO]["14"]:
        key = g["bossInfoDict"][stage["bossId"]]["enemyId"]
        level = read("levels/" + stage["levelId"].lower() + ".json")
        ref, = (x for x in level["enemyDbRefs"] if x["id"] == key)
        assert ref["useDb"]
        records = [x["enemyData"] for x in db[key] if x["level"] <= ref["level"]]
        records.append(ref["overwrittenData"] or {})
        attrs = {k: value["m_value"] for row in records for k, value in (row.get("attributes") or {}).items()
                 if value["m_defined"]}
        boss = e.catalog.waves._build_enemy(key, 14, True)
        hp = v["bossInfoDict"][stage["bossId"]]["bloodDataDict"][SOLO]
        assert boss.is_boss and abs(boss.hp - hp) < 1
        bosses[key] = dict(name=boss.name, stage=stage["levelId"], level=ref["level"], hp=hp,
                           max_time=level["options"]["maxPlayTime"],
                           immune=[k[:-6] for k, value in attrs.items() if k.endswith("Immune") and value])
    limits = [read("levels/" + v["battleDataDict"][SOLO][str(r)][0]["levelId"].lower() + ".json")
              ["options"]["maxPlayTime"] for r in range(1, 14)]
    return dict(commit=REF, version="act3autochess.V3_1_1", mode=SOLO, source_sha256=used, limits=limits,
                bonds=bonds, strategies=strategies, operators=operators, garrisons=garrisons,
                owned_buffs={x["effectId"]: buffs(x["effectId"]) for x in g["cultivateEffectList"]},
                equipment=equipment, no_upgrade=sorted(no_upgrade), bosses=bosses,
                immunity_counts=dict(Counter(s for b in bosses.values() for s in b["immune"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir())/("regulation-" + REF[:8]))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    d = extract(args.cache, args.download)
    print(len(d["operators"]), len(d["bosses"]), d["immunity_counts"], d["no_upgrade"])
    args.out.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
