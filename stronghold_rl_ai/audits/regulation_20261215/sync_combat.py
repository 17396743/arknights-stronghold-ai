"""Refresh regulation combat data from the pinned V3_1_1 client tables.

Run with --cache DIR [--download] [--write]. Without --write this is an offline
consistency check. No game installation, account or network is used by default.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit import HERE, MULTI, RL, SOLO, read_pinned
from wave_versions import Tables
from combat_sim import WaveCatalog, load_maps, round_time_limit, simulate_wave_combat


# These are parts of a leader skill/encounter, not lane attackers. Do not turn
# them into ordinary walking enemies (or count them as player leaks).
LEADER_PARTS = {
    "enemy_9014_acstma", "enemy_9015_acstmb", "enemy_9018_actrpa",
    "enemy_9019_actrpb", "enemy_9020_actrpc", "enemy_9022_acdumm",
}


def sync_packs(raw, tables):
    """Retain the preview's per-type weighting and nearest-even count estimator."""
    rounds = raw["rounds"]
    for rnd in range(1, 14):
        original = {g["key"]: g for g in rounds[str(rnd)]}
        eligible = {k: v for k, v in tables.packs.items()
                    if v["randomWeight"] > 0 and v["isInFirstHalf"] == (rnd <= 7)}
        totals = Counter()
        for pack in eligible.values():
            totals[pack["type"]] += pack["randomWeight"]
        groups = []
        # Keep the ordering of existing groups and simultaneous spawns stable.
        for key in dict.fromkeys([*original, *eligible]):
            if key not in eligible:
                continue
            pack = eligible[key]
            kind, weight = pack["type"], pack["randomWeight"]
            actions = tables.actions(rnd, key)
            order = [(a.get("slot", "-"), a["gate"], a["pre"], a["interval"])
                     for a in original.get(key, {}).get("acts", [])]
            if set(order) != set(actions) or len(order) != len(actions):
                order = sorted(actions, key=lambda x: (x[2], x[1]))
            acts = []
            for slot, gate, pre, interval in order:
                enemy, count = actions[slot, gate, pre, interval]
                if enemy not in raw["enemies"]:
                    raise ValueError(f"Missing R{rnd} pack member {enemy}")
                action = dict(gate=gate, enemy=enemy, count=count)
                if slot != "-":
                    action["slot"] = slot
                acts.append(dict(action, pre=pre, interval=interval))
            groups.append(dict(key=key, name=raw["enemies"][key]["name"], type=kind,
                               weight=weight, prob=round(weight / totals[kind], 6),
                               flying=kind == "FLY", acts=acts))
        rounds[str(rnd)] = groups


def fixed_actions(tables, level, leader):
    wave, = level["waves"]
    fragment, = wave["fragments"]
    if wave["preDelay"] or fragment["preDelay"]:
        raise ValueError("Check endgame spawn offsets")
    placeholders = {*tables.slots, tables.constants["templateEnemyToken"],
                    tables.constants["templateEnemyTokenFly"]}
    actions = []
    for act in fragment["actions"]:
        key = act["key"]
        if act["actionType"] != "SPAWN" or key in placeholders or key in LEADER_PARTS:
            continue
        row = level["routes"][act["routeIndex"]]["startPosition"]["row"]
        if key != leader and row not in (1, 4):
            raise ValueError(f"Check follower route for {key}")
        action = dict(gate="upper" if row == 4 else "lower", enemy=key,
                      count=act["count"], pre=act["preDelay"], interval=act["interval"])
        ref, = (e for e in level["enemyDbRefs"] if e["id"] == key)
        hp = ((ref["overwrittenData"] or {}).get("attributes") or {}).get("maxHp")
        if key != leader and hp and hp["m_defined"]:
            action["baseHp"] = hp["m_value"]
        actions.append(action)
    return actions


def sync_enemies(raw, tables, handbook):
    for key in ("enemy_1401_pogpro_2", "enemy_1111_ucommd_2"):
        base = tables.db[key][0]["enemyData"]
        if tables.attributes[key]["level"] != 0 or handbook[key]["damageType"] != ["PHYSIC"]:
            raise ValueError(f"Check new enemy {key}")
        attr = {k: val["m_value"] for k, val in base["attributes"].items() if val["m_defined"]}
        raw["enemies"][key] = {
            "name": base["name"]["m_value"], "hp": attr["maxHp"], "atk": attr["atk"],
            "def": attr["def"], "res": attr["magicResistance"], "speed": attr["moveSpeed"],
            "interval": attr["baseAttackTime"], "range": max(0, base["rangeRadius"]["m_value"]),
            "flying": tables.attributes[key]["isFlyEnemy"], "arts": False,
            "rank": base["levelType"]["m_value"], "lifePoints": base["lifePointReduce"]["m_value"],
            "weight": attr["massLevel"],
        }
    for key, enemy in raw["enemies"].items():
        # Mixed-damage tags include secondary skills, terrain conversions and
        # DoTs. Only the normal attack is represented by the 'arts' field.
        kinds = handbook[key]["damageType"]
        if kinds in (["PHYSIC"], ["MAGIC"], ["NO_DAMAGE"]):
            enemy["arts"] = kinds == ["MAGIC"]
        elif kinds == ["PHYSIC", "MAGIC"]:
            if key.startswith("enemy_9013_acstmk"):
                enemy["arts"] = True
            elif key.startswith(("enemy_1270_", "enemy_1422_", "enemy_1425_", "enemy_1431_", "enemy_9033_")):
                enemy["arts"] = False
        else:
            raise ValueError(f"Check damage types for {key}: {kinds}")
        if kinds == ["NO_DAMAGE"]:
            enemy["noAttack"] = True
        else:
            enemy.pop("noAttack", None)


def combat_stats(tables, key, level, override):
    parts = [entry["enemyData"] for entry in tables.db[key] if entry["level"] <= level]
    parts.append(override or {})
    attrs = {name: val["m_value"] for part in parts
             for name, val in (part.get("attributes") or {}).items() if val["m_defined"]}
    # Do not interpret an undefined zero as 1 ASPD. Store baseAttackTime
    # separately from the actual zero ASPD of the two special leader types.
    return dict(hp=attrs["maxHp"], atk=attrs["atk"], defense=attrs["def"],
                res=attrs["magicResistance"], interval=attrs["baseAttackTime"],
                attackSpeed=attrs.get("attackSpeed", 100.),
                immune=sorted(k[:-6] for k, v in attrs.items() if k.endswith("Immune") and v))


def leader_traits(tables, key, ref):
    """Keep only the parameters used on our side of the board."""
    parts = [x["enemyData"] for x in tables.db[key] if x["level"] <= ref["level"]]
    parts.append(ref["overwrittenData"] or {})
    bb = {v["key"]: v["value"] for part in parts for v in (part.get("talentBlackboard") or ())}
    base = key.removesuffix("_2")
    skills = {s["prefabKey"]: {p["key"]: p["value"] for p in s.get("blackboard") or ()}
              for part in parts for s in part.get("skills") or ()}
    if base == "enemy_9013_acstmk":
        return dict(style="random")
    if base == "enemy_9017_achunt":
        return dict(style="focus", focus_aspd=bb["2.attack_speed"], focus_limit=int(bb["2.max_valid_stack_cnt"]))
    if base == "enemy_9021_acduml":
        return dict(style="chord", hits=3, radius=1.8, dodge=bb["1.prob"])
    if base == "enemy_1521_dslily":
        return dict(style="defense", targets=2)
    if base == "enemy_9032_aclionk":
        return dict(style="armor", def_up=bb["advance.def"], res_up=bb["advance.magic_resistance"])
    if base == "enemy_9033_acdeer":
        return dict(style="columns", targets=int(bb["Madness.attack@max_cnt"]),
                    extra_targets=int(bb["Madness.enemy_smdeer_mad[attack].max_cnt"]) - 1,
                    reduction=bb["Madness.damage_resistance"])
    if base == "enemy_9029_acfnc":
        return dict(style="chain", jumps=int(bb.get("Summon.attack@hit_times", 0)),
                    jump_scale=bb.get("Summon.attack@chain.atk_scale", 1.))
    if base == "enemy_9035_acspider":
        return dict(style="health", targets=int(bb["Passive.attack@max_target"]), dodge=bb["Evade.prob"],
                    dodge_interval=bb["Evade.hp_ratio"], dodge_duration=bb["Evade.duration"])
    if base == "enemy_9037_aceel":
        return dict(style="melee", jumps=int(bb.get("Charge.attack@chain.max_target", 0)),
                    jump_scale=bb.get("Charge.attack@chain.atk_scale", 1.),
                    reduction=skills["ShieldGen"]["damage_resistance"],
                    first_scale=skills["ShieldGen"]["damage_scale"],
                    radius=bb.get("Passive.attack@projectile_range", 0.))
    if base == "enemy_2124_dyjsfg":
        return dict(style="trample", radius=bb["Trample.range_radius"], pulse_iv=bb["Trample.interval"],
                    first_scale=skills["CombatAoe"]["combat_atk_scale"],
                    reduction=bb["Huge.enemy_dyjsfg_high_damage_resistance.damage_resistance"],
                    reduction_still=bb["Huge.enemy_dyjsfg_low_damage_resistance.damage_resistance"],
                    block_extra=int(bb["Overload.block_volume"]), atk_up=bb["Overload.atk"],
                    speed_scale=bb["Overload.move_speed"],
                    status_scale=round(1 + bb["Huge.one_minus_status_resistance"], 6))
    raise ValueError(f"Check leader traits for {key}")


def path_for(level, key):
    action, = (a for wave in level["waves"] for frag in wave["fragments"] for a in frag["actions"]
               if a["actionType"] == "SPAWN" and a["key"] == key)
    route = level["routes"][action["routeIndex"]]
    # Project the left side of the 17 x 6 mirrored field into our 7 x 4 board.
    # The field includes a one-tile border and numbers rows from the bottom.
    def xy(pos):
        return [pos["col"] - 0.5, 4.5 - pos["row"]]

    x, y = xy(route["startPosition"])
    offset = route["spawnOffset"]
    start = [x + offset["x"], y - offset["y"]]
    checks = route["checkpoints"]
    if len(checks) == 1 and checks[0]["type"] == "WAIT_FOR_SECONDS" and checks[0]["time"] >= 999:
        return [start]
    if len(checks) == 2 and all(c["type"] == "PATROL_MOVE" for c in checks):
        return [start, *(xy(c["position"]) for c in checks)]
    raise ValueError(f"Unsupported leader route for {key}")


def refresh(raw, cache, download):
    tables = Tables(cache, download, False)
    pins = json.loads((HERE / "sha256.json").read_text("utf-8"))
    rel = "excel/enemy_handbook_table.json"
    sync_enemies(raw, tables, read_pinned(cache, download, rel, pins[rel])["enemyData"])
    sync_packs(raw, tables)
    leaders = {}
    for mode in (SOLO, MULTI):
        for rnd, stages in tables.version["battleDataDict"][mode].items():
            for stage in stages:
                rel = "levels/" + stage["levelId"].lower() + ".json"
                level = read_pinned(cache, download, rel, pins[rel])
                if level["options"]["maxPlayTime"] != round_time_limit(int(rnd)):
                    raise ValueError(f"Check R{rnd} time limit")
                if int(rnd) < 14:
                    continue
                group, = (g for g in raw["endgame"][rnd] if g["id"] == stage["bossId"])
                key = group["bossKey"]
                actions = fixed_actions(tables, level, key)
                group["singleActions" if mode == SOLO else "actions"] = actions
                for action in actions:
                    if action["enemy"] not in raw["enemies"]:
                        raise ValueError(f"Missing follower {action['enemy']}")
                ref, = (ref for ref in level["enemyDbRefs"] if ref["id"] == key)
                if not ref["useDb"]:
                    raise ValueError(f"Check level override for {key}")
                stats = combat_stats(tables, key, ref["level"], ref["overwrittenData"])
                # A leader's unused base HP can differ across the two boards.
                del stats["hp"]
                entry = stats, path_for(level, key), leader_traits(tables, key, ref)
                if leaders.setdefault(key, entry) != entry:
                    raise ValueError(f"Check mode-specific data for {key}")
    if set(leaders) != set(raw["boss_lpr"]):
        raise ValueError("Unexpected leader roster")
    for key, enemy in raw["enemies"].items():
        if key in leaders:
            stats, enemy["leaderRoute"], enemy["leaderTraits"] = leaders[key]
        else:
            stats = combat_stats(tables, key, tables.attributes[key]["level"], tables.overrides.get(key))
            enemy["hp"] = stats["hp"]
        # Leader HP comes from bloodDataDict. Other panel stats come from the
        # stage, which can override the normal handbook entry for that enemy.
        enemy.update(atk=stats["atk"], res=stats["res"], interval=stats["interval"])
        enemy["def"] = stats["defense"]
        if stats["attackSpeed"] != 100.:
            enemy["attackSpeed"] = stats["attackSpeed"]
        else:
            enemy.pop("attackSpeed", None)
        flags = stats["immune"]
        if flags:
            enemy["immune"] = flags
        else:
            enemy.pop("immune", None)
    return tables


def verify_runtime(tables, raw, simulate):
    """Check the runtime expansion, including the five training CLI modes."""
    data_dir = RL / "data"
    arena = load_maps(data_dir)["m02"] if simulate else None
    tested = 0
    for mode in (SOLO, *raw["buffs"]):
        catalog = WaveCatalog(data_dir, mode)
        inactive = set(tables.version["modeDataDict"][mode]["inactiveEnemyKey"])
        if set(raw["inactive"].get(mode, [])) != inactive:
            raise ValueError(f"Check inactive packs for {mode}")
        for rnd, groups in catalog.groups_by_round.items():
            if rnd < 14:
                expected = sum(pack["randomWeight"] > 0 and pack["isInFirstHalf"] == (rnd <= 7)
                               and key not in inactive for key, pack in tables.packs.items())
                if len(groups) != expected:
                    raise ValueError(f"Missing packs for {mode} R{rnd}")
            for _, acts, boss in groups:
                spawns, preview = catalog._build_wave(rnd, acts, boss, 1.)
                if not spawns or len(spawns) != preview.enemy_count or preview.is_boss != boss:
                    raise ValueError(f"Bad preview for {mode} R{rnd}")
                if boss:
                    lead, = (s for s in spawns if s.enemy.is_boss)
                    group, = (g for g in raw["endgame"][str(rnd)] if g["bossKey"] == lead.enemy.key)
                    meta = tables.version["bossInfoDict"][group["id"]]
                    if lead.enemy.hp != meta["bloodDataDict"][mode] or not lead.enemy.leader_route:
                        raise ValueError(f"Bad leader for {mode} {lead.enemy.key}")
                if not simulate or mode not in (SOLO, MULTI):
                    continue
                result = simulate_wave_combat(arena, (), spawns, target_hp=10, rng_seed=12)
                tested += 1
                if boss:
                    if (result.boss_leaks or result.hp_damage < 10 or result.duration_sec > 130.
                            or result.boss_hp_remaining != result.boss_hp_total):
                        raise ValueError(f"Check leader settlement for {mode} {lead.enemy.key}")
                elif (result.killed + result.leaks != result.total_enemies
                      or result.total_enemies != len(spawns) or result.duration_sec > round_time_limit(rnd)):
                    raise ValueError(f"Check normal settlement for {mode} R{rnd}")
    if simulate:
        print(f"Simulated {tested} empty-board waves in {SOLO} and {MULTI}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--simulate", action="store_true", help="Test all solo-20 and abyss waves on m02.")
    args = parser.parse_args()
    path = RL / "data/garrison_spawns.json"
    before = path.read_bytes()
    data = json.loads(before)
    tables = refresh(data, args.cache, args.download)
    if args.write:
        newline = "\r\n" if b"\r\n" in before else "\n"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8", newline=newline)
    elif data != json.loads(before):
        raise SystemExit("Local spawn data differs. Check the diff with --write.")
    verify_runtime(tables, data, args.simulate)
    print("Verified timers, packs, fixed spawns, immunities and leader routes.",
          len(data["enemies"]), "templates.")
