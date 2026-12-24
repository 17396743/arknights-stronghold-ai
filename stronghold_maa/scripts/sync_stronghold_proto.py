#!/usr/bin/env python3
"""
===============================================================================
卫戍协议静态协议字典同步工具（sync_stronghold_proto.py）
===============================================================================
功能：
  1. 从官方解包表（`activity_table.json`、`character_table.json`、`enemy_handbook_table.json`）
     自动生成 100% 兼容 `StrongholdProtoCatalog`（`StrongholdChessCatalog`）的 7 张静态协议字典：
       - `chess-id-map.zh_CN.json`
       - `covenants.zh_CN.json`
       - `item-effects.json`
       - `skill-info.zh_CN.json`
       - `char-names.zh_CN.json`
       - `enemy-names.zh_CN.json`
       - `enemy-effects.json`（全量 `aceffect_enemy_*` 敌人强化词条定义）
  2. 自动探测 `activity.AUTOCHESS` 下最新活动 ID（如 `act3autochess < act4autochess`）与
     最高版本键（自然版本号排序：`V3_1 < V3_1_1 < V3_1_2 < V3_2`），也支持显式参数指定。
  3. 默认或 `--check` 仅做只读比对并输出结构化 Diff（有差异返回非 0）；`--write` 原子写回变更表。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_MAA_ROOT = _SCRIPT_DIR.parent
_DEFAULT_PROTO_DIR = _MAA_ROOT / "data" / "stronghold_proto"

PROTO_FILENAMES: tuple[str, ...] = (
    "chess-id-map.zh_CN.json",
    "covenants.zh_CN.json",
    "item-effects.json",
    "skill-info.zh_CN.json",
    "char-names.zh_CN.json",
    "enemy-names.zh_CN.json",
    "enemy-effects.json",
)

_RE_RICH_TAG = re.compile(r"<[@$][^>]+>|</>|\{@[^}]+\}")
_RE_BOND_PHASE_TAG = re.compile(r"<(在场|每叠加|首次达到|达到)([^>]+)>")
_RE_LEADING_BRACKET_TITLE = re.compile(r"^【([^】]+)】\s*\n?")
_RE_DIGITS_SPLIT = re.compile(r"(\d+)")
_RE_VER_NUMS = re.compile(r"\d+")
_RE_BOND_FIELD_COUNT = re.compile(r"在场(\d+)名")


def _natural_sort_key(text: str) -> tuple[tuple[int, int, str], ...]:
    parts: list[tuple[int, int, str]] = []
    for tok in _RE_DIGITS_SPLIT.split(str(text)):
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok), ""))
        else:
            parts.append((1, 0, tok.lower()))
    return tuple(parts)


def version_sort_key(ver: str) -> tuple[tuple[int, ...], str]:
    """自然版本号排序键，确保 V3_1 < V3_1_1 < V3_1_2 < V3_2 < V3_10。"""
    nums = tuple(int(x) for x in _RE_VER_NUMS.findall(str(ver)))
    return (nums, str(ver).lower())


def _is_season_payload(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    return any(
        k in obj
        for k in ("charChessDataDict", "trapChessDataDict", "bondInfoDict", "bandDataListDict")
    )


def resolve_autochess_version(
    activity_table: dict[str, Any],
    *,
    activity_id: str | None = None,
    version_key: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """从 `activity_table` 中定位目标活动 ID、版本键与赛季数据字典。"""
    root = activity_table
    if isinstance(root.get("activity"), dict) and isinstance(root["activity"].get("AUTOCHESS"), dict):
        autochess = root["activity"]["AUTOCHESS"]
    elif isinstance(root.get("AUTOCHESS"), dict):
        autochess = root["AUTOCHESS"]
    else:
        autochess = root

    if not isinstance(autochess, dict) or not autochess:
        raise ValueError("activity_table 中缺少有效的 activity.AUTOCHESS 结构")

    valid_activities: dict[str, dict[str, dict[str, Any]]] = {}
    for act_k, act_val in autochess.items():
        if not isinstance(act_val, dict):
            continue
        if _is_season_payload(act_val):
            valid_activities[str(act_k)] = {"V1_0": act_val}
            continue
        ver_map = {str(vk): vv for vk, vv in act_val.items() if _is_season_payload(vv)}
        if ver_map:
            valid_activities[str(act_k)] = ver_map

    if not valid_activities:
        raise ValueError("activity.AUTOCHESS 下未找到包含卫戍协议词表的赛季数据")

    if activity_id is not None:
        if activity_id not in valid_activities:
            raise KeyError(f"未找到指定活动 ID: {activity_id}，可用: {sorted(valid_activities)}")
        chosen_act = activity_id
    else:
        chosen_act = max(valid_activities.keys(), key=_natural_sort_key)

    versions = valid_activities[chosen_act]
    if version_key is not None:
        if version_key not in versions:
            raise KeyError(
                f"活动 {chosen_act} 下未找到指定版本键: {version_key}，可用: {sorted(versions, key=version_sort_key)}"
            )
        chosen_ver = version_key
    else:
        chosen_ver = max(versions.keys(), key=version_sort_key)

    return chosen_act, chosen_ver, versions[chosen_ver]


def _clean_rich_text(raw: Any) -> str:
    if not raw:
        return ""
    text = str(raw).replace("\\n", "\n")
    text = _RE_RICH_TAG.sub("", text)
    return text.strip()


def _clean_bond_desc(raw: Any) -> str:
    text = _clean_rich_text(raw)
    if not text:
        return ""
    return _RE_BOND_PHASE_TAG.sub(r"\1\2", text)


def _clean_skill_desc(raw: Any) -> str:
    text = _clean_rich_text(raw)
    if not text:
        return ""
    return _RE_LEADING_BRACKET_TITLE.sub("", text).strip()


def _extract_buff_bb_int(buffs: Any, key_name: str) -> int | None:
    if not isinstance(buffs, list):
        return None
    for row in buffs:
        if not isinstance(row, dict):
            continue
        bb = row.get("blackboard")
        if isinstance(bb, list):
            for item in bb:
                if isinstance(item, dict) and item.get("key") == key_name:
                    val = item.get("value")
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        return int(round(val))
        elif isinstance(bb, dict) and key_name in bb:
            val = bb[key_name]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return int(round(val))
    return None


def _derive_bond_tiers(
    bond_row: dict[str, Any],
    clean_desc: str,
    effect_buffs: dict[str, Any],
) -> list[int]:
    tiers: list[int] = []
    phase_type = str(bond_row.get("phaseType") or "").upper()
    phase_counts = bond_row.get("phaseCounts")
    if phase_type == "PEOPLE_COUNT" and isinstance(phase_counts, list) and phase_counts:
        for v in phase_counts:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0:
                iv = int(v)
                if iv not in tiers:
                    tiers.append(iv)
        if tiers:
            return sorted(tiers)

    raw_thresholds = bond_row.get("thresholds")
    if isinstance(raw_thresholds, list) and raw_thresholds:
        for v in raw_thresholds:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0:
                iv = int(v)
                if iv not in tiers:
                    tiers.append(iv)
        if tiers:
            return sorted(tiers)

    active_cnt = bond_row.get("activeCount")
    if isinstance(active_cnt, int) and active_cnt > 0:
        tiers.append(active_cnt)

    # 若原始表仅有 activeCount，结合 effectBuffInfoDataDict 的 power_bond_char_cnt 或描述补齐高阶人数档位
    eff_id = str(bond_row.get("effectId") or "")
    if eff_id and isinstance(effect_buffs, dict):
        for cand_eid in (eff_id, f"{eff_id}_2"):
            pwr = _extract_buff_bb_int(effect_buffs.get(cand_eid), "power_bond_char_cnt")
            if pwr is not None and pwr > 0 and pwr not in tiers:
                tiers.append(pwr)
    for m in _RE_BOND_FIELD_COUNT.finditer(clean_desc):
        n = int(m.group(1))
        if n > 0 and n not in tiers and ("失效" not in clean_desc):
            tiers.append(n)

    if not tiers:
        tiers = [1]
    return sorted(tiers)


def _derive_bond_mode(bond_row: dict[str, Any], clean_desc: str) -> str:
    tmpl = str(bond_row.get("thresholdTemplate") or "").lower()
    active_cond = str(bond_row.get("activeCondition") or "").upper()
    count_mode = str(bond_row.get("countMode") or "").upper()
    if (
        "golden" in tmpl
        or bool(bond_row.get("countsGoldenOnly"))
        or active_cond in ("GOLDEN", "ELITE")
        or count_mode == "BOARD_ALL_CHESS"
        or "精锐状态的干员" in clean_desc
    ):
        return "golden"
    if (
        "downward" in tmpl
        or active_cond in ("LE", "BELOW", "MAX")
        or (bond_row.get("maxCount") is not None and isinstance(bond_row.get("maxCount"), int) and int(bond_row["maxCount"]) > 0)
        or ("及以上" in clean_desc and "失效" in clean_desc)
    ):
        return "below"
    return "above"


def _derive_bond_bench(bond_row: dict[str, Any], clean_desc: str) -> bool:
    return bool(
        bond_row.get("isActiveInDeck")
        or bond_row.get("countsHand")
        or str(bond_row.get("activeType") or "").upper() == "ALL"
        or str(bond_row.get("countMode") or "").upper() == "BOARD_AND_DECK"
        or "整备区的" in clean_desc
    )


def build_proto_tables(
    activity_table: dict[str, Any],
    character_table: dict[str, Any],
    enemy_handbook: dict[str, Any],
    *,
    activity_id: str | None = None,
    version_key: str | None = None,
) -> dict[str, dict[str, Any]]:
    """
    由官方 `activity_table`、`character_table`、`enemy_handbook` 构建 7 张静态协议字典
    （含 `enemy-effects.json`），返回 `{filename: json_obj}`，100% 兼容 `StrongholdProtoCatalog`。
    """
    act_id, ver_key, season = resolve_autochess_version(
        activity_table,
        activity_id=activity_id,
        version_key=version_key,
    )
    general = activity_table.get("autoChessData") if isinstance(activity_table.get("autoChessData"), dict) else {}

    char_chess_dict: dict[str, Any] = season.get("charChessDataDict") or {}
    char_shop_dict: dict[str, Any] = season.get("charShopChessDatas") or {}
    trap_chess_dict: dict[str, Any] = season.get("trapChessDataDict") or {}
    trap_shop_dict: dict[str, Any] = season.get("trapShopChessDatas") or {}
    bond_info_dict: dict[str, Any] = (
        season.get("bondInfoDict")
        or general.get("bondInfoDict")
        or {}
    )
    effect_info_dict: dict[str, Any] = {}
    if isinstance(general.get("effectInfoDataDict"), dict):
        effect_info_dict.update(general["effectInfoDataDict"])
    if isinstance(season.get("effectInfoDataDict"), dict):
        effect_info_dict.update(season["effectInfoDataDict"])

    effect_buffs_dict: dict[str, Any] = {}
    if isinstance(general.get("effectBuffInfoDataDict"), dict):
        effect_buffs_dict.update(general["effectBuffInfoDataDict"])
    if isinstance(season.get("effectBuffInfoDataDict"), dict):
        effect_buffs_dict.update(season["effectBuffInfoDataDict"])

    band_dict: dict[str, Any] = season.get("bandDataListDict") or {}
    band_meta_dict: dict[str, Any] = (
        general.get("bandDataDict")
        if isinstance(general.get("bandDataDict"), dict)
        else {}
    )
    skill_info_dict: dict[str, Any] = (
        season.get("skillInfoDataDict")
        if isinstance(season.get("skillInfoDataDict"), dict)
        else {}
    )
    band_skill_dict: dict[str, Any] = {}
    for sk_key in ("bandSkillDataDict", "bandSkillDict", "skillDataDict"):
        if isinstance(general.get(sk_key), dict):
            band_skill_dict.update(general[sk_key])
        if isinstance(season.get(sk_key), dict):
            band_skill_dict.update(season[sk_key])

    # ── 1. 构建 char_shop 与 trap_shop 反查索引 ────────────────────────────────
    shop_by_base: dict[str, dict[str, Any]] = {}
    base_of_upgrade: dict[str, str] = {}
    for _sk, srow in char_shop_dict.items():
        if not isinstance(srow, dict):
            continue
        cid_a = srow.get("chessId")
        cid_b = srow.get("goldenChessId")
        if cid_a:
            shop_by_base[str(cid_a)] = srow
        if cid_a and cid_b:
            base_of_upgrade[str(cid_b)] = str(cid_a)
    for ckey, crow in char_chess_dict.items():
        if isinstance(crow, dict) and crow.get("upgradeChessId"):
            base_of_upgrade.setdefault(str(crow["upgradeChessId"]), str(ckey))

    tshop_by_item: dict[str, dict[str, Any]] = {}
    tbase_of_upgrade: dict[str, str] = {}
    for _tk, trow in trap_shop_dict.items():
        if not isinstance(trow, dict):
            continue
        iid_a = trow.get("itemId")
        iid_b = trow.get("goldenItemId")
        if iid_a:
            tshop_by_item[str(iid_a)] = trow
        if iid_b:
            tshop_by_item.setdefault(str(iid_b), trow)
        if iid_a and iid_b:
            tbase_of_upgrade[str(iid_b)] = str(iid_a)
    for ikey, irow in trap_chess_dict.items():
        if isinstance(irow, dict) and irow.get("upgradeChessId"):
            tbase_of_upgrade.setdefault(str(irow["upgradeChessId"]), str(ikey))

    def _lookup_char_name(cid: str | None) -> str | None:
        if not cid or not isinstance(character_table, dict):
            return None
        entry = character_table.get(cid)
        if isinstance(entry, dict) and entry.get("name"):
            return str(entry["name"])
        return None

    # ── 2. 构建 chess-id-map.zh_CN.json 与 item-effects.json ──────────────────
    chess_out: dict[str, dict[str, Any]] = {}
    ident_to_key: dict[int, str] = {}
    item_effects_out: dict[str, dict[str, Any]] = {}

    for ckey, crow in char_chess_dict.items():
        if not isinstance(crow, dict):
            continue
        ident = crow.get("identifier")
        if not isinstance(ident, int) or isinstance(ident, bool):
            continue
        shop_row = shop_by_base.get(ckey)
        base_key = base_of_upgrade.get(ckey)
        base_shop = shop_by_base.get(base_key) if base_key else None
        base_crow = char_chess_dict.get(base_key) if (base_key and isinstance(char_chess_dict.get(base_key), dict)) else None

        char_id = (
            (shop_row.get("charId") if shop_row else None)
            or crow.get("charId")
            or (base_shop.get("charId") if base_shop else None)
            or (base_crow.get("charId") if base_crow else None)
        )
        char_id_s = str(char_id) if char_id else None
        backup_id = (
            (shop_row.get("backupCharId") if shop_row else None)
            or crow.get("backupCharId")
            or (base_shop.get("backupCharId") if base_shop else None)
            or (base_crow.get("backupCharId") if base_crow else None)
        )
        name = _lookup_char_name(char_id_s)
        inherited = bool(shop_row is None and base_key is not None and name)

        entry: dict[str, Any] = {
            "kind": "char",
            "identifier": int(ident),
            "charId": char_id_s,
        }
        if backup_id and str(backup_id) != (char_id_s or ""):
            entry["backupCharId"] = str(backup_id)
        entry["name"] = name
        entry["upgradeChessId"] = str(crow["upgradeChessId"]) if crow.get("upgradeChessId") else None
        entry["upgradeNum"] = int(crow.get("upgradeNum") or 0)
        entry["equipSlotNum"] = int(crow.get("equipSlotNum") or 2)
        entry["bondIds"] = [str(b) for b in (crow.get("bondIds") or ()) if b]
        entry["desc"] = crow.get("desc")
        entry["shopLevelSortId"] = (
            shop_row.get("shopLevelSortId") if shop_row is not None else None
        )
        entry["chessLevel"] = (
            shop_row.get("chessLevel") if shop_row is not None else None
        )
        if inherited and base_key:
            entry["nameSource"] = f"inherited_from:{base_key}"

        chess_out[str(ckey)] = entry
        ident_to_key[int(ident)] = str(ckey)

    for ikey, irow in trap_chess_dict.items():
        if not isinstance(irow, dict):
            continue
        ident = irow.get("identifier")
        if not isinstance(ident, int) or isinstance(ident, bool):
            continue
        tshop = tshop_by_item.get(ikey)
        tbase_key = tbase_of_upgrade.get(ikey)
        tbase_row = trap_chess_dict.get(tbase_key) if (tbase_key and isinstance(trap_chess_dict.get(tbase_key), dict)) else None

        trap_id = (
            irow.get("charId")
            or (tshop.get("trapId") if tshop else None)
            or (tbase_row.get("charId") if tbase_row else None)
        )
        trap_id_s = str(trap_id) if trap_id else None
        eff_id = str(irow.get("effectId") or "")
        eff_row = effect_info_dict.get(eff_id) if isinstance(effect_info_dict, dict) else None
        eff_row = eff_row if isinstance(eff_row, dict) else {}

        eff_name_raw = eff_row.get("effectName") or eff_row.get("name")
        name = _lookup_char_name(trap_id_s) or (str(eff_name_raw) if eff_name_raw else None)

        chess_out[str(ikey)] = {
            "kind": "item",
            "identifier": int(ident),
            "charId": trap_id_s,
            "name": name,
            "upgradeChessId": str(irow["upgradeChessId"]) if irow.get("upgradeChessId") else None,
            "itemType": str(irow.get("itemType") or "EQUIP"),
            "purchasePrice": int(irow.get("purchasePrice") or 0),
            "giveBondId": str(irow["giveBondId"]) if irow.get("giveBondId") else None,
            "desc": irow.get("desc"),
        }
        ident_to_key[int(ident)] = str(ikey)

        eff_desc = _clean_rich_text(eff_row.get("effectDesc") or eff_row.get("desc") or irow.get("desc") or "")
        duration = irow.get("duration")
        consume = bool((isinstance(duration, int) and duration == 0) or ("装备时销毁" in eff_desc))
        eff_name = str(eff_name_raw or name or ikey)
        item_effects_out[str(ident)] = {
            "consume": consume,
            "desc": eff_desc,
            "effectId": eff_id,
            "effectName": eff_name,
            "name": str(name or eff_name),
        }

    # ── 3. 构建 covenants.zh_CN.json 与 chess-id-map.bond ────────────────────
    covenants_out: dict[str, dict[str, Any]] = {}
    bond_summary_out: dict[str, dict[str, Any]] = {}
    bond_entries = [
        (str(bid), brow)
        for bid, brow in bond_info_dict.items()
        if isinstance(brow, dict) and isinstance(brow.get("identifier"), int) and not isinstance(brow.get("identifier"), bool)
    ]
    bond_entries.sort(key=lambda kv: int(kv[1]["identifier"]))
    for bid, brow in bond_entries:
        b_ident = int(brow["identifier"])
        b_name = str(brow.get("name") or bid)
        clean_desc = _clean_bond_desc(brow.get("desc") or brow.get("effectDesc") or "")
        tiers = _derive_bond_tiers(brow, clean_desc, effect_buffs_dict)
        mode = _derive_bond_mode(brow, clean_desc)
        bench = _derive_bond_bench(brow, clean_desc)
        stack = not bool(brow.get("noStack", False))

        bond_summary_out[bid] = {"identifier": b_ident, "name": b_name}
        covenants_out[bid] = {
            "identifier": b_ident,
            "activityId": act_id,
            "version": ver_key,
            "name": b_name,
            "tiers": tiers,
            "stack": stack,
            "mode": mode,
            "bench": bench,
            "desc": clean_desc,
        }

    chess_id_map_out: dict[str, Any] = {
        "source": f"ArknightsGameData/zh_CN/gamedata/excel (activity_table.{ver_key})",
        "mode": act_id,
        "version": ver_key,
        "counts": {"chess": len(chess_out), "bond": len(bond_summary_out)},
        "chess": chess_out,
        "identifier": {str(k): ident_to_key[k] for k in sorted(ident_to_key)},
        "bond": bond_summary_out,
    }

    # ── 4. 构建 skill-info.zh_CN.json ────────────────────────────────────────
    skill_info_out: dict[str, dict[str, Any]] = {}

    def _lookup_band_display_name(bid_str: str, band_row: dict[str, Any] | None = None) -> str:
        meta_row = band_meta_dict.get(bid_str) if isinstance(band_meta_dict.get(bid_str), dict) else {}
        if meta_row.get("bandName"):
            return str(meta_row["bandName"])
        if isinstance(band_row, dict):
            if band_row.get("bandName"):
                return str(band_row["bandName"])
            if band_row.get("name"):
                return str(band_row["name"])
        return bid_str

    if skill_info_dict:
        # 现代官方结构（V3_1 / V3_1_1+）：以 season.skillInfoDataDict 为权威表，关联 autoChessData.bandDataDict 策略展示名
        for eid_raw, srow in skill_info_dict.items():
            if not isinstance(srow, dict):
                continue
            eid = str(srow.get("effectId") or eid_raw)
            bid = str(srow.get("bandId") or "")
            band_row = band_dict.get(bid) if isinstance(band_dict.get(bid), dict) else {}
            ef_row = effect_info_dict.get(eid) if isinstance(effect_info_dict.get(eid), dict) else {}
            raw_clean = _clean_rich_text(
                srow.get("skillDesc")
                or ef_row.get("effectDesc")
                or ef_row.get("desc")
                or band_row.get("bandDesc")
                or ""
            )
            m_title = _RE_LEADING_BRACKET_TITLE.match(raw_clean)
            sk_name = str(
                ef_row.get("effectName")
                or ef_row.get("name")
                or (m_title.group(1) if m_title else "")
                or eid
            )
            sk_desc = _RE_LEADING_BRACKET_TITLE.sub("", raw_clean).strip()
            skill_info_out[eid] = {
                "n": sk_name,
                "b": _lookup_band_display_name(bid, band_row),
                "bid": bid,
                "hp": int(band_row.get("totalHp") or 0),
                "t": str(srow.get("skillType") or srow.get("type") or "PASSIVE").upper(),
                "c": int(srow.get("skillCost") or srow.get("cost") or 0),
                "k": int(srow.get("skillAvailCount") or srow.get("availCount") or 0),
                "d": sk_desc,
            }
    else:
        skills_by_band_from_dict: dict[str, list[str]] = {}
        for sk_id, sk_row in band_skill_dict.items():
            if isinstance(sk_row, dict) and sk_row.get("bandId"):
                skills_by_band_from_dict.setdefault(str(sk_row["bandId"]), []).append(str(sk_id))

        for bid, band in band_dict.items():
            if not isinstance(band, dict):
                continue
            band_id = str(band.get("bandId") or bid)
            band_name = _lookup_band_display_name(band_id, band)
            total_hp = int(band.get("totalHp") or 0)

            inline_skills: dict[str, dict[str, Any]] = {}
            seed_eids: list[str] = []
            if band.get("effectId"):
                seed_eids.append(str(band["effectId"]))
            for s_item in band.get("skills") or ():
                if isinstance(s_item, dict) and s_item.get("effectId"):
                    seid = str(s_item["effectId"])
                    inline_skills[seid] = s_item
                    if seid not in seed_eids:
                        seed_eids.append(seid)
                elif isinstance(s_item, str) and s_item not in seed_eids:
                    seed_eids.append(s_item)
            for extra_eid in skills_by_band_from_dict.get(band_id, ()):
                if extra_eid not in seed_eids:
                    seed_eids.append(extra_eid)

            # 追踪多阶段升级链（next / nextEffectId / upgradeEffectId / unlockEffectId）
            queue = list(seed_eids)
            visited: set[str] = set()
            while queue:
                eid = queue.pop(0)
                if not eid or eid in visited:
                    continue
                visited.add(eid)
                sk_row = inline_skills.get(eid) or (
                    band_skill_dict.get(eid) if isinstance(band_skill_dict.get(eid), dict) else {}
                )
                ef_row = effect_info_dict.get(eid) if isinstance(effect_info_dict.get(eid), dict) else {}

                sk_name = str(
                    ef_row.get("effectName")
                    or ef_row.get("name")
                    or sk_row.get("name")
                    or band.get("effectName")
                    or eid
                )
                raw_type = sk_row.get("type") or sk_row.get("skillType")
                if raw_type:
                    sk_type = str(raw_type).upper()
                else:
                    has_active_attr = bool(sk_row.get("cost") or sk_row.get("availCount"))
                    sk_type = "ACTIVE" if has_active_attr else "PASSIVE"
                cost = int(sk_row.get("cost") or sk_row.get("skillCost") or 0)
                avail = int(sk_row.get("availCount") or sk_row.get("skillAvailCount") or 0)
                raw_desc = (
                    ef_row.get("effectDesc")
                    or ef_row.get("desc")
                    or sk_row.get("skillDesc")
                    or sk_row.get("desc")
                    or band.get("bandDesc")
                    or band.get("desc")
                    or ""
                )
                skill_info_out[eid] = {
                    "n": sk_name,
                    "b": band_name,
                    "bid": band_id,
                    "hp": total_hp,
                    "t": sk_type,
                    "c": cost,
                    "k": avail,
                    "d": _clean_skill_desc(raw_desc),
                }

                for nxt_key in ("next", "nextEffectId", "upgradeEffectId", "unlockEffectId"):
                    nxt = sk_row.get(nxt_key) or ef_row.get(nxt_key)
                    if isinstance(nxt, str) and nxt and nxt not in visited:
                        queue.append(nxt)

        # 补充仅存在于 effectInfoDataDict 且命名前缀为 aceffect_band_ 的游离指令条目
        for eid, ef_row in effect_info_dict.items():
            eid_s = str(eid)
            if not isinstance(ef_row, dict) or eid_s in skill_info_out:
                continue
            if str(ef_row.get("effectType") or "").upper() != "BAND_SKILL":
                continue
            if not eid_s.startswith("aceffect_band_"):
                continue
            sk_row = band_skill_dict.get(eid_s) if isinstance(band_skill_dict.get(eid_s), dict) else {}
            bid_s = str(sk_row.get("bandId") or "")
            skill_info_out[eid_s] = {
                "n": str(ef_row.get("effectName") or ef_row.get("name") or eid_s),
                "b": str(sk_row.get("bandName") or _lookup_band_display_name(bid_s)),
                "bid": bid_s,
                "hp": int(sk_row.get("totalHp") or 0),
                "t": str(sk_row.get("type") or sk_row.get("skillType") or "PASSIVE").upper(),
                "c": int(sk_row.get("cost") or sk_row.get("skillCost") or 0),
                "k": int(sk_row.get("availCount") or sk_row.get("skillAvailCount") or 0),
                "d": _clean_skill_desc(ef_row.get("effectDesc") or ef_row.get("desc") or ""),
            }

    # 按指令后缀数字自然排序，输出稳定可读
    skill_info_sorted = {k: skill_info_out[k] for k in sorted(skill_info_out, key=_natural_sort_key)}

    # ── 5. 构建 char-names.zh_CN.json ────────────────────────────────────────
    char_names_out: dict[str, str] = {}
    if isinstance(character_table, dict):
        for cid, crow in character_table.items():
            cid_s = str(cid)
            if cid_s.startswith("char_") and isinstance(crow, dict) and crow.get("name"):
                char_names_out[cid_s] = str(crow["name"])

    # ── 6. 构建 enemy-names.zh_CN.json ───────────────────────────────────────
    enemy_names_out: dict[str, str] = {}
    enemy_src = (
        enemy_handbook.get("enemyData")
        if isinstance(enemy_handbook, dict) and isinstance(enemy_handbook.get("enemyData"), dict)
        else enemy_handbook
    )
    if isinstance(enemy_src, dict):
        for eid, erow in enemy_src.items():
            if isinstance(erow, dict) and erow.get("name"):
                enemy_names_out[str(eid)] = str(erow["name"])

    # ── 7. 构建 enemy-effects.json（全部 aceffect_enemy_* 官方敌人强化词条）───
    enemy_eff_keys = sorted(
        {
            str(k)
            for k in list(effect_info_dict.keys()) + list(effect_buffs_dict.keys())
            if str(k).startswith("aceffect_enemy_")
        },
        key=_natural_sort_key,
    )
    enemy_effects_map: dict[str, dict[str, Any]] = {}
    for eid in enemy_eff_keys:
        ef_row = effect_info_dict.get(eid) if isinstance(effect_info_dict.get(eid), dict) else {}
        buff_rows = effect_buffs_dict.get(eid) if isinstance(effect_buffs_dict.get(eid), list) else []
        atk_mult = 1.0
        hp_mult = 1.0
        aspd_add = 0.0
        mspd_mult = 1.0
        exclude_by_stat: dict[str, set[str]] = {}

        for brow in buff_rows:
            if not isinstance(brow, dict):
                continue
            bkey = str(brow.get("key") or "")
            bb_raw = brow.get("blackboard")
            bb_map: dict[str, dict[str, Any]] = {}
            if isinstance(bb_raw, list):
                for item in bb_raw:
                    if isinstance(item, dict) and item.get("key"):
                        bb_map[str(item["key"])] = item
            elif isinstance(bb_raw, dict):
                for bk, bv in bb_raw.items():
                    bb_map[str(bk)] = {"key": str(bk), "value": bv}

            ex_entry = bb_map.get("enemy_exclude") or {}
            ex_str = str(ex_entry.get("valueStr") or "")
            ex_ids = [tok.strip() for tok in ex_str.split("|") if tok.strip()]

            if bkey == "enemy_attribute_mul":
                if "atk" in bb_map and isinstance(bb_map["atk"].get("value"), (int, float)):
                    atk_mult *= float(bb_map["atk"]["value"])
                    if ex_ids:
                        exclude_by_stat.setdefault("atk", set()).update(ex_ids)
                if "max_hp" in bb_map and isinstance(bb_map["max_hp"].get("value"), (int, float)):
                    hp_mult *= float(bb_map["max_hp"]["value"])
                    if ex_ids:
                        exclude_by_stat.setdefault("max_hp", set()).update(ex_ids)
            elif bkey == "enemy_attribute_add":
                if "attack_speed" in bb_map and isinstance(bb_map["attack_speed"].get("value"), (int, float)):
                    aspd_add += float(bb_map["attack_speed"]["value"])
                    if ex_ids:
                        exclude_by_stat.setdefault("attack_speed", set()).update(ex_ids)
            elif bkey == "env_gbuff_new":
                if "move_speed" in bb_map and isinstance(bb_map["move_speed"].get("value"), (int, float)):
                    mspd_mult *= 1.0 + float(bb_map["move_speed"]["value"])
                    if ex_ids:
                        exclude_by_stat.setdefault("move_speed", set()).update(ex_ids)

        enemy_effects_map[eid] = {
            "name": str(ef_row.get("effectName") or ef_row.get("name") or eid),
            "desc": _clean_rich_text(ef_row.get("effectDesc") or ef_row.get("desc") or ""),
            "atk_mult": round(atk_mult, 6),
            "hp_mult": round(hp_mult, 6),
            "aspd_add": round(aspd_add, 6),
            "mspd_mult": round(mspd_mult, 6),
            "enemy_exclude": {
                stat: sorted(ids)
                for stat, ids in sorted(exclude_by_stat.items())
                if ids
            },
        }

    enemy_effects_out: dict[str, Any] = {
        "source": f"ArknightsGameData/zh_CN/gamedata/excel (activity_table.{ver_key})",
        "mode": act_id,
        "version": ver_key,
        "count": len(enemy_effects_map),
        "effects": enemy_effects_map,
    }

    item_effects_sorted = {
        str(k): item_effects_out[str(k)]
        for k in sorted((int(x) for x in item_effects_out), key=int)
    }

    return {
        "chess-id-map.zh_CN.json": chess_id_map_out,
        "covenants.zh_CN.json": covenants_out,
        "item-effects.json": item_effects_sorted,
        "skill-info.zh_CN.json": skill_info_sorted,
        "char-names.zh_CN.json": char_names_out,
        "enemy-names.zh_CN.json": enemy_names_out,
        "enemy-effects.json": enemy_effects_out,
    }


def locate_cache_file(cache_dir: Path, filename: str) -> Path:
    """在缓存目录及其常见子目录（`excel/`、`zh_CN/gamedata/excel/`）中定位官方表 JSON。"""
    cands = (
        cache_dir / filename,
        cache_dir / "excel" / filename,
        cache_dir / "gamedata" / "excel" / filename,
        cache_dir / "zh_CN" / "gamedata" / "excel" / filename,
    )
    for c in cands:
        if c.is_file():
            return c
    for hit in sorted(cache_dir.rglob(filename)):
        if hit.is_file():
            return hit
    raise FileNotFoundError(f"在缓存目录 {cache_dir} 中未找到 {filename}")


def _diff_flat_dict(old_d: dict[str, Any], new_d: dict[str, Any]) -> dict[str, Any]:
    old_keys = set(old_d.keys())
    new_keys = set(new_d.keys())
    added = sorted(new_keys - old_keys)
    removed = sorted(old_keys - new_keys)
    modified = sorted(k for k in (old_keys & new_keys) if old_d[k] != new_d[k])
    return {
        "old_count": len(old_d),
        "new_count": len(new_d),
        "added_count": len(added),
        "removed_count": len(removed),
        "modified_count": len(modified),
        "added_sample": added[:20],
        "removed_sample": removed[:20],
        "modified_sample": modified[:20],
    }


def diff_proto_tables(
    proto_dir: Path,
    generated: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """将生成后的 7 张字典与现存 `--proto-dir` 逐表比对，输出结构化 Diff 摘要。"""
    per_file: dict[str, Any] = {}
    has_diff = False

    for fname in PROTO_FILENAMES:
        new_obj = generated[fname]
        fpath = proto_dir / fname
        if not fpath.is_file():
            has_diff = True
            cnt = len(new_obj.get("effects") or {}) if fname == "enemy-effects.json" else len(new_obj)
            per_file[fname] = {"status": "missing_local", "new_count": cnt}
            continue
        old_obj = json.loads(fpath.read_text(encoding="utf-8"))
        if old_obj == new_obj:
            per_file[fname] = {"status": "identical"}
            continue
        has_diff = True
        if fname == "chess-id-map.zh_CN.json":
            chess_diff = _diff_flat_dict(old_obj.get("chess") or {}, new_obj.get("chess") or {})
            bond_diff = _diff_flat_dict(old_obj.get("bond") or {}, new_obj.get("bond") or {})
            per_file[fname] = {
                "status": "changed",
                "old_mode": old_obj.get("mode"),
                "new_mode": new_obj.get("mode"),
                "old_version": old_obj.get("version"),
                "new_version": new_obj.get("version"),
                "chess": chess_diff,
                "bond": bond_diff,
            }
        elif fname == "enemy-effects.json":
            old_effs = old_obj.get("effects") if isinstance(old_obj, dict) and isinstance(old_obj.get("effects"), dict) else (old_obj if isinstance(old_obj, dict) else {})
            new_effs = new_obj.get("effects") if isinstance(new_obj, dict) and isinstance(new_obj.get("effects"), dict) else {}
            per_file[fname] = {
                "status": "changed",
                "old_mode": old_obj.get("mode") if isinstance(old_obj, dict) else None,
                "new_mode": new_obj.get("mode"),
                "old_version": old_obj.get("version") if isinstance(old_obj, dict) else None,
                "new_version": new_obj.get("version"),
                **_diff_flat_dict(old_effs, new_effs),
            }
        else:
            per_file[fname] = {
                "status": "changed",
                **_diff_flat_dict(old_obj if isinstance(old_obj, dict) else {}, new_obj),
            }

    cim = generated["chess-id-map.zh_CN.json"]
    ee = generated["enemy-effects.json"]
    return {
        "activity_id": cim.get("mode"),
        "version_key": cim.get("version"),
        "proto_dir": str(proto_dir),
        "has_diff": has_diff,
        "counts": {
            "chess": len(cim.get("chess") or {}),
            "bond": len(generated["covenants.zh_CN.json"]),
            "item_effects": len(generated["item-effects.json"]),
            "skills": len(generated["skill-info.zh_CN.json"]),
            "char_names": len(generated["char-names.zh_CN.json"]),
            "enemy_names": len(generated["enemy-names.zh_CN.json"]),
            "enemy_effects": len(ee.get("effects") or {}),
        },
        "files": per_file,
    }


def _atomic_write_json(path: Path, obj: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp.{os.getpid()}.json")
    if compact:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(obj, ensure_ascii=False, indent=1) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def write_proto_tables(
    proto_dir: Path,
    generated: dict[str, dict[str, Any]],
    *,
    force: bool = False,
) -> list[Path]:
    """将存在差异或缺失的协议字典原子写回目标目录（已完全一致的旧表默认跳过以保持零无谓改动）。"""
    written: list[Path] = []
    compact_names = {"char-names.zh_CN.json", "enemy-names.zh_CN.json"}
    for fname in PROTO_FILENAMES:
        dst = proto_dir / fname
        new_obj = generated[fname]
        if not force and dst.is_file():
            try:
                old_obj = json.loads(dst.read_text(encoding="utf-8"))
                if old_obj == new_obj:
                    continue
            except Exception:
                pass
        _atomic_write_json(dst, new_obj, compact=(fname in compact_names))
        written.append(dst)
    return written


def format_diff_text(diff_report: dict[str, Any]) -> str:
    lines = [
        f"=== 卫戍协议静态字典同步比对（{diff_report['activity_id']}.{diff_report['version_key']}）===",
        f"目标目录: {diff_report['proto_dir']}",
        f"生成条数: {json.dumps(diff_report['counts'], ensure_ascii=False)}",
        f"存在差异: {'是' if diff_report['has_diff'] else '否（完全一致）'}",
    ]
    for fname in PROTO_FILENAMES:
        info = diff_report["files"].get(fname, {})
        st = info.get("status", "unknown")
        if st == "identical":
            lines.append(f"  - {fname}: 一致")
        elif st == "missing_local":
            lines.append(f"  - {fname}: 本地缺失（待生成 {info.get('new_count', 0)} 条）")
        elif fname == "chess-id-map.zh_CN.json" and st == "changed":
            ch = info["chess"]
            bd = info["bond"]
            lines.append(
                f"  - {fname}: 有变更 ({info.get('old_mode')}.{info.get('old_version')} -> "
                f"{info.get('new_mode')}.{info.get('new_version')}) | "
                f"chess +{ch['added_count']}/-{ch['removed_count']}/改{ch['modified_count']} | "
                f"bond +{bd['added_count']}/-{bd['removed_count']}/改{bd['modified_count']}"
            )
        else:
            lines.append(
                f"  - {fname}: {st} | +{info.get('added_count', 0)} / -{info.get('removed_count', 0)} / "
                f"改 {info.get('modified_count', 0)}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从官方 ArknightsGameData 同步卫戍协议 7 张静态解码字典")
    parser.add_argument("--cache", required=True, type=Path, help="官方解包表缓存目录（自动查找 excel/*.json）")
    parser.add_argument("--proto-dir", type=Path, default=_DEFAULT_PROTO_DIR, help="协议静态字典输出/比对目录")
    parser.add_argument("--activity", type=str, default=None, help="显式指定活动 ID（默认自动探测最新）")
    parser.add_argument("--version", type=str, default=None, help="显式指定版本键（默认自然排序最高版本）")
    parser.add_argument("--check", action="store_true", help="仅比对输出结构化 Diff，存在差异时返回退出码 1")
    parser.add_argument("--write", action="store_true", help="将存在变更或新增的协议字典原子写回 --proto-dir")
    parser.add_argument("--force", action="store_true", help="配合 --write 强制重写全部 7 张表")
    parser.add_argument("--json-out", type=Path, default=None, help="将结构化 Diff 摘要写入指定 JSON 文件")
    args = parser.parse_args(argv)

    if args.check and args.write:
        parser.error("--check 与 --write 不能同时指定")

    act_path = locate_cache_file(args.cache, "activity_table.json")
    char_path = locate_cache_file(args.cache, "character_table.json")
    enemy_path = locate_cache_file(args.cache, "enemy_handbook_table.json")

    activity_table = json.loads(act_path.read_text(encoding="utf-8"))
    character_table = json.loads(char_path.read_text(encoding="utf-8"))
    enemy_handbook = json.loads(enemy_path.read_text(encoding="utf-8"))

    generated = build_proto_tables(
        activity_table,
        character_table,
        enemy_handbook,
        activity_id=args.activity,
        version_key=args.version,
    )
    diff_report = diff_proto_tables(args.proto_dir, generated)
    if args.json_out is not None:
        _atomic_write_json(args.json_out, diff_report, compact=False)

    print(format_diff_text(diff_report))

    if args.write:
        written = write_proto_tables(args.proto_dir, generated, force=bool(args.force))
        print(f"已原子写回 {len(written)} 张协议字典至 {args.proto_dir}（跳过 {len(PROTO_FILENAMES) - len(written)} 张未变更表）")
        return 0

    return 1 if diff_report["has_diff"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
