"""在已核对的本席位账本上给滑动指令找落点。此模块不触发任何输入。"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

from .commander_skills import paid_refresh_requested
from .strategy_skills import StrategySkillSpec, perform


# 这三条指令会移除原干员。只替代模型已经批准、目标完全一致的出售。
REPLACES_SALE = frozenset({"band_sell", "band_yan2", "band_mess"})
SHOP_CHANGES = frozenset({"band_transfer", "band_iberia", "band_pudd"})
# 模型可能用完最后一金才结束采购。这三种指令可以占用该次刷新预算。
_LAST_COIN = frozenset({"band_pudd", "band_evolve", "band_treasure"})


def drag_window(sid: str, kind: str) -> bool:
    if sid in REPLACES_SALE:
        return kind == "sell"
    if sid in ("band_transfer", "band_iberia"):
        return kind in ("refresh", "end")
    return kind == "end" or (kind == "refresh" and sid in _LAST_COIN)


def _can_use_last_coin(st, ledger, packet) -> bool:
    """只替代确定要花掉最后一金的普通刷新，不动免费机会、冻结商店或未核清的余额。"""
    if (getattr(st, "money", None) != 1 or ledger.get("money") != 1
            or getattr(packet, "money", None) not in (None, 1)
            or ledger.get("frozen") or getattr(packet, "frozen", False)
            or not paid_refresh_requested(st, "refresh", ledger, packet)):
        return False
    if getattr(packet, "strategy_command_cost_known", False) and packet.strategy_command_cost != 1:
        return False
    prices = {getattr(v, "refresh_cost", None) for v in (st, packet)} - {None}
    return prices == {1}


@lru_cache(maxsize=4)
def _traits(folder: Path):
    traits, equipment = {}, set()
    try:
        doc = json.loads((folder / "operators.json").read_bytes())
        for op in doc["operators"]:
            for elite, key in enumerate(("normal", "elite")):
                traits[op["name"], bool(elite)] = "\n".join(
                    t.get("traitDescription", "") for t in op.get(key, {}).get("traits", ()))
        doc = json.loads((folder / "equipment.json").read_bytes())
        for item in doc["equipment"]:
            texts = [item.get(k, {}).get("effectDescription", "") for k in ("normal", "elite")]
            if texts[0] and not any("销毁" in text for text in texts):
                equipment.add(item["name"])
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        # 未读到特质时，不推断获得时、休整期结束时、叠层上限或装备类型。
        pass
    return traits, equipment


def _name(row):
    return row.get("canonical_name") or row.get("name", "")


def active_bonds(q, catalog) -> dict[str, set[str]]:
    """同名只算一次；缺少可靠的在场人数时不推断阵营指令已激活/已被替换。"""
    members = defaultdict(set)
    for row in q.get("board", ()):
        name = _name(row)
        op = catalog.operators.get(name)
        if not op or row.get("uncertain") or row.get("is_summon"):
            continue
        for cov in op.all_covenants:
            members[cov].add(name)
    return members


def replaced_by_bond(sid, q, catalog) -> bool:
    cov = {"band_yan2": "炎", "band_kazimier": "卡西米尔", "band_egir": "阿戈尔"}.get(sid)
    return bool(cov and catalog and len(active_bonds(q, catalog)[cov]) >= 6)


def _shop_target(spec, st, q, catalog, equipment, kind):
    if (not getattr(st, "shop_expanded", False) or getattr(st, "frozen", False)
            or getattr(st, "shop_layout_conflict", "") or getattr(st, "in_promo_pick", False)):
        return None
    desired = "operator" if spec.target_scope == "shop_char" else "equipment"
    if desired == "equipment":
        if not any(len(row.get("items", ())) < 2 for row in q.get("board", ())):
            return None
    elif kind == "refresh" and (q.get("free") or getattr(st, "free_refreshes", 0)
                                or getattr(st, "refresh_cost", None) == 0):
        return None
    skip = set(getattr(st, "uncertain_shop_slots", ()) or ()) | set(getattr(st, "sold_shop_slots", ()) or ())
    candidates = []
    for slot, card in (getattr(st, "shop_cards", {}) or {}).items():
        if (type(slot) is not int or not 0 <= slot < 6 or slot in skip or getattr(card, "slot", slot) != slot
                or getattr(card, "kind", None) != desired or not getattr(card, "name", "")
                or any(getattr(card, k, False) for k in ("bought", "sold", "locked", "uncertain"))
                or getattr(card, "price", None) == 0):
            continue
        name = getattr(card, "canonical_name", "") or card.name
        if desired == "equipment":
            if name not in equipment:
                continue
            tier = 0
        else:
            op = catalog.operators.get(name)
            if not op or (spec.strategy_id == "band_iberia" and "伊比利亚" in op.core_covenants):
                continue
            tier = op.tier
        candidates.append((tier, -slot, card.name))
    if candidates:
        _, neg_slot, name = max(candidates)
        return dict(shop_slot=-neg_slot, name=name, kind=desired, theme=getattr(st, "theme", "terminal"))
    return None


def _tile_target(spec, q, catalog, tracker):
    mp = catalog.maps.get(q.get("map"))
    if not mp:
        return None
    occupied = {tuple(x["cell"]) for x in q.get("board", ()) if x.get("cell") is not None}
    placed = set(tracker.acted_tiles)
    candidates = []
    for c, r, high in q.get("tiles", ()):
        cell = (c, r)
        tile = mp.tiles.get(cell)
        if not tile or high or tile.is_high or cell in placed or cell in occupied:
            continue
        if spec.target_scope == "path":
            if not tile.on_route:
                continue
            # 优先多条路线的交点，后续落点尽量分散。
            gap = min((abs(c - x) + abs(r - y) for x, y in placed), default=0)
            score = (gap, tile.route_hits, -tile.dist_to_blue)
        else:
            # PASSABLE_AND_BUILDABLE。围栏可以站人但敌人无法通行，宝藏不能放在围栏上。
            if (not tile.on_route or tile.is_sealed_ground or cell in getattr(mp, "leader_cells", ())
                    or cell in tracker.treasures):
                continue
            # 优先路线较少、靠近保护目标的空地，避开多路敌人的交点。
            score = (-tile.route_hits, -tile.dist_to_blue)
        candidates.append((score, cell))
    if candidates:
        cell = max(candidates)[1]
        return dict(tile=cell, name=f"地块{cell}")
    return None


def _unit_target(spec, seat, catalog, traits, sale_uid, hand_free, blocked):
    q, sid = seat.state, spec.strategy_id
    board, bench = q.get("board", ()), q.get("bench", ())
    if sid == "band_copy" and hand_free < 1:
        return None
    if sid == "band_yan2" and hand_free < 1:
        return None
    if sid == "band_breakaway" and (not bench or q.get("unknown_bench")):
        return None
    if sid in REPLACES_SALE and type(sale_uid) is not int:
        return None
    bonds = active_bonds(q, catalog)
    active = {cov for cov, names in bonds.items() if len(names) >= catalog.cov_threshold.get(cov, 99)}
    mp = catalog.maps.get(q.get("map"))
    candidates = []
    for row in (*board, *bench):
        uid = row.get("uid")
        if (type(uid) is not int or ("unverified", uid) in blocked or ("strategy_skill", uid) in blocked
                or uid not in seat.pieces or not row.get("name")):
            continue
        p = seat.pieces[uid]
        if (_name(p) != _name(row) or any(p.get(k) for k in ("uncertain", "is_summon", "locked"))
                or p.get("cell") != row.get("cell") or p.get("slot") != row.get("slot")):
            continue
        on_board = "cell" in p
        if on_board and (not mp or tuple(p["cell"]) not in mp.tiles
                         or tuple(p["cell"]) in getattr(seat, "unknown_board", ())):
            continue
        op = catalog.operators.get(_name(p))
        if not op:
            continue
        elite = bool(p.get("elite"))
        items = len(p.get("items") or ())
        desc = traits.get((op.name, elite), "")
        value = (op.tier, elite, items, on_board)
        if sid in REPLACES_SALE:
            if (uid != sale_uid or elite or items or p.get("is_stand_in") or (on_board and len(board) <= 1)
                    or (sid == "band_mess" and op.tier >= 6)
                    or (sid == "band_yan2" and "炎" in op.core_covenants)):
                continue
        elif sid == "band_gain":
            if "<获得时>" not in desc:
                continue
            value = (elite, op.tier, on_board)
        elif sid == "band_prepfin":
            if "<休整期结束时>" not in desc or (not on_board and "整备区也生效" not in desc):
                continue
        elif sid == "band_jenga":
            n = len(set(op.all_covenants) & active)
            if not n:
                continue
            value = (n, *value)
        elif sid == "band_copy":
            if q["round"] < 8 and op.tier < 4 and not elite:
                continue
            value = (op.tier + 2 * elite + items, *value)
        elif sid in ("band_upgrade", "band_evolve"):
            if elite or not on_board or (sid == "band_upgrade" and q["round"] < 8 and op.tier < 4):
                continue
            value = (op.tier, items, op.elite_power - op.normal_power)
        elif not on_board:
            continue
        elif sid == "band_limit":
            if "<战斗中>" not in desc or "叠加" not in desc or "至多" not in desc:
                continue
            value = (len(set(op.all_covenants) & active), *value)
        elif sid == "band_shield":
            speed = (op.e_aspd / max(.1, op.e_interval)) if elite else (op.n_aspd / max(.1, op.n_interval))
            value = (not op.is_healer, speed, *value)
        elif sid == "band_survive":
            value = (mp.tiles[tuple(p["cell"])].on_route, op.is_melee, *value)
        elif sid == "band_breakaway":
            reserve = max(bench, key=lambda x: x["slot"])
            other = catalog.operators.get(_name(reserve))
            if (not other or items or elite or not mp.tiles[tuple(p["cell"])].on_route
                    or (other.tier, bool(reserve.get("elite"))) <= (op.tier, elite)):
                continue
            value = (-op.tier,)
        else:
            continue
        candidates.append((value, uid, p))
    if candidates:
        return max(candidates, key=lambda x: x[:2])[2]
    return None


def choose_drag_target(spec: StrategySkillSpec, *, seat, st, catalog, tracker, kind: str,
                       hand_free: int, sale_uid=None, blocked=(), packet=None):
    """按真实显示账本返回唯一的落点。未确定的卡位、单位和地图保持原样。"""
    if (not catalog or not seat or spec.interaction != "drag_target" or not drag_window(spec.strategy_id, kind)
            or "strategy_skill" in blocked or getattr(st, "in_promo_pick", False)
            or replaced_by_bond(spec.strategy_id, seat.state, catalog)):
        return None
    if (kind == "refresh" and spec.strategy_id in _LAST_COIN
            and (spec.cost != 1 or not _can_use_last_coin(st, seat.state, packet))):
        return None
    if spec.target_scope in ("ground", "path"):
        target = _tile_target(spec, seat.state, catalog, tracker)
    else:
        traits, equipment = _traits(Path(catalog.data_dir))
        if spec.target_scope in ("shop_char", "shop_equip"):
            target = _shop_target(spec, st, seat.state, catalog, equipment, kind)
        else:
            target = _unit_target(spec, seat, catalog, traits, sale_uid, hand_free, blocked)
    if target and perform(None, spec, target, expanded=bool(getattr(st, "shop_expanded", False)), preview=True):
        return target
    return None
