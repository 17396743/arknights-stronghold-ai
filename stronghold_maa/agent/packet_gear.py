"""Positive evidence for a solo consumable that changes several slots at once."""
from __future__ import annotations

from collections import Counter


def _ids(board, bench, bag, deployed, waiting, loose):
    """Only a named summon in reserve can share its deployed owner's id."""
    if board.keys() != deployed.keys() or bench.keys() != waiting.keys() or bag.keys() != loose.keys():
        return None
    owners = {deployed[cell]: row.get("name") for cell, row in board.items()}
    ids = [*deployed.values(), *loose.values()]
    for i, row in bench.items():
        uid = waiting[i]
        if row.get("is_summon"):
            if not owners.get(uid) or row.get("name") != owners[uid] + "·召唤物":
                return None
        else:
            ids.append(uid)
    if any(type(i) is not int or i <= 0 for i in ids) or len(set(ids)) != len(ids):
        return None
    return set(ids)


def _full_frame(r, event, st, *, promo):
    """No implicit slots or cached data. Use one new, complete personal inventory."""
    p = event.payload
    if (r.kind != "equip" or r.rejected or r.promo or r.interrupted(st) or not r.seat
            or not r.gear_mode.startswith("mode_single") or r.gear_mode != st.mode_id
            or p.get("mode_id") != r.gear_mode or event.seq <= r.gear_seq
            or not (p.get("seat") == p.get("my_seat") == st.my_seat == r.seat)
            or p.get("round_num") != r.round or st.is_spectating or st.decision_active
            or st.is_question_round or not st.roster_known or not st.is_rest_phase
            or p.get("is_rest_phase") is not True or p.get("roster_known") is not True
            or p.get("inventory_observed") is not True or p.get("incremental")
            or p.get("error") or p.get("unknown_ids") or p.get("is_spectating")
            or p.get("is_battle") or p.get("is_ready") or p.get("is_decision_phase")
            or p.get("is_question_round") or p.get("ok") is False or p.get("success") is False
            or p.get("in_promo_pick") is not promo or st.in_promo_pick is not promo
            or type(st.money) is not int or st.money != p.get("money")
            or type(st.level) is not int or st.level != p.get("level")
            or p.get("overflow_bench") or st.overflow_bench or r.gear_overflow
            or r.slot not in r.bag or not r.bag[r.slot].get("name")):
        return False
    old = _ids(r.board, r.bench, r.bag, r.board_entity_ids, r.bench_entity_ids, r.equip_entity_ids)
    new = _ids(st.board_units, st.bench_units, st.equip_bag,
               st.board_entity_ids, st.bench_entity_ids, st.equip_entity_ids)
    if not old or new is None or r.equip_entity_ids[r.slot] in new:
        return False
    for k, records, ids in (("units", st.board_units, st.board_entity_ids),
                            ("bench", st.bench_units, st.bench_entity_ids),
                            ("equip_bag", st.equip_bag, st.equip_entity_ids),
                            ("shop_cards", st.shop_cards, None)):
        rows = p.get(k)
        if not isinstance(rows, list) or len(rows) != len(records):
            return False
        remaining = set(records)
        for row in rows:
            if not isinstance(row, dict) or not row.get("name") or row.get("removed") or row.get("uncertain"):
                return False
            pos = (row.get("col"), row.get("row")) if k == "units" else row.get("slot")
            if (pos not in remaining or row["name"] != records[pos].get("name")
                    or row.get("occupied") is False):
                return False
            remaining.remove(pos)
            if ids is None:
                if (row.get("bought") or type(row.get("price")) is not int
                        or row["price"] != records[pos].get("price")
                        or (row["price"] != 0 if promo else row["price"] <= 0)):
                    return False
            elif (row.get("entity_id") != ids[pos]
                  or row.get("elite") is not records[pos].get("elite", False)
                  or bool(row.get("is_summon")) != bool(records[pos].get("is_summon"))
                  or (k != "equip_bag" and row.get("equip_items") != records[pos].get("equip_items"))):
                return False
    return bool(st.shop_cards)


def consumed_in_paid_shop(receipt, event, state):
    # The caller has already authenticated a 306 or full non-incremental 354.
    # This only permits resynchronisation. Never replay or credit the failed use.
    return receipt is not None and _full_frame(receipt, event, state, promo=False)


def communicator_gift_frame(r, event, st):
    """One new reserve and a new item in the exact slot of the consumed device."""
    if (event.kind != "round_sync" or event.payload.get("source_msg") != 306
            or st.is_coop_mode or not _full_frame(r, event, st, promo=False)
            or r.money != st.money or r.level != st.level or r.free != st.free_refreshes
            or r.frozen != st.frozen or r.shop != st.shop_cards
            or r.board != st.board_units or r.board_entity_ids != st.board_entity_ids
            or r.bag.keys() != st.equip_bag.keys() or r.slot not in st.equip_bag):
        return False
    added = st.bench_units.keys() - r.bench.keys()
    if len(added) != 1:
        return False
    pos, = added
    unit = st.bench_units[pos]
    old_ids = (set(r.board_entity_ids.values()) | set(r.bench_entity_ids.values())
               | set(r.equip_entity_ids.values()))
    if (unit.get("is_stand_in") or unit.get("name") in r.recruit_merges
            or st.bench_entity_ids[pos] in old_ids or st.equip_entity_ids[r.slot] in old_ids
            or st.equip_entity_ids[r.slot] == st.bench_entity_ids[pos]):
        return False
    return all(st.equip_bag[i] == old and st.equip_entity_ids[i] == r.equip_entity_ids[i]
               for i, old in r.bag.items() if i != r.slot)


def communicator_promotion(r, event, st):
    """Two normal copies + recruit -> elite, free offer, exactly the detached gear."""
    if (not r.recruit_merges or event.kind != "round_sync" or event.payload.get("source_msg") != 306
            or not _full_frame(r, event, st, promo=True) or set(st.shop_cards) != {3, 4, 5}
            or len({v.get("name") for v in st.shop_cards.values() if v.get("kind") == "operator"}) != 3
            or r.money != st.money or r.level != st.level or r.free != st.free_refreshes
            or r.frozen != st.frozen):
        return False
    old, new = {**r.board, **r.bench}, {**st.board_units, **st.bench_units}
    old_ids = {**r.board_entity_ids, **r.bench_entity_ids}
    new_ids = {**st.board_entity_ids, **st.bench_entity_ids}
    # A coalesced move or unrelated replacement is still ambiguous.
    if not new.keys() < old.keys() or len(old) != len(new) + 1:
        return False
    changed = [k for k in new if new[k] != old[k] or new_ids[k] != old_ids[k]]
    if len(changed) != 1:
        return False
    keep, gone = changed[0], next(iter(old.keys() - new.keys()))
    elite = new[keep]
    name = elite.get("name")
    prior_ids = set(old_ids.values()) | set(r.equip_entity_ids.values())
    if (name not in r.recruit_merges or not elite.get("elite") or elite.get("is_summon")
            or elite.get("is_stand_in") or elite.get("equip_items") or elite.get("equips")
            or new_ids[keep] in prior_ids):
        return False
    returns = Counter()
    for pos in (keep, gone):
        unit = old[pos]
        items = unit.get("equip_items") or []
        if (unit.get("name") != name or unit.get("elite") or unit.get("is_summon")
                or unit.get("is_stand_in") or unit.get("equips", []) != [x.get("name") for x in items]):
            return False
        returns.update((x.get("name"), x.get("elite")) for x in items)
    for slot, item in r.bag.items():
        if slot != r.slot and (st.equip_bag.get(slot) != item
                              or st.equip_entity_ids.get(slot) != r.equip_entity_ids[slot]):
            return False
    added = set(st.equip_bag) - (set(r.bag) - {r.slot})
    return (r.slot in added and not prior_ids.intersection(st.equip_entity_ids[i] for i in added)
            and returns == Counter((st.equip_bag[i]["name"], st.equip_bag[i].get("elite")) for i in added))
