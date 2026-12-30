"""Single-player checks for immediate losses and redundant reserve equipment."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

# Do not infer 'no benefit' from a missing/unknown trigger or translated name.
_DELAYED = {"SERVER_PREP_START", "SERVER_PREP_FIN", "IN_BATTLE",
            "SERVER_BATTLE_FIN", "SERVER_REFRESH_SHOP"}


@lru_cache(maxsize=32)
def _last_playable(root: Path, mode_id: str) -> int | None:
    # A boss may unlock a hidden fight. Never treat the main boss as the
    # end if another round is present in this version's rule table.
    modes = json.loads((root / "data/config.json").read_bytes())["modes"]
    mode = modes[mode_id]
    if (mode["type"] != "SINGLE" or mode["modeId"] != mode_id
            or not mode_id.removeprefix("mode_single_").isdecimal()):
        return None
    main, hidden = mode["lastRound"], mode["hiddenRound"]
    if type(main) is not int or main < 1:
        return None
    if hidden is not None and (type(hidden) is not int or hidden <= main):
        return None
    final = hidden if hidden is not None else main
    if set(mode["rounds"]) != {str(i) for i in range(1, final + 1)}:
        return None
    return final


def terminal_round(brain, mode_id, round_num) -> bool:
    try:
        return (type(round_num) is int and mode_id.startswith("mode_single_")
                and round_num == _last_playable(Path(brain._asset_root), mode_id))
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return False


@lru_cache(maxsize=4)
def _rules(root: Path, *, battle_only=False):
    cards = json.loads((root / "data/chess.json").read_bytes())
    triggers = json.loads((root / "data/garrisons.json").read_bytes())
    delayed, next_income, seen, counters = {}, {}, set(), set()
    for op in cards.values():
        name = op.get("name")
        if not name or op.get("isDiy"):
            continue
        effects = [triggers.get(key, {}) for key in op.get("garrisonIds") or ()]
        # Gross spending and acquisitions can earn layers on another unit.
        # The shop balance and the purchased unit's own trigger cannot rule this out.
        if any(fx.get("effectType") == "SERVER_ADD_BOND_ROUND_COIN_COST"
               or fx.get("effectKey") == "SERVER_ADD_BOND_ROUND_COIN_COST"
               or (fx.get("bbStr") or {}).get("add_method") in {"round_gain_char", "round_coin_cost"}
               or any(p in (fx.get("desc") or "") for p in
                      ("每获得", "每购买", "每售出", "获得过", "购买干员", "售出干员",
                       "每消耗", "已消耗", "每花费", "累计消费"))
               for fx in effects):
            counters.add(name)
        if op.get("isGolden") or op.get("chessType") not in {"NORMAL", "PRESET"}:
            continue
        if name in seen:
            delayed.pop(name, None)
            next_income.pop(name, None)
            continue
        seen.add(name)
        if not effects or type(op.get("sellPrice")) is not int or op["sellPrice"] < 0:
            continue
        allowed = {"IN_BATTLE"} if battle_only else _DELAYED
        if all(fx.get("eventType") in allowed for fx in effects):
            delayed[name] = op["sellPrice"]
        elif all(fx.get("eventType") == "SERVER_CHESS_SOLD"
                 and fx.get("effectType") == "SERVER_ONCE_GOLD"
                 and "下回合" in (fx.get("desc") or "") for fx in effects):
            next_income[name] = op["sellPrice"]
    return delayed, next_income, counters


def would_resell(brain, seat, st, choice, *, held_refresh=True, last_round=False, after_roll=False) -> bool:
    """Check the same loss in all possible slots, with optional last-coin refresh probes.

    Reads the current table and ranks isolated inputs. Never observe a hypothetical
    state, advance the real turn counters, or generate a transaction/receipt.
    """
    if (choice.kind != "buy" or getattr(brain, "variant", None) != "uabq_gf_split"
            or getattr(brain, "_economy_model", None) is not None):
        return False
    try:
        q = seat.state
        if (q["promo"] or q["band"] != "band_bonus" or q.get("unknown_bench")
                or q.get("unknown_bag") or seat.unknown_board or q.get("strategy_skill_ready")
                or q["round"] != st.round_num or q["money"] != st.money):
            return False
        card = st.shop_cards[choice.slot]
        idx, price = choice.raw["idx"], choice.raw["price"]
        if (card.kind != "operator" or card.price != price or seat.slots.get(idx) != choice.slot
                or type(price) is not int or price > q["money"]):
            return False
        (offer,) = (v for v in q["shop"] if v["idx"] == idx)
        name = offer["name"]
        if offer["kind"] != "operator" or card.name != name:
            return False
        delayed, next_income, counters = _rules(Path(brain._asset_root), battle_only=after_roll)
        sale = delayed.get(name)
        if last_round and not after_roll and sale is None:
            sale = next_income.get(name)
        if sale is None or price <= sale:
            return False
        if any(p["name"] == name or p["name"] in counters for p in q["board"] + q["bench"]):
            return False
        occupied = {p["slot"] for p in q["bench"]}
        slots = set(range(10))
        if (len(occupied) != len(q["bench"]) or not occupied < slots
                or any(p["uid"] != 100 + p["slot"] for p in q["bench"])):
            return False
        if after_roll and (held_refresh or len(occupied) != 9 or price + 1 != q["money"]):
            return False
        for slot in sorted(slots - occupied):
            sim = deepcopy(q)
            uid = 100 + slot
            sim["bench"].append(dict(uid=uid, slot=slot, name=name, elite=False, items=[]))
            sim["bench"].sort(key=lambda p: p["slot"])
            sim["shop"].remove(offer)
            sim["money"] -= price
            for key in ("seed", "steps", "buys"):
                sim[key] += 1
            result = brain.runner.request("rank", sim)
            best = next((row for row in result["ranked"]
                         if not held_refresh or row["kind"] != "refresh"), {})
            if after_roll:
                # Two sensitivity checks with only information known before buying:
                # hide the whole shop, then keep only the unsold original offers.
                return (best.get("kind") == "refresh" and _plain_economy(result)
                        and _probe_sale(brain, sim, uid, [])
                        and _probe_sale(brain, sim, uid, sim["shop"]))
            if result.get("phase") != "econ" or best.get("kind") != "sell" or best.get("uid") != uid:
                return False
        return True
    except Exception:
        # An incomplete rule table, missing identity or failed lookahead cannot
        # justify discarding a live choice. Keep the original decision intact.
        return False


def _probe_sale(brain, bought, uid, shop):
    """Probe one paid refresh without reading future offers or changing the live state."""
    sim = deepcopy(bought)
    sim.update(shop=deepcopy(shop), money=0, refreshes=sim["refreshes"] + 1)
    for step in range(3):
        sim["steps"] += 1
        sim["seed"] += 1
        result = brain.runner.request("rank", sim)
        if not _plain_economy(result):
            return False
        row = result["ranked"][0]
        if row["kind"] == "sell":
            return row.get("uid") == uid
        if step == 2:
            return False
        # Only follow up to two no-cost actions on existing deployed units.
        # Neither action may involve the prospective purchase or change funds.
        board = {v["uid"]: v for v in sim["board"]}
        if row["kind"] == "link":
            src, dst = row["source"], row["target"]
            if src == dst or src not in board or dst not in board or src in sim["linked"]:
                return False
            sim["linked"] = sorted([*sim["linked"], src])
            sim["links"] = sorted([*sim["links"], [src, dst]])
        elif row["kind"] == "equip":
            unit = board[row["target"]]
            item, = sim["bag"]
            if (unit["items"] or item["uid"] != row["item"]
                    or (item["name"], item["elite"]) not in _passive_gear(
                        Path(brain._asset_root), include_cold=True)):
                return False
            unit["items"].append(dict(name=item["name"], elite=item["elite"]))
            sim["bag"].clear()
        else:
            return False
    return False


def _plain_economy(result):
    flags = result["uabq_gf"]
    return result["phase"] == "econ" and all(
        flags[k] is False for k in ("pref_active", "emergency_override", "strong_diy_bias_applied")
    )


def refresh_before_loss(brain, seat, st, packet, choice, history, options, buy_action):
    """Break a near tie in favor of the runner's legal refresh, never force a sale."""
    if (history is None or options.get("preview") or options.get("locked")
            or options.get("rejected_equips") or not options.get("auto_equip", True)):
        return None
    try:
        q = seat.state
        if (len(q["bench"]) != 9 or len(q["board"]) != q["cap"] or not q["cap"]
                or len(packet.bench_units) != 9 or len(packet.board_units) != len(q["board"])
                or any(u.get("is_stand_in") or u.get("is_summon")
                       for group in (packet.bench_units, packet.board_units) for u in group.values())
                or any(packet.bench_units[u["slot"]].get("name") != u["name"]
                       or not packet.bench_entity_ids.get(u["slot"]) for u in q["bench"])
                or packet.shop_cards[choice.slot].get("is_stand_in")
                or packet.shop_cards[choice.slot].get("bought")
                or packet.shop_cards[choice.slot]["price"] != choice.raw["price"]
                or packet.shop_cards[choice.slot]["name"] != st.shop_cards[choice.slot].name
                or packet.overflow_bench or packet.hand_full or q["frozen"] or q["free"]
                or packet.free_refreshes or packet.frozen or packet.strategy_skill_ready
                or st.refresh_cost not in (1, None) or packet.refresh_cost not in (1, None)
                or q["money"] != packet.money or q["money"] != choice.raw["price"] + 1
                or not 0 < q["refreshes"] < 12
                or q["benched"] or q["linked"] or q["links"]):
            return None
        original = brain.last_decision
        order = original["order"]
        first, second = order["rows"][:2]
        # Conservative tie-break: dominant top pair within five percentage points.
        if (order["status"] not in ("normal", "off") or first["kind"] != "buy"
                or first["label"] != choice.label or first["outcome"] != "selected"
                or second["kind"] != "refresh" or second["outcome"] != "available"
                or second["probability"] < .40
                or not 0 <= first["probability"] - second["probability"] <= .05
                or brain.runner._get_live_prefs()["pref_bonds"]
                or not would_resell(brain, seat, st, choice, held_refresh=False, after_roll=True)):
            return None
        old_history, advice = brain._decision_history, brain.advice_limits
    except Exception:
        return None
    accepted = False
    try:
        brain._decision_history = history
        alt = brain.decide(seat, st, blocked={buy_action}, **options)
        if (alt.kind != "refresh" or alt.label != second["label"]
                or brain.runner._get_live_prefs()["pref_bonds"]):
            return None
        brain.last_decision["reason"] = "啊噗噜派买卖复核，买入占满整备且刷新后两种推演都优先卖回，先刷新"
        accepted = True
        return alt
    except Exception:
        return None
    finally:
        if not accepted:
            brain.last_decision, brain._decision_history, brain.advice_limits = original, old_history, advice


def _merge_roster(board, deployed, bench, waiting):
    """Map each ordinary operator ID to a slot, name and promotion status."""
    units = {}
    for pieces, ids in ((board, deployed), (bench, waiting)):
        if pieces.keys() != ids.keys():
            return None
        for pos, row in pieces.items():
            if row.get("is_summon"):
                return None
            uid = ids[pos]
            if (type(uid) is not int or uid <= 0 or uid in units or not row.get("name")
                    or row.get("uncertain") or row.get("removed") or row.get("is_stand_in")
                    or type(row.get("elite")) is not bool):
                return None
            units[uid] = (pos, row["name"], row["elite"])
    return units


def release_merged_recalls(brain, receipt, event, st) -> int:
    """Retire a recalled operator's slot lock only after a confirmed merge.

    The economy bridge uses 100 + slot as its reserve UID. A promotion may
    consume the recalled operator without a sale or field action. Its empty
    spot can then be filled by an unrelated free pick in the same turn.
    """
    marks = getattr(brain, "benched", None)
    if (getattr(brain, "variant", None) != "uabq_gf_split" or not isinstance(marks, set)
            or not marks or event is None or receipt.kind not in ("buy", "equip", "sell")):
        return 0
    try:
        p = event.payload
        if (receipt.rejected or receipt.interrupted(st) or st.is_coop_mode
                or not str(st.mode_id).startswith("mode_single_") or p.get("mode_id") != st.mode_id
                or not receipt.seat or p.get("seat") != receipt.seat or p.get("my_seat") != receipt.seat
                or p.get("round_num") != receipt.round or not receipt.gear_seq < event.seq == st.last_seq
                or not st.roster_known or not st.is_rest_phase or st.is_spectating or st.decision_active
                or st.is_question_round or receipt.gear_overflow or st.overflow_bench or p.get("overflow_bench")
                or p.get("roster_known") is not True or p.get("inventory_observed") is not True
                or p.get("is_rest_phase") is not True or p.get("incremental") or p.get("error")
                or p.get("unknown_ids") or p.get("is_battle") or p.get("is_ready") or p.get("is_spectating")
                or p.get("is_question_round") or p.get("is_decision_phase")
                or p.get("view_seat") not in (None, st.my_seat)
                or p.get("success") is False or p.get("ok") is False):
            return 0
        if not ((event.kind == "action_ack" and p.get("source_msg") == 354
                 and p.get("action") == receipt.kind and p.get("incremental") is False)
                or (event.kind == "round_sync" and p.get("source_msg") == 306)):
            return 0
        vacant = {k for k in receipt.bench.keys() - st.bench_units.keys()
                  if type(k) is int and 0 <= k < 10 and 100 + k in marks}
        if not vacant:
            return 0
        before = _merge_roster(receipt.board, receipt.board_entity_ids, receipt.bench, receipt.bench_entity_ids)
        after = _merge_roster(st.board_units, st.board_entity_ids, st.bench_units, st.bench_entity_ids)
        if not before or not after:
            return 0
        # Don't trust missing rows in a partial projection or an older receipt.
        for key, ids in (("units", st.board_entity_ids), ("bench", st.bench_entity_ids)):
            rows = p.get(key)
            if not isinstance(rows, list) or len(rows) != len(ids):
                return 0
            remaining = set(ids)
            for row in rows:
                pos = (row["col"], row["row"]) if key == "units" else row["slot"]
                if pos not in remaining or row["entity_id"] != ids[pos] or row.get("uncertain"):
                    return 0
                remaining.remove(pos)
                if row.get("is_summon") or row.get("removed") or row.get("occupied") is False:
                    return 0
                if after.get(ids[pos]) != (pos, row["name"], row["elite"]):
                    return 0
        gone, added = before.keys() - after.keys(), after.keys() - before.keys()
        if receipt.kind == "sell":
            sold = (receipt.board_entity_ids.get(receipt.origin) if receipt.origin is not None
                    else receipt.bench_entity_ids.get(receipt.slot))
            if sold not in gone:
                return 0
            gone.remove(sold)
        if len(gone) != 2 or len(added) != 1:
            return 0
        new_id, = added
        _, name, elite = after[new_id]
        if not elite or any(before[k][1:] != (name, False) for k in gone):
            return 0
        retired = {100 + k for k in vacant if receipt.bench_entity_ids.get(k) in gone}
    except (AttributeError, KeyError, TypeError, ValueError):
        return 0
    marks.difference_update(retired)
    return len(retired)


@lru_cache(maxsize=4)
def _passive_gear(root: Path, *, include_cold=False):
    """Permanent combat SP buffs, optionally cold. No coupon, currency or trait."""
    items = json.loads((root / "data/items.json").read_bytes())
    effects = json.loads((root / "data/effects.json").read_bytes())
    abilities = {("env_gbuff_new_with_verify", frozenset({"sp_recovery_per_sec"})),
                 ("env_gbuff_new_with_verify", frozenset({"sp_each_person"})),
                 ("char_dynamic_ability_new", frozenset({"at_root", "sp"}))}
    if include_cold:
        abilities.add(("env_gbuff_new_with_verify", frozenset({"prob", "cold"})))
    known, seen = set(), set()
    for x in items.values():
        key = (x.get("name"), x.get("isGolden"))
        if key in seen:
            known.discard(key)
            continue
        seen.add(key)
        fx = effects.get(x.get("effectId"), {})
        buffs = fx.get("buffs") or []
        if (not key[0] or type(key[1]) is not bool or x.get("itemType") != "EQUIP"
                or x.get("duration") != -1 or x.get("canGiveBond") is not False
                or x.get("givePowerId") or x.get("requiresBondId")
                or fx.get("effectType") != "EQUIP" or fx.get("counterType") != "NONE"
                or fx.get("name") != key[0] or len(buffs) != 1):
            continue
        buff, = buffs
        if (buff.get("countType") == "NONE"
                and (buff.get("key"), frozenset(buff.get("bb") or ())) in abilities):
            known.add(key)
    return known


def without_returned_gear(brain, seat, st, packet, choice, history, options):
    """Skip one equip gesture only when both model rankings sell this same reserve.

    The original top non-equipment action must be the same legal sale as the
    top action with the item attached. No sale is synthesized from a prediction.
    """
    if (history is None or options.get("preview") or not options.get("auto_equip", True)
            or options.get("locked") or options.get("rejected_equips")
            or getattr(brain, "_economy_model", None) is not None):
        return None
    try:
        q = seat.state
        if (q["promo"] or q["band"] != "band_bonus" or seat.unknown_board or q.get("unknown_bench")
                or q.get("unknown_bag") or q.get("strategy_skill_ready") or packet.overflow_bench
                or q["round"] != st.round_num or not q["money"] == st.money == packet.money):
            return None
        original = brain.last_decision
        first_other = next(row for row in original["order"]["rows"]
                           if row["kind"] != "equip" and row["outcome"] == "available")
        if (first_other["kind"] != "sell" or original["label"] != choice.label
                or original["order"]["status"] not in ("normal", "off")):
            return None
        item, = q["bag"]
        i, uid = item["slot"], choice.raw["target"]
        unit, = (u for u in q["bench"] if u["uid"] == uid)
        pos = unit["slot"]
        physical, target = packet.equip_bag[i], packet.bench_units[pos]
        if (uid != 100 + pos or unit["items"] or unit["elite"] or target.get("elite")
                or target.get("name") != unit["name"] or target.get("is_summon")
                or target.get("equips") or target.get("equip_items") or target.get("is_stand_in")
                or not packet.bench_entity_ids.get(pos) or not packet.equip_entity_ids.get(i)
                or len(packet.equip_bag) != 1 or item["uid"] != choice.raw["item"] or choice.slot != i
                or physical["name"] != item["name"] or physical["elite"] != item["elite"]
                or (item["name"], item["elite"]) not in _passive_gear(Path(brain._asset_root))):
            return None
        sim = deepcopy(q)
        sim["bag"].clear()
        next(u for u in sim["bench"] if u["uid"] == uid)["items"].append(
            {"name": item["name"], "elite": item["elite"]})
        sim["seed"] += 1
        sim["steps"] += 1
        post = brain.runner.request("rank", sim)
        top = post["ranked"][0]
        if post["phase"] != "econ" or top["kind"] != "sell" or top.get("uid") != uid:
            return None
        old_history, advice = brain._decision_history, brain.advice_limits
    except Exception:
        return None

    # Request the real alternative from the normal executor, preserving the
    # user's settings. Restore both the UI and the history on any disagreement.
    accepted = False
    try:
        brain._decision_history = history
        alt = brain.decide(seat, st, blocked=set(), **{**options, "auto_equip": False})
        if alt.kind != "sell" or alt.raw.get("uid") != uid or alt.label != first_other["label"]:
            return None
        brain.last_decision["reason"] = "啊噗噜派穿装复核，穿装前后均优先售出同一整备干员，保留背包原装备"
        accepted = True
        return alt
    except Exception:
        return None
    finally:
        if not accepted:
            brain.last_decision, brain._decision_history, brain.advice_limits = original, old_history, advice
