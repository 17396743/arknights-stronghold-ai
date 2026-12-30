"""A new player inventory can invalidate a gesture without proving it succeeded."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.packet_capture import PacketEvent
from agent.alphaark_policy import AlphaArkBrain
from agent.packet_receipts import PendingReceipt
from test_coop_refresh_resume import inventory
from test_packet_step_guard import delayed_refresh


def unit(name, uid, pos, *items):
    at = dict(col=pos[0], row=pos[1], facing="right") if isinstance(pos, tuple) else dict(slot=pos)
    return dict(name=name, entity_id=uid, occupied=True, elite=False, equips=list(items),
                equip_items=[dict(name=item, elite=True) for item in items], **at)


def solo(seq, **changes):
    before = seq == 10
    other = unit("安洁莉娜", 75, 5)
    wolf = dict(unit("伺夜·召唤物", 50, 8), is_summon=True)
    bench = [other, wolf, unit("伊桑", 74, 4)] if before else [other, wolf]
    data = dict(round_num=9, mode_id="mode_single_20", in_promo_pick=False, level=4,
                units=[unit("伺夜", 50, (0, 2)), unit("复奏", 56, (1, 1) if before else (0, 3))],
                bench=bench, balance=3 if before else 4)
    return inventory(seq, **{**data, **changes})


def coop(seq, **changes):
    tea = "萨尔贡浓茶"
    bag = [dict(name=tea, entity_id=755, elite=True, slot=4, kind="equipment", occupied=True)]
    data = dict(round_num=13, balance=0, in_promo_pick=False, level=4,
                units=[unit("薇薇安娜", 883, (4, 1), tea),
                       unit("佩佩", 761, (3, 1), *([tea] if seq != 10 else []))],
                equip_bag=bag if seq == 10 else [])
    return inventory(seq, **{**data, **changes})


def pending(frame=solo, *, start=True):
    bridge, control = delayed_refresh()
    pf = bridge.pf
    pf._receipt_wait = None
    pf._consume_events([frame(10)])
    pf.source.restart_stream = Mock(return_value=(True, ""))
    pf.source.poll_events.return_value = []
    pf.brain.apply_shadow_action = Mock()
    r = PendingReceipt(pf.state, "sell", slot=4, name="伊桑") if frame is solo else (
        PendingReceipt(pf.state, "equip", slot=4, recipient=(4, 1)))
    if start:
        pf._guard_wait("timeout", None, receipt=r, choice=SimpleNamespace(raw={}))
    return bridge, pf, control, r


@pytest.mark.parametrize("stage", ["before_wait", "waiting", "reconnected", "twice", "manual"])
def test_sold_unit_gone_after_player_moved_another_unit(stage):
    _, pf, control, r = pending(start=stage != "before_wait")
    if stage in ("reconnected", "twice"):
        pf._receipt_wait.started_mono -= 4
        assert pf._still_waiting(None)
        if stage == "twice":
            pf._receipt_wait.last_reconnect_mono -= 3
            assert pf._still_waiting(None)
    if stage == "manual":
        control["paused"] = True
    event = solo(11)
    event.payload.pop("mode_id")  # 306 can rely on the already confirmed mode
    pf._consume_events([event])
    if stage == "before_wait":
        pf._guard_wait("timeout", None, receipt=r, choice=SimpleNamespace(raw={}))
    w = pf._receipt_wait
    assert w.resynced and not w.confirmed
    if stage == "manual":
        assert pf._still_waiting(None)
        control.update(paused=False, pending_commands=[1])
        assert pf._still_waiting(None)
        control.update(pending_commands=[])
    assert not pf._still_waiting(None)
    assert not pf._still_waiting(None) and pf._receipt_wait is None
    pf.brain.record.assert_not_called()
    pf.brain.apply_shadow_action.assert_not_called()
    assert pf.trace.actions_executed == 0 and pf.state.money == 4
    assert pf._sale_hold == (pf.state.match_epoch, 9) and pf.trace.retired_drags == 1
    assert 4 not in pf.state.bench_units and pf.state.board_entity_ids[(0, 3)] == 56


@pytest.mark.parametrize("case", [
    "wrong_seat", "foreign", "spectating", "ready", "decision", "battle", "promo", "round",
    "incremental", "unknown", "duplicate_uid", "duplicate_slot", "cache", "stale", "missing_id",
    "missing_inventory", "rejected", "empty_slot_only", "same_seller", "on_board", "renumbered",
    "summon_unknown", "wrong_mode", "wrong_kind", "bad_shop", "no_original_id", "error",
])
def test_ambiguous_inventory_does_not_unblock_a_sale(case):
    _, pf, _, r = pending()
    pf._receipt_wait.resync_after = 10
    event = solo(11)
    p = event.payload
    p.update(dict(wrong_seat=dict(seat=1), foreign=dict(view_seat=1), spectating=dict(is_spectating=True),
                  ready=dict(is_ready=True), decision=dict(is_decision_phase=True), battle=dict(is_battle=True),
                  promo=dict(in_promo_pick=True), round=dict(round_num=8), incremental=dict(incremental=True),
                  unknown=dict(unknown_ids=[71]), cache=dict(restored_from_cache=True),
                  missing_inventory=dict(inventory_observed=False), empty_slot_only=dict(money=3),
                  wrong_mode=dict(mode_id="mode_multi_abyss"), wrong_kind=dict(source_msg=328),
                  bad_shop=dict(shop_cards=[]), error=dict(success=False)).get(case, {}))
    if case == "duplicate_uid":
        p["bench"].append(unit("奥斯塔", 75, 6))
    if case == "duplicate_slot":
        p["bench"].append(unit("奥斯塔", 76, 5))
    if case == "missing_id":
        p["units"][0].pop("entity_id")
    if case == "summon_unknown":
        p["bench"][1]["entity_id"] = 900
    if case == "stale":
        pf._receipt_wait.after_seq = event.seq
    if case == "rejected":
        r.rejected = True
    if case == "no_original_id":
        r.bench_entity_ids.pop(4)
    if case in ("same_seller", "renumbered"):
        p["bench"].append(unit("伊桑", 74, 4 if case == "same_seller" else 7))
    if case == "on_board":
        p["units"].append(unit("伊桑", 74, (2, 1)))
    pf._consume_events([event])
    assert not pf._receipt_wait.confirmed and not pf._receipt_wait.resynced
    assert pf._still_waiting(None)
    pf.brain.apply_shadow_action.assert_not_called()


def test_exact_late_sale_still_has_priority_and_is_recorded_once():
    _, pf, _, r = pending()
    pf._consume_events([solo(11, units=solo(10).payload["units"])])
    assert pf._receipt_wait.confirmed and not pf._receipt_wait.resynced
    assert not pf._still_waiting(None) and not pf._still_waiting(None)
    pf.brain.record.assert_called_once_with("sell", uid=None)
    assert pf._sale_hold is None and pf.trace.retired_drags == 0


@pytest.mark.parametrize("case", ["different", "empty", "original", "wrong_grade", "retained", "missing_target"])
def test_consumed_gear_must_be_accounted_for(case):
    _, pf, _, r = pending(coop)
    pf._receipt_wait.resync_after = 10
    e = coop(11)
    a, b = e.payload["units"]
    if case == "empty":
        b.update(equip_items=[], equips=[])
    if case == "original":
        a["equip_items"] += b.pop("equip_items")
        a["equips"] += b.pop("equips")
        b.update(equip_items=[], equips=[])
    if case == "wrong_grade":
        b["equip_items"][0]["elite"] = False
    if case == "retained":
        e.payload["equip_bag"] = [dict(coop(10).payload["equip_bag"][0], slot=3)]
    if case == "missing_target":
        a.pop("entity_id")
    pf._consume_events([e])
    assert pf._receipt_wait.resynced == (case == "different")
    assert pf._receipt_wait.confirmed == (case == "original")
    assert pf._still_waiting(None) == (case not in ("different", "original"))
    assert pf.brain.record.call_count == int(case == "original")


def layout_after(event, **patch):
    p = event.payload
    data = {k: deepcopy(p[k]) for k in ("seat", "my_seat", "roster_known", "units", "bench", "equip_bag")}
    data.update(source_msg=328, action="layout", is_rest_phase=True, incremental=False, layout_observed=True)
    return PacketEvent(seq=event.seq + 1, ts=event.ts + .01, kind="action_ack", payload={**data, **patch})


def move_sequence(event, col):
    """Native moves emit three 327 projections before the personal 328."""
    from dataclasses import replace

    target = layout_after(event)
    target.payload["units"][-1].update(col=col, facing="left")
    for i, (kind, key) in enumerate((("board", "units"), ("bench", "bench"), ("equip", "equip_bag"))):
        yield replace(target, seq=event.seq + i + 1, kind=kind + "_sync",
                      payload={"source_msg": 327, key: deepcopy(target.payload[key])})
    yield replace(target, seq=event.seq + 4)


@pytest.mark.parametrize("fault", ["none", "foreign", "wallet", "changed", "missing", "partial", "ambiguous"])
def test_shelf_lock_and_subsequent_personal_move_preserve_only_a_verified_roster(fault):
    from dataclasses import replace

    bridge, pf, _, _ = pending()
    e = solo(11)
    data = dict(my_seat=2, frozen=True, source_msg=319, replace=True,
                shop_cards=deepcopy(e.payload["shop_cards"]), stand_in_map={})
    if fault == "changed":
        data["shop_cards"][0]["price"] += 1
    if fault == "missing":
        data.pop("shop_cards")
    data.update({"foreign": dict(my_seat=1), "wallet": dict(money=4),
                 "partial": dict(replace=False), "ambiguous": dict(unknown_ids=[123])}.get(fault, {}))
    toggle = PacketEvent(seq=12, kind="shop_sync", ts=e.ts + .001, payload=data)
    pf._consume_events([e, toggle, *move_sequence(replace(e, seq=12), 3)])
    if fault == "none":
        assert pf.state.frozen and pf._receipt_wait.resynced
        assert not pf._still_waiting(None) and pf._sale_hold == (pf.state.match_epoch, 9)
    else:
        assert "尚未收到" in bridge.review_manual_sale()
        assert pf._still_waiting(None)
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("when", ["waiting", "before_timeout", "before_force", "after_force"])
def test_sale_and_several_manual_moves_do_not_erase_personal_inventory(when):
    manual = "force" in when
    bridge, pf, _, r = pending(start=when != "before_timeout")
    pf._receipt_context = object()
    if when == "before_force":
        assert "尚未收到" in bridge.review_manual_sale()
    # For manual review even a seller that is still present must be protected.
    e = solo(11, **({"bench": solo(10).payload["bench"], "balance": 3,
                     "units": solo(10).payload["units"]} if manual else {}))
    pf._consume_events([e])
    for col in (2, 3):
        *previews, e = move_sequence(e, col)
        pf._consume_events(previews)
        if when != "before_timeout":
            assert pf._still_waiting(None)
        pf._consume_events([e])
    if when == "before_timeout":
        pf._guard_wait("timeout", None, receipt=r)
    if when == "after_force":
        assert pf._still_waiting(None)
        assert "放弃原卖出" in bridge.review_manual_sale()
    assert pf._receipt_wait.resynced and not pf._receipt_wait.confirmed
    assert not pf._still_waiting(None)
    assert pf._sale_hold == (pf.state.match_epoch, 9)
    assert pf.state.board_entity_ids[(3, 1 if manual else 3)] == 56
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("fault", ["uid", "elite", "equip", "missing", "foreign", "dup", "unobserved",
                                   "preview_only", "missing_before", "other_event"])
def test_a_changed_roster_or_incomplete_preview_cannot_extend_a_sale_snapshot(fault):
    bridge, pf, _, r = pending()
    e = solo(11)
    *previews, end = move_sequence(e, 2)
    if fault == "missing_before":
        e.payload["units"][-1].pop("entity_id")
    if fault == "uid":
        end.payload["units"][-1]["entity_id"] = 74
    if fault == "elite":
        end.payload["units"][-1]["elite"] = True
    if fault == "equip":
        end.payload["units"][-1]["equip_items"] = [dict(name="萨尔贡浓茶", elite=True)]
    if fault == "missing":
        end.payload["bench"].pop()
    if fault == "foreign":
        end.payload["seat"] = 1
    if fault == "dup":
        end.payload["units"][-1].update(col=0, row=2)
    if fault == "unobserved":
        end.payload["layout_observed"] = False
    if fault == "other_event":
        previews[0].payload["source_msg"] = 354
    pf._consume_events([e, *previews] + ([] if fault == "preview_only" else [end]))
    assert "尚未收到" in bridge.review_manual_sale()
    assert pf._still_waiting(None)
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("before_timeout", [True, False])
def test_position_ack_after_new_inventory_does_not_rearm_a_retired_request(before_timeout):
    _, pf, _, r = pending(start=not before_timeout)
    e = solo(11)
    pf._consume_events([e, layout_after(e)])
    if before_timeout:
        pf._guard_wait("timeout", None, receipt=r)
    assert pf._receipt_wait.resynced and not pf._still_waiting(None)
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("fault", ["none", "unit_returns", "money", "no_roster", "unknown_id"])
def test_exact_sale_followed_by_layout_in_one_poll(fault):
    _, pf, _, r = pending(start=False)
    e = solo(11, units=solo(10).payload["units"])
    layout = layout_after(e)
    if fault == "unit_returns":
        layout.payload["bench"] = solo(10).payload["bench"]
    if fault == "money":
        layout.payload["money"] = 3
    if fault == "no_roster":
        layout.payload["roster_known"] = False
    if fault == "unknown_id":
        layout.payload["unknown_ids"] = [777]
    pf.source.poll_events.return_value = [e, layout]
    assert pf._wait_for_ack_or_delta(10, r, timeout=0) == (fault == "none")
    assert pf.state.last_seq == 12


@pytest.mark.parametrize("when", ["after", "before", "paused", "layout", "status"])
def test_explicit_continue_can_retire_moved_seller_without_selling_its_replacement(when):
    bridge, pf, control, _ = pending()
    e = solo(11, balance=3)
    e.payload["bench"] += [unit("伊桑", 74, 7), unit("忍冬", 69, 4)]
    if when == "before":
        assert "尚未收到" in bridge.review_manual_sale()
        assert pf._still_waiting(None)
    pf._consume_events([e])
    if when == "layout":
        pf._consume_events([layout_after(e)])
    if when == "status":
        pf._consume_events([PacketEvent(seq=12, ts=12., kind="status", payload={
            "source_msg": 310, "my_seat": 2, "level": 4, "shop_capacity": 4, "round_num": 9})])
    if when != "before":
        assert pf._still_waiting(None)
        assert "放弃原卖出" in bridge.review_manual_sale()
    if when == "paused":
        control["paused"] = True
        assert pf._still_waiting(None)
        control["paused"] = False
    assert not pf._still_waiting(None) and not bridge.waiting_for_packet()
    pf.brain.record.assert_not_called()
    assert pf._sale_hold == (pf.state.match_epoch, 9)
    assert pf.state.bench_entity_ids[4] == 69 and pf.state.bench_entity_ids[7] == 74


@pytest.mark.parametrize("case", ["no_updates", "no_change", "wrong_seat", "error", "partial", "reverted"])
def test_force_continue_does_not_discard_disputed_state(case):
    bridge, pf, _, _ = pending()
    if case != "no_updates":
        e = solo(11)
        if case == "no_change":
            e.payload.clear()
            e.payload.update(solo(10).payload)
        if case == "wrong_seat":
            e.payload["seat"] = 1
        if case == "error":
            e.payload["error"] = "denied"
        if case == "partial":
            e.payload["incremental"] = True
        pf._consume_events([e])
        if case == "reverted":
            pf._consume_events([layout_after(e, bench=solo(10).payload["bench"])])
    assert "尚未收到" in bridge.review_manual_sale()
    assert pf._still_waiting(None) and pf._sale_hold is None
    pf.brain.record.assert_not_called()


def test_sale_wait_log_explains_server_evidence_and_manual_recheck():
    bridge, pf, _, r = pending(start=False)
    logs = []
    pf._guard_wait("卖出未同步", logs.append, receipt=r)
    assert "卖出后的完整库存" in logs[-1] and "强制继续" in logs[-1]
    same = solo(11, bench=solo(10).payload["bench"], units=solo(10).payload["units"], balance=3)
    pf._consume_events([same])
    assert "仍有原干员编号" in bridge.review_manual_sale()
    *previews, server_move = move_sequence(same, 3)
    pf._consume_events(previews)
    assert "拖动预览" in bridge.review_manual_sale() and pf._still_waiting(None)
    pf._consume_events([server_move])
    assert not pf._still_waiting(logs.append)
    assert "不重放" in logs[-1] and "本回合不再自动卖人" in logs[-1]
    pf.brain.record.assert_not_called()


def test_policy_sale_hold_applies_to_every_sale_but_still_allows_rolls():
    brain = Mock()
    brain._candidate.return_value = "checked"
    ranked = [{"kind": "sell", "uid": i} for i in (104, 105)] + [{"kind": "refresh"}]
    rows = list(AlphaArkBrain._ranked_candidates(brain, ranked, None, None, (), {"sell"}, True, ()))
    assert all("本回合保留干员" in s for _, s in rows[:2])
    assert rows[2][1] == "checked"
    brain._candidate.assert_called_once()
