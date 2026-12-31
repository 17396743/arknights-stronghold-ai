"""Interrupted purchases, a preferred refresh, and a full reserve in one-turn packet mode."""
from dataclasses import replace
from types import SimpleNamespace as Obj
from unittest.mock import Mock
import threading
import time

import pytest

from agent.alphaark_policy import AlphaArkOfferFull, Choice
from agent.geometry import PixelPoint
from agent.packet_capture import PacketEvent, PassiveSocketSnifferSource, StrongholdCatalogMapper
from agent.packet_receipts import PendingReceipt
from agent.stronghold_proto import ProtoFrame, StrongholdBinaryDecoder
from test_coop_refresh_resume import inventory, local_status
from test_offer_review import offer
from test_packet_price_review import game as packet_game
from test_packet_step_guard import delayed_refresh
from test_stronghold_proto import _build_306_payload, _build_354_payload


def r4(seq, balance=0, **updates):
    cards = [dict(slot=i, kind="operator", price=2, name=name)
             for i, name in enumerate(("寒檀", "慕斯", "深靛", "拜松"), 2)]
    info = dict(round_num=4, mode_id="mode_single_20", level=2, shop_capacity=5,
                shop_cards=cards, money=balance, shop_expanded=True, in_promo_pick=False)
    return inventory(seq, **{**info, **updates})


def stalled(kind="buy", success=True):
    b, control = delayed_refresh()
    pf = b.pf
    pf._receipt_wait = None
    pf._consume_events([r4(10, 2)])
    pf._guard_wait("R4", None, receipt=PendingReceipt(pf.state, kind, slot=4, name="深靛"), choice=Obj(raw={}))
    pf.source.restart_stream = Mock(return_value=(success, "denied" if not success else ""))
    pf.source.poll_events.return_value = []
    pf._receipt_wait.started_mono -= 3.1
    return b, pf, control


def test_r4_reconnect_replaces_obsolete_purchase_without_credit_or_second_input():
    b, pf, control = stalled()
    b._poll_once_brief()
    pf.source.restart_stream.assert_called_once()
    assert pf._still_waiting(None)
    pf._consume_events([r4(11, 27, restored_from_cache=True, source_msg=0, round_num=3)])
    assert (pf.state.money, pf.state.round_num) == (2, 4)
    pf._consume_events([r4(12), local_status(13, round_num=4, level=2, shop_capacity=5,
                                              mode_id="mode_single_20")])
    assert pf._receipt_wait.resynced and not pf._receipt_wait.confirmed
    control["paused"] = True
    assert pf._still_waiting(None)
    control["paused"] = False
    assert not pf._still_waiting(None) and pf._receipt_wait is None
    pf.brain.record.assert_not_called()
    assert pf.state.money == 0 and pf.trace.actions_executed == 0


@pytest.mark.parametrize("patch", [
    dict(seat=1), dict(my_seat=1), dict(view_seat=1), dict(mode_id="mode_multi_abyss"),
    dict(source_msg=328), dict(incremental=True), dict(inventory_observed=False),
    dict(restored_from_cache=True), dict(round_num=3), dict(unknown_ids=[11]), dict(is_ready=True),
    dict(is_battle=True), dict(is_spectating=True), dict(is_decision_phase=True), dict(shop_expanded=False),
    dict(in_promo_pick=True), dict(money=2), dict(error="denied"), dict(success=False), dict(shop_cards=[]),
    dict(bench=[dict(slot=0, name="深靛", occupied=True)]),
])
def test_reconnect_does_not_replay_stale_or_wrong_inventory(patch):
    _, pf, _ = stalled()
    assert pf._still_waiting(None)
    pf._consume_events([r4(11, **patch)])
    assert pf._still_waiting(None)
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("kind", ["sell", "bench", "equip", "layout", "ready"])
def test_missing_nonshop_action_still_needs_its_own_effect(kind):
    _, pf, _ = stalled(kind)
    assert pf._still_waiting(None)
    pf._consume_events([r4(11)])
    assert not pf._receipt_wait.resynced


@pytest.mark.parametrize("case", ["paused", "commands", "next", "stop", "unsupported", "denied", "exception"])
def test_unavailable_restart_cannot_authorize_a_snapshot(case):
    b, pf, control = stalled(success=False)
    if case == "paused":
        control["paused"] = True
    elif case == "commands":
        control["pending_commands"] = [1]
    elif case == "next":
        pf._receipt_wait.require_next_turn = True
    elif case == "stop":
        b._stop_event.set()
    elif case == "unsupported":
        pf.source.restart_stream = None
    elif case == "exception":
        pf.source.restart_stream.side_effect = OSError()
    b._poll_once_brief()
    assert pf._receipt_wait.reconnect_count == 0
    if case != "unsupported":
        assert pf.source.restart_stream.call_count == int(case in ("denied", "exception"))
    pf._consume_events([r4(11)])
    assert not pf._receipt_wait.resynced and not pf._receipt_wait.confirmed


def test_retry_budget_and_matching_late_receipt_win():
    _, pf, _ = stalled()
    w = pf._receipt_wait
    w.started_mono = time.monotonic()
    assert pf._still_waiting(None) and not pf.source.restart_stream.called
    w.started_mono -= 3.2
    assert pf._still_waiting(None) and w.reconnect_count == 1
    assert pf._still_waiting(None) and w.reconnect_count == 1
    for _ in range(4):
        w.last_reconnect_mono -= 10
        assert pf._still_waiting(None) and w.reconnect_count == 2
    pf.brain.apply_shadow_action = Mock()
    rows = [c for c in r4(11).payload["shop_cards"] if c["slot"] != 4]
    pf._consume_events([r4(11), r4(12, shop_cards=rows)])
    assert w.confirmed and not w.resynced
    assert not pf._still_waiting(None) and not pf._still_waiting(None)
    pf.brain.apply_shadow_action.assert_called_once()


def test_reused_slot_after_reconnect_needs_a_new_server_sequence():
    _, pf, _ = stalled()
    pf.state.shop_ack_seq = 51
    assert pf._still_waiting(None)
    def ack(seq, server_seq):
        p = dict(r4(seq).payload, source_msg=354, replace_shop=True,
                 incremental=False, ack_seq=server_seq, action="buy")
        return PacketEvent(seq=seq, ts=seq, kind="action_ack", payload=p)
    pf._consume_events([ack(11, 51), ack(12, 50)])
    assert pf.state.money == 2 and pf._still_waiting(None)
    pf._consume_events([ack(13, 52)])
    assert pf.state.money == 0 and not pf._still_waiting(None)


def test_repeated_native_354_does_not_consume_next_command():
    dec = StrongholdBinaryDecoder()
    dec.my_seat = 1
    def reply(ack, money):
        return _build_354_payload(ack_seq=ack, seat=1, hp=20, round_num=4, level=2,
                                  gold=money, price=3, offers=[], chars=[], items=[], units=[],
                                  bond_ids=dec.catalog.bond_identifiers)
    out = []
    dec._on_354(reply(7, 2), 1., out)
    dec._last_c2s_action = "buy"
    dec._on_354(reply(7, 4), 2., out)
    assert out[-1][1]["duplicate_ack"] and not out[-1][1]["inventory_observed"]
    assert dec.last_gold == 2 and dec._last_c2s_action == "buy"
    dec._on_354(reply(8, 0), 3., out)
    assert out[-1][1]["action"] == "buy" and dec.last_gold == 0


@pytest.mark.parametrize("cause", ["elevation", "fixed", "stop"])
def test_no_automatic_uac_or_fixed_session_restart(tmp_path, cause):
    cap = PassiveSocketSnifferSource("live://npcap", session_dir=tmp_path if cause == "fixed" else None)
    cap._direct_mode = cause != "elevation"
    cap._opened = True
    cap._closing = cause == "stop"
    cap.open, cap.close = Mock(), Mock()
    assert cap.restart_stream()[0] is False
    cap.open.assert_not_called()
    cap.close.assert_not_called()


def test_one_turn_stays_listening_but_does_not_resume_on_a_new_turn():
    _, pf, _ = stalled()
    pf.source.is_eof.return_value = False
    pf.source.poll_events.side_effect = [[], [r4(11, round_num=5)]]
    pf.execute_rest_turn_packet_fast = Mock(return_value=pf._waiting_result(["buy"]))
    result = pf.run_single_turn({"wait_for_rest_phase": True}, stop_event=threading.Event())
    assert result["reason"] == "phase_changed" and not result["ready_clicked"]
    pf.execute_rest_turn_packet_fast.assert_called_once()


def full_offer(g):
    pf = g.pf
    pf.state.apply_event(offer(10, mode_id="mode_single_20"))
    g.control.update(force_continue=True, click_inspect_uncertain=True, pause_before_ready=True)
    g.seat.slots = {0: 3, 1: 4, 2: 5}
    g.brain.decide.side_effect = AlphaArkOfferFull("skip")
    g.brain.promo_bench_sale = Mock(return_value=(
        dict(slot=2, uid=102, name="赫德雷"), Choice("offer", "免费", {}, slot=4)))
    pf._prepare_live_offer = Mock(return_value=False)
    pf.owner.geo = g.actor.geo
    pf.owner.inspect_point_via_detail = Mock(return_value=Obj(
        name="赫德雷", kind="operator", confidence=1., elite=False, equips=[], panel_opened=True))
    g.vis.is_sell_overlay_visible.return_value = False
    g.vis.detect_occupied_bench_slots.return_value = list(range(10))
    g.vis.read_state.return_value = pf.state.to_live_screen_state()
    pf._receipt_context = None
    return pf


@pytest.mark.parametrize("case", ["ok", "wrong", "elite", "equips", "manual", "disabled", "changed", "retry"])
def test_full_offer_only_repairs_the_selected_empty_slot(packet_game, case):
    g = packet_game
    pf = full_offer(g)
    reading = pf.owner.inspect_point_via_detail.return_value
    if case == "wrong":
        reading.name = "寒檀"
    if case == "elite":
        reading.elite = True
    if case == "equips":
        reading.equips = ["狙击镜"]
    if case == "manual":
        g.control["paused"] = True
    if case == "disabled":
        g.control["click_inspect_uncertain"] = False
    if case == "changed":
        before = g.vis.read_state.return_value
        g.vis.read_state.side_effect = [before, replace(before, money=12)]
    if case == "retry":
        pf._offer_sale_turn = (pf.state.match_epoch, 10, 3, "mode_single_20")
    g.seat.identity = lambda uid: dict(slot=2, uid=102, name="赫德雷")
    result = g.run(mode="single", max_actions_per_round=1, packet_review_context=object,
                   auto_ready=False, pause_before_ready=True)
    assert g.actor.sell_bench_unit.call_count == int(case == "ok"), g.logs
    if case == "ok":
        g.actor.sell_bench_unit.assert_called_once_with(2, shop_expanded=True)
    assert not result["ready_clicked"]
    g.actor.click_ready.assert_not_called()


def quote_game(g):
    pf = g.pf
    pf.state.apply_event(inventory(10, balance=0, shop_expanded=True))
    pf.state.refresh_cost = None
    pf.state.free_refreshes = 0
    g.control.update(click_inspect_uncertain=True, block_risky_fallbacks=True)
    g.actor.geo.refresh_btn.return_value = PixelPoint(1216, 458)
    pf._prepare_live_action_view = Mock(return_value=True)
    screen = pf.state.to_live_screen_state()
    screen.refresh_button_center = (1216, 458)
    screen.width, screen.height = 1280, 720
    screen.refresh_cost, screen.free_refreshes = 0, 1
    g.vis.read_state.return_value = screen
    g.brain.last_decision = dict(round=10, action="bench", refresh_recheck=True)
    g.brain.decide.side_effect = [Choice("bench", "blocked", {})]
    return pf, screen


@pytest.mark.parametrize("change", ["ok", "different", "partial", "funds", "paid", "explicit", "paused"])
def test_packet_original_roll_can_use_a_verified_missing_free_quote(packet_game, change):
    g = packet_game
    pf, screen = quote_game(g)
    if change == "different":
        g.vis.read_state.side_effect = [screen, replace(screen, refresh_button_center=(1180, 458))]
    elif change == "partial":
        screen.shop_cards.pop(3)
    elif change == "funds":
        screen.money = 2
    elif change == "paid":
        screen.free_refreshes, screen.refresh_cost = 0, 1
    elif change == "explicit":
        pf.state.refresh_cost = 1
    elif change == "paused":
        g.control["paused"] = True
    result = g.run(max_actions_per_round=1, mode="single", auto_ready=False)
    assert g.actor.refresh_shop.call_count == int(change == "ok"), g.logs
    g.actor.sell_bench_unit.assert_not_called()
    g.actor.recall_from_board.assert_not_called()
    assert not result["ready_clicked"] and pf.state.money == 0 and pf.state.free_refreshes == 0


def test_packet_updated_during_recheck_takes_precedence(packet_game):
    g = packet_game
    pf, _ = quote_game(g)
    g.packets.extend([[], [inventory(11, balance=1, refresh_cost=1, shop_expanded=True)]])
    g.brain.decide.side_effect = [Choice("bench", "blocked", {}), Choice("refresh", "刷新", {})]
    g.run(max_actions_per_round=2, mode="single", auto_ready=False)
    assert pf.state.money == 1
    g.actor.refresh_shop.assert_called_once()
    g.actor.recall_from_board.assert_not_called()
    g.vis.read_state.assert_not_called()


@pytest.mark.parametrize("msg", [306, 354])
def test_native_inventory_at_zero_gold_does_not_need_a_drawer_flag(msg):
    decoder = StrongholdBinaryDecoder()
    decoder.my_seat, decoder.mode_id, decoder.round_num, decoder.phase = 2, "mode_single_20", 4, "prep"
    mapper = StrongholdCatalogMapper()
    ids = sorted(i for i in decoder.catalog.char_ids if i > 0 and i not in decoder.catalog.item_ids)[:6]

    def event(seq, balance):
        info = dict(seat=2, hp=20, round_num=4, level=2, gold=balance, price=5,
                    offers=[(i, 2, ids[i], 0) for i in range(5)], chars=[(111, ids[5], [])],
                    items=[], units=[(111, 2, 3, 1, 0)], bond_ids=decoder.catalog.bond_identifiers)
        data = _build_306_payload(**info) if msg == 306 else _build_354_payload(**info, ack_seq=seq)
        [(kind, raw, ts)] = decoder.feed_frame(
            ProtoFrame(ts_ms=seq * 1000, dir="s2c", msg=msg, data=data, role="battle"))
        return PacketEvent(seq=seq, ts=ts, kind=kind, payload=mapper.normalize_payload(kind, raw))

    b, _ = delayed_refresh()
    pf = b.pf
    pf._receipt_wait = None
    pf._consume_events([event(9, 2)])
    pf._guard_wait("buy", None, receipt=PendingReceipt(pf.state, "buy", slot=4))
    pf.source.restart_stream = Mock(return_value=(True, ""))
    pf._receipt_wait.started_mono -= 3.1
    assert pf._still_waiting(None)
    pf._consume_events([event(10, 0)])
    assert pf._receipt_wait.resynced and not pf._receipt_wait.confirmed
    assert not pf._still_waiting(None) and pf.state.money == 0


def test_zero_gold_complete_inventory_followed_by_status_settles_early():
    _, pf, _ = stalled()
    r = pf._receipt_wait.receipt
    pf._receipt_wait = None
    pf._consume_events([
        r4(11),
        local_status(12, round_num=4, level=2, shop_capacity=5, mode_id="mode_single_20"),
    ])
    assert (pf.state.money, pf.state.last_seq) == (0, 12)
    pf._guard_wait("R4", None, receipt=r)
    assert pf._receipt_wait.resynced and not pf._receipt_wait.confirmed
    assert not pf._still_waiting(None)
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("case", ["current", "cache", "old", "different_seat", "partial", "mismatched_mode"])
def test_zero_gold_complete_inventory_received_during_the_click(case):
    _, pf, _ = stalled()
    r = pf._receipt_wait.receipt
    pf._receipt_wait = None
    change = {"cache": dict(restored_from_cache=True), "different_seat": dict(seat=1),
              "partial": dict(inventory_observed=False), "mismatched_mode": dict(mode_id="mode_multi_abyss")}
    pf._consume_events([r4(10 if case == "old" else 11, **change.get(case, {}))])
    pf._guard_wait("R4", None, receipt=r)
    assert pf._receipt_wait.resynced is (case == "current")
    assert not pf._receipt_wait.confirmed and not pf.source.restart_stream.called
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("case", ["ok", "wrong_unit", "changed_offer", "no_refund", "no_space"])
def test_after_selling_exactly_once_rerank_only_same_offer(packet_game, case):
    g = packet_game
    pf = full_offer(g)
    g.seat.identity = lambda uid: dict(slot=2, uid=102, name="赫德雷")
    g.brain.decide.side_effect = [
        AlphaArkOfferFull("skip"),
        Choice("offer", "免费", {"kind": "offer", "idx": 1}, slot=4),
    ]
    pf._buy_shop_card_safe = Mock()
    pf._prepare_live_action_view = Mock(return_value=True)
    paid = offer(11, sold=None if case == "no_space" else 2, mode_id="mode_single_20")
    if case == "wrong_unit":
        paid.payload["bench"][0]["entity_id"] = 102
    if case == "changed_offer":
        paid.payload["shop_cards"][1]["name"] = "霜叶"
    if case == "no_refund":
        paid.payload["money"] = 2

    def settle(prev_seq, label, retry, **kw):
        receipt = kw["receipt"]
        if receipt.kind == "sell":
            assert kw["retries"] == 0
            pf._consume_events([paid])
        return True, False
    pf._settle_action = Mock(side_effect=settle)
    result = pf.execute_rest_turn_packet_fast(dict(
        mode="single", max_actions_per_round=2, packet_review_context=object,
        auto_ready=False, pause_before_ready=True, ack_timeout_retries=1,
    ), on_status=g.logs.append)
    g.actor.sell_bench_unit.assert_called_once_with(2, shop_expanded=True)
    assert pf._buy_shop_card_safe.call_count == int(case == "ok"), g.logs
    if case == "ok":
        assert pf._buy_shop_card_safe.call_args.args[0] == 4 and result["reason"] == "offer_resolved"
    else:
        assert result["packet_wait"]
    g.actor.click_ready.assert_not_called()
