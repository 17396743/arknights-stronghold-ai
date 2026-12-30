"""The R14 identity error and packet timeout must not authorize a different game action."""
from __future__ import annotations

from types import SimpleNamespace as Box
from unittest.mock import Mock

import pytest

from agent.manual_control import manual_settings
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import ACT_REFRESH, BackgroundPacketBridge
from agent.packet_receipts import PendingReceipt
from test_alphaark_live import demo, game
from test_coop_prep_budget import bridge_for_round
from test_coop_refresh_resume import inventory, local_status, prime
from test_local_review import live_turn, reading, step
from test_packet_layout_resync import start, preview, snapshot, wait
from test_packet_match_flow import _make_controller
from test_packet_price_review import game as packet_game
from web_ui import StrongholdWebController


def test_default_is_shared_by_the_workbench_and_running_agent(tmp_path):
    web = StrongholdWebController(tmp_path)
    core = _make_controller(tmp_path, [""])
    key = "block_risky_fallbacks"
    assert web.get_manual_control()[key] is True and core.read_manual_control()[key] is True
    for invalid in (None, 0, 1, "false", [], {}):
        assert not web.update_manual_control({key: invalid})[0]
        assert manual_settings({key: invalid}, board_default="full")[key] is True
    for value in (False, True):
        assert web.update_manual_control({key: value})[0]
        assert core.read_manual_control()[key] is value
        assert StrongholdWebController(tmp_path).get_manual_control()[key] is value


@pytest.mark.parametrize("next_kind", ["sell", "bench", "field", "equip", "freeze", "level", "end"])
def test_unreadable_target_never_redirects_to_another_piece_or_layout(demo, monkeypatch, next_kind):
    t = live_turn(demo, monkeypatch)
    t._read = Mock(return_value=None)
    step(t)
    assert t.owner._guard_identity is not None
    t.brain.decide = Mock(return_value=Box(kind=next_kind))
    t._try_click_no_target_skill = Mock(return_value=False)
    for _ in range(3):
        assert step(t).guard_reason
    assert t._read.call_count == 2
    t._try_click_no_target_skill.assert_not_called()
    t.brain.decide.assert_not_called()
    assert not t.actor.method_calls and not t.actions and not t.ended


def test_recovered_identity_requires_fresh_ranking(demo, monkeypatch):
    t = live_turn(demo, monkeypatch)
    t._read = Mock(side_effect=[None, reading("深靛")])
    step(t)
    assert not step(t).guard_reason and not t.actions and not t.actor.method_calls
    assert t.owner._guard_identity is None and not t._unverified
    assert t.owner.live_bench_slots == [(9, "深靛")]
    demo[2].rows = [dict(kind="freeze")]
    step(t)
    t.actor.toggle_freeze.assert_called_once()


def test_ocr_refresh_protects_before_skill_or_ranking(demo, monkeypatch):
    t = live_turn(demo, monkeypatch)
    t.owner._alpha_skip_refresh_round = t.owner._state_round_token(t.st)
    t.brain.decide = Mock()
    t._try_click_no_target_skill = Mock()
    assert step(t).guard_reason
    t.brain.decide.assert_not_called()
    t._try_click_no_target_skill.assert_not_called()
    assert not t.actor.method_calls and not t.ended


@pytest.mark.parametrize("kind", ["sell", "bench", "equip", "refresh", "end"])
def test_blocked_refresh_preempts_the_entire_policy(packet_game, kind):
    g = packet_game
    g.control["block_risky_fallbacks"] = True
    g.pf._held_shop_actions[ACT_REFRESH] = (g.pf.state.match_epoch, g.pf.state.round_num)
    g.brain.decide.side_effect = [Box(kind=kind)]
    for _ in range(3):
        res = g.run()
        assert res["packet_wait"] and not res["ready_clicked"] and not res["actions"]
    g.brain.decide.assert_not_called()
    assert not g.actor.method_calls


@pytest.mark.parametrize("kind", ["refresh", "buy", "equip", "bench", "sell", "layout"])
@pytest.mark.parametrize("reason", ["ack_timeout", "ocr_confirmed_waiting_sync"])
def test_timeout_stays_packet_only_across_pipeline_reentry(packet_game, kind, reason):
    g, pf = packet_game, packet_game.pf
    pf.state.my_seat = 2
    pf.state.roster_known = True
    receipt = PendingReceipt(pf.state, kind)
    g.brain.decide.side_effect = [Box(kind=kind, label=kind), Box(kind="sell", label="forbidden")]
    pf._prepare_live_action_view = Mock(return_value=True)
    pf._execute_alphaark_choice = Mock(return_value=(True, receipt))

    def miss(*args, **kwargs):
        pf.trace.degraded_reason = reason
        return False, False

    pf._wait_ack_with_retry = Mock(side_effect=miss)
    b = BackgroundPacketBridge(pf.source, owner=pf.owner)
    b.pf = pf
    b._recover_turn = Mock(side_effect=AssertionError("whole turn fallback"))
    for i in range(3):
        res = b.execute_rest_turn(g.actor.ctrl, {"mode": "auto"}, actor=g.actor, ocr_context=object())
        assert res["packet_wait"] and b.waiting_for_packet() and not res["ready_clicked"]
        assert res["actions"] == ([kind] if not i else [])
    g.brain.decide.assert_called_once()
    pf._execute_alphaark_choice.assert_called_once()
    g.actor.click_ready.assert_not_called()


def delayed_refresh(*, free=0):
    b = bridge_for_round()
    control = prime(b)
    pf = b.pf
    pf.source.status.return_value = PacketIngestStatus(state="active_plaintext", source_kind="passive_sniffer")
    pf.state.refresh_cost = 1
    pf.state.free_refreshes = free
    pf.brain = Box(record=Mock())
    pf._guard_wait("refresh", None, receipt=PendingReceipt(pf.state, "refresh"), choice=Box(raw={}))
    return b, control


@pytest.mark.parametrize("bad", [
    dict(seat=1), dict(my_seat=1), dict(view_seat=1), dict(source_msg=328),
    dict(source_msg=327), dict(money=3), dict(money=0), dict(incremental=True),
    dict(inventory_observed=False), dict(unknown_ids=[12]), dict(restored_from_cache=True),
    dict(shop_cards=[]), dict(success=False), dict(error="error"), dict(shop_capacity=5),
    dict(free_refreshes=1), dict(is_spectating=True),
])
def test_incomplete_foreign_and_unrelated_events_do_not_unblock(bad):
    b, _ = delayed_refresh()
    pf = b.pf
    pf._consume_events([inventory(3, **bad)])
    assert not pf._receipt_wait.confirmed
    pf.brain.record.assert_not_called()


@pytest.mark.parametrize("free", [0, 1])
def test_paid_or_free_refresh_resumes_only_after_full_own_receipt(free):
    b, control = delayed_refresh(free=free)
    pf = b.pf
    success = inventory(4, balance=3 if free else 2, free_refreshes=0)
    pf._consume_events([inventory(2), inventory(3, "霜叶", balance=2)])
    assert pf._still_waiting(None)
    pf._consume_events([success])
    control["paused"] = True
    assert pf._still_waiting(None)
    pf.brain.record.assert_not_called()
    control["paused"] = False
    assert not pf._still_waiting(None)
    assert not pf._still_waiting(None)
    pf.brain.record.assert_called_once_with("refresh")


def test_ignored_receipts_cannot_reorder_the_ledger():
    b, _ = delayed_refresh()
    pf = b.pf
    pf._consume_events([inventory(5, seat=1), inventory(3), inventory(5), inventory(4, round_num=11)])
    assert pf.state.money == 3 and pf.state.round_num == 10
    assert pf._still_waiting(None)
    pf._consume_events([inventory(6), local_status(7)])
    assert not pf._still_waiting(None)
    pf.brain.record.assert_called_once_with("refresh")


@pytest.mark.parametrize("new_turn", [False, True])
def test_live_wait_does_not_spend_the_last_round_or_dispatch_during_silence(new_turn):
    b, _ = delayed_refresh()
    pf = b.pf
    pf._receipt_wait = None
    pf.source.is_eof.return_value = False
    pf.source.poll_events.side_effect = [
        [], [], [inventory(3, seat=1)], [],
        [inventory(4, round_num=11 if new_turn else 10)],
    ]
    stop = Mock()
    stop.is_set.return_value = stop.wait.return_value = False

    def run(*args, **kwargs):
        if pf.source.poll_events.call_count == 1:
            pf._guard_wait("refresh", None, receipt=PendingReceipt(pf.state, "refresh"), choice=Box(raw={}))
            return pf._waiting_result(["refresh"])
        assert pf.source.poll_events.call_count == 5
        return {"ok": True, "ready_clicked": False, "round": pf.state.round_num}

    pf.execute_rest_turn_packet_fast = Mock(side_effect=run)
    result = pf.run_auto_loop({"live_wait": True}, max_rounds=1, stop_event=stop)
    assert result["ok"]
    assert result["turns"] == [{"ok": True, "ready_clicked": False, "round": 11 if new_turn else 10}]
    assert pf.execute_rest_turn_packet_fast.call_count == 2 and stop.wait.call_count == 3
    assert pf.brain.record.call_count == int(not new_turn)


def _worn(seq, *, board=False, bench=False, uid=101, elite=False, item="灵巧滑轮手套", before=False):
    gear = dict(name=item, elite=elite)
    return inventory(
        seq, balance=3,
        units=[dict(name="Stormeye", col=2, row=1, entity_id=uid, occupied=True,
                    equip_items=[gear] if board else [])],
        bench=[dict(name="慕斯", slot=1, entity_id=111, occupied=True,
                    equip_items=[gear] if bench else [])],
        equip_bag=[dict(slot=4, name=item, entity_id=44)] if before else [],
    )


@pytest.mark.parametrize("recipient", [(2, 1), 1])
@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("wrong", ["other", "lost", "tier", "source"])
def test_missing_item_alone_never_confirms_equipment(recipient, late, wrong):
    b, _ = delayed_refresh()
    pf = b.pf
    pf._receipt_wait = None
    pf._consume_events([_worn(3, before=True)])
    r = PendingReceipt(pf.state, "equip", slot=4, recipient=recipient)
    board = isinstance(recipient, tuple)
    right = {"board": board, "bench": not board}
    changes = dict(other={"board": not board, "bench": board}, lost={},
                   tier=dict(**right, elite=True), source=dict(**right, item="战术电台"))[wrong]
    bad, good = _worn(4, **changes), _worn(5, **right)
    if late:
        pf._guard_wait("equip", None, receipt=r)
        pf._consume_events([bad])
        assert pf._still_waiting(None)
        pf._consume_events([good])
        assert not pf._still_waiting(None)
    else:
        pf.source.poll_events.side_effect = [[bad], [good]]
        assert not pf._wait_for_ack_or_delta(3, r, timeout=0)
        assert pf._wait_for_ack_or_delta(4, r, timeout=0)


def test_late_equip_must_match_original_entity_even_when_the_name_and_cell_match():
    b, _ = delayed_refresh()
    pf = b.pf
    pf._receipt_wait = None
    pf._consume_events([_worn(3, before=True)])
    pf._guard_wait("equip", None, receipt=PendingReceipt(pf.state, "equip", slot=4, recipient=(2, 1)))
    pf._consume_events([_worn(4, board=True, uid=102)])
    assert pf._still_waiting(None)


def test_late_consumable_does_not_require_a_persistent_equipment_slot():
    b, _ = delayed_refresh()
    pf = b.pf
    pf.owner = Box(vision=Box(consumed_on_equip=Mock(return_value=True)))
    pf._receipt_wait = None
    pf._consume_events([_worn(3, before=True, item="拟态物质")])
    pf._guard_wait("consume", None, receipt=PendingReceipt(pf.state, "equip", slot=4, recipient=(2, 1)))
    pf._consume_events([_worn(4)])
    assert not pf._still_waiting(None)


@pytest.mark.parametrize("kind", ["sell", "sell_equip", "equip", "bench"])
def test_no_blind_second_drag_without_a_review_context(kind):
    b, _ = delayed_refresh()
    pf = b.pf
    pf._receipt_wait = None
    pf._consume_events([_worn(3, before=True)])
    pf.trace.degraded_reason = "ack_timeout"
    pf._wait_for_ack_or_delta = Mock(return_value=False)
    retry = Mock()
    r = PendingReceipt(pf.state, kind, slot=1 if kind == "sell" else 4, recipient=(2, 1))
    assert pf._settle_action(3, kind, retry, retries=3, pause_on_timeout=False,
                             on_status=None, receipt=r) == (False, False)
    retry.assert_not_called()
    assert pf._still_waiting(None)


def test_temporary_ready_does_not_release_wait_for_same_round():
    b, _ = delayed_refresh()
    pf = b.pf
    pf._consume_events([inventory(3, is_ready=True)])
    assert pf._still_waiting(None)
    pf._consume_events([inventory(4, "霜叶", balance=3, is_ready=False)])
    assert pf._still_waiting(None)
    pf._consume_events([inventory(5, is_ready=False)])
    assert not pf._still_waiting(None)


@pytest.mark.parametrize("late", [False, True])
def test_newer_inventory_cancels_a_reverted_refresh_but_not_a_heartbeat(late):
    b, _ = delayed_refresh()
    pf = b.pf
    r = pf._receipt_wait.receipt
    reverted = [inventory(3), inventory(4, "霜叶", balance=3)]
    settled = [inventory(5), local_status(6)]
    if late:
        pf._consume_events(reverted)
        assert pf._still_waiting(None)
        pf._consume_events(settled)
        assert not pf._still_waiting(None)
    else:
        pf._receipt_wait = None
        pf.source.poll_events.side_effect = [reverted, settled]
        assert not pf._wait_for_ack_or_delta(2, r, timeout=0)
        assert pf._wait_for_ack_or_delta(4, r, timeout=0)


def test_refresh_cannot_also_add_an_operator_to_the_bench():
    b, _ = delayed_refresh()
    pf = b.pf
    r = pf._receipt_wait.receipt
    pf._receipt_wait = None
    pf.source.poll_events.side_effect = [[inventory(3, bench=[dict(name="慕斯", slot=1, occupied=True)])], [inventory(4)]]
    assert not pf._wait_for_ack_or_delta(2, r, timeout=0)
    assert pf._wait_for_ack_or_delta(3, r, timeout=0)


def test_prompt_refresh_must_also_match_the_debit():
    b, _ = delayed_refresh()
    pf = b.pf
    r = pf._receipt_wait.receipt
    pf._receipt_wait = None
    pf.source.poll_events.side_effect = [[inventory(3, balance=3)], [inventory(4)]]
    assert not pf._wait_for_ack_or_delta(2, r, timeout=0)
    assert pf._wait_for_ack_or_delta(3, r, timeout=0)


def test_new_round_does_not_commit_the_old_step():
    b, _ = delayed_refresh()
    pf = b.pf
    pf._consume_events([inventory(3, round_num=11)])
    assert not pf._still_waiting(None)
    pf.brain.record.assert_not_called()


def test_position_probe_can_only_repeat_an_unaffected_position_and_direction(monkeypatch):
    g = start(monkeypatch, guard=True)
    g.batches.append([preview()])
    g.actor.reposition_board_unit.side_effect = lambda *a, **kw: g.batches.append([snapshot(second=False)])
    assert wait(g) == (True, False)
    g.actor.reposition_board_unit.assert_called_once()
    assert g.actor.reposition_board_unit.call_args.args == (4, 2, 4, 2, "left")
    assert g.r.layout_probe.step.plan_key is None
    assert g.pf.state.board_entity_ids[(4, 2)] == 20


@pytest.mark.parametrize("promo", [False, True])
def test_same_price_different_card_does_not_settle_purchase(promo):
    b = bridge_for_round()
    pf = b.pf
    prime(b)
    st = pf.state
    st.in_promo_pick = promo
    if promo:
        for card in st.shop_cards.values():
            card["price"] = 0
    pending = {i: PendingReceipt(st, "buy", slot=i) for i in st.shop_cards}
    old = [dict(c, slot=i) for i, c in st.shop_cards.items() if i != 4]
    after = inventory(3, balance=3 if promo else 1, shop_cards=[] if promo else old,
                      bench=[dict(name="慕斯", slot=1, occupied=True)], in_promo_pick=False)
    event = PacketEvent(seq=3, ts=3, kind="action_ack",
                        payload=dict(after.payload, source_msg=354, action="buy", ack_seq=44,
                                     replace_shop=True, incremental=False))
    pf._guard_wait("buy", None, receipt=pending[3])
    pf._consume_events([event])
    assert not pf._receipt_wait.confirmed
    assert [i for i, r in pending.items() if r.matches(event, st)] == [4]


def test_native_refresh_response_without_quoted_cost_requires_full_shelf_and_debit():
    b, _ = delayed_refresh()
    pf = b.pf
    pf._receipt_wait.receipt.refresh_cost = None
    payload = dict(inventory(3).payload, source_msg=354, action="refresh", replace_shop=True,
                   ack_seq=12, incremental=False)
    for seq, patch in enumerate((dict(action="buy"), dict(money=3), dict(inventory_observed=False), {}), 3):
        pf._consume_events([PacketEvent(seq=seq, ts=seq, kind="action_ack", payload={**payload, **patch})])
        assert pf._receipt_wait.confirmed is (not patch)


def test_late_layout_ack_does_not_need_an_ocr_turn(monkeypatch):
    g = start(monkeypatch, guard=True)
    pf = g.pf
    pf._guard_wait("未确认站位", None, receipt=g.r)
    pf._consume_events([preview(), snapshot(403, second=False, my_seat=1)])
    assert pf._still_waiting(None)
    pf._consume_events([snapshot(404, second=False)])
    assert not pf._still_waiting(None)
    assert pf.state.board_entity_ids == {(3, 1): 10, (4, 2): 20}
    g.actor.reposition_board_unit.assert_not_called()
    g.v.read_state.assert_not_called()


def test_waiting_packet_blocks_unavailable_source_ocr_fallback(tmp_path):
    core = _make_controller(tmp_path, [""])
    b, _ = delayed_refresh()
    core._packet_bridge = b
    b.is_rest_turn_ready = Mock(return_value=(False, "暂缺名册"))
    core._execute_rest_turn_ocr_body = Mock(side_effect=AssertionError("整轮 OCR"))
    core._force_submit_ready_continue = Mock(side_effect=AssertionError("强制就绪"))
    result = core.execute_rest_turn(None, None, {})
    assert result["packet_wait"] and result["gestures"] == 0
    assert not result["ready_clicked"] and not result["actions"]


def test_failed_execution_does_not_select_a_sale(packet_game):
    g = packet_game
    g.control["block_risky_fallbacks"] = True
    pf = g.pf
    pf._prepare_live_action_view = Mock(return_value=True)
    pf._execute_alphaark_choice = Mock(return_value=(False, None))
    g.brain.decide.side_effect = [Box(kind="equip", label="手套"), Box(kind="sell", label="不应改卖")]
    assert g.run()["packet_wait"] and g.run()["packet_wait"]
    g.brain.decide.assert_called_once()
    assert not g.actor.method_calls
