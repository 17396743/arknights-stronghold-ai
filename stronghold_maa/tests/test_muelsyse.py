"""缪尔赛思买后即卖，覆盖真实买卖回执流程、纯 OCR 及工作台热切换。"""
from __future__ import annotations

from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent import muelsyse as mu
from agent.alphaark_live import AlphaArkTurn
from agent.main import _PurchaseReceipt, _ShopPurchase
from agent.packet_fast import PacketFastController, PacketMatchState
from agent.packet_receipts import PendingReceipt
from agent.vision import DetailPanelReading, ShopSlotReading
from test_alphaark_live import demo, game, screen
from test_drag_shop import sim
from test_packet_fast import _DummyActor, _ScriptedPacketSource, _make_controller
from test_packet_ocr_review import game as packet_game, sync


def snapshots(price=3, name=mu.MUELSYSE, *, stand_in=False, old_name="慕斯", promo=False):
    identity = dict(is_stand_in=True, canonical_name=mu.MUELSYSE) if stand_in else {}
    common = dict(round_num=6, my_seat=2, seat=2, hp=18, map_id="m04", level=5,
                  is_rest_phase=True, shop_expanded=True, roster_known=True, units=[])
    old = dict(slot=9, name=old_name, entity_id=103)
    new = dict(slot=8, name=name, entity_id=121, **identity)
    bonus = [dict(slot=3, name="变形同构体")]
    price_card = dict(slot=2, name=name, kind="operator", price=price, **identity)
    bought = [dict(slot=2, name="", bought=True)]
    return (
        sync(630, **common, money=8, bench=[old], equip_bag=[], in_promo_pick=promo, shop_cards=[price_card]),
        sync(631, **common, money=8-price, bench=[old, new], equip_bag=bonus, in_promo_pick=False,
             shop_cards=bought, source_msg=354),
        sync(632, **common, money=9-price, bench=[old], equip_bag=bonus, in_promo_pick=False,
             shop_cards=bought, source_msg=306),
    )


def purchase(g, *args, **kwargs):
    before, after, sale = snapshots(*args, **kwargs)
    g.pf.state = PacketMatchState()
    g.pf.state.apply_event(before)
    receipt = PendingReceipt(g.pf.state, "buy", slot=2)
    g.pf.state.apply_event(after)
    assert receipt.matches(after, g.pf.state)
    g.batches[:] = [[sale]]
    g.pf.brain = Mock(is_alphaark=True, _override_locked_fields=set())
    g.pf._prepare_live_action_view = Mock(return_value=True)
    return receipt


def sell(g, receipt):
    return g.pf._sell_new_muelsyse(
        receipt, g.pf.state.to_live_screen_state(), g.log,
        stop_event=g.stop, on_status=g.log.append, pause_on_timeout=False,
    )


@pytest.mark.parametrize("price,promo,alias", [(4, False, False), (0, False, False),
                                               (0, True, False), (0, True, True), (4, False, True)])
def test_paid_free_promo_and_packet_confirmed_substitution(packet_game, price, promo, alias):
    g = packet_game
    name = mu.STAND_IN if alias else mu.MUELSYSE
    receipt = purchase(g, price, name, stand_in=alias, old_name=name, promo=promo)
    assert sell(g, receipt) == (True, False)
    g.actor.sell_bench_unit.assert_called_once_with(8, shop_expanded=True)
    assert g.pf.state.bench_entity_ids == {9: 103}
    assert g.pf.state.money == 9 - price
    g.pf.brain.record.assert_called_once_with("sell", uid=108)
    assert any("买后即卖确认" in msg for msg in g.log)
    assert sell(g, receipt) is None
    assert g.actor.sell_bench_unit.call_count == 1


@pytest.mark.parametrize("case", [
    "disabled", "stop", "paused", "pending_commands", "control_unavailable", "changed_control",
    "locked", "dry", "changed_slot", "id_reuse", "old_unknown_id", "new_unknown_id",
    "different_name", "elite", "equips", "summon", "merged", "two_new", "rejected",
    "wrong_seat", "new_match", "new_round", "battle", "ready", "spectator", "failed_view",
    "unknown_stand_in", "wrong_stand_in", "different_card", "old_slot_changed",
])
def test_packet_never_scans_or_sells_unrelated_units(packet_game, case):
    g = packet_game
    name = mu.STAND_IN if "stand_in" in case else "拜松" if case == "different_card" else mu.MUELSYSE
    receipt = purchase(g, name=name, old_name=name)
    s = g.pf.state
    unit = s.bench_units[8]
    if case == "disabled":
        g.control["auto_sell_muelsyse"] = False
    elif case == "stop":
        g.stop.set()
    elif case in ("paused", "pending_commands", "control_unavailable"):
        g.control[case] = True
    elif case == "changed_control":
        g.pf._prepare_live_action_view.side_effect = lambda *a, **kw: g.control.update(auto_sell_muelsyse=False) or True
    elif case == "locked":
        g.pf.brain._override_locked_fields = {"bench"}
    elif case == "dry":
        g.actor.dry_run = True
    elif case == "changed_slot":
        g.pf._prepare_live_action_view.side_effect = lambda *a, **kw: s.bench_entity_ids.update({8: 999}) or True
    elif case == "id_reuse":
        s.bench_entity_ids[8] = 103
    elif case == "old_unknown_id":
        receipt.bench_entity_ids.clear()
    elif case == "new_unknown_id":
        s.bench_entity_ids.pop(8)
    elif case == "different_name":
        unit["name"] = "拜松"
    elif case == "elite":
        unit["elite"] = True
    elif case == "equips":
        unit["equip_items"] = [dict(name="盟约之币")]
    elif case == "summon":
        unit["is_summon"] = True
    elif case == "merged":
        s.bench_units.pop(8)
        s.bench_units[9] = dict(s.bench_units[9], elite=True)
    elif case == "two_new":
        s.bench_units[7] = dict(unit, slot=7)
    elif case == "rejected":
        receipt.rejected = True
    elif case == "wrong_seat":
        s.my_seat = 3
    elif case == "new_match":
        s.match_epoch += 1
    elif case == "new_round":
        s.round_num += 1
    elif case in ("battle", "ready", "spectator"):
        setattr(s, "is_spectating" if case == "spectator" else "is_" + case, True)
    elif case == "failed_view":
        g.pf._prepare_live_action_view.return_value = False
    elif case == "wrong_stand_in":
        s.stand_in_map = {name: "拜松"}
    elif case == "old_slot_changed":
        s.bench_units[9] = dict(s.bench_units[9], name="深靛")
    assert sell(g, receipt) is None
    g.actor.sell_bench_unit.assert_not_called()
    g.pf.brain.record.assert_not_called()


def test_map_alone_can_confirm_alias_but_explicit_negatives_take_precedence(packet_game):
    g = packet_game
    receipt = purchase(g, 0, mu.STAND_IN)
    g.pf.state.stand_in_map = {mu.STAND_IN: mu.MUELSYSE}
    assert mu.packet_target(receipt, g.pf.state) == (8, mu.STAND_IN, 121)
    g.pf.state.bench_units[8]["is_stand_in"] = False
    assert mu.packet_target(receipt, g.pf.state) is None


@pytest.mark.parametrize("case", [
    "unchanged", "old_board_to_new_slot", "board_id_lost", "old_id_reused",
    "unknown_new_id", "another_board_arrival", "old_bench_replaced", "overflow",
])
def test_packet_purchase_distinguishes_same_name_board_units(packet_game, case):
    first, after, _ = snapshots()
    old = dict(col=2, row=2, name=mu.MUELSYSE, entity_id=220)
    first.payload["units"] = [old]
    after.payload["units"] = [dict(old)]
    if case == "old_board_to_new_slot":
        after.payload["units"][0]["entity_id"] = 121
        after.payload["bench"][1]["entity_id"] = 220
    if case == "board_id_lost":
        del after.payload["units"][0]["entity_id"]
    if case == "old_id_reused":
        after.payload["bench"][1]["entity_id"] = 220
    if case == "unknown_new_id":
        del after.payload["bench"][1]["entity_id"]
    if case == "another_board_arrival":
        after.payload["units"].append(dict(col=3, row=2, name="慕斯", entity_id=301))
    if case == "old_bench_replaced":
        after.payload["bench"][0] = dict(after.payload["bench"][0], entity_id=405)
    if case == "overflow":
        first.payload["overflow_bench"] = [dict(y=-11, entity_id=121, name=mu.MUELSYSE)]
    s = packet_game.pf.state = PacketMatchState()
    s.apply_event(first)
    receipt = PendingReceipt(s, "buy", slot=2)
    s.apply_event(after)
    assert receipt.matches(after, s)
    if case == "unchanged":
        assert mu.packet_target(receipt, s) == (8, mu.MUELSYSE, 121)
    else:
        assert mu.packet_target(receipt, s) is None
        assert sell(packet_game, receipt) is None
        packet_game.actor.sell_bench_unit.assert_not_called()


@pytest.mark.parametrize("field", ["shop_cards", "bench"])
@pytest.mark.parametrize("mapped", [False, True])
def test_explicit_uncertainty_survives_normalization(packet_game, field, mapped):
    from dataclasses import replace
    from agent.packet_capture import StrongholdCatalogMapper

    first, second, _ = snapshots()
    (first if field == "shop_cards" else second).payload[field][-1]["uncertain"] = True
    if mapped:
        mapper = StrongholdCatalogMapper()
        first, second = (replace(ev, payload=mapper.normalize_payload(ev.kind, ev.payload))
                         for ev in (first, second))
    s = packet_game.pf.state = PacketMatchState()
    s.apply_event(first)
    if field == "shop_cards":
        assert s.to_live_screen_state().uncertain_shop_slots == [2]
    receipt = PendingReceipt(s, "buy", slot=2)
    s.apply_event(second)
    assert mu.packet_target(receipt, s) is None
    assert sell(packet_game, receipt) is None
    packet_game.actor.sell_bench_unit.assert_not_called()


@pytest.mark.parametrize("case", ["moved", "no_income", "wrong_income", "changed_later", "bare_ack"])
def test_auto_sale_does_not_commit_a_false_receipt(packet_game, case):
    g = packet_game
    receipt = purchase(g)
    result = g.batches[0][0]
    if case == "moved":
        result.payload["units"] = [dict(col=1, row=2, name=mu.MUELSYSE, entity_id=121)]
    if case == "changed_later":
        g.batches[0].append(sync(633, **dict(result.payload, units=[
            dict(col=1, row=2, name=mu.MUELSYSE, entity_id=121),
        ])))
    if case == "no_income":
        result.payload["money"] = g.pf.state.money
    if case == "wrong_income":
        result.payload["money"] = g.pf.state.money + 2
    if case == "bare_ack":
        from agent.packet_capture import PacketEvent
        g.batches[:] = [[PacketEvent(seq=632, ts=632., kind="action_ack", payload={"action": "sell"})]]
    assert sell(g, receipt) == (False, False)
    g.actor.sell_bench_unit.assert_called_once()
    g.pf.brain.record.assert_not_called()
    assert sell(g, receipt) is None
    g.actor.sell_bench_unit.assert_called_once()


def test_sale_waits_for_late_payment_without_repeating_drag(packet_game):
    g = packet_game
    receipt = purchase(g)
    sold = g.batches[0][0]
    g.batches[:] = [[sync(632, **dict(sold.payload, money=g.pf.state.money))],
                    [sync(633, **sold.payload)]]
    assert sell(g, receipt) == (True, False)
    assert g.pf.state.money == 6 and not g.batches
    g.actor.sell_bench_unit.assert_called_once()
    g.pf.brain.record.assert_called_once()


def test_sale_timeout_no_duplicate_touch_or_false_record(packet_game):
    g = packet_game
    receipt = purchase(g)
    g.batches.clear()
    g.pf._wait_ack_with_retry = Mock(return_value=(False, False))
    assert sell(g, receipt) == (False, False)
    g.actor.sell_bench_unit.assert_called_once()
    assert g.pf._wait_ack_with_retry.call_args.kwargs["retries"] == 0
    g.pf.brain.record.assert_not_called()


def test_workbench_manual_switch_defaults_to_on_and_is_shared(tmp_path):
    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=tmp_path)
    owner = _make_controller(tmp_path)
    key = "auto_sell_muelsyse"
    legacy = web.get_manual_control()
    assert legacy.pop(key) is True
    web._write_manual_control(legacy)
    assert web.get_manual_control()[key] is True and owner.read_manual_control()[key] is True
    assert web.update_manual_control({key: False})[0]
    assert owner.read_manual_control()[key] is False
    assert StrongholdWebController(root_dir=tmp_path).get_manual_control()[key] is False
    for value in ["false", 1, None]:
        assert not web.update_manual_control({key: value})[0]
        assert owner.read_manual_control()[key] is False
    assert web.update_manual_control({key: True})[0]
    assert owner.read_manual_control()[key] is True


@pytest.mark.parametrize("price,promo,enabled", [(3, False, True), (0, True, True), (3, False, False)])
def test_sale_precedes_second_rank_even_on_last_step(tmp_path, price, promo, enabled):
    first, bought, sold = snapshots(price, promo=promo)
    src = _ScriptedPacketSource([[first], [bought]] + ([[sold]] if enabled else []))
    o, actor = _make_controller(tmp_path), _DummyActor()
    o._write_manual_control({**o.read_manual_control(), "auto_sell_muelsyse": enabled})
    brain = Mock(is_alphaark=True, _override_locked_fields=set())
    brain.observe.return_value = Obj(board=[], bench=[])
    brain.decide.return_value = Obj(kind="offer" if promo else "buy", slot=2,
                                   label="领取" if promo else "购买", raw={"price": price})
    controller = PacketFastController(src, owner=o, brain=brain, actor=actor,
                                      ack_timeout_sec=.05, poll_interval_sec=.005)
    controller.project_to_controller = Mock(side_effect=lambda **kw: controller.state.to_live_screen_state())
    log = []
    res = controller.execute_rest_turn_packet_fast(
        {"dry_run": False, "auto_ready": False, "max_actions_per_round": 1}, on_status=log.append,
    )
    assert [(a, s) for a, s, _ in actor.calls] == (
        [("buy_shop_card", 2)] + ([("sell_bench_unit", 8)] if enabled else [])
    ), (log, res)
    assert brain.decide.call_count == 1
    assert res["trace"]["actions_executed"] == 1 + int(enabled)
    assert (8 in controller.state.bench_units) is not enabled
    assert any(item["name"] == "变形同构体" for item in controller.state.equip_bag.values())


def ocr_purchase(demo, monkeypatch, *, price=3, promo=False, name=mu.MUELSYSE,
                 identity=None, inspect=True, enabled=True, detail=None):
    o, b, runner, st, device = demo
    o._write_manual_control({**o.read_manual_control(), "auto_sell_muelsyse": enabled,
                             "click_inspect_uncertain": inspect})
    st.in_promo_pick = promo
    st.shop_cards[3] = ShopSlotReading(3, name, "operator", **(identity or {}))
    if identity:
        # 抓包转识图后，画面仍是郁金香，模型牌架用缪尔赛思。
        b.ops = b.ops | {mu.MUELSYSE}
        b.sync_live_state(st, map_id="m10")
        assert b.env.shop[3].name == mu.MUELSYSE
    else:
        b.env.shop[3].name = name
    t = AlphaArkTurn(o, b, object(), device, 1, [])
    t.actor = Mock(dry_run=False, k=1., w=1280, h=720, ctrl=device)
    t.st, t.locked = st, set()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[0, 0] = 255
    t.frame = Mock(return_value=frame)
    cash = st.money - price
    receipt = _PurchaseReceipt(True, True if price else None, 8, frozenset({8, 9}))
    monkeypatch.setattr(_ShopPurchase, "run", lambda _: receipt)
    o.vision.detect_occupied_bench_slots.side_effect = [[9], [8, 9], [8, 9], [9], [9]]
    o.vision.read_state.side_effect = None
    o.vision.read_state.return_value = screen(money=None, shop_expanded=False)
    o.vision.read_money = Mock(side_effect=[cash, cash, cash + 1, cash + 1])
    o.inspect_point_via_detail = Mock(return_value=DetailPanelReading(**(
        dict(name=name, kind="operator", confidence=1., panel_opened=True, elite=0, exact_title=True)
        | (detail or {}))))
    choice = Obj(label="免费领取" if not price else "购买", slot=3, raw={"price": price})
    return o, b, t, lambda: t._purchase(choice, frame, set())


@pytest.mark.parametrize("price,promo,alias", [(3, False, False), (0, True, False), (0, False, False),
                                               (0, True, True)])
def test_ocr_commits_only_fresh_slot_and_confirmed_income(demo, monkeypatch, price, promo, alias):
    identity = dict(canonical_name=mu.MUELSYSE, is_stand_in=True) if alias else None
    name = mu.STAND_IN if alias else mu.MUELSYSE
    o, b, t, execute = ocr_purchase(demo, monkeypatch, price=price, promo=promo, name=name, identity=identity)
    result = execute()
    assert not result.bought_operator and result.money == 6 - price
    o.inspect_point_via_detail.assert_called_once()
    t.actor.sell_bench_unit.assert_called_once_with(8, shop_expanded=True)
    assert b.counts["sells"] == b.counts["buys"] == 1
    assert o.live_bench_slots == [(9, "慕斯")] and 8 not in o.live_bench_meta
    assert o._last_detected_bench_occ == [9]


@pytest.mark.parametrize("kw", [
    dict(name=mu.STAND_IN), dict(name="拜松"), dict(enabled=False), dict(inspect=False),
    dict(detail=dict(name="拜松")), dict(detail=dict(confidence=.6)), dict(detail=dict(elite=1)),
    dict(detail=dict(elite=None)), dict(detail=dict(equips=["盟约之币"])), dict(detail=dict(panel_opened=False)),
])
def test_ocr_does_not_sell_without_permission_and_proof(demo, monkeypatch, kw):
    o, b, t, execute = ocr_purchase(demo, monkeypatch, **kw)
    assert execute().bought_operator
    t.actor.sell_bench_unit.assert_not_called()
    assert b.counts["sells"] == 0 and len(o.live_bench_slots) == 2
    if not kw.get("detail"):
        o.inspect_point_via_detail.assert_not_called()


def test_ocr_no_second_drag_or_lost_ledger_on_uncertain_sale(demo, monkeypatch):
    o, b, t, execute = ocr_purchase(demo, monkeypatch)
    o.vision.detect_occupied_bench_slots.side_effect = [[9]] + [[8, 9]] * 8
    o.vision.read_money = Mock(return_value=2)
    o._pause_for_verification = Mock(side_effect=RuntimeError("复核"))
    with pytest.raises(RuntimeError, match="复核"):
        execute()
    t.actor.sell_bench_unit.assert_called_once()
    assert b.counts["sells"] == 0 and (8, mu.MUELSYSE) in o.live_bench_slots


def test_ocr_cannot_separate_an_old_board_copy_from_new_arrival(demo, monkeypatch):
    o, b, t, execute = ocr_purchase(demo, monkeypatch)
    o.board_unit_records[(1, 0)] = mu.MUELSYSE
    assert execute().bought_operator
    t.actor.sell_bench_unit.assert_not_called()
    assert b.counts["sells"] == 0


@pytest.mark.parametrize("case", ["verified", "elite", "new_round", "manual", "different_slot", "closed_shop",
                                  "missing_income", "changed_balance", "disabled", "same_name_new_id"])
def test_packet_timeout_reuses_verified_panel_once(packet_game, monkeypatch, case):
    from agent.packet_ocr_review import ShopObservation, ReviewTarget

    g = packet_game
    first, _, _ = snapshots()
    s = g.pf.state = PacketMatchState()
    s.apply_event(first)
    receipt = PendingReceipt(s, "buy", slot=2)
    target = ReviewTarget(8, mu.MUELSYSE, 5)
    detail = DetailPanelReading(mu.MUELSYSE, "operator", confidence=1., panel_opened=True,
                                elite=int(case == "elite"))
    monkeypatch.setattr("agent.packet_ocr_review.read_shop_observation",
                        Mock(return_value=ShopObservation(5, (), target=target)))

    def inspect(target, *, on_verified, before_click, **kw):
        assert before_click()
        on_verified(detail)
        return True

    monkeypatch.setattr("agent.packet_ocr_review.inspect_target", inspect)
    g.pf._wait_for_ack_or_delta = Mock(return_value=False)
    g.pf.brain = Obj(is_alphaark=True, _override_locked_fields=set())
    g.owner.live_bench_summon_slots = {}
    g.owner._state_round_token.side_effect = lambda st: st.round_num
    g.vis.read_state.return_value = screen(round_num=6, shop_expanded=False, money=None)
    g.vis.is_shop_expanded.return_value = case != "closed_shop"
    g.vis.read_money.side_effect = ([4] if case == "changed_balance" else [5] * 7 if case == "missing_income"
                                    else [5, 6, 6])
    g.vis.detect_occupied_bench_slots.side_effect = [[7 if case == "different_slot" else 8, 9]] + [[9]] * 6
    assert not g.pf._review_missing_shop_update(630, receipt, stop_event=g.stop, on_status=g.log.append)
    assert g.pf.trace.degraded_reason == "ocr_confirmed_waiting_sync"
    assert receipt.ocr_arrival == (target, detail)
    if case == "new_round":
        s.round_num += 1
    elif case == "manual":
        g.control["paused"] = True
    elif case == "disabled":
        g.control["auto_sell_muelsyse"] = False
    elif case == "same_name_new_id":
        s.bench_entity_ids[9] = 500
    actions = []
    g.pf._sell_reviewed_muelsyse(receipt, actions, stop_event=g.stop, on_status=g.log.append)
    assert receipt.ocr_arrival is None
    g.owner.inspect_point_via_detail.assert_not_called()
    if case in ("verified", "missing_income"):
        g.actor.sell_bench_unit.assert_called_once_with(8, shop_expanded=True)
        assert actions == [mu.label(8, mu.MUELSYSE)]
        assert g.owner._pause_for_verification.called == (case == "missing_income")
    else:
        assert not actions
        g.actor.sell_bench_unit.assert_not_called()
    # 复核期间不伪造抓包余额或库存。
    assert s.money == 8 and s.bench_entity_ids == {9: 500 if case == "same_name_new_id" else 103}


def test_receipt_timeout_cannot_trigger_another_sale(packet_game):
    g = packet_game
    receipt = purchase(g)
    g.pf._wait_ack_with_retry = Mock(return_value=(False, False))
    assert sell(g, receipt) == (False, False)
    assert sell(g, receipt) is None
    g.actor.sell_bench_unit.assert_called_once()


def test_ocr_abort_after_switch_changes_during_detail(demo, monkeypatch):
    o, b, t, execute = ocr_purchase(demo, monkeypatch)
    detail = o.inspect_point_via_detail.return_value

    def disable(*args, **kw):
        o._write_manual_control({**o.read_manual_control(), "auto_sell_muelsyse": False})
        return detail

    o.inspect_point_via_detail.side_effect = disable
    assert execute().bought_operator
    t.actor.sell_bench_unit.assert_not_called()
    assert b.counts["sells"] == 0


def test_split_inventory_catches_up_without_resending_gestures(packet_game):
    from agent.packet_capture import PacketEvent

    g = packet_game
    receipt = purchase(g)
    first, bought, _ = snapshots()
    s = g.pf.state = PacketMatchState()
    s.apply_event(first)
    g.pf.project_to_controller.side_effect = lambda **kw: s.to_live_screen_state()
    sold = g.batches[0][0]
    ack = PacketEvent(seq=632, ts=632., kind="action_ack", payload={"action": "sell"})
    g.batches[:] = [[bought], [ack], [sync(633, **sold.payload)]]
    assert sell(g, receipt) == (True, False)
    g.actor.sell_bench_unit.assert_called_once()
    assert s.bench_entity_ids == {9: 103} and s.money == 6


def test_bare_purchase_receipt_does_not_sell_old_card(packet_game):
    g = packet_game
    receipt = purchase(g, old_name=mu.MUELSYSE)
    g.pf.state = PacketMatchState()
    g.pf.state.apply_event(snapshots(old_name=mu.MUELSYSE)[0])
    g.batches.clear()
    g.pf._wait_for_ack_or_delta = Mock(return_value=False)
    assert sell(g, receipt) is None
    g.actor.sell_bench_unit.assert_not_called()


@pytest.mark.parametrize("scale", [.9, 1.])
@pytest.mark.parametrize("packet", [False, True])
def test_real_touch_uses_new_slot_and_closed_shop_only(sim, packet, scale):
    g, c, actor, pf = sim.g, sim.c, sim.a, sim.pf
    actor.k = scale
    before, bought, sale = snapshots(0, promo=True)
    c.phase.round_num = 6
    pf.state.apply_event(before)
    receipt = PendingReceipt(pf.state, "buy", slot=2)
    pf.state.apply_event(bought)
    actions = []
    if packet:
        c.after_drag = lambda: sim.packets.append(sale)
        result = pf._sell_new_muelsyse(receipt, pf.state.to_live_screen_state(g, ui_scale=scale), actions,
                                        stop_event=None, on_status=None, pause_on_timeout=False)
        assert result == (True, False)
    else:
        sim.owner.live_bench_summon_slots = {}
        sim.owner._check_auto_input = Mock()
        sim.owner.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
            mu.MUELSYSE, "operator", confidence=1., panel_opened=True, elite=0))
        sim.vis.detect_occupied_bench_slots.side_effect = lambda *a, **kw: [9] if c.swipes else [8, 9]
        sim.vis.is_shop_expanded.side_effect = lambda *a, **kw: c.expanded
        sim.vis.read_money.side_effect = lambda *a, **kw: 9 if c.swipes else 8
        assert mu.sell_from_screen(sim.owner, object(), actor, c.get, name=mu.MUELSYSE, slot=8,
                                   before=[9], money=8, turn=6, actions=actions, log=lambda _: None) == 9
        assert c.expanded and actor.drag_view is None
        sim.owner.inspect_point_via_detail.assert_called_once()
    assert actions == [mu.label(8, mu.MUELSYSE)]
    src = g.bench_slot_point(8, 1280, 720, shop_expanded=False, k=scale)
    dest = g.sell_drop_zone(1280, 720, scale)
    assert c.swipes == [(src.x, src.y, dest.x, dest.y, False)]


@pytest.mark.parametrize("from_board", [False, True])
def test_transient_third_copy_is_not_a_sellable_arrival(packet_game, from_board):
    g = packet_game
    receipt = purchase(g, old_name=mu.MUELSYSE)
    other = dict(name=mu.MUELSYSE, elite=False)
    if from_board:
        receipt.board[(1, 1)] = other
        g.pf.state.board_units[(1, 1)] = other
    else:
        receipt.bench[6] = other
        g.pf.state.bench_units[6] = other
        receipt.bench_entity_ids[6] = g.pf.state.bench_entity_ids[6] = 102
    assert sell(g, receipt) is None
    g.actor.sell_bench_unit.assert_not_called()


@pytest.mark.parametrize("locked", [False, True])
def test_free_pick_can_read_balance_after_promo_but_respects_override(demo, monkeypatch, locked):
    o, b, t, execute = ocr_purchase(demo, monkeypatch, promo=True, price=0)
    t.st.money = None
    if locked:
        t.locked.add("money")
    result = execute()
    assert t.actor.sell_bench_unit.call_count == int(not locked)
    if not locked:
        assert result.money == 6


def test_ocr_rejects_an_unrelated_shadow_card_even_when_alias_is_confirmed(demo, monkeypatch):
    o, b, t, execute = ocr_purchase(demo, monkeypatch, name=mu.STAND_IN,
                                    identity=dict(is_stand_in=True, canonical_name=mu.MUELSYSE))
    b.env.shop[3].name = "拜松"
    o._pause_for_verification = Mock(side_effect=RuntimeError("货架不同"))
    with pytest.raises(RuntimeError, match="货架不同"):
        execute()
    t.actor.sell_bench_unit.assert_not_called()


def test_real_tulip_loadout_from_start_through_inventory(tmp_path):
    from agent.stronghold_proto import StrongholdBinaryDecoder
    from test_packet_stand_ins import _apply, _frame, _start
    from test_stronghold_proto import _build_306_payload

    dec = StrongholdBinaryDecoder(context_cache_path=tmp_path / "local-session.json")
    s = PacketMatchState()
    opening = _start([("chess_char_6_19_a", "char_608_acpion", 1)])
    _apply(s, dec.feed_frame(opening))
    assert s.stand_in_map[mu.STAND_IN] == mu.MUELSYSE

    def inventory(after):
        data = _build_306_payload(
            seat=1, hp=18, round_num=12, level=6, gold=6 if after else 10, price=8,
            offers=[] if after else [(0, 4, 274, 0)], chars=[(581, 274, [])] if after else [],
            items=[], units=[(581, 0, -2, 0, 0)] if after else [],
            bond_ids=dec.catalog.bond_identifiers, bond_overrides={10: (True, 5, 2)},
        )
        _apply(s, dec.feed_frame(_frame(306, data)))

    inventory(False)
    slot, = [slot for slot, row in s.shop_cards.items() if row.get("name") == mu.STAND_IN]
    receipt = PendingReceipt(s, "buy", slot=slot)
    inventory(True)
    dest, = s.bench_units
    assert mu.packet_target(receipt, s) == (dest, mu.STAND_IN, 581)
