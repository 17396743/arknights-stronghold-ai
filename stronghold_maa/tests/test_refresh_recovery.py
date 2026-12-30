"""Refresh completion via mocked screens and receipts. No input device."""
from copy import deepcopy
from unittest.mock import Mock

import pytest

from agent.alphaark_runtime import AlphaArkError
from agent.geometry import PixelPoint
from agent.packet_capture import PacketEvent
from agent.packet_receipts import PendingReceipt
from agent.vision import ShopSlotReading
from test_alphaark_receipts import demo, game, make_turn
from test_packet_ocr_review import game as packet_game, r15

CENTER = (1216, 458)


def _ocr(demo, monkeypatch, free=0):
    owner, brain, runner, st, device = demo
    turn = make_turn(demo, monkeypatch)
    turn.actor.dry_run = False
    turn.actor.k = 1.
    turn.actor.geo.refresh_btn.return_value = PixelPoint(1216, 458)
    owner.vision.has_facing_prompt = Mock(return_value=False)
    st.shop_capacity = 4
    st.refresh_cost = 0 if free else 1
    st.free_refreshes = free
    st.shop_cards[4] = ShopSlotReading(4, "伊桑", "operator")
    for c in st.shop_cards.values():
        c.price = 2
    runner.rows = [dict(kind="refresh")]
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    turn.actor.refresh_shop.assert_called_once()
    before = deepcopy(st)
    before.refresh_button_center = CENTER
    after = deepcopy(before)
    after.money -= int(not free)
    after.free_refreshes -= int(bool(free))
    after.shop_cards[4].name = "霜叶"
    return turn, owner, before, after, device.image


@pytest.mark.parametrize("free", [0, 1, 2])
@pytest.mark.parametrize("late", [True, False])
def test_ocr_completes_original_roll_without_double_debit(demo, monkeypatch, free, late):
    turn, owner, before, after, img = _ocr(demo, monkeypatch, free)
    owner.vision.read_state = Mock(side_effect=[deepcopy(before) for _ in range(3 if late else 4)] + [after])
    final, _ = turn.verify_shop_action(turn.actor, before, img)
    assert final is after and owner._alpha_pending_shop is None
    assert turn.actor.refresh_shop.call_count == (1 if late else 2)
    if not late:
        assert turn.actor.refresh_shop.call_args.kwargs == dict(
            shop_expanded=True, button_center=CENTER, force_pointer=True)
    assert turn.brain.counts["refreshes"] == 1
    assert owner._alpha_skip_refresh_round is None


@pytest.mark.parametrize("fault", [
    "moved", "blocked", "uncertain", "debit", "free", "new_round", "freeze", "promo", "missing", "override",
])
def test_ocr_must_revalidate_before_second_click(demo, monkeypatch, fault):
    turn, owner, before, _, img = _ocr(demo, monkeypatch)
    changed = deepcopy(before)
    if fault == "moved":
        changed.refresh_button_center = (1065, 458)
    elif fault == "blocked":
        owner.vision.has_facing_prompt.return_value = True
    elif fault == "uncertain":
        changed.uncertain_shop_slots = [3]
    elif fault == "debit":
        changed.money -= 1
    elif fault == "free":
        changed.free_refreshes += 1
    elif fault == "new_round":
        changed.round_num += 1
    elif fault == "freeze":
        changed.frozen = True
    elif fault == "promo":
        changed.in_promo_pick = True
    elif fault == "missing":
        changed.shop_cards.pop(4)
    else:
        owner._override_locked_fields.add("shop")
    owner.vision.read_state = Mock(side_effect=[deepcopy(before) for _ in range(3)] + [changed])
    with pytest.raises(AlphaArkError):
        turn.verify_shop_action(turn.actor, before, img)
    turn.actor.refresh_shop.assert_called_once()


def test_retry_budget_belongs_to_pending_roll_not_turn_object(demo, monkeypatch):
    turn, owner, before, _, img = _ocr(demo, monkeypatch)
    owner.vision.read_state = Mock(side_effect=lambda *a, **k: deepcopy(before))
    for trial in (turn, make_turn(demo, monkeypatch)):
        with pytest.raises(AlphaArkError):
            trial.verify_shop_action(turn.actor, before, img)
    assert turn.actor.refresh_shop.call_count == 2


def _packet(g, monkeypatch, free=0):
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    g.owner._override_locked_fields = set()
    g.control["force_continue"] = True
    g.batches.clear()
    st = g.pf.state
    st.my_seat = 1
    st.mode_id = "mode_multi_abyss"
    st.frozen, st.free_refreshes, st.refresh_cost = False, free, 0 if free else 1
    st.shop_capacity = 6
    cards = [dict(slot=i, name=name, price=2)
             for i, name in enumerate(("陨星", "卡达", "角峰", "霜叶", "伊桑", "拜松"))]
    st._apply_shop_list(cards)
    g.receipt = PendingReceipt(st, "refresh")
    frame = st.to_live_screen_state()
    frame.width, frame.height = 1280, 720
    frame.shop_expanded, frame.shop_capacity = True, 6
    frame.refresh_button_center = CENTER
    g.vis.read_state.return_value = frame
    g.actor.geo.refresh_btn.return_value = PixelPoint(1216, 458)
    cards[5] = {**cards[5], "name": "温蒂"}
    g.event = r15(632, 4 if free else 3, "伊桑", seat=1, my_seat=1, shop_cards=cards,
                  free_refreshes=max(0, free - 1), inventory_observed=True)
    return frame


def _attempt(g, retries=1):
    return g.pf._wait_ack_with_retry(628, "刷新商店", g.retry, retries=retries, receipt=g.receipt,
                                     stop_event=g.stop, is_shop_action=True, on_status=g.log.append,
                                     pause_on_timeout=True)


@pytest.mark.parametrize("free", [0, 1])
@pytest.mark.parametrize("refused", [False, True])
def test_packet_recovers_missed_or_refused_refresh(packet_game, monkeypatch, free, refused):
    g = packet_game
    _packet(g, monkeypatch, free)
    if refused:
        g.batches.append([PacketEvent(seq=629, ts=629.0, kind="action_ack", payload=dict(
            action="refresh", ok=False, seat=1, my_seat=1, round_num=15))])
    g.actor.refresh_shop.side_effect = lambda **kw: g.batches.append([g.event])
    assert _attempt(g) == (True, False)
    g.retry.assert_not_called()
    g.actor.refresh_shop.assert_called_once_with(shop_expanded=True, button_center=CENTER, force_pointer=True)
    assert not g.receipt.verified_unchanged and not g.receipt.rejected
    assert g.pf.state.shop_cards[5]["name"] == "温蒂"
    assert g.pf.state.money == (4 if free else 3)


@pytest.mark.parametrize("case", ["late", "no_ack", "stopped", "no_retry", "conflict", "wrong_label"])
def test_packet_uses_last_screen_and_limits_physical_retry(packet_game, monkeypatch, case):
    g = packet_game
    frame = _packet(g, monkeypatch)

    def read(*a, **kw):
        if g.vis.read_state.call_count == 3:
            if case == "late":
                g.batches.append([g.event])
            if case == "stopped":
                g.stop.set()
            if case == "conflict":
                frame.money = 3
            if case == "wrong_label":
                frame.refresh_button_center = (1065, 458)
        return frame

    g.vis.read_state.side_effect = read
    ok, _ = _attempt(g, retries=int(case != "no_retry"))
    assert ok == (case == "late")
    g.retry.assert_not_called()
    assert g.actor.refresh_shop.call_count == int(case == "no_ack")
    if case == "no_ack":
        assert g.receipt.verified_unchanged and g.pf.state.money == 4


def test_recheck_unaffordable_first_choice_then_execute_refresh(demo, monkeypatch):
    owner, brain, runner, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    runner.rows = [dict(kind="refresh"), dict(kind="freeze")]
    st.refresh_cost = st.money + 1
    turn.step(turn.actor, st, None, set(), set(), "m10", turn.same_rest)
    turn.actor.refresh_shop.assert_not_called()
    turn.actor.toggle_freeze.assert_not_called()
    assert brain.last_decision["refresh_recheck"]
    fresh = deepcopy(st)
    fresh.refresh_cost, fresh.free_refreshes = 0, 1
    turn.step(turn.actor, fresh, None, set(), set(), "m10", turn.same_rest)
    turn.actor.refresh_shop.assert_called_once()
    turn.actor.toggle_freeze.assert_not_called()


@pytest.mark.parametrize("fault", ["none", "roster", "wrong_charge", "manual"])
def test_delayed_debit_restores_legal_roll_only_on_same_shelf(demo, monkeypatch, fault):
    turn, owner, before, after, img = _ocr(demo, monkeypatch)
    after.shop_cards[3].name = "温蒂"
    pending = deepcopy(after)
    pending.money = before.money
    owner.vision.read_state = Mock(side_effect=lambda *a, **kw: deepcopy(pending))
    turn.verify_shop_action(turn.actor, pending, img)
    assert turn.refresh_held(pending)
    assert turn.refresh_held(after, preview=True)
    if fault == "roster":
        after.shop_cards[3].name = "陨星"
    if fault == "wrong_charge":
        after.money -= 1
    if fault == "manual":
        owner._override_locked_fields.add("money")
    assert turn.refresh_held(after) == (fault != "none")
    turn.actor.refresh_shop.assert_called_once()


def test_nonclassic_complete_shop_recovers_without_capacity_on_onnx(demo, monkeypatch):
    from agent.refresh_recovery import ShopActionVerifier, shelf
    turn, owner, before, after, img = _ocr(demo, monkeypatch)
    before.shop_capacity = after.shop_capacity = None
    assert shelf(before).capacity == 4
    missing = deepcopy(before)
    missing.shop_cards.pop(4)
    assert shelf(missing) is None
    verifier = ShopActionVerifier(owner, turn.context, turn.controller, turn.k)
    verifier.begin_refresh(before, 0)
    owner.vision.read_state = Mock(side_effect=[deepcopy(before) for _ in range(4)] + [after])
    final, _ = verifier.verify_shop_action(turn.actor, before, img)
    assert final is after and owner._alpha_pending_shop is None
    assert turn.actor.refresh_shop.call_count == 2


def test_packet_last_frame_failure_cannot_click(packet_game, monkeypatch):
    g = packet_game
    frame = _packet(g, monkeypatch)
    g.vis.read_state.side_effect = [frame, frame, OSError("lost frame")]
    ok, _ = _attempt(g)
    assert not ok
    g.actor.refresh_shop.assert_not_called()
    g.retry.assert_not_called()


@pytest.mark.parametrize("observed_cost", [1, 2, None])
def test_packet_without_refresh_quote_uses_three_standard_ocr_quotes(packet_game, monkeypatch, observed_cost):
    g = packet_game
    frame = _packet(g, monkeypatch)
    g.pf.state.refresh_cost = g.pf.state.frozen = None
    g.receipt = PendingReceipt(g.pf.state, "refresh")
    frame.refresh_cost = observed_cost
    g.actor.refresh_shop.side_effect = lambda **kw: g.batches.append([g.event])
    ok, _ = _attempt(g)
    assert ok == (observed_cost == 1)
    assert g.actor.refresh_shop.call_count == int(observed_cost == 1)
    if ok:
        assert g.vis.read_state.call_count == 3


@pytest.mark.parametrize("late_inventory", [True, False])
def test_command_ack_without_inventory_is_never_permission_to_pay_again(packet_game, monkeypatch, late_inventory):
    g = packet_game
    _packet(g, monkeypatch)
    g.batches.append([PacketEvent(seq=629, ts=629., kind="action_ack",
                                  payload=dict(action="refresh", ok=True, seat=1, round_num=15))])
    if late_inventory:
        g.batches.append([g.event])
    ok, _ = _attempt(g)
    assert ok == late_inventory
    assert g.receipt.refresh_ack_only
    assert not g.receipt.verified_unchanged
    g.actor.refresh_shop.assert_not_called()
    g.retry.assert_not_called()
