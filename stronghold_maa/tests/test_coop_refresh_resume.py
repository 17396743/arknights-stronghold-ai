"""A confirmed refresh may close a co-op observation fallback, never a pending sale/move."""
from dataclasses import replace
import struct
from unittest.mock import Mock

import pytest

from agent.alphaark_live import AlphaArkTurn, Step
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_receipts import PendingReceipt
from agent.stronghold_proto import ProtoFrame, Roster, StrongholdBinaryDecoder
from test_alphaark_live import demo, game
from test_coop_prep_budget import bridge_for_round, clock, recovering, setup_live


def cards(first):
    return [dict(slot=i, name=name, kind="operator", price=2) for i, name in
            enumerate((first, "拜松", "慕斯", "深靛"), 2)]


def inventory(seq, first="寒檀", balance=2, **overrides):
    payload = dict(source_msg=306, seat=2, my_seat=2, round_num=10, mode_id="mode_multi_abyss",
                   is_rest_phase=True, money=balance, hp=18, level=1, shop_capacity=4, frozen=False,
                   inventory_observed=True, roster_known=True, units=[], bench=[], equip_bag=[],
                   shop_cards=cards(first))
    return PacketEvent(seq=seq, ts=seq, kind="round_sync", payload={**payload, **overrides})


def push(b, *events):
    for e in events:
        b.pf.state.apply_event(e)
    b._handle_round_or_match_transition(list(events))


def view(b):
    return replace(b.pf.state.to_live_screen_state(), shop_expanded=True)


def prime(b):
    mc = dict(force_continue=True, paused=False, pending_commands=[], click_inspect_uncertain=True)
    b.pf._read_manual_control_safe = Mock(side_effect=lambda: dict(mc))
    b.pf.project_to_controller = Mock()
    push(b, inventory(2, "霜叶", 3))
    return mc


def remember(b, free=0):
    first = view(b)
    pending = (10, (3, free, AlphaArkTurn._shop_sig(first)), False)
    b.begin_ocr_refresh(first, pending)
    assert b._ocr_refresh is not None
    return pending


def local_status(seq, **changes):
    decoder = StrongholdBinaryDecoder()
    decoder.my_seat, decoder.round_num, decoder.phase = 2, 10, "prep"
    decoder.mode_id, decoder.roster = "mode_multi_abyss", Roster((), (), 0, 0)
    data = struct.pack("!HBBBBHBBBB4s", 1, 2, 0, 0, 1, 18, 2, 0, 0, 0, bytes(4))
    [(kind, payload, ts)] = decoder.feed_frame(
        ProtoFrame(ts_ms=seq * 1000, dir="s2c", msg=310, data=data, role="battle"))
    assert (payload["level"], payload["shop_capacity"]) == (1, 4)
    return PacketEvent(seq=seq, ts=ts, kind=kind, payload={**payload, **changes})


@pytest.mark.parametrize("free", [0, 1])
def test_first_matching_own_inventory_releases_once_even_with_status_in_batch(clock, free):
    b = bridge_for_round()
    prime(b)
    turn = recovering(b)
    with b.suspend_projection_for_ocr():
        pending = remember(b, free)
        push(b, local_status(3), inventory(4, balance=2 + free), local_status(5))
        frame = view(b)
        clock.now += 6.2
        assert b.resume_from_ocr(turn, frame, refresh=pending)
        assert not b.resume_from_ocr(turn, frame, refresh=pending)
        assert b._recovery_turn is None and b._ocr_refresh is None
        b.pf.project_to_controller.assert_called_once()


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("case", [
    "same", "same_next_poll", "conflict", "reverted", "capacity", "other_view",
    "other_seat", "unrelated", "status_only", "free", "frozen", "wrong_round",
])
def test_status_can_only_preserve_an_existing_refresh_receipt(clock, timeout, case):
    from agent.packet_fast import ACT_REFRESH

    b = bridge_for_round()
    prime(b)
    turn = b.pf.state.match_epoch, 10
    if timeout:
        b.pf._held_shop_actions[ACT_REFRESH] = turn
        b._recover_turn(turn, "ack_timeout", {"failed_kind": "refresh"})
    else:
        recovering(b)
    with b.suspend_projection_for_ocr():
        pending = None if timeout else remember(b)
        events = [] if case == "status_only" else [inventory(3, in_promo_pick=False)]
        patch = {
            "conflict": dict(level=2, shop_capacity=5), "reverted": dict(level=2, shop_capacity=5),
            "capacity": dict(shop_capacity=5), "other_view": dict(view_seat=3), "other_seat": dict(seat=3),
            "free": dict(free_refreshes=0), "frozen": dict(frozen=False), "wrong_round": dict(round_num=9),
        }.get(case, {})
        if case == "same_next_poll":
            push(b, *events)
            events = []
        if case == "unrelated":
            events.append(PacketEvent(seq=4, ts=4, kind="round_sync",
                                      payload=dict(source_msg=310, team_states=[dict(seat=3, level=4)])))
        else:
            events.append(local_status(4, **patch))
        if case == "reverted":
            events.append(local_status(5))
        push(b, *events)
        expected = case in ("same", "same_next_poll", "unrelated")
        assert b.resume_from_ocr(turn, view(b), refresh=pending) == expected
        if timeout:
            assert (ACT_REFRESH not in b.pf._held_shop_actions) == expected
        assert not b.pf.trace.actions_executed


@pytest.mark.parametrize("case", [
    "stale", "old_seq", "no_response", "seat", "teammate", "different_round", "battle", "promo", "ready",
    "no_force", "pause", "override", "blocked_equip", "blocked_shop", "source", "no_inspect", "before_ready",
    "identity", "incomplete", "ambiguous", "bad_price", "no_price", "bad_kind", "wrong_name", "wrong_level",
    "wallet", "packet_money", "unchanged", "unknown", "partial", "other_action", "short_shelf", "inventory",
    "second_response", "different_then_matching", "packet_only", "delta_before_full", "new_sale", "no_token",
    "credits", "capacity", "freeze_conflict", "missing_freeze",
])
def test_ambiguous_result_never_authorizes_handoff(clock, case):
    b = bridge_for_round()
    mc = prime(b)
    turn = recovering(b)
    with b.suspend_projection_for_ocr():
        pending = remember(b)
        changes = {"teammate": dict(seat=4), "different_round": dict(round_num=11),
                   "packet_money": dict(money=1), "unchanged": dict(shop_cards=cards("霜叶")),
                   "unknown": dict(unknown_ids=[123]), "partial": dict(incremental=True),
                   "other_action": dict(source_msg=354, action="buy", replace_shop=True, incremental=False, ack_seq=15),
                   "short_shelf": dict(shop_cards=cards("寒檀")[:3]),
                   "inventory": dict(inventory_observed=False),
                   "new_sale": dict(bench=[dict(slot=1, name="慕斯")])}.get(case, {})
        update = inventory(2 if case == "old_seq" else 3, **changes)
        if case == "other_action":
            update = replace(update, kind="action_ack")
        if case == "second_response":
            push(b, update, inventory(4, "阿米娅"))
        elif case in ("different_then_matching", "delta_before_full"):
            push(b, inventory(3, "阿米娅", 3, incremental=case == "delta_before_full"), inventory(4))
        elif case != "no_response":
            push(b, update)
        out = view(b)
        if case == "stale":
            clock.now += 8.1
        elif case == "seat":
            b.pf.state.my_seat = 4
        elif case == "battle":
            b.pf.state.is_battle = True
        elif case == "promo":
            out.in_promo_pick = True
        elif case == "ready":
            out.is_ready = True
        elif case == "no_force":
            mc["force_continue"] = False
        elif case == "pause":
            mc["paused"] = True
        elif case == "before_ready":
            mc["pause_before_ready"] = True
        elif case == "override":
            mc["pending_commands"] = ["edit"]
        elif case == "no_inspect":
            mc["click_inspect_uncertain"] = False
        elif case == "blocked_equip":
            b.pf._held_equip_slots = {2: turn}
        elif case == "blocked_shop":
            b.pf._held_shop_actions[3] = turn
        elif case == "source":
            b.pf._check_source_unreadable = Mock(return_value=True)
        elif case == "identity":
            pending = tuple(list(pending))
        elif case == "no_token":
            pending = None
        elif case == "packet_only":
            b.owner = Mock(info_source="packet")
        elif case == "incomplete":
            del out.shop_cards[3]
        elif case == "ambiguous":
            out.shop_cards[2].confidence = .64
        elif case == "bad_price":
            out.shop_cards[2].price = 1
        elif case == "no_price":
            out.shop_cards[2].price = None
        elif case == "bad_kind":
            out.shop_cards[2].kind = "equipment"
        elif case == "wrong_name":
            out.shop_cards[2].name = "阿米娅"
        elif case == "wrong_level":
            out.level = 2
        elif case == "wallet":
            out.money = 10
        elif case == "credits":
            out.free_refreshes = 2
        elif case == "capacity":
            out.shop_capacity = 6
        elif case in ("freeze_conflict", "missing_freeze"):
            out.frozen = True if case == "freeze_conflict" else None
        assert not b.resume_from_ocr(turn, out, refresh=pending), case
        b.pf.project_to_controller.assert_not_called()
    assert b._ocr_refresh is None


@pytest.mark.parametrize("free", [0, 1])
def test_ocr_turn_returns_on_same_frame_before_another_model_action(clock, demo, monkeypatch, free):
    o, device, cfg, b, _ = setup_live(demo, monkeypatch, 10)
    del b.resume_from_ocr
    b.owner = b.pf.owner = o
    prime(b)
    first = view(b)
    frames = [first]
    attempts = []

    def perform(self, actor, st, img, *args, **kwargs):
        assert st is first and not attempts
        attempts.append(st)
        self.st = st
        self._pending_refresh = (st.money, free, self._shop_sig(st))
        self._remember_shop_action()
        assert b._ocr_refresh is not None
        push(b, inventory(3, balance=2 + free))
        frames.append(view(b))
        return Step(money=2 + free)

    o.vision.read_state = Mock(side_effect=lambda *a, **kw: frames.pop(0))
    monkeypatch.setattr(AlphaArkTurn, "step", perform)
    with b.suspend_projection_for_ocr():
        result = o._run_rest_turn(object(), device, {**cfg, "max_actions_per_round": 2})
    assert result["resumed_packet"] and not result["ready_clicked"]
    assert attempts == [first] and o.vision.read_state.call_count == 2
    assert all(c.kwargs.get("read_covenants") is False for c in o.vision.read_state.call_args_list)
    assert o.vision.read_covenant_bar.call_count == 1
    assert o._alpha_pending_shop is None and b._recovery_turn is None
    b.pf.project_to_controller.assert_called_once()
    o._submit_ready.assert_not_called()
    o._self_heal_alphaark_state.assert_not_called()


@pytest.mark.parametrize("case", ["ok", "status", "teammate", "old", "rejected", "wrong_round", "ignored"])
def test_only_matched_local_progress_breaks_observation_streak(clock, case):
    b = bridge_for_round()
    prime(b)
    state = b.pf.state
    tip = state.last_seq
    b.source.status.return_value = PacketIngestStatus(state="active_plaintext", source_kind="live")
    b.source.poll_events.return_value = []
    b.source.is_eof.return_value = True
    b.pf.execute_rest_turn_packet_fast = Mock(return_value={"actions": ["attempted"], "observe_aborted": True})
    actor = Mock(dry_run=False)

    def step():
        return b.execute_rest_turn(Mock(), {"mode": "auto"}, actor=actor, ocr_context=object())

    assert "recover_turn" not in step()
    assert "recover_turn" not in step()
    assert b._observe_abort_count == 2

    def abort_after_input(*a, **kw):
        status = PacketEvent(seq=4, ts=4, kind="round_sync", payload={"source_msg": 310, "my_seat": 2})
        changes = {"teammate": dict(seat=3), "wrong_round": dict(round_num=11)}.get(case, {})
        batch = [inventory(tip if case == "old" else 3, **changes), status]
        if case == "status":
            batch = [status]
        if case == "rejected":
            batch.append(PacketEvent(seq=5, ts=5, kind="action_ack",
                                     payload={"source_msg": 354, "action": "refresh", "ok": False}))
        b.source.poll_events.return_value = batch
        receipt = PendingReceipt(state, "freeze" if case == "ignored" else "refresh")
        b.pf._wait_for_ack_or_delta(tip, receipt, timeout=0)
        b.source.poll_events.return_value = []
        return {"actions": ["attempted"], "observe_aborted": True}

    b.pf.execute_rest_turn_packet_fast.side_effect = abort_after_input
    result = step()
    if case == "ok":
        assert b.pf._last_confirmed_step == (state.match_epoch, 10, 2, 3)
        assert "recover_turn" not in result and b._observe_abort_count == 1
        b.pf.execute_rest_turn_packet_fast.side_effect = None
        assert "recover_turn" not in step()
        assert step()["degraded_reason"] == "observe_aborted"
    else:
        assert b.pf._last_confirmed_step is None
        if case != "wrong_round":
            assert result["degraded_reason"] == "observe_aborted"
    actor.click_ready.assert_not_called()


@pytest.mark.parametrize("why", ["price", "held", "post_306_missing", "brain_lock"])
def test_unproven_refresh_stays_in_ocr_and_reads_layers_once_for_next_decision(clock, demo, monkeypatch, why):
    o, device, cfg, b, _ = setup_live(demo, monkeypatch, 10)
    del b.resume_from_ocr
    b.owner = b.pf.owner = o
    prime(b)
    first = view(b)
    frames = [first]
    attempts = []
    layers = {"test_layer": 17}

    class NextDecision(Exception):
        pass

    def perform(self, actor, st, img, *args, **kwargs):
        attempts.append(st)
        if len(attempts) == 2:
            assert st.money == 2 and st.covenant_layers == layers
            assert self.owner._alpha_pending_shop is None
            raise NextDecision
        self.st = st
        self._pending_refresh = (3, 0, self._shop_sig(st))
        self._remember_shop_action()
        assert b._ocr_refresh is not None
        if why == "post_306_missing":
            b.pf.state.apply_event(inventory(3))
        else:
            push(b, inventory(3))
        after = view(b)
        if why == "held":
            b.pf._held_shop_actions[5] = cfg["_packet_recovery_turn"]
        elif why == "price":
            after.shop_cards[2].price = 1
        elif why == "brain_lock":
            self.brain._override_locked_fields = {"bench"}
        frames.append(after)
        return Step(money=2)

    o.vision.read_state = Mock(side_effect=lambda *a, **kw: frames.pop(0))
    o.vision.read_covenant_bar = Mock(side_effect=[{}, layers])
    monkeypatch.setattr(AlphaArkTurn, "step", perform)
    with b.suspend_projection_for_ocr(), pytest.raises(NextDecision):
        o._run_rest_turn(object(), device, {**cfg, "max_actions_per_round": 2})
    assert o.vision.read_state.call_count == o.vision.read_covenant_bar.call_count == 2
    assert b._recovery_turn == cfg["_packet_recovery_turn"]
    b.pf.project_to_controller.assert_not_called()
    o._submit_ready.assert_not_called()


@pytest.mark.parametrize("case", ["before_price", "before_name", "no_shop", "manual", "promo", "stale_signature",
                                  "other_reason", "changed_bag", "no_projection_guard", "old_shop", "seat"])
def test_ambiguous_prestate_cannot_arm_a_future_receipt(clock, case):
    b = bridge_for_round()
    prime(b)
    turn = recovering(b)
    first = view(b)
    if case == "before_price":
        first.shop_cards[2].price = None
    elif case == "before_name":
        first.shop_cards[2].name = "阿米娅"
    elif case == "no_shop":
        first.shop_expanded = False
    elif case == "manual":
        b._held_rest_turn = turn
    elif case == "promo":
        first.in_promo_pick = True
    elif case == "other_reason":
        b._recovery_reason = "ack_timeout"
    elif case == "old_shop":
        b.pf._held_shop_actions[1] = turn
    elif case == "seat":
        b.pf.state.my_seat = 3
    pending = (10, (3, 0, () if case == "stale_signature" else AlphaArkTurn._shop_sig(first)), False)
    if case == "no_projection_guard":
        b.begin_ocr_refresh(first, pending)
        assert b._ocr_refresh is None
        return
    with b.suspend_projection_for_ocr():
        b.begin_ocr_refresh(first, pending)
        if case == "changed_bag":
            assert b._ocr_refresh is not None
            push(b, inventory(3))
            b.pf.state.equip_bag[1] = {"name": "佣兵名牌"}
            assert not b.resume_from_ocr(turn, view(b), refresh=pending)
        else:
            assert b._ocr_refresh is None


@pytest.mark.parametrize("case", [
    "ok", "free", "balance", "name", "other", "partial", "other-mode", "failed",
    "stale", "promo", "freeze", "paused", "bad-ack", "control_unavailable", "free_conflict",
    "packet_free", "frozen_conflict", "capacity_conflict", "unknown_frozen", "unknown_free",
    "unknown_capacity", "unknown_price", "hidden_shop", "short_shop", "duplicate", "uncertain",
])
def test_timeout_restores_only_new_refresh_decisions(clock, case):
    from agent.packet_fast import ACT_REFRESH, ACT_FREEZE

    b = bridge_for_round()
    control = prime(b)
    turn = b.pf.state.match_epoch, 10
    b.pf._held_shop_actions = {ACT_REFRESH: turn, ACT_FREEZE: turn}
    b._recover_turn(turn, "ack_timeout", {"failed_kind": "freeze" if case == "freeze" else "refresh"})
    patch = {"other": dict(seat=3), "partial": dict(inventory_observed=False),
             "other-mode": dict(mode_id="mode_multi_other"), "failed": dict(ok=False),
             "bad-ack": dict(success=False), "free": dict(free_refreshes=2),
             "packet_free": dict(free_refreshes=2), "hidden_shop": dict(shop_expanded=False),
             "short_shop": dict(shop_cards=cards("寒檀")[:1]),
             "duplicate": dict(shop_cards=cards("寒檀") + cards("寒檀")[:1]),
             "uncertain": dict(shop_cards=[dict(c, uncertain=True) for c in cards("寒檀")])}.get(case, {})
    push(b, inventory(3, in_promo_pick=False, **patch))
    screen = view(b)
    if case == "balance":
        screen.money += 1
    if case == "name":
        screen.shop_cards[2].name = "霜叶"
    if case == "stale":
        clock.now += 10
    if case == "paused":
        control["paused"] = True
    if case == "control_unavailable":
        control["control_unavailable"] = True
    if case in ("free_conflict", "packet_free", "unknown_free"):
        screen.free_refreshes = {"free_conflict": 2, "packet_free": 0, "unknown_free": None}[case]
    if case in ("capacity_conflict", "unknown_capacity"):
        screen.shop_capacity = 6 if case == "capacity_conflict" else None
    if case in ("frozen_conflict", "unknown_frozen"):
        screen.frozen = True if case == "frozen_conflict" else None
    if case == "unknown_price":
        screen.shop_cards[2].price = None
    if case == "promo":
        screen.in_promo_pick = True
    b.resume_from_ocr(turn, screen)
    assert (ACT_REFRESH in b.pf._held_shop_actions) == (case not in ("ok", "free"))
    assert b.pf._held_shop_actions[ACT_FREEZE] == turn
    assert not b.pf.trace.actions_executed


def test_refresh_timeout_can_wait_for_a_complete_matching_frame(clock):
    from agent.packet_fast import ACT_REFRESH

    b = bridge_for_round()
    prime(b)
    turn = b.pf.state.match_epoch, 10
    b.pf._held_shop_actions[ACT_REFRESH] = turn
    b._recover_turn(turn, "ack_timeout", {"failed_kind": "refresh"})
    push(b, inventory(3, in_promo_pick=False))
    assert not b.resume_from_ocr(turn, replace(view(b), frozen=True))
    assert b.pf._held_shop_actions[ACT_REFRESH] == turn
    b.pf.project_to_controller.assert_not_called()
    push(b, inventory(4, in_promo_pick=False))
    assert b.resume_from_ocr(turn, view(b))
    assert ACT_REFRESH not in b.pf._held_shop_actions
    assert not b.pf.trace.actions_executed


@pytest.mark.parametrize("patch", [
    {}, dict(seat=4), dict(inventory_observed=False), dict(error="partial"),
    dict(unknown_ids=[55]), dict(incremental=True), dict(shop_expanded=False),
    dict(in_promo_pick=True), dict(success=False), dict(shop_cards=[]),
    dict(shop_cards=[dict(slot=3, name="寒檀", price=0, kind="operator")]),
])
def test_paid_inventory_ends_stale_coop_promo_guard_only(clock, patch):
    b = bridge_for_round()
    prime(b)
    s = b.pf.state
    s.bench_units = {i: dict(name="角峰") for i in range(10)}
    s.in_promo_pick = True
    turn = s.match_epoch, s.round_num
    b._recover_turn(turn, "promo_full", {})
    assert b._full_offer is not None and b.recovery_current(turn)
    event = inventory(3, **dict(dict(in_promo_pick=False, shop_expanded=True), **patch))
    push(b, event)
    assert b.recovery_current(turn) == bool(patch)
    assert not b.pf.trace.actions_executed
