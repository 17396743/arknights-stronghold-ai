"""A visible drawer is insufficient evidence that a toggle or a second roll will land."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.packet_fast import PacketFastController, PendingReceipt


@pytest.fixture
def live(monkeypatch):
    source = Obj(poll_events=Mock(return_value=[]))
    pf = PacketFastController(source, brain=Obj(variant="uabq_gf_split"))
    pf._receipt_context = object()
    pf._check_source_unreadable = Mock(return_value=None)
    control = {}
    pf._read_manual_control_safe = lambda: control
    clock = [50.]
    monkeypatch.setattr("agent.packet_fast.time.monotonic", lambda: clock[0])
    s = pf.state
    s.mode_id, s.my_seat = "mode_single_20", 1
    s.round_num, s.level, s.money = 4, 2, 0
    s.is_rest_phase = s.roster_known = True
    s.frozen = False
    s.shop_cards = {2: dict(name="安哲拉", kind="operator", price=3)}
    st = s.to_live_screen_state()
    pf._ensure_live_shop_open_if_needed = Mock(return_value=False)
    pf._probe_live_shop_expanded = Mock(return_value=True)
    stop = Obj(is_set=lambda: False, wait=Mock(return_value=False))

    def prepare(kind="freeze", retry=False):
        return pf._prepare_live_action_view(st, shop=True, stop_event=stop, shop_kind=kind, retry=retry)
    return Obj(**locals())


@pytest.mark.parametrize("case,delay", [
    ("open", .18), ("open_refresh", .18), ("recent", .39), ("recent_freeze", .39),
    ("combined", .39), ("short", .18), ("steady", 0.), ("expired", 0.), ("different", 0.),
    ("buy", 0.), ("multi", 0.), ("other", 0.), ("stale", 0.), ("epoch", 0.), ("seat", 0.),
    ("no_seat", 0.), ("retry", 0.), ("after_other", 0.), ("unsupported", 0.),
])
def test_only_new_solo_drawer_or_recent_roll_needs_extra_settle(live, case, delay):
    a, p = live, live.pf
    if case == "multi": a.s.mode_id = "mode_multi_abyss"
    if case == "unsupported": a.s.mode_id = None
    if case == "no_seat": a.s.my_seat = None
    if case == "other": p.brain.variant = "other"
    p._ensure_live_shop_open_if_needed.return_value = case in (
        "open", "open_refresh", "combined", "short", "buy", "multi", "other",
        "no_seat", "retry", "unsupported")
    if case not in ("open", "open_refresh", "steady"):
        p._record_boss_animation(PendingReceipt(a.s, "freeze" if case == "different" else "refresh"))
    if case == "after_other": p._record_boss_animation(PendingReceipt(a.s, "buy"))
    if case == "stale": a.s.round_num = a.st.round_num = 5
    if case == "epoch": a.s.match_epoch += 1
    if case == "seat": a.s.my_seat = 2
    a.clock[0] += {"short": .43, "expired": 1.3}.get(case, .11)
    kind = {"buy": "buy", "recent": "refresh", "open_refresh": "refresh"}.get(case, "freeze")
    assert a.prepare(kind, retry=case == "retry")
    assert p.trace.solo_shop_waits == int(bool(delay))
    assert p.trace.solo_shop_cancels == 0
    if delay:
        a.stop.wait.assert_called_once_with(pytest.approx(delay))
        p._probe_live_shop_expanded.assert_called_once()
    else:
        a.stop.wait.assert_not_called()
        p._probe_live_shop_expanded.assert_not_called()


@pytest.mark.parametrize("case", ["manual", "pending", "stop", "eof", "epoch", "round", "money",
                                  "shelf", "seat", "battle", "ready", "spectating", "frozen",
                                  "closed", "ambiguous", "after_probe", "reward"])
def test_discard_stale_solo_decision_before_sending_input(live, case):
    a, p = live, live.pf
    p._ensure_live_shop_open_if_needed.return_value = True
    def wait(_):
        if case == "manual": a.control["paused"] = True
        if case == "pending": a.control["pending_commands"] = ["stop"]
        if case == "eof": p._check_source_unreadable.return_value = object()
        if case == "epoch": a.s.match_epoch += 1
        if case == "round": a.s.round_num += 1
        if case == "money": a.s.money += 1
        if case == "shelf": a.s.shop_cards[2]["name"] = "真理"
        if case == "seat": a.s.my_seat = 2
        if case == "battle": a.s.is_battle = True
        if case == "ready": a.s.is_ready = True
        if case == "spectating": a.s.is_spectating = True
        if case == "frozen": a.s.frozen = True
        if case == "reward": a.s.decision_active = True
        if case == "closed": p._probe_live_shop_expanded.return_value = False
        if case == "ambiguous": p._probe_live_shop_expanded.return_value = None
        if case == "after_probe":
            def probe():
                a.s.money = 1
                return True
            p._probe_live_shop_expanded.side_effect = probe
        return case == "stop"
    a.stop.wait.side_effect = wait
    assert not a.prepare()
    assert p.trace.solo_shop_waits == 1
    assert p.trace.actions_executed == 0
    assert not PendingReceipt(a.s, "freeze").can_retry(a.s)
    assert not PendingReceipt(a.s, "refresh").can_retry(a.s)


def _bench_gear(a, case=None):
    p, s = a.pf, a.s
    # Exercise the extra solo timer in isolation. R14–15 also have a general
    # camera delay, even when the target is on the board or the item is spent.
    s.round_num = a.st.round_num = 15 if case == "boss" else 13
    s.bench_units = {2: dict(name="艾雅法拉", equips=[]), 7: dict(name="至简"), 9: dict(name="至简")}
    s.bench_entity_ids = {2: 365, 7: 388, 9: 387}
    s.equip_bag = {3: dict(name="灵巧涡轮手套")}
    s.equip_entity_ids = {3: 210}
    p._dismiss_live_detail_if_open = Mock()
    p._ensure_live_shop_closed_if_needed = Mock(return_value=True)
    if case == "coop": s.mode_id = "mode_multi_abyss"
    if case == "model": p.brain.variant = "other"
    if case == "unknown": s.bench_entity_ids.pop(2)
    receipt = PendingReceipt(s, "equip", slot=3, recipient=(3, 3) if case == "board" else 2)
    s.equip_bag.clear()
    s.equip_entity_ids.clear()
    s.bench_units[2] = dict(name="艾雅法拉", equips=[] if case == "consumed" else ["灵巧涡轮手套"])
    if case == "changed": s.bench_entity_ids[2] = 399
    if case == "promo": s.in_promo_pick = a.st.in_promo_pick = True
    p._record_boss_animation(receipt)
    if case == "coop":
        assert p._solo_worn_at is None
        p._boss_animation = None  # the independent coop timer is covered separately
    if case == "other": p._record_boss_animation(PendingReceipt(s, "refresh"))
    if case == "epoch": s.match_epoch += 1
    if case == "round": s.round_num = a.st.round_num = 14
    if case == "seat": s.my_seat = 2
    a.clock[0] += .73 if case == "elapsed" else .14


@pytest.mark.parametrize("case", [
    "hit", "boss", "elapsed", "board", "consumed", "changed", "unknown", "epoch", "round", "seat",
    "model", "coop", "promo", "other", "retry", "deploy",
])
def test_solo_wait_only_between_reserve_attachment_and_first_sale(live, case):
    a, p = live, live.pf
    _bench_gear(a, case)
    assert p._prepare_live_action_view(a.st, stop_event=a.stop, retry=case == "retry",
                                       shop_kind="field" if case == "deploy" else "sell")
    assert p.trace.solo_sale_waits == int(case in ("hit", "boss"))
    if case in ("hit", "boss"):
        a.stop.wait.assert_called_once_with(pytest.approx(.41))
    else:
        a.stop.wait.assert_not_called()
    assert p.trace.actions_executed == 0


@pytest.mark.parametrize("case", [
    "pause", "manual", "stop", "round", "battle", "new_identity", "gold", "reward", "source", "ready",
])
def test_do_not_sell_if_the_screen_or_authority_changes_during_gear_delay(live, case):
    a, p = live, live.pf
    _bench_gear(a)

    def wait(_):
        if case == "pause": a.control["paused"] = True
        if case == "manual": a.control["pending_commands"] = ["pause"]
        if case == "round": a.s.round_num += 1
        if case == "battle": a.s.is_battle = True
        if case == "new_identity": a.s.bench_entity_ids[9] = 388
        if case == "gold": a.s.money += 1
        if case == "reward": a.s.decision_active = True
        if case == "source": p._check_source_unreadable.return_value = object()
        if case == "ready": a.s.is_ready = True
        return case == "stop"

    a.stop.wait.side_effect = wait
    assert not p._prepare_live_action_view(a.st, stop_event=a.stop, shop_kind="sell")
    assert p.trace.solo_sale_waits == 1
    p._dismiss_live_detail_if_open.assert_not_called()
    p._ensure_live_shop_closed_if_needed.assert_not_called()
    assert p.trace.actions_executed == 0
