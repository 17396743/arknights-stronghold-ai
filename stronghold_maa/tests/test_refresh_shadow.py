"""A personal roll may replace the entire shop while the reported balance stays flat."""
from unittest.mock import Mock

import pytest

from agent.packet_receipts import PendingReceipt
from agent.packet_wait import ReceiptWait
from test_coop_refresh_resume import inventory
from test_coop_prep_budget import bridge_for_round
from test_packet_ocr_review import game as packet_game
from test_refresh_recovery import _attempt, _packet


def _roll(mode, turn, gold):
    def sync(seq, names):
        cards = [dict(slot=i, name=n, kind="equipment" if i == 0 else "operator",
                      price=2, bought=False) for i, n in enumerate(names) if n]
        return inventory(seq, balance=gold, round_num=turn, mode_id=mode, level=4,
                         shop_capacity=6, shop_cards=cards, seat=1, my_seat=1)
    if turn == 8:
        old = (None, "精准狙击镜", "青枳", "杰克", "吉星", "青枳")
        new = ("寻呼模块", "泡泡", "海沫", "野鬃", "卡涅利安", "山")
    else:
        old = ("动能单手弩", "星源", None, "星极", "锡人", "旅骨")
        new = ("定期存折", "奥尔佳", "吉星", "远牙", "锡人", "仇白")
    bridge = bridge_for_round()
    pf = bridge.pf
    pf._read_manual_control_safe = lambda: dict(paused=False, pending_commands=[])
    pf._consume_events([sync(3, old)])
    return pf, PendingReceipt(pf.state, "refresh"), sync(4, new)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("turn,gold", [(8, 4), (9, 10)])
@pytest.mark.parametrize("late", [False, True])
def test_complete_roll_without_debit_never_repeats_or_runs_ocr(mode, turn, gold, late):
    pf, r, event = _roll(mode, turn, gold)
    assert r.refresh_cost is None
    pf._receipt_context = object()
    pf._review_timeout = Mock(side_effect=AssertionError("already received"))
    pf._record_alphaark_receipt = Mock()
    retry = Mock()
    if late:
        pf._guard_wait("refresh", None, receipt=r, choice=object())
        pf._consume_events([event])
        assert not pf._still_waiting(None)
        assert not pf._still_waiting(None)
        pf._record_alphaark_receipt.assert_called_once()
    else:
        pf.source.poll_events.return_value = [event]
        assert pf._settle_action(3, "refresh", retry, receipt=r, retries=1,
                                 pause_on_timeout=True, on_status=None) == (True, False)
        assert not pf._receipt_wait
    assert pf.state.money == gold and len(pf.state.shop_cards) == 6
    assert pf.trace.ocr_calls == pf.trace.ack_timeouts == 0
    retry.assert_not_called()


@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("bad", [
    {"view_seat": 2}, {"seat": 2}, {"my_seat": 2}, {"inventory_observed": False},
    {"restored_from_cache": True}, {"incremental": True}, {"in_promo_pick": True},
    {"free_refreshes": 0}, {"refresh_cost": 1}, {"unknown_ids": [5]}, {"is_spectating": True},
    {"frozen": True}, {"money": 11}, {"money": 8}, {"action": "buy"}, {"success": False},
    {"level": 3}, {"shop_capacity": 5}, {"bench": [dict(name="霜叶", slot=1, occupied=True)]},
    "partial", "duplicate", "single_label", "reshuffle", "different_occupant", "quoted",
])
def test_no_debit_requires_own_complete_replacement(bad, late):
    pf, r, event = _roll("mode_single_20", 9, 10)
    cards = event.payload["shop_cards"]
    if isinstance(bad, dict):
        event.payload.update(bad)
    elif bad == "partial":
        cards.pop()
    elif bad == "duplicate":
        cards[5]["slot"] = 1
    elif bad == "quoted":
        r.refresh_cost = 1
    elif bad == "different_occupant":
        r.refresh_entities[0][(0, 1)] = 712
    else:
        names = ("动能单手弩", "星源", "至简", "星极", "锡人", "旅骨")
        if bad == "reshuffle":
            names = names[:1] + tuple(reversed(names[1:]))
        for c, name in zip(cards, names, strict=True):
            c["name"] = name
    if late:
        pf._receipt_wait = ReceiptWait.begin(pf.state, r)
        pf._consume_events([event])
        assert not pf._receipt_wait.confirmed
    else:
        pf.source.poll_events.return_value = [event]
        assert not pf._wait_for_ack_or_delta(3, r, timeout=0)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
def test_shadow_retry_once_then_packet_takes_over(packet_game, monkeypatch, mode):
    g = packet_game
    _packet(g, monkeypatch)
    g.pf.state.mode_id = mode
    g.receipt = PendingReceipt(g.pf.state, "refresh")
    g.event.payload["mode_id"] = mode
    g.actor.refresh_shop.side_effect = lambda **kw: g.batches.append([g.event])
    assert _attempt(g) == (True, False)
    g.actor.refresh_shop.assert_called_once()
    g.retry.assert_not_called()
    assert g.receipt.refresh_retry_sent and g.pf.trace.degraded_reason == ""


def test_intervening_debit_stays_unsafe_even_after_reversion(packet_game, monkeypatch):
    g = packet_game
    _packet(g, monkeypatch)
    from agent.packet_capture import PacketEvent
    g.batches.append([PacketEvent(seq=i, ts=float(i), kind="round_sync",
                                  payload=dict(money=money, seat=1, round_num=15))
                      for i, money in ((629, 3), (630, 4))])
    assert _attempt(g) == (False, False)
    assert g.receipt.refresh_progress
    g.actor.refresh_shop.assert_not_called()
    g.retry.assert_not_called()
