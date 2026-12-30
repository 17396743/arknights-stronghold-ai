"""Delayed co-op selection animation and local reward receipts, using a fake screen."""
from unittest.mock import Mock

import numpy as np
import pytest

from agent.packet_fast import PacketEvent, PacketFastController
from agent.vision import RewardDecisionReading, RewardOptionReading
from test_coop_live_regressions import ctrl
from test_coop_overhaul import _FakeController
from test_packet_fast import _ScriptedPacketSource

TAP = (654, 490)
BTN = (652, 634)


def decision(ctrl, tmp_path):
    dev = _FakeController([np.full((720, 1280, 3), 35, dtype=np.uint8)])
    pf = PacketFastController(_ScriptedPacketSource([]), owner=ctrl, brain=object(), poll_interval_sec=.01)
    pf.state.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload={
        "source_msg": 302, "round_num": 3, "mode_id": "mode_multi_abyss", "my_seat": 4,
        "is_decision_phase": True, "decision_order": [2, 3, 4, 1], "decision_current_seat": 4,
        "decision_turn_seq": 2, "decision_picked": {1: 2, 3: 3},
        "decision_event_id": "enemy_initial_2", "decision_options": ["enemyeffect_11_4"] * 6,
    }))
    pf._save_coop_decision_sample = Mock(return_value=None)
    cfg = {"coop_sample_dir": tmp_path, "decision_click_wait_sec": 0, "decision_ack_timeout_sec": .05}
    return pf, dev, cfg


def ack(pf):
    pf.state.apply_event(PacketEvent(seq=2, ts=2., kind="decision_pick", payload={
        "seat": 4, "opt_idx": 4, "turn_seq": 3, "decision_current_seat": 1, "source_msg": 332,
    }))


def loc(point=None, idx=4):
    return {"matched": {"opt_idx": idx, "tap_point": TAP}, "confirm_point": point}


def test_no_double_submit_after_slow_receipt_in_same_and_next_pipeline_call(ctrl, tmp_path):
    pf, dev, cfg = decision(ctrl, tmp_path)
    ctrl.vision.locate_decision_card_by_meta = Mock(return_value=loc(BTN))
    for _ in range(2):
        res = pf.execute_reward_decision_packet_fast(None, dev, cfg)
        assert not res["ok"] and res["picked"] is None
        assert dev.clicks == [TAP, BTN]
    pf.state.decision_event_id = "next"
    pf.execute_reward_decision_packet_fast(None, dev, cfg)
    assert dev.clicks == [TAP, BTN] * 2


@pytest.mark.parametrize("change", ["ack", "other", "pause", "spectator", "seat", "turn", "event"])
def test_final_poll_during_ocr_never_confirms_outdated_card(ctrl, tmp_path, change):
    pf, dev, cfg = decision(ctrl, tmp_path)
    locator = ctrl.vision.locate_decision_card_by_meta = Mock(return_value=loc(BTN))

    def poll():
        if locator.call_count < 2 or not pf.state.is_my_decision_turn:
            return
        if change == "ack":
            ack(pf)
        elif change == "other":
            pf.state.decision_picked[4] = 1
        elif change == "pause":
            pf._read_manual_control_safe = lambda: {"paused": True}
        elif change == "spectator":
            pf.state.is_spectating = True
        elif change == "seat":
            pf.state.my_seat = pf.state.decision_current_seat = 1
        elif change == "turn":
            pf.state.decision_turn_seq = 6
        else:
            pf.state.decision_event_id = "new"

    result = pf.execute_reward_decision_packet_fast(None, dev, cfg, poll_fn=poll)
    assert dev.clicks == [TAP]
    if change == "ack":
        assert result["ack_confirmed"] and result["opt_idx"] == 4


def test_late_button_uses_fresh_frame_before_old_timeout(ctrl, tmp_path, monkeypatch):
    from agent import packet_fast
    from types import SimpleNamespace
    pf, dev, cfg = decision(ctrl, tmp_path)
    cfg["decision_ack_timeout_sec"] = 2.2
    t = SimpleNamespace(now=0.)
    t.monotonic = lambda: t.now
    t.sleep = lambda delay: setattr(t, "now", t.now + delay)
    t.time = t.perf_counter = t.monotonic
    monkeypatch.setattr(packet_fast, "time", t)
    ctrl.vision.locate_decision_card_by_meta = Mock(side_effect=[loc(None), loc(None), loc(BTN)])
    res = pf.execute_reward_decision_packet_fast(None, dev, cfg, poll_fn=lambda: ack(pf) if len(dev.clicks) == 2 else None)
    assert dev.clicks == [TAP, BTN] and res["ack_confirmed"]
    assert .35 <= t.now <= .55


def test_wrong_option_on_second_frame_never_confirms(ctrl, tmp_path):
    pf, dev, cfg = decision(ctrl, tmp_path)
    ctrl.vision.locate_decision_card_by_meta = Mock(side_effect=[loc(None), loc(BTN, 0), loc(BTN, 0)])
    pf.execute_reward_decision_packet_fast(None, dev, cfg)
    assert dev.clicks == [TAP]


def test_ocr_only_late_button_does_not_retap_card(ctrl, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    dev = _FakeController([np.full((720, 1280, 3), 35, dtype=np.uint8)])
    opt = RewardOptionReading(0, "奖励", TAP, 10, "获得1资金")
    def rd(btn):
        return RewardDecisionReading("bounty", "悬赏决策", [opt], btn, "coop_2x3", False, bool(btn))
    ctrl.vision.read_reward_decision_screen = Mock(side_effect=[rd(None), rd(None), rd(BTN), None])
    result = ctrl.execute_pick_reward(None, dev, {"play_mode": "coop"})
    assert dev.clicks == [TAP, BTN] and result["picked"]


def test_own_receipt_queued_while_locating_first_card_does_not_retap(ctrl, tmp_path):
    pf, dev, cfg = decision(ctrl, tmp_path)
    lookup = ctrl.vision.locate_decision_card_by_meta = Mock(return_value=loc(BTN))
    result = pf.execute_reward_decision_packet_fast(
        None, dev, cfg, poll_fn=lambda: ack(pf) if lookup.called else None)
    assert dev.clicks == []
    assert result["ack_confirmed"] and result["opt_idx"] == 4


@pytest.mark.parametrize("btn", [(997, 634), (653, 336), (309, 634), (652, 634)])
def test_confirm_without_new_title_stays_within_the_original_card(ctrl, tmp_path, btn):
    pf, dev, cfg = decision(ctrl, tmp_path)
    ctrl.vision.locate_decision_card_by_meta = Mock(
        side_effect=lambda *args, **kw: {"confirm_point": btn} if dev.clicks else loc())
    res = pf.execute_reward_decision_packet_fast(
        None, dev, cfg, poll_fn=lambda: ack(pf) if len(dev.clicks) == 2 else None)
    if btn == BTN:
        assert dev.clicks == [TAP, BTN] and res["ack_confirmed"]
    else:
        assert dev.clicks == [TAP] and res["picked"] is None
