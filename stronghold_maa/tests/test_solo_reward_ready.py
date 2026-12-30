"""Packet options can arrive several seconds before the solo reward panel."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.packet_capture import PacketEvent
from agent.packet_fast import PacketFastController


@pytest.mark.parametrize("case", ["delayed", "blank", "partial", "screen_changed", "new_match", "pause",
                                  "spectator", "battling", "row", "geometry", "ocr_error", "other_seat"])
def test_solo_waits_for_reward_screen_and_rechecks_turn(monkeypatch, case):
    screen = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _: None)
    vision = Mock()
    ctrl = Mock()
    ctrl.post_screencap.return_value.wait.return_value.get.return_value = screen
    actor = Mock()
    source = Mock(source_kind="passive_sniffer")
    pf = PacketFastController(source, owner=Obj(vision=vision), actor=actor)
    controls = dict(paused=False, pending_commands=[], auto_pick_reward=True)
    pf._read_manual_control_safe = lambda: controls
    pf._rank_decision_cards_heuristic = Mock(return_value=[
        dict(opt_idx=i, oid=str(i), name="卡"+str(i), desc="", kind="enemy", coin=0, rank=rank, logit=3-rank)
        for rank, i in enumerate((2, 0, 1))])
    st = pf.state
    st.apply_event(PacketEvent(1,1.,"round_sync",dict(round_num=3,my_seat=1,mode_id="mode_single_20",
                    is_decision_phase=True,is_rest_phase=False,is_battle=False,decision_event_id="enemy_initial_5_s",
                    decision_options=["a","b","c"],decision_order=[1],decision_turn_seq=0,decision_current_seat=1)))
    def poll():
        if actor.click.called:
            st.apply_event(PacketEvent(2,2.,"decision_pick",dict(seat=1,opt_idx=2,turn_seq=1,
                    decision_completed=True,decision_current_seat=None,source_msg=332)))
        elif vision.locate_decision_card_by_meta.call_count:
            if case == "pause": controls["paused"] = True
            if case == "screen_changed": st.decision_event_id = "different"
            if case == "new_match": st.match_epoch += 1
            if case == "spectator": st.is_spectating = True
            if case == "battling": st.is_battle = True
            if case == "other_seat": st.my_seat = 2
    def locate(*args,**kwargs):
        if case == "ocr_error": raise ValueError("not ready")
        if case == "geometry": return {"all_matches":[dict(opt_idx=0,tap_point=(316,312))]}
        if case == "delayed" and vision.locate_decision_card_by_meta.call_count == 3:
            assert not actor.click.called
            return {"all_matches":[dict(opt_idx=2,tap_point=(990,325),match_mode="exact")]}
        return {"all_matches":[]}
    vision.locate_decision_card_by_meta.side_effect=locate
    vision.solo_reward_card_point.return_value=(934,317)
    vision.read_reward_decision_screen.return_value = None
    if case in ("partial","row"):
        vision.read_reward_decision_screen.return_value = Obj(options=[
            Obj(col_idx=i,tap_point=(300+i*345,315),available=True) for i in range(3 if case=="row" else 2)])
    result = pf.execute_reward_decision_packet_fast(None, ctrl, dict(decision_click_wait_sec=0),poll_fn=poll)
    if case in ("delayed","row","geometry"):
        assert result["ok"] and result["opt_idx"]==2
        actor.click.assert_called_once()
        p = actor.click.call_args.args[0]
        assert (p.x, p.y)=={"delayed":(990,325),"row":(990,315),"geometry":(934,317)}[case]
    else:
        assert not result["ok"]
        actor.click.assert_not_called()
