"""A lost Ready tap is different from an accepted one or a confirmation dialog."""
from dataclasses import replace
import threading
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.packet_fast import PacketFastController, PacketIngestStatus
from agent.packet_receipts import PendingReceipt
from agent.vision import LiveScreenState


@pytest.fixture
def live():
    src = Mock()
    src.status.return_value = PacketIngestStatus("active_plaintext", "passive_sniffer")
    src.poll_events.return_value = []
    src.is_eof.return_value = False
    actor = Mock(k=1., w=1280, h=720, dry_run=False)
    img = np.ones((720,1280,3), dtype=np.uint8)
    job = actor.ctrl.post_screencap.return_value.wait.return_value
    job.succeeded = True
    job.get.return_value = img
    vis = Mock()
    vis.has_ready_button_fast.return_value = True
    vis.has_detail_panel.return_value = False
    screen = LiveScreenState(width=1280, height=720, is_rest_phase=True, raw_ready="准备就绪",
                             money=0, round_num=5, level=3)
    vis.read_state.return_value = screen
    pf = PacketFastController(src,owner=Obj(vision=vis),brain=None,actor=actor)
    pf._receipt_context = object()
    pf._wait_for_ack_or_delta = Mock(return_value=False)
    pf._sync_ui_scale = Mock(return_value=1.)
    pf.project_to_controller = Mock(return_value=screen)
    mc = {"force_continue":True,"pause_before_ready":False,"paused":False,"click_inspect_uncertain":True}
    pf._read_manual_control_safe = Mock(return_value=mc)
    st=pf.state
    st.my_seat, st.round_num, st.mode_id=1,5,"mode_single_20"
    st.last_seq, st.level, st.money=153,3,0
    st.is_rest_phase=st.roster_known=True
    st.board_units={(2,2):dict(name="卡达",elite=False)}
    turn=(st.match_epoch, st.round_num, st.my_seat)
    rec=PendingReceipt(st,"ready")
    stop=threading.Event()
    cfg=dict(ready_only=True, auto_ready=True, mode="auto", defer_ready_popup=True, ack_timeout_retries=1)
    return Obj(**locals())


@pytest.mark.parametrize("case", ["ok","ready","battle","turn","seat","epoch","promo","decision","coop",
                                  "unknown_mode","roster","spectator","no_board","question","short","paid","money",
                                  "replay","no_ctx","paused","pending","manual","disabled","offline","stop",
                                  "failed","unknown","fallback","eof","disabled_review","duplicate","changed",
                                  "no_button","detail","no_image","stale_frame","error","late_ack","late_move",
                                  "during_pause","during_battle","during_mode","late_stop","late_money","late_phase"])
def test_requires_uninterrupted_personal_proof(live,case):
    s=live
    p=s.st
    if case=="ready": p.is_ready=True
    if case=="battle": p.is_battle=True
    if case=="turn": p.round_num+=1
    if case=="seat": p.my_seat=2
    if case=="epoch": p.match_epoch+=1
    if case=="promo": p.in_promo_pick=True
    if case=="decision": p.decision_active=True
    if case=="coop": p.mode_id="mode_multi_1"
    if case=="unknown_mode": p.mode_id=None
    if case=="roster": p.roster_known=False
    if case=="spectator": p.is_spectating=True
    if case=="no_board": p.board_units.clear()
    if case=="question": p.is_question_round=True
    if case=="short": s.pf.ack_timeout_sec=.5
    if case=="paid": s.rec.money=p.money=1
    if case=="money": p.money=3
    if case=="replay": s.src.status.return_value=PacketIngestStatus("active_plaintext","replay")
    if case=="no_ctx": s.pf._receipt_context=None
    if case=="paused": s.mc["paused"]=True
    if case=="pending": s.mc["pending_commands"]=[1]
    if case=="manual": s.mc["pause_before_ready"]=True
    if case=="disabled": s.mc["force_continue"]=False
    if case=="offline": s.mc["control_unavailable"]=True
    if case=="stop": s.stop.set()
    if case=="failed": s.src.status.return_value=PacketIngestStatus("offline","passive_sniffer")
    if case=="unknown": s.src.status.return_value=replace(s.src.status.return_value,unknown_ids={"cards":[19]})
    if case=="fallback": s.src.status.return_value=replace(s.src.status.return_value,fallback_recommended=True)
    if case=="eof": s.src.is_eof.return_value=True
    if case=="disabled_review": s.mc["click_inspect_uncertain"]=False
    if case=="duplicate": s.pf._ready_recheck_turn=s.turn
    if case=="changed": p.board_units[(2,1)]={"name":"空弦"}
    if case=="no_button": s.vis.has_ready_button_fast.side_effect=[True,False]
    if case=="detail": s.vis.has_detail_panel.side_effect=[False,True]
    if case=="no_image": s.job.succeeded=False
    if case=="stale_frame": s.job.get.return_value=s.img[:500]
    if case=="error": s.vis.read_state.side_effect=ValueError("unreadable")
    if case=="late_ack": s.pf._wait_for_ack_or_delta.side_effect=[False, False, True]
    def read(*args, **kwargs):
        if s.vis.read_state.call_count==2:
            if case=="late_move": p.last_seq+=1
            if case=="during_pause": s.mc['paused']=True
            if case=="during_battle": p.is_battle=True
            if case=="during_mode": p.mode_id="mode_single_other"
            if case=="late_stop": s.stop.set()
            if case=="late_money": p.money=1
            if case=="late_phase": p.is_rest_phase=False
        return s.screen
    if case!="error":s.vis.read_state.side_effect=read
    assert s.pf._same_solo_ready_button(153,s.rec,s.stop)==(case=="ok")
    if case=="ok":
        assert s.vis.read_state.call_count==s.actor.ctrl.post_screencap.call_count==2
        assert [c.kwargs["timeout"] for c in s.pf._wait_for_ack_or_delta.call_args_list]==[0,.2,0]
    s.actor.click_ready.assert_not_called()


@pytest.mark.parametrize("change",[{"raw_ready":"取消准备"},{"raw_ready":"就绪"},{"raw_ready":"准备就绪?"},
                                  {"is_battle":True},{"is_ready":True},{"is_rest_phase":False},
                                  {"in_promo_pick":True},{"promo_picked":True},{"upgrade_pending":True},
                                  {"money":1},{"round_num":4},{"is_question_round":True}])
def test_second_frame_conflicts(live,change):
    s=live
    s.vis.read_state.side_effect=[s.screen, replace(s.screen, **change)]
    assert not s.pf._same_solo_ready_button(153,s.rec,s.stop)
    assert s.vis.read_state.call_count==2


@pytest.mark.parametrize("case", ["normal","dropped","late","paid","no_retry","no_defer","stale","no_proof"])
def test_retry_taps_ready_only_once_and_does_not_fake_an_ack(live,case):
    s=live
    logs=[]
    if case=="paid":s.st.money=2
    if case=="no_retry":s.cfg["ack_timeout_retries"]=0
    if case=="no_defer":s.cfg["defer_ready_popup"]=False
    if case=="stale":s.pf._ready_recheck_turn=s.turn
    if case=="no_proof":s.vis.has_ready_button_fast.return_value=False
    def wait(*args,**kwargs):
        n=s.pf._wait_for_ack_or_delta.call_count
        if case=="normal" or (case=="late" and n==3):
            s.st.is_ready=True
            return True
        return False
    s.pf._wait_for_ack_or_delta.side_effect=wait
    result=s.pf.execute_rest_turn_packet_fast(s.cfg,stop_event=s.stop,on_status=logs.append)
    assert result["ready_clicked"]
    assert s.actor.click_ready.call_count==(2 if case=="dropped" else 1)
    assert s.pf.trace.ack_timeouts==0
    phase=s.pf.project_to_controller.call_args.kwargs["phase"]
    assert phase==("抓包已就绪" if case in ("normal","late") else "抓包等待就绪确认")
    if case=="dropped":
        assert s.pf._ready_recheck_turn==s.turn
        assert not s.pf._same_solo_ready_button(153,s.rec,s.stop)
        assert sum("抓包就绪复核" in l for l in logs)==1
