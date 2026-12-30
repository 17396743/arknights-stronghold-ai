"""No live input. A partial snapshot or an open blank panel isn't a receipt."""
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_runtime import AlphaArkError
from agent.main import _AutoInputStopped
from agent.packet_fast import PacketMatchState
from agent.packet_receipts import PendingReceipt
from agent.refresh_recovery import _UnconfirmedShopAction
from agent.vision import BoardScan, DetailPanelReading
from test_alphaark_live import demo, game
from test_alphaark_receipts import make_turn
from test_recruit_refill import event


@pytest.mark.parametrize("case", [
    "valid", "missing", "empty", "other", "stale", "uncertain", "foreign", "wrong_turn",
    "missing_bench", "wrong_phase", "duplicate", "mixed", "wrong_pos", "ready", "wrong_item",
])
def test_sale_requires_all_other_board_and_bench_entities(case):
    s = PacketMatchState()
    target = dict(col=2, row=1, name="拜松", entity_id=41)
    other = dict(col=4, row=2, name="霜叶", entity_id=42)
    bench = dict(name="慕斯", entity_id=43, slot=2)
    base = dict(is_rest_phase=True, money=2, my_seat=1, seat=1, round_num=3, roster_known=True,
                units=[target, other], bench=[bench], mode_id="mode_multi_abyss", source_msg=306)
    s.apply_event(event(base, 10))
    sale = PendingReceipt(s, "sell", origin=(2, 1), name="拜松")
    change = {
        "empty": dict(units=[]), "other": dict(units=[dict(other, name="真理")]),
        "uncertain": dict(units=[dict(other, uncertain=True)]), "foreign": dict(view_seat=2),
        "wrong_turn": dict(round_num=4), "missing_bench": dict(bench=[]),
        "wrong_phase": dict(is_battle=True), "duplicate": dict(units=[other, other]),
        "mixed": dict(units=[dict(other, entity_id=55)]), "wrong_pos": dict(units=[dict(other, col=5)]),
        "ready": dict(is_ready=True), "wrong_item": dict(units=[dict(other, equips=["精准狙击镜"])]),
    }.get(case, {})
    post = dict(base, money=3, units=[other]) | change
    if case == "missing":
        del post["units"]
    ev = event(post, 9 if case == "stale" else 11)
    s.apply_event(ev)
    assert sale.matches(ev, s) is (case == "valid")


@pytest.mark.parametrize("case", [
    "valid", "missing", "empty", "other", "stale", "wrong_turn", "wrong_phase", "duplicate",
    "missing_bench", "wrong_pos", "ready", "unknown", "foreign", "missing_stamp",
])
def test_ocr_remove_never_credits_a_bad_sidecar_board(demo, monkeypatch, case):
    o, b, _, st, _ = demo
    turn = make_turn(demo, monkeypatch)
    piece = b.observe(o, st).identity(224)
    turn._confirm = Mock()
    turn._hand = Mock(return_value={9})
    turn.deployment = Mock()
    turn.deployment._grid_frame.return_value = BoardScan((), {}, {(3, 3): .9, (4, 3): .9})
    o.info_source = "packet"
    o._packet_in_rest_fresh = Mock(return_value=True)
    o.vision.read_money = Mock(return_value=5)
    other = dict(col=4, row=3, name="霜叶")
    post = dict(board=[other], bench=[dict(slot=0, name="慕斯")], phase="prep",
                round=st.round_num, gold=st.money+1, term=st.level,
                lastFrameAtEpochMs=100001, mySeat=1, viewSeat=1)
    if case == "missing":
        del post["board"]
    elif case == "missing_stamp":
        del post["lastFrameAtEpochMs"]
    else:
        post.update({
            "empty": dict(board=[]), "other": dict(board=[dict(other, name="真理")]),
            "stale": dict(lastFrameAtEpochMs=99998), "wrong_turn": dict(round=st.round_num+1),
            "wrong_phase": dict(phase="battle"), "duplicate": dict(board=[other, other]),
            "missing_bench": dict(bench=[]), "wrong_pos": dict(board=[dict(other, col=5)]),
            "ready": dict(prepReady=True), "unknown": dict(board=[dict(other, name="")]),
            "foreign": dict(viewSeat=2),
        }.get(case, {}))
    o._packet_fresh_snapshot = Mock(return_value=post)
    monkeypatch.setattr("agent.alphaark_live.time.time_ns", lambda: 100000_000_000)
    if case == "valid":
        turn._remove(piece, sale=True)
        assert o.board_unit_records == {(4, 3): "霜叶"}
    else:
        with pytest.raises(AlphaArkError):
            turn._remove(piece, sale=True)
        assert o.board_unit_records[(3, 3)] == "拜松"
    turn.actor.sell_board_unit.assert_called_once()


@pytest.mark.parametrize("opened", [True, None, False])
def test_open_panel_without_a_name_is_not_an_empty_equipment_slot(demo, monkeypatch, opened):
    o, b, _, st, _ = demo
    t = make_turn(demo, monkeypatch)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    t.current = Mock(return_value=frame)
    t._confirm = Mock(return_value=DetailPanelReading("源石溶剂", "equipment", 1., panel_opened=True))
    t._hand = Mock(return_value={1})
    t._bag = Mock(return_value={3})
    o._checked_equip_drag = Mock(return_value=(frame, [3]))
    o._inspect_equip_slot_via_detail = Mock(return_value=DetailPanelReading(None, "equipment", 0., panel_opened=opened))
    b.record = Mock()
    item = dict(slot=3, name="源石溶剂", elite=False)
    target = dict(slot=1, name="霜叶", items=[], uid=101)
    if opened is False:
        t._equip(item, target)
    else:
        with pytest.raises(AlphaArkError, match="未能确认"):
            t._equip(item, target)
        b.record.assert_not_called()
        assert (st.round_num, 3, item["name"]) in o._alpha_uncertain_items
    o._checked_equip_drag.assert_called_once()


@pytest.mark.parametrize("exc", [_AutoInputStopped("阶段变化"), AlphaArkError("回合已变"), RuntimeError("过期")])
def test_phase_end_during_review_does_not_use_force_continue(demo, exc):
    o, _, _, _, dev = demo
    o._packet_recovery_guard = Mock(side_effect=[True, False, False])
    o._run_rest_turn = Mock(side_effect=exc)
    o._handle_force_continue_turn_error = Mock()
    cfg = {"mode": "auto", "brain": "onnx", "model_path": "alphaark", "auto_ready": True,
           "_packet_recovery_turn": (2, 5)}
    out = o._ocr_rest_actions(None, dev, cfg)
    o._handle_force_continue_turn_error.assert_not_called()
    assert not out["ready_clicked"] and out["reason"] == "phase_changed"
    assert not o._can_force_recover(cfg)


@pytest.mark.parametrize("setting", [{}, {"mode": "single"}, {"pause_before_ready": True}])
def test_uncertain_recovery_trade_cannot_be_forced_through(demo, setting):
    o, _, _, _, dev = demo
    o._packet_recovery_guard = lambda: True
    o._run_rest_turn = Mock(side_effect=_UnconfirmedShopAction("出售结果未核实"))
    o._handle_force_continue_turn_error = Mock()
    cfg = dict(mode="auto", play_mode="coop", model_path="alphaark", brain="onnx", auto_ready=True,
               _packet_recovery_turn=(3, 5))
    out = o._ocr_rest_actions(None, dev, cfg | setting)
    o._handle_force_continue_turn_error.assert_not_called()
    assert not out["ready_clicked"]
    if setting:
        assert not o._can_force_recover(cfg | setting)


def test_cancel_yield_keeps_scheduled_rest_out_of_ocr(demo):
    o, _, _, _, dev = demo
    bridge = o._packet_bridge = Mock()
    bridge.is_rest_turn_ready.return_value = (False, "manual")
    bridge.waiting_for_manual_ready.return_value = True
    bridge.waiting_for_packet.return_value = False
    o._execute_rest_turn_ocr_body = Mock()
    o.execute_rest_turn(None, dev, {"model_path": "alphaark", "brain": "onnx"})
    o._execute_rest_turn_ocr_body.assert_not_called()
