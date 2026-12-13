"""自动托管的异常回放，所有手势发往内存中的假控制器。"""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent.actions import NativeMaaActions
from agent.main import _BoardDeployment, _CardChangedBeforeTouch, _ShopPurchase
from agent.onnx_brain import ACT_BUY_START, ACT_END_TURTLE
from test_live_guards import CFG, _r3_purchase, game, screen


AUTO = {**CFG, "auto_recover": True}


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr("agent.main.time.sleep", lambda _: None)


def test_pipeline_only_enables_recovery_for_full_automation():
    path = Path(__file__).resolve().parents[1] / "resource/base/pipeline/stronghold.json"
    pipeline = json.loads(path.read_text(encoding="utf-8"))
    assert pipeline["Stronghold_ExecuteRestTurn"]["custom_action_param"]["auto_recover"]
    assert not pipeline["Stronghold_ExecuteSingleTurn"]["custom_action_param"].get("auto_recover")


def test_unknown_map_can_only_use_shared_cells(game):
    ctrl, brain, device = game
    ctrl._unattended = True
    ctrl.vision.recognize_board_map.return_value = None, 44, 0
    session = _BoardDeployment(ctrl, object(), device, Mock(), brain, screen(), 1, set(), lambda s: True)
    assert session.shared_only and ctrl.match_map_id is None
    assert {(c, r) for c, r, _ in session.shared_candidates("拜松", set())} == {(1, 3), (0, 3)}
    assert {(c, r) for c, r, _ in session.shared_candidates("卡达", {(1, 3)})} == {(0, 3), (4, 1)}
    assert not session._allowed(9, "卡达", (1, 2), False)
    assert not session._allowed(9, "拜松", (4, 1), False)
    assert session._allowed(9, "卡达", (4, 1), False)
    assert not session.shared_candidates("未知", set())
    assert not ctrl.read_manual_control()["paused"]


def test_unknown_map_and_bounced_unit_still_finish_round(game, monkeypatch):
    ctrl, brain, device = game
    ctrl.vision.recognize_board_map.return_value = None, 26, 1
    # 同一局 R1 已完成购买，不能触发开新局的整备记录重置。
    ctrl._last_turn_round = 1
    ctrl.live_bench_slots = [(9, "卡达")]
    ctrl.live_bench_meta[9] = {"name": "卡达", "elite": False}
    ctrl.vision.read_state = Mock(return_value=screen(round_num=1, raw_ready="准备就绪", remaining_deploy=8))
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    drag = Mock()
    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", drag)
    ctrl._repair_after_board_verify = Mock()
    ctrl.execute_rest_turn(object(), device, {**AUTO, "map_id": ""})
    assert [call.args[:3] for call in drag.call_args_list] == [(9, 1, 3), (9, 0, 3)]
    assert not ctrl.match_map_id and not ctrl.board_unit_records and ctrl.live_bench_slots == [(9, "卡达")]
    ctrl._repair_after_board_verify.assert_not_called()
    assert device.clicks == [(1200, 103)] and not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("failure", ["ledger", "exception"])
def test_recover_without_double_spending_then_resume_next_round(game, failure):
    ctrl, brain, device = game
    purchase, *_ = _r3_purchase(game)
    def fail(*_):
        if failure == "ledger":
            ctrl._pause_for_verification("扣款不明确")
        raise RuntimeError("测试异常")
    brain.predict_action = Mock(side_effect=fail)
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert device.clicks == [(1200, 103)] and not ctrl.read_manual_control()["paused"]
    assert not ctrl._unattended
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert brain.predict_action.call_count == 1
    purchase.state.round_num += 1
    brain.predict_action.side_effect = None
    brain.predict_action.return_value = ACT_END_TURTLE, 1.0
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert brain.predict_action.call_count == 2
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("issue", ["battle", "promo", "ready", "changed", "paused", "obscured", "no_label", "wait"])
def test_no_recovery_gesture_on_ambiguous_frame_or_operator_intent(game, issue):
    ctrl, _, device = game
    st = screen(raw_ready="准备就绪")
    ctrl._last_observed_ocr_round = st.round_num
    if issue == "battle":
        st.is_battle = True
    if issue == "promo":
        st.in_promo_pick = True
    if issue == "ready":
        st.is_ready = True
    if issue == "changed":
        st.round_num += 1
    if issue == "paused":
        ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "paused": True})
    if issue == "wait":
        ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "pause_before_ready": True})
    if issue == "obscured":
        ctrl.vision.is_sell_overlay_visible.return_value = True
    if issue == "no_label":
        st.raw_ready = ""
    ctrl.vision.read_state = Mock(return_value=st)
    ctrl._run_rest_turn = Mock(side_effect=RuntimeError("测试异常"))
    ctrl.execute_rest_turn(object(), device, AUTO)
    assert not device.clicks and not device.swipes
    assert ctrl.read_manual_control()["paused"] == (issue == "paused")


def test_purchase_preflight_change_does_not_restart_same_purchase_forever(game, monkeypatch):
    ctrl, brain, device = game
    purchase, *_ = _r3_purchase(game)
    preflight = Mock(side_effect=_CardChangedBeforeTouch("选卡前变化"))
    monkeypatch.setattr(_ShopPurchase, "run", preflight)
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert 1 <= preflight.call_count <= 2
    assert not ctrl.live_bench_slots and not ctrl.read_manual_control()["paused"]
    assert device.clicks == [(1200, 103)]


def test_promo_resume_cancels_stale_selection_once_before_rereading(game, monkeypatch):
    ctrl, brain, device = game
    dismiss = Mock()
    monkeypatch.setattr(NativeMaaActions, "dismiss_detail_safe", dismiss)
    promo = screen(in_promo_pick=True, raw_ready="准备就绪")
    battle = screen(is_rest_phase=False, is_battle=True)
    ctrl.vision.read_state = Mock(side_effect=[promo, battle])
    ctrl.vision.selected_shop_slot = Mock(return_value=3)
    ctrl.vision.purchase_phase_active = Mock(return_value=True)
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(object(), device, AUTO)
    dismiss.assert_called_once()
    assert ctrl.vision.selected_shop_slot.call_count == 2
    assert ctrl.vision.purchase_phase_active.call_args.kwargs == {"round_num": 5, "promo": True}
    assert ctrl.vision.read_state.call_count == 2 and not device.clicks
    brain.predict_action.assert_not_called()
    assert not ctrl.read_manual_control()["paused"]


def test_close_stuck_detail_then_recheck_instead_of_clicking_through(game, monkeypatch):
    ctrl, _, device = game
    ctrl._run_rest_turn = Mock(side_effect=ValueError("画面读数中断"))
    ctrl.vision.read_state = Mock(return_value=screen(raw_ready="准备就绪"))
    ctrl.vision.has_detail_panel = Mock(side_effect=[True, True, False, False])
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    dismiss = Mock()
    monkeypatch.setattr(NativeMaaActions, "dismiss_detail_safe", dismiss)
    ctrl.execute_rest_turn(object(), device, AUTO)
    dismiss.assert_called_once()
    assert ctrl.vision.read_state.call_count == 4 and device.clicks == [(1200, 103)]


def test_obscured_recovery_does_not_retry_ambiguous_payment(game):
    ctrl, brain, device = game
    purchase, *_ = _r3_purchase(game)
    def fault():
        ctrl.vision.is_sell_overlay_visible.return_value = True
        ctrl._pause_for_verification("无法确认是否已付款")
    brain.predict_action = Mock(side_effect=fault)
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert not device.clicks and not ctrl.read_manual_control()["paused"]
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    brain.predict_action.assert_called_once()
    assert device.clicks == [(1200, 103)]


def test_fifteen_rest_rounds_survive_injected_faults_and_reach_settlement(game):
    ctrl, brain, device = game
    ctrl.vision.has_detail_panel = Mock(return_value=False)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    failed = set()
    def predict():
        if st.round_num in (2, 6, 13):
            failed.add(st.round_num)
            raise RuntimeError("模拟模型异常")
        return ACT_END_TURTLE, 1.0
    brain.predict_action = Mock(side_effect=predict)
    for rnd in range(1, 16):
        st = screen(round_num=rnd, remaining_deploy=8, raw_ready="准备就绪")
        ctrl.vision.read_state = Mock(return_value=st)
        ctrl.execute_rest_turn(object(), device, AUTO)
        assert device.clicks == [(1200, 103)] * rnd
        assert not ctrl.read_manual_control()["paused"]
    assert failed == {2, 6, 13}
    ctrl._read_settlement_result = Mock(return_value="模拟完成")
    outcome = ctrl.execute_match_flow(object(), device, {"step": "settlement", "auto_next": False})
    assert outcome["reason"] == "report_kept" and ctrl._matches_finished == 1
    assert ctrl._finish_only_round is None and not ctrl._unattended
