"""工作台连打和刷角标的跨进程热切换；假进程、假屏幕，不连接任何游戏。"""

from unittest.mock import Mock
import sys

import numpy as np
import pytest

import run_live
from agent.actions import NativeMaaActions
from agent.geometry import PixelPoint
from agent.launch_preferences import load_launch_choices
from test_packet_match_flow import SETTLEMENT_BOX, _FakeController, _FakePacketBridge, _make_controller
from test_strategy_badges import AMIYA, BTN, GOLD, Picker


@pytest.fixture
def session(tmp_path, monkeypatch):
    from test_alphaark_web import _prepare_temp_root, _stub_runtime_module
    from web_ui import StrongholdWebController

    root = _prepare_temp_root(str(tmp_path), with_onnx=False)
    web = StrongholdWebController(root_dir=root)
    monkeypatch.setitem(sys.modules, "agent.alphaark_runtime", _stub_runtime_module(lambda: {"available": True, "error": ""}))
    proc = Mock()
    proc.poll.return_value = None
    start = Mock(return_value=proc)
    monkeypatch.setattr("web_ui.subprocess.Popen", start)
    monkeypatch.setattr(web, "_pump_process_output", lambda *_: None)
    monkeypatch.setattr(web._job_guard, "bind", lambda *_: None)

    def launch(**kw):
        ok, msg = web.start_task({"mode": "auto", "device": "win32", "brain": "onnx",
                                  "model_path": "alphaark", "farm_badges": True, **kw})
        assert ok, msg
        web._log_reader.join(timeout=2)
        core = _make_controller(root, ["模拟完成"])
        assert core._control_path == web.control_file
        core.match_loop_id = start.call_args.kwargs["env"].get("STRONGHOLD_MATCH_LOOP", "")
        assert core.match_loop_id == web._current_cfg.get("loop_id", "")
        return core

    return web, launch, start


def update(web, **kw):
    ok, message, cfg = web.update_match_loop({"loop_id": web._current_cfg["loop_id"], **kw})
    assert ok, message
    return cfg["auto_next"], cfg["farm_badges"]


def test_toggles_affect_current_process_and_preferences_without_clobbering_manual(session):
    web, launch, start = session
    core = launch()
    assert core.match_loop_settings()["farm_badges"]
    web.update_manual_control({"paused": True, "auto_sell_muelsyse": False, "auto_pick_strategy": False})
    web.enqueue_manual_command({"cmd": "click_ready"})
    before = web.get_manual_control()
    assert before["pending_commands"]
    assert update(web, farm_badges=False) == (True, False)
    mc = core.read_manual_control()
    assert mc["paused"] and not mc["auto_pick_strategy"] and not mc["auto_sell_muelsyse"]
    assert mc["pending_commands"] == before["pending_commands"]
    assert not core.match_loop_settings(mc)["farm_badges"]
    assert update(web, farm_badges=True) == (True, True)
    assert core.read_manual_control()["auto_pick_strategy"]
    assert update(web, auto_next=False) == (False, False)
    assert core.pop_manual_commands() == before["pending_commands"]
    assert not core.match_loop_settings()["auto_next"]
    web.save_workbench_choices({"autoNext": True, "farmBadges": True, "scale": "0.9"})
    assert load_launch_choices(web.launch_file) == {"autoNext": False, "farmBadges": False, "scale": "0.9"}
    assert web.get_status()["status"] == "running"
    assert update(web, auto_next=True) == (True, False)
    assert update(web, farm_badges=True) == (True, True)
    assert core.match_loop_settings()["farm_badges"] and not core.read_manual_control()["auto_sell_muelsyse"]
    assert start.call_count == 1


@pytest.mark.parametrize("invalid", [
    {}, None, {"auto_next": False}, {"loop_id": "old", "auto_next": False},
    {"auto_next": "false"}, {"farm_badges": 0}, {"farm_badges": None},
    {"auto_next": True, "farm_badges": False}, {"paused": True},
])
def test_no_unscoped_or_ambiguous_writes(session, invalid):
    web, launch, _ = session
    core = launch()
    before = web.control_file.read_bytes()
    patch = invalid
    if isinstance(patch, dict) and patch != {"auto_next": False}:
        patch = {"loop_id": core.match_loop_id, **patch}
    assert not web.update_match_loop(patch)[0]
    assert web.control_file.read_bytes() == before


def test_previous_session_and_non_auto_cannot_change_new_job(session):
    web, launch, _ = session
    old = launch()
    web._proc = None
    new = launch()
    assert new.match_loop_id != old.match_loop_id
    assert not web.update_match_loop({"loop_id": old.match_loop_id, "auto_next": False})[0]
    assert new.match_loop_settings()["auto_next"]
    web._status = "stopping"
    assert not web.update_match_loop({"loop_id": new.match_loop_id, "farm_badges": False})[0]
    web._proc = None
    check = launch(mode="check")
    assert not check.match_loop_id and not check.match_loop_settings()
    assert not web.update_match_loop({"loop_id": new.match_loop_id, "auto_next": False})[0]
    assert "match_loop" not in web.get_manual_control()


def test_locked_strategy_forbids_badges_but_can_end_after_match(session):
    web, launch, _ = session
    core = launch(farm_badges=False, lock_strategy=True, strategy_id="band_amiya")
    assert not web.update_match_loop({"loop_id": core.match_loop_id, "farm_badges": True})[0]
    assert update(web, auto_next=False) == (False, False)


def test_failed_write_leaves_live_state_and_preferences_intact(session, monkeypatch):
    web, launch, _ = session
    core = launch()
    monkeypatch.setattr(web, "_write_manual_control", Mock(side_effect=PermissionError))
    assert not web.update_match_loop({"loop_id": core.match_loop_id, "auto_next": False})[0]
    assert web.get_status()["config"]["auto_next"]
    assert core.match_loop_settings()["auto_next"]
    assert not load_launch_choices(web.launch_file)


def test_current_job_works_even_if_preference_file_read_only(session, monkeypatch):
    web, launch, _ = session
    core = launch()
    monkeypatch.setattr("web_ui.save_launch_choices", Mock(side_effect=PermissionError))
    ok, msg, _ = web.update_match_loop({"loop_id": core.match_loop_id, "auto_next": False})
    assert ok and "未保存" in msg
    assert not core.match_loop_settings()["auto_next"]


def set_options(core, repeat=True, farm=False):
    core.match_loop_id = "test"
    mc = core.read_manual_control()
    mc["match_loop"] = {"id": "test", "auto_next": repeat, "farm_badges": farm}
    core._write_manual_control(mc)


@pytest.mark.parametrize("mode", ["solo", "coop"])
@pytest.mark.parametrize("perception", ["packet_fast", "ocr"])
def test_active_badges_override_both_static_settings(tmp_path, monkeypatch, mode, perception):
    picker = Picker(tmp_path, monkeypatch)
    picker.core._next_opening_strategy = (mode, AMIYA.strategy_id)
    set_options(picker.core, farm=False)
    picker.core._badge_retry_after = float("inf")
    result = picker.run(mode, perception_mode=perception, farm_badges=True)
    assert result["picked"] == AMIYA.strategy_id
    assert picker.device.clicks == [AMIYA.tap_point, BTN]
    picker = Picker(tmp_path, monkeypatch)
    picker.core._next_opening_strategy = (mode, AMIYA.strategy_id)
    set_options(picker.core, farm=True)
    assert picker.run(mode, perception_mode=perception, farm_badges=False)["picked"] == GOLD.strategy_id
    assert picker.device.clicks == [GOLD.tap_point, BTN]


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_change_during_badge_scan_does_not_confirm_stale_target(tmp_path, monkeypatch, mode):
    picker = Picker(tmp_path, monkeypatch)
    set_options(picker.core, farm=True)

    def detail():
        set_options(picker.core, farm=False)
        return picker.read_detail()

    picker.detail = detail
    picker.run(mode)
    assert BTN not in picker.device.clicks
    assert not picker.core._match_strategy_committed
    assert not picker.core.read_manual_control()["paused"]


@pytest.fixture
def match(tmp_path, monkeypatch):
    core = _make_controller(tmp_path, ["模拟完成"])
    device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *a: None)
    core._last_turn_round, core.match_strategy_id = 14, "band_bonus"
    set_options(core, repeat=False)
    return core, device


@pytest.mark.parametrize("mode", ["solo", "coop"])
@pytest.mark.parametrize("node", ["Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr",
                                   "Stronghold_SettlementReport"])
def test_report_kept_for_all_end_nodes_once(match, mode, node):
    core, device = match
    core.set_play_mode(mode)
    settings = run_live._auto_flow_override(True, {}, play_mode=mode)
    default = {"step": "settlement", "report_only": node == "Stronghold_SettlementReport"}
    cfg = settings.get(node, {}).get("custom_action_param") or default
    for _ in range(2):
        result = core.execute_match_flow(None, device, cfg, box=SETTLEMENT_BOX)
        assert result["reason"] == "report_kept"
    assert core._match_settled and core._matches_finished == 1
    assert core._match_results == ["模拟完成"] and core._next_opening_strategy is None
    assert not device.clicks


def test_no_repeat_does_not_interrupt_packet_game_and_can_be_undone(match):
    core, device = match
    bridge = _FakePacketBridge(core)
    core._packet_bridge = bridge
    bridge.arm_rest_turn(round_num=15, strategy_id="band_bonus")
    result = core.execute_rest_turn(None, device, {"brain": "rule", "strategy_id": "band_bonus"})
    assert result["ready_clicked"] and core._last_turn_round == 15 and not core._match_settled
    set_options(core, repeat=True)
    result = core.execute_match_flow(None, device, {"step": "settlement", "auto_next": False}, box=SETTLEMENT_BOX)
    assert result["clicked"] and len(device.clicks) == 1
    assert core._next_opening_strategy == ("solo", "band_bonus")
    assert not core.read_manual_control()["paused"]


@pytest.mark.parametrize("step", ["enter_solo", "select_solo_tab", "start_sim", "search_coop"])
def test_verified_lobby_without_report_never_starts_next_match(match, monkeypatch, step):
    core, device = match
    cfg = {"step": step, "auto_next": True}
    if step == "search_coop":
        core.set_play_mode("coop")
        cfg["play_mode"] = "coop"
        target = ("搜寻队友", PixelPoint(1111, 640))
        detector = "coop_search_target"
    else:
        target = PixelPoint(1111, 640)
        detector = "solo_lobby_tab_point" if step == "select_solo_tab" else "solo_opening_point"
    monkeypatch.setattr(core.vision, detector, lambda *a, **kw: None)
    unconfirmed = core.execute_match_flow(None, device, cfg, box=SETTLEMENT_BOX)
    assert unconfirmed["reason"].endswith("unconfirmed")
    monkeypatch.setattr(core.vision, detector, lambda *a, **kw: target)
    result = core.execute_match_flow(None, device, cfg, box=SETTLEMENT_BOX)
    assert result["reason"] == "next_match_disabled" and not device.clicks
    assert core._matches_finished == 0


def test_single_match_opening_is_allowed_once_and_stays_in_solo(match, monkeypatch):
    core, device = match
    core._last_turn_round = 0
    core.single_opening = True
    monkeypatch.setattr(core.vision, "solo_opening_point", lambda *a, **kw: PixelPoint(1150, 647))
    cfg = {"step": "enter_solo"}
    assert core.execute_match_flow(None, device, cfg)["clicked"]
    core._last_turn_round = 14
    core.execute_match_flow(None, device, {"step": "settlement"}, box=SETTLEMENT_BOX)
    assert core.execute_match_flow(None, device, cfg)["reason"] == "next_match_disabled"
    assert device.clicks == [(1150, 647)]


@pytest.mark.parametrize("when", ["ocr", "cleanup", "touch"])
def test_late_request_cannot_click_home_or_count_twice(match, monkeypatch, when):
    core, device = match
    set_options(core, repeat=True, farm=True)

    def turn_off():
        set_options(core, repeat=False)

    if when == "ocr":
        monkeypatch.setattr(core, "_read_settlement_result", lambda *a: turn_off() or "模拟完成")
    elif when == "cleanup":
        monkeypatch.setattr(core, "_save_ai_memory_snapshot", lambda **kw: turn_off())
    else:
        original = NativeMaaActions.click

        def late(*args, **kwargs):
            turn_off()
            return original(*args, **kwargs)

        monkeypatch.setattr(NativeMaaActions, "click", late)
    cfg = {"step": "settlement", "auto_next": True}
    assert not core.execute_match_flow(None, device, cfg, box=SETTLEMENT_BOX)["clicked"]
    assert core.execute_match_flow(None, device, cfg, box=SETTLEMENT_BOX)["reason"] == "report_kept"
    assert not device.clicks and core._matches_finished == 1 and core._next_opening_strategy is None


def test_live_solo_title_fallback_toggles_on_first_poll_and_back(match):
    core, device = match
    ctx = Mock()
    title = "Stronghold_SettlementReport"
    core.check_manual_control(device.image, ctx)
    ctx.override_pipeline.assert_called_once_with({title: {"enabled": True}})
    core.check_manual_control(device.image, ctx)
    assert ctx.override_pipeline.call_count == 1
    set_options(core, repeat=True)
    core.check_manual_control(device.image, ctx)
    ctx.override_pipeline.assert_called_with({title: {"enabled": False}})
    result = core.execute_match_flow(None, device, {"step": "settlement", "report_only": True})
    assert result["reason"] == "wait_for_return" and not device.clicks
    assert not core._match_settled


@pytest.mark.parametrize("data", ["{", "{}", '{"match_loop":{"id":"other","auto_next":true,"farm_badges":true}}'])
def test_missing_or_stale_settings_do_not_use_launch_default(match, data):
    core, device = match
    core._control_path.write_text(data, encoding="utf8")
    result = core.execute_match_flow(None, device, {"step": "settlement", "auto_next": True})
    assert not result["clicked"] and not device.clicks and core._matches_finished == 0
    set_options(core, repeat=False)
    assert core.execute_match_flow(None, device, {"step": "settlement"})["reason"] == "report_kept"


def test_command_line_settings_not_overridden_by_workbench_leftovers(match):
    core, device = match
    core.match_loop_id = ""
    assert core.execute_match_flow(None, device, {"step": "settlement", "auto_next": True})["clicked"]
    assert len(device.clicks) == 1


@pytest.mark.parametrize("node", ["Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr",
                                   "Stronghold_SettlementReport"])
@pytest.mark.parametrize("can_finish", [True, False])
def test_local_action_finishes_job_only_after_settlement(match, monkeypatch, node, can_finish):
    from types import SimpleNamespace

    core, device = match
    registry, ctx = Mock(), Mock()
    actions = {}
    registry.custom_action.side_effect = lambda name: lambda cls: actions.setdefault(name, cls)
    monkeypatch.setattr("maa.resource.Resource", lambda: registry)
    run_live._register_local_resource(core)
    ctx.tasker.controller = device
    ctx.override_next.return_value = can_finish
    argv = SimpleNamespace(node_name=node, box=SETTLEMENT_BOX, custom_action_param={"step": "settlement"})
    handler = actions["Stronghold_MatchFlow"]()
    mc = core.read_manual_control()
    core._write_manual_control({**mc, "paused": True})
    handler.run(ctx, argv)
    assert not core._match_settled and not ctx.override_next.called and not ctx.tasker.post_stop.called
    core._write_manual_control(mc)
    handler.run(ctx, argv)
    assert core._matches_finished == 1 and not device.clicks
    ctx.override_next.assert_called_once_with(node, [])
    assert ctx.tasker.post_stop.called is (not can_finish)
    assert not ctx.tasker.post_stop.return_value.wait.called


def test_non_loop_uses_current_frame_before_ending_pipeline(match, monkeypatch):
    from types import SimpleNamespace

    core, device = match
    core.match_loop_id = ""
    registry, ctx, actions = Mock(), Mock(), {}
    registry.custom_action.side_effect = lambda name: lambda cls: actions.setdefault(name, cls)
    monkeypatch.setattr("maa.resource.Resource", lambda: registry)
    run_live._register_local_resource(core)
    ctx.tasker.controller = device
    node = "Stronghold_FlowReturnHome"
    argv = SimpleNamespace(node_name=node, box=SETTLEMENT_BOX,
                           custom_action_param={"step": "settlement", "auto_next": False})
    handler = actions["Stronghold_MatchFlow"]()
    with monkeypatch.context() as blank:
        blank.setattr(core.vision, "_run_ocr", lambda *a: [])
        handler.run(ctx, argv)
    ctx.override_next.assert_called_once_with(node, ["Stronghold_AutoPlay"])
    assert not core._match_settled and not device.clicks
    handler.run(ctx, argv)
    ctx.override_next.assert_called_with(node, [])
    assert core._match_results == ["模拟完成"] and not device.clicks


def test_corrupt_loop_does_not_take_over_ordinary_gameplay(match):
    core, device = match
    core._control_path.write_text("{}", encoding="utf8")
    assert core.check_manual_control(device.image, Mock())[0] is False
    outcome = core.execute_match_flow(None, device, {"step": "reconnect"}, box=SETTLEMENT_BOX)
    assert outcome["clicked"] and not core._match_settled
