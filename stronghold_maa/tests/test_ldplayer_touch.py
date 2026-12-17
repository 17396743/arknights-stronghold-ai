"""用模拟控制器和时钟验证雷电分段触控，不连接模拟器。"""
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, call

import numpy as np
import pytest
from maa.controller import MaaAdbInputMethodEnum as Input

from agent import actions
from agent.actions import LDPlayerTouchError, NativeMaaActions
from agent.geometry import PixelPoint
from agent.main import StrongholdAgentController


ORIGIN, TILE, AIM = PixelPoint(10, 20), PixelPoint(70, 80), PixelPoint(120, 80)


@pytest.fixture
def clock(monkeypatch):
    timer = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(seconds):
        timer.sleeps.append(seconds)
        timer.now += seconds

    timer.sleep = sleep
    timer.monotonic = lambda: timer.now
    monkeypatch.setattr(actions, "time", timer)
    return timer


def controller(method=Input.Maatouch):
    ctrl = Mock()
    ctrl.info = {"type": "adb", "input_methods": int(method), "config": {"extras": {"ld": {"enable": True}}}}
    for post in (ctrl.post_touch_down, ctrl.post_touch_move, ctrl.post_touch_up):
        job = post.return_value
        job.wait.return_value = job
        job.succeeded = True
    return ctrl


@pytest.mark.parametrize("method", [Input.Maatouch, Input.MinitouchAndAdbKey])
def test_deploy_and_aim_preserve_all_steps_and_holds(clock, method):
    ctrl = controller(method)
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    # 第二步比预定的 60ms 更慢，下一步仍要留足时间。
    latencies = iter([0.01, 0.08] + [0.01] * 9)

    def wait_move():
        clock.now += next(latencies)
        return ctrl.post_touch_move.return_value

    ctrl.post_touch_move.return_value.wait.side_effect = wait_move
    actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    assert ctrl.post_touch_down.call_args_list == [call(10, 20), call(70, 80)]
    assert ctrl.post_touch_move.call_args_list == (
        [call(x, x + 10) for x in range(20, 71, 10)] + [call(x, 80) for x in range(80, 121, 10)]
    )
    assert ctrl.post_touch_up.call_count == 2
    assert clock.sleeps == pytest.approx(
        [0.110] + [0.050] * 5 + [0.140, 0.300, 0.080] + [0.042] * 5 + [0.100]
    )
    ctrl.post_swipe.assert_not_called()


@pytest.mark.parametrize("stage,label,moves", [("down", "按下", 0), ("move", "移动", 1), ("up", "抬起", 6)])
@pytest.mark.parametrize("fault", ["failed", "post_error", "wait_error", "missing_job"])
def test_failed_drag_stops_before_aim_and_attempts_release(clock, stage, label, moves, fault):
    ctrl = controller()
    post = getattr(ctrl, f"post_touch_{stage}")
    if fault == "post_error":
        post.side_effect = OSError()
    elif fault == "wait_error":
        post.return_value.wait.side_effect = RuntimeError()
    elif fault == "missing_job":
        post.return_value = None
    else:
        post.return_value.succeeded = False
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    with pytest.raises(LDPlayerTouchError, match=f"雷电.*{label}失败.*通用 ADB"):
        actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    ctrl.post_touch_down.assert_called_once_with(10, 20)
    assert ctrl.post_touch_move.call_count == moves
    ctrl.post_touch_up.assert_called_once_with()
    ctrl.post_swipe.assert_not_called()


@pytest.mark.parametrize("operation", ["click", "drag"])
@pytest.mark.parametrize("auto_recover", [False, True])
def test_failed_ld_input_pauses_without_auto_ready(clock, tmp_path, operation, auto_recover):
    device = controller()
    device.post_click.return_value.wait.return_value.succeeded = False
    device.post_touch_move.return_value.succeeded = False
    actor = NativeMaaActions(device, Mock(), 1280, 720)
    core = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    core._finish_unattended = Mock()

    def rest(*args):
        if operation == "click":
            actor.click(ORIGIN)
        else:
            actor.drag_with_hold(ORIGIN, TILE)
        pytest.fail("雷电触控失败后仍在执行")

    core._run_rest_turn = rest
    result = core.execute_rest_turn(None, device, {"auto_recover": auto_recover, "auto_ready": True})
    assert "雷电分段触控" in result["reason"]
    assert core.read_manual_control()["paused"]
    core._finish_unattended.assert_not_called()
    assert not core._unattended


@pytest.fixture
def manual_game(clock, tmp_path):
    device = controller(Input.MinitouchAndAdbKey)
    device.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    core = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    return core, device


def test_manual_equip_release_failure_cancels_queued_ready(manual_game):
    core, device = manual_game
    core._write_manual_control({"pending_commands": [
        {"cmd": "manual_equip", "eq_slot": 3, "norm_x": 0.50, "norm_y": 0.40},
        {"cmd": "click_ready"},
    ]})
    device.post_touch_up.return_value.succeeded = False

    result = core.execute_manual_control(None, device, {"dry_run": False})

    origin = core.geo.equip_slot_point(3, 1280, 720, shop_expanded=True)
    device.post_touch_down.assert_called_once_with(origin.x, origin.y)
    assert device.post_touch_move.call_args == call(640, 288)
    device.post_touch_up.assert_called_once_with()
    device.post_click.assert_not_called()
    device.post_swipe.assert_not_called()
    assert result["paused"] and not result["clicked_ready"] and "抬起失败" in result["error"]
    state = core.read_manual_control()
    assert state["paused"] and not state["pending_commands"]


def test_detail_dismiss_failure_stops_inspection_and_pauses(manual_game):
    core, device = manual_game
    core._write_manual_control({"pending_commands": [{"cmd": "inspect_equips"}, {"cmd": "click_ready"}]})
    core._scan_equip_slots_safe = Mock(return_value=[1, 2])
    core.vision.read_detail_panel = Mock(return_value=SimpleNamespace(
        name="测试装备", kind="equipment", equip_role="any", confidence=1.0,
    ))
    # 打开详情成功，点击空白关闭时失败。不得继续检查第二件装备或点击就绪。
    device.post_click.return_value.wait.side_effect = [SimpleNamespace(succeeded=True), SimpleNamespace(succeeded=False)]

    result = core.execute_manual_control(None, device, {"dry_run": False})

    core.vision.read_detail_panel.assert_called_once()
    assert device.post_click.call_count == 2
    assert result["paused"] and not result["clicked_ready"] and "点击失败" in result["error"]
    assert core.read_manual_control()["paused"]
    assert not core._inspected_equip_cache


def test_pause_survives_release_failure(clock):
    ctrl = controller()
    ctrl.post_touch_up.return_value.succeeded = False
    pause = RuntimeError("人工接管")
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720, before_input=Mock(side_effect=[None, None, pause]))
    with pytest.raises(RuntimeError) as error:
        actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    assert error.value is pause
    ctrl.post_touch_move.assert_called_once_with(20, 30)
    ctrl.post_touch_up.assert_called_once_with()
    ctrl.post_swipe.assert_not_called()


def test_no_probe_during_preview_or_when_interface_incomplete(clock):
    ctrl = controller()
    del ctrl.post_touch_up
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720, dry_run=True)
    actor.deploy_and_aim_on_tile(ORIGIN, TILE, AIM)
    actor.dry_run = False
    with pytest.raises(RuntimeError, match="分段触控接口不可用"):
        actor.drag_with_hold(ORIGIN, TILE)
    assert not ctrl.method_calls
    assert not clock.sleeps


@pytest.mark.parametrize("mode", ["win32", "mumu", "generic", "shell", "disabled", "missing", "error"])
def test_other_channels_keep_swipe_fallback_and_move_timing(clock, mode):
    ctrl = controller()
    if mode == "win32":
        ctrl.info["type"] = "win32"
    elif mode == "mumu":
        ctrl.info["config"]["extras"] = {"mumu": {"enable": True}}
    elif mode == "generic":
        ctrl.info["input_methods"] = Input.Maatouch | Input.MinitouchAndAdbKey | Input.AdbShell
    elif mode == "shell":
        ctrl.info["input_methods"] = Input.AdbShell
    elif mode == "disabled":
        ctrl.info["config"]["extras"]["ld"]["enable"] = False
    elif mode == "missing":
        ctrl.info = None
    elif mode == "error":
        type(ctrl).info = PropertyMock(side_effect=RuntimeError())
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    ctrl.post_touch_down.return_value.succeeded = False
    actor.drag_with_hold(ORIGIN, TILE)
    ctrl.post_swipe.assert_called_once_with(10, 20, 70, 80, 360)
    ctrl.post_touch_up.assert_not_called()

    ctrl.post_touch_down.return_value.succeeded = True
    clock.monotonic = Mock(side_effect=AssertionError("其他通道不补偿耗时"))
    actor.drag_with_hold(ORIGIN, TILE)
    assert clock.sleeps == pytest.approx([0.110] + [0.060] * 6 + [0.130])
    ctrl.post_touch_up.assert_called_once_with()
