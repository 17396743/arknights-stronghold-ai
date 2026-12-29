"""Cross-process contracts exercised against the real control files and loopback service."""
import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from agent.device_target import DeviceTarget, REPORT_ENV
from agent.mcp_bridge import McpDecisionBridge, post_bridge
from test_packet_match_flow import _FakeController, _make_controller
from web_ui import StrongholdWebController


@pytest.mark.parametrize("command", ["force_continue_now", "click_ready"])
@pytest.mark.parametrize("pause_last", [True, False])
def test_last_user_action_takes_precedence(tmp_path, command, pause_last):
    web = StrongholdWebController(tmp_path)
    core = _make_controller(tmp_path, [""])
    assert core._control_path == web.control_file
    assert web.enqueue_manual_command({"cmd": "sync_board"})[0]
    if not pause_last:
        assert web.update_manual_control({"paused": True})[0]
    assert web.enqueue_manual_command({"cmd": command})[0]
    if pause_last:
        assert web.update_manual_control({"paused": True})[0]
    expected = ["sync_board"] if pause_last else ["sync_board", command]
    assert [c["cmd"] for c in core.pop_manual_commands()] == expected
    assert core.read_manual_control()["paused"] is pause_last
    assert not core.pop_manual_commands()


@pytest.mark.parametrize("command", ["force_continue_now", "click_ready"])
def test_pause_after_dequeue_stops_automatic_input(tmp_path, command, monkeypatch):
    web = StrongholdWebController(tmp_path)
    core = _make_controller(tmp_path, [""])
    device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
    assert web.enqueue_manual_command({"cmd": command, "skip_to_ready": True})[0]
    pop = core.pop_manual_commands

    def delayed():
        commands = pop()
        assert web.update_manual_control({"paused": True})[0]
        return commands

    monkeypatch.setattr(core, "pop_manual_commands", delayed)
    clear = Mock()
    monkeypatch.setattr(core, "_clear_screen_overlays_for_force_continue", clear)
    out = core.execute_manual_control(None, device, {})
    assert out["paused"] and not out["executed"] and not device.clicks
    clear.assert_not_called()


def test_start_keeps_ready_preference_and_pins_the_tap_target(tmp_path):
    web = StrongholdWebController(tmp_path)
    web._job_guard = Mock()
    assert web.update_manual_control({"pause_before_ready": True, "paused": True})[0]
    target = dict(device="ldplayer9", adb_address="emulator-5556", ld_touch="maatouch")
    with patch("web_ui.subprocess.Popen") as start, patch("web_ui.threading.Thread"):
        start.return_value.poll.return_value = None
        ok, message = web.start_task(dict(mode="auto", brain="astra", **target))
        assert ok, message
    status = web.get_status()
    assert target.items() <= status["config"].items()
    assert status["manual"]["pause_before_ready"] and not status["manual"]["paused"]
    with patch.object(web, "_connect_tap_controller", return_value=("", None, "offline")) as connect:
        assert web.manual_tap(dict(x=1, y=2, adb_address="emulator-5554"))[1] == 409
        connect.assert_not_called()
        assert web.manual_tap(dict(x=1, y=2))[1] == 503
        connect.assert_called_once_with(DeviceTarget.parse(target))


def test_pause_is_acknowledged_by_idle_executor_only(tmp_path):
    web = StrongholdWebController(tmp_path)
    core = _make_controller(tmp_path, [""])
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert web.update_manual_control({"paused": True, "pause_confirmed": True})[0]
    assert not web.get_manual_control()["pause_confirmed"]
    core._packet_bridge = Mock()
    core._packet_bridge.is_decision_active.return_value = True
    core.check_manual_control(frame)
    assert not web.get_manual_control()["pause_confirmed"]
    core._packet_bridge.is_decision_active.return_value = False
    assert web.enqueue_manual_command({"cmd": "sync_board"})[0]
    core.check_manual_control(frame)
    assert not web.get_manual_control()["pause_confirmed"]
    assert core.pop_manual_commands()
    core.check_manual_control(frame)
    assert web.get_manual_control()["pause_confirmed"]
    assert web.update_manual_control({"paused": False})[0]
    assert not core.read_manual_control()["pause_confirmed"]
    # A delayed poll must not bring a cancelled pause back.
    assert web.update_manual_control({"paused": True})[0]
    delayed = core.read_manual_control()
    assert web.update_manual_control({"paused": False})[0]
    assert not core._confirm_idle_pause(delayed)["paused"]
    assert not web.get_manual_control()["pause_confirmed"]


def test_status_is_reused_only_within_one_metadata_request(tmp_path):
    web = StrongholdWebController(tmp_path)
    with patch.object(web, "_native_status", return_value={"available": False}) as resolve:
        web.get_meta()
        first = [call.args[0] for call in resolve.call_args_list]
        assert first and len(first) == len(set(first))
        resolve.reset_mock()
        web.get_meta()
        assert first == [call.args[0] for call in resolve.call_args_list]


def test_independent_mcp_task_receives_status_and_end(tmp_path, monkeypatch):
    web = StrongholdWebController(tmp_path)
    web._proc = Mock()
    web._proc.poll.return_value = None
    monkeypatch.setattr("agent.packet_capture.signal_active_live_capture_stop", Mock(return_value=False))
    session = tmp_path / "session.json"
    web._mcp_bridge = McpDecisionBridge(tmp_path, session_file=session)
    other = McpDecisionBridge(tmp_path, session_file=session)
    try:
        web._mcp_bridge.mark_session_active()
        other.mark_session_active()
        other.end("来自子进程")
        assert web.get_mcp_status()["failure"] == "来自子进程"
        assert web.stop_task()[0]
        assert other.status_snapshot()["failure"] == "用户已停止任务"
    finally:
        other.close()
        web._mcp_bridge.close()


@pytest.mark.parametrize("change", ["exited", "stopping", "replaced", "new_launch"])
def test_tap_rechecks_the_task_after_screenshot(tmp_path, change):
    web = StrongholdWebController(tmp_path)
    web._proc = Mock()
    web._proc.poll.return_value = None
    web._task_started_at = 8.0
    web._connected_device = DeviceTarget.parse({}).bind("adb 127.0.0.1:7555")
    web._status = "running"
    controller = Mock()

    def interrupt(_controller):
        if change == "exited":
            web._proc.poll.return_value = 0
        if change == "stopping":
            web._status = "stopping"
        if change == "replaced":
            web._proc = None
        if change == "new_launch":
            web._task_started_at += 1
        return 1280, 720

    with patch.object(web, "_connect_tap_controller", return_value=("auto", controller, "")), \
            patch.object(web, "_grab_tap_frame_dims", side_effect=interrupt):
        assert web.manual_tap({"x": 20, "y": 60})[1] == 409
    controller.post_click.assert_not_called()


@pytest.mark.parametrize("url", ["http://127.0.0.1:8123", "http://127.0.0.1:8123/mcp/short",
                                 "http://127.0.0.1:80000/mcp/" + "a" * 32])
def test_bridge_requires_a_complete_session_before_connecting(url):
    with patch("agent.mcp_bridge.HTTPConnection") as connect:
        assert post_bridge(url, "/status", {})["ok"] is False
        connect.assert_not_called()


@pytest.mark.parametrize("request_type", ["preference", "command", "start", "reset"])
def test_unreadable_control_cannot_overwrite_a_new_safety_pause(tmp_path, monkeypatch, request_type):
    web = StrongholdWebController(tmp_path)
    core = _make_controller(tmp_path, [""])
    assert not web.get_manual_control()["paused"]
    assert core._pause_control(manual=True)
    before = web.control_file.read_bytes()
    read = Path.read_text

    def unavailable(path, *args, **kwargs):
        if path == web.control_file:
            raise PermissionError
        return read(path, *args, **kwargs)

    with monkeypatch.context() as m, patch("web_ui.subprocess.Popen") as start:
        m.setattr(Path, "read_text", unavailable)
        if request_type == "preference":
            result = web.update_manual_control({"auto_equip": False})
        elif request_type == "command":
            result = web.enqueue_manual_command({"cmd": "sync_board"})
        elif request_type == "start":
            result = web.start_task(dict(mode="auto", brain="astra"))
        else:
            reset = web.reset_session_memory()
            result = reset["ok"], str(reset["failed"])
        assert not result[0] and "无法读取" in result[1]
        start.assert_not_called()
    assert before == web.control_file.read_bytes()
    assert web.get_manual_control()["paused"]
    assert web.update_manual_control({"auto_equip": False})[0]
    assert core.read_manual_control()["paused"]


@pytest.mark.parametrize("channel", ["auto", "adb", "adb-generic", "adb-native", "win32"])
def test_worker_report_binds_manual_reconnect_to_its_actual_device(tmp_path, monkeypatch, capsys, channel):
    import run_live

    web = StrongholdWebController(tmp_path)
    web._job_guard = Mock()
    first = SimpleNamespace(address="127.0.0.1:7555", name="a", hwnd=1001, config={})
    other = SimpleNamespace(address="127.0.0.1:7557", name="b", hwnd=1002, config={})
    with patch("web_ui.subprocess.Popen") as spawn, patch("web_ui.threading.Thread"):
        proc = spawn.return_value
        proc.poll.return_value = None
        proc.wait.return_value = 0
        assert web.start_task(dict(mode="auto", brain="astra", device=channel))[0]
        tag = spawn.call_args.kwargs["env"][REPORT_ENV]
    controller = Mock(connected=True)
    controller.post_connection.return_value.wait.return_value.succeeded = True
    controller.post_click.return_value.wait.return_value.succeeded = True
    monkeypatch.setattr(run_live.generic_adb, "scan", lambda ds, addr:
                        ([d for d in ds if not addr or d.address == addr], "offline"))
    monkeypatch.setattr(run_live.generic_adb, "connect", lambda *a, **kw: controller)
    monkeypatch.setattr(run_live.generic_adb, "has_frame", lambda *_: True)
    monkeypatch.setattr(run_live, "_build_controller", lambda *a, **kw: controller)
    monkeypatch.setattr(run_live, "_check_win32_frame_valid", lambda *_: (True, ""))
    monkeypatch.setattr(web, "_grab_tap_frame_dims", lambda *_: (1280, 720))
    monkeypatch.setattr("agent.packet_capture.signal_active_live_capture_stop", Mock(return_value=False))
    current = [first]

    def candidates(*args, **kw):
        return (current, []) if channel == "win32" else ([], current)

    monkeypatch.setattr(run_live, "_discover_targets", candidates)
    with monkeypatch.context() as env:
        env.setenv(REPORT_ENV, tag)
        assert run_live._connect_target(channel, *candidates())[2] == 0
    report, = [line for line in capsys.readouterr().out.splitlines() if line.startswith(tag)]
    tap = {"x": 1, "y": 2}

    def lines(_proc):
        yield "[device-previous] adb 127.0.0.1:7557"
        assert web.manual_tap(tap)[1] == 409
        yield report
        current[:] = [other]
        assert web.manual_tap(tap)[1] == 503
        controller.post_click.assert_not_called()
        yield tag + "adb 127.0.0.1:7557"
        current[:] = [other, first]
        assert web.manual_tap(tap)[1] == 200
        controller.post_click.assert_called_once_with(1, 2)
        controller.connected = False
        current[:] = [other]
        assert web.manual_tap(tap)[1] == 503
        controller.post_click.assert_called_once()

    with patch("web_ui._live_output_lines", lines):
        web._pump_process_output(proc)
    assert tag not in str(web.get_status()["logs"])


def test_report_cannot_change_an_explicit_channel_or_endpoint():
    target = DeviceTarget.parse(dict(device="ldplayer9", adb_address="emulator-5556"))
    assert target.bind("ldplayer9 emulator-5556") == target
    for raw in ("ldplayer9 emulator-5554", "win32 5556", "adb emulator-5556", "ldplayer9 "):
        with pytest.raises(ValueError):
            target.bind(raw)


def test_window_handle_is_the_same_as_an_integer_or_a_native_pointer(capsys, monkeypatch):
    from agent.device_target import connection_result

    monkeypatch.setenv(REPORT_ENV, "test ")
    game = SimpleNamespace(hwnd=ctypes.c_void_p(544000))
    connection_result("win32", game, object())
    bound = DeviceTarget.parse({"device": "win32"}).bind(capsys.readouterr().out.removeprefix("test "))
    for window in (game, SimpleNamespace(hwnd=544000)):
        assert bound.connection_args([window], [])[1] == [window]
    with pytest.raises(ValueError):
        bound.connection_args([SimpleNamespace(hwnd=123)], [])
