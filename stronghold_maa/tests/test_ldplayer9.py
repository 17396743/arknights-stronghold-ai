"""雷电 9 实例匹配、截图与控制器回退、桌面端到 CLI 的参数传递，全部离线。"""
import sys
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot
from maa.toolkit import AdbDevice

import run_live
from agent import ldplayer9
from web_ui import StrongholdWebController


def instance(index=0):
    directory = Path("D:/leidian/LDPlayer9")
    config = {"extras": {"ld": {"index": index, "pid": 3800 + index, "enable": True, "path": str(directory)}}}
    return AdbDevice(f"多开 {index}-LDPlayer", directory / "adb.exe", f"emulator-{5554 + 2 * index}",
                     Shot.EmulatorExtras, 2**64 - 9, config)


def controller(*, connected=True, black=False):
    ctrl = Mock()
    ctrl.post_connection.return_value.wait.return_value.succeeded = connected
    frame = ctrl.post_screencap.return_value.wait.return_value
    frame.succeeded = True
    frame.get.return_value = np.full((72, 128, 3), 0 if black else 120, dtype=np.uint8)
    return ctrl


@pytest.fixture
def fake_ld(monkeypatch):
    monkeypatch.delenv("STRONGHOLD_TEST_NO_DEVICES")
    with (patch("agent.generic_adb._adb_command", return_value="emulator-5554\tdevice\nemulator-5556\tdevice") as adb,
          patch("maa.controller.AdbController", return_value=controller()) as create,
          patch("agent.ldplayer9._adb_frame", return_value=np.full((108, 192, 3), 120, dtype=np.uint8)),
          patch("agent.generic_adb.time.sleep")):
        yield adb, create


def test_offline_test_mode_never_touches_device():
    with patch("agent.generic_adb._adb_command") as adb, patch("maa.controller.AdbController") as create:
        assert not ldplayer9.scan([instance()])[0]
        assert ldplayer9.connect(instance()) is None
        adb.assert_not_called()
        create.assert_not_called()


def test_ld_scan_filters_by_config_and_status_not_title_or_port(fake_ld, tmp_path):
    adb, _ = fake_ld
    named = instance()
    named.config = {"extras": {"mumu": {"enable": True}}}
    bad_pid, wrong_index = instance(), instance()
    bad_pid.config["extras"]["ld"]["pid"] = 0
    wrong_index.address = "emulator-5556"
    assert not ldplayer9.scan([named, bad_pid, wrong_index])[0]
    adb.assert_not_called()
    first, second = instance(), instance(1)
    adb.return_value = "emulator-5554\toffline\nemulator-5556\tdevice\n127.0.0.1:5555\tdevice"
    with patch("agent.device_discovery.discover_targets", return_value=([Mock()], [first, second, second])):
        result = StrongholdWebController(root_dir=tmp_path).discover_devices(ldplayer9=True)
    assert result["win32"] == []
    assert result["adb"] == [{"name": second.name, "kind": "adb", "detail": second.address}]
    adb.assert_called_once_with(str(second.adb_path), "devices")


@pytest.mark.parametrize("address", ["", "emulator-5558", "5555", "remote:5555"])
def test_no_implicit_switch_across_instances_or_channels(fake_ld, address):
    _, create = fake_ld
    assert run_live._connect_target("ldplayer9", [Mock()], [instance(), instance(1)], address)[2] == 2
    create.assert_not_called()


def test_reject_offline_or_ambiguous_target_even_if_another_is_online(fake_ld):
    adb, create = fake_ld
    serial = "emulator-5556"
    first, selected, conflict = instance(), instance(1), instance(1)
    conflict.config["extras"]["ld"]["pid"] += 100
    assert run_live._connect_target("ldplayer9", [], [first, selected, conflict], serial)[2] == 2
    adb.return_value = "emulator-5554\tdevice\nemulator-5556\tunauthorized"
    assert run_live._connect_target("ldplayer9", [], [first, selected], serial)[2] == 2
    create.assert_not_called()


@pytest.mark.parametrize("channel", ["auto", "adb", "ldplayer9"])
def test_single_ldplayer_uses_enhanced_capture_and_fine_touch_without_probing(channel, fake_ld, capsys):
    _, create = fake_ld
    device = instance(1)
    assert run_live._connect_target(channel, [], [device]) == ("ldplayer9", create.return_value, 0)
    options = create.call_args.kwargs
    assert options["address"] == device.address and options["adb_path"] == device.adb_path
    assert options["config"]["extras"] == device.config["extras"]
    assert options["config"]["command"]["KillServer"] == ["{ADB}", "-s", "{ADB_SERIAL}", "get-state"]
    assert "command" not in device.config
    assert options["screencap_methods"] == Shot.EmulatorExtras
    assert options["input_methods"] == Input.MinitouchAndAdbKey
    assert "雷电增强截图 + Minitouch" in capsys.readouterr().out
    assert [call[0] for call in create.return_value.method_calls] == ["post_connection", "post_screencap"]


def test_initialization_failure_changes_only_touch_then_black_screen_changes_capture(fake_ld):
    _, create = fake_ld
    selected = instance(1)
    ok = controller()
    create.side_effect = [controller(connected=False), controller(black=True), ok]
    assert run_live._connect_target("ldplayer9", [], [instance(), selected], selected.address)[1] is ok
    options = [c.kwargs for c in create.call_args_list]
    assert all(o["address"] == selected.address and o["config"]["extras"] == selected.config["extras"]
               for o in options)
    assert [o["screencap_methods"] for o in options[:2]] == [Shot.EmulatorExtras] * 2
    assert [o["input_methods"] for o in options[:2]] == [Input.MinitouchAndAdbKey, Input.Maatouch]
    assert options[2]["screencap_methods"] & Shot.Encode
    assert not options[2]["screencap_methods"] & Shot.EmulatorExtras
    assert options[2]["input_methods"] == Input.Maatouch


@pytest.mark.parametrize("touch,method", [("maatouch", Input.Maatouch), ("minitouch", Input.MinitouchAndAdbKey)])
def test_forced_method_never_silently_downgrades_to_shell(fake_ld, touch, method):
    _, create = fake_ld
    create.side_effect = [RuntimeError("missing DLL"), controller(connected=False)]
    assert run_live._connect_target("ldplayer9", [], [instance()], "", touch)[1:] == (None, 3)
    assert [c.kwargs["input_methods"] for c in create.call_args_list] == [method, method]


def test_respect_toolkit_capabilities(fake_ld):
    _, create = fake_ld
    device = instance()
    device.input_methods = Input.Maatouch | Input.AdbShell
    device.screencap_methods = Shot.Encode
    assert ldplayer9.connect(device, "minitouch") is None
    create.assert_not_called()
    assert ldplayer9.connect(device) is create.return_value
    assert create.call_args.kwargs["input_methods"] == Input.Maatouch
    assert not create.call_args.kwargs["screencap_methods"] & Shot.EmulatorExtras


def test_capture_comparison_is_binary_and_targets_selected_serial():
    frame = np.full((54, 96, 3), 133, np.uint8)
    png = cv2.imencode(".png", frame)[1].tobytes()
    selected = instance(1)
    with patch("agent.ldplayer9.subprocess.run", return_value=Mock(stdout=png, returncode=0)) as run:
        assert np.array_equal(ldplayer9._adb_frame(selected), frame)
        assert run.call_args.args[0] == [str(selected.adb_path), "-s", "emulator-5556", "exec-out", "screencap", "-p"]
        run.side_effect = subprocess.TimeoutExpired("adb", 5)
        assert ldplayer9._adb_frame(selected) is None


def test_repeatedly_different_native_and_adb_frames_abort_without_trying_another_target(fake_ld):
    _, create = fake_ld
    ldplayer9._adb_frame.return_value = np.full((108, 192, 3), 230, dtype=np.uint8)
    assert ldplayer9.connect(instance()) is None
    assert ldplayer9._adb_frame.call_count == 2
    assert create.call_count == 1
    create.return_value.post_touch_down.assert_not_called()


def test_transient_unmatched_frame_is_rechecked(fake_ld):
    _, create = fake_ld
    ldplayer9._adb_frame.side_effect = [np.full((108, 192, 3), level, np.uint8) for level in [10, 124]]
    assert ldplayer9.connect(instance()) is create.return_value
    assert ldplayer9._adb_frame.call_count == 2
    assert create.call_count == 1


def test_inverted_ld_frame_switches_to_adb_capture_with_same_touch(fake_ld):
    _, create = fake_ld
    first, fallback = controller(), controller()
    frame = first.post_screencap.return_value.wait.return_value.get.return_value
    frame[:36] = 30
    ldplayer9._adb_frame.return_value = cv2.flip(frame, -1)
    create.side_effect = [first, fallback]
    assert ldplayer9.connect(instance(1), "minitouch") is fallback
    assert create.call_count == 2 and ldplayer9._adb_frame.call_count == 1
    assert not create.call_args.kwargs["screencap_methods"] & Shot.EmulatorExtras
    for call in create.call_args_list:
        assert call.kwargs["input_methods"] == Input.MinitouchAndAdbKey
        assert call.kwargs["address"] == "emulator-5556"


def test_web_capture_round_trip_to_cli_and_reject_mismatched_parameters(tmp_path, monkeypatch):
    web = StrongholdWebController(root_dir=tmp_path)
    web._job_guard = Mock()
    with patch("web_ui.subprocess.Popen") as start, patch("web_ui.threading.Thread"):
        for serial, touch in [("", "auto"), ("5555", "auto"), ("emulator-5554", "shell")]:
            assert not web.capture_frame("ldplayer9", serial, touch)[0]
        assert not web.start_task({"device": "adb-generic", "ld_touch": "minitouch"})[0]
        start.assert_not_called()
        start.return_value.poll.return_value = None
        assert web.capture_frame("ldplayer9", "emulator-5556", "maatouch")[0]
        args = start.call_args.args[0]
    monkeypatch.setattr(sys, "argv", ["run_live.py", *args[args.index("--mode"):]])
    with patch("run_live.run_task", return_value=0) as run:
        assert run_live.main() == 0
        params = run.call_args.kwargs
        assert run.call_args.args == ("check",)
        assert params["prefer_device"] == "ldplayer9" and params["adb_address"] == "emulator-5556"
        assert params["ld_touch"] == "maatouch"


@pytest.mark.parametrize("args", [
    ["--device", "ldplayer9", "--adb-address", "5555"],
    ["--device", "win32", "--ld-touch", "maatouch"],
    ["--device", "ldplayer9", "--ld-touch", "shell"],
])
def test_invalid_cli_parameters_do_not_start(args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_live.py", "--mode", "check", *args])
    with patch("run_live.run_task") as run, pytest.raises(SystemExit):
        run_live.main()
    run.assert_not_called()
