"""雷电 14 本机实例补全、冲突处理与工作台路由。全程不连接真实设备。"""
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot
from maa.toolkit import AdbDevice, Toolkit

import run_live
from agent import generic_adb, ldplayer9, ldplayer14, mumu_nx
from web_ui import StrongholdWebController

LIST2 = "0,自定义,中文名,333,444,1,59140,61532,1920,1080,280\n"
LISTEN = " TCP    0.0.0.0:5555   0.0.0.0:0   LISTENING   61532\n"
STOPPED = "0,自定义,中文名,0,0,0,-1,-1,1920,1080,280\n"


@pytest.fixture
def local(monkeypatch, tmp_path):
    root = tmp_path / "雷电 14"
    root.mkdir()
    (root / "ldopengl64.dll").touch()
    mock = SimpleNamespace(root=root, rows=LIST2, ports=LISTEN, devices="emulator-5554\tdevice\n")
    monkeypatch.setattr(mumu_nx, "_install_dir", lambda: None)
    monkeypatch.setattr(ldplayer14, "_install_dir", lambda: root)
    monkeypatch.setattr(ldplayer14, "_output", lambda exe, *args: {
        ("ldconsole.exe", "list2"): mock.rows,
        ("netstat.exe", "-ano", "-p", "TCP"): mock.ports,
    }[(exe.name, *args)] if exe.name != "powershell.exe" else json.dumps(getattr(mock, "processes", [])))

    def adb(binary, *args):
        assert Path(binary) == root / "adb.exe"
        assert args == ("devices",)  # 不允许主动连接、重启 ADB 或发送任何输入
        return mock.devices

    monkeypatch.setattr(generic_adb, "_adb_command", adb)
    monkeypatch.setattr(Toolkit, "find_adb_devices", lambda: [])
    monkeypatch.setattr(Toolkit, "find_desktop_windows", lambda: [])
    monkeypatch.delenv("STRONGHOLD_TEST_NO_DEVICES", raising=False)
    return mock


def test_offline_guard_before_registry_or_subprocess(monkeypatch):
    monkeypatch.setenv("STRONGHOLD_TEST_NO_DEVICES", "1")
    probe = Mock(side_effect=AssertionError)
    monkeypatch.setattr(ldplayer14, "_install_dir", probe)
    existing = [object()]
    assert ldplayer14.supplement(existing) is existing
    assert run_live._discover_targets(init_toolkit=False) == ([], [])
    probe.assert_not_called()


@pytest.mark.parametrize("encoding", ["gb18030", "utf-8-sig"])
def test_cli_decodes_title_and_uses_vm_pid(monkeypatch, encoding):
    monkeypatch.setattr(subprocess, "run", lambda *args, **kw: SimpleNamespace(
        returncode=0, stdout=LIST2.encode(encoding)))
    output = ldplayer14._output(Path("ldconsole.exe"), "list2")
    assert ldplayer14._instances(output) == {0: (61532, "自定义,中文名")}


@pytest.mark.parametrize("exc", [FileNotFoundError(), subprocess.TimeoutExpired("list2", 4)])
def test_broken_cli_is_nonfatal(monkeypatch, exc):
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=exc))
    assert ldplayer14._output(Path("ldconsole.exe"), "list2") == ""


def test_empty_toolkit_auto_and_explicit_web_path(local, monkeypatch, tmp_path):
    wins, devices = run_live._discover_targets(init_toolkit=False)
    assert not wins and len(devices) == 1
    target = devices[0]
    assert target.config["extras"]["ld"] == {
        "index": 0, "enable": True, "pid": 61532, "path": str(local.root)}
    assert target.adb_path == local.root / "adb.exe"
    assert target.screencap_methods & Shot.EmulatorExtras
    assert target.input_methods & Input.MinitouchAndAdbKey and target.input_methods & Input.Maatouch
    assert ldplayer9.scan(devices) == (devices, "")
    connect = Mock(return_value=object())
    monkeypatch.setattr(ldplayer9, "connect", connect)
    for channel, address, touch in [("auto", "", "auto"), ("ldplayer9", "emulator-5554", "maatouch")]:
        assert run_live._connect_target(channel, wins, devices, address, touch) == (
            "ldplayer9", connect.return_value, 0)
        connect.assert_called_with(target, touch)
    web = StrongholdWebController(root_dir=tmp_path)
    assert web.discover_devices(ldplayer9=True)["adb"] == [
        {"kind": "adb", "name": "雷电 14 #0 · 自定义,中文名", "detail": "emulator-5554", "ldVersion": 14}]


def test_multiple_instances_filter_and_require_explicit_choice(local, monkeypatch):
    local.rows += "2,小号,111,222,1,6999,7000,1280,720,200\n"
    local.ports += " TCP 127.0.0.1:5559 0.0.0.0:0 LISTENING 7000\n"
    local.devices += "emulator-5558 device\n"
    devices = ldplayer14.supplement([])
    assert [d.address for d in devices] == ["emulator-5554", "emulator-5558"]
    connect = Mock()
    monkeypatch.setattr(ldplayer9, "connect", connect)
    assert run_live._connect_target("ldplayer9", [], devices) == ("", None, 2)
    connect.assert_not_called()
    assert ldplayer9.scan(devices, "emulator-5558") == ([devices[1]], "")
    assert devices[1].config["extras"]["ld"]["pid"] == 7000
    local.devices = "emulator-5554 device\n"
    assert not ldplayer9.scan(devices, "emulator-5558")[0]


@pytest.mark.parametrize("rows", [
    "", "0,broken", LIST2.replace(",1,59140", ",0,59140"),
    LIST2.replace("61532", "-1"), LIST2.replace("0,自定义", "-1,自定义"),
    LIST2 + LIST2.replace("61532", "8888"),
])
def test_skip_stopped_invalid_or_conflicting_instance(local, rows):
    local.rows = rows
    assert not ldplayer14.supplement([])


@pytest.mark.parametrize("ports", [
    "", LISTEN.replace("61532", "59140"), LISTEN.replace("5555", "5556"),
    LISTEN.replace("0.0.0.0:5555", "192.168.1.10:5555"),
    LISTEN + LISTEN.replace("61532", "1234"), LISTEN.replace("LISTENING", "ESTABLISHED"),
])
def test_port_number_alone_is_not_instance_identity(local, ports):
    local.ports = ports
    assert not ldplayer14.supplement([])


@pytest.mark.parametrize("status", ["", "emulator-5554 offline", "emulator-5554 unauthorized",
                                    "127.0.0.1:5555 device", "emulator-5556 device"])
def test_never_guess_a_different_adb_device(local, status):
    local.devices = status
    assert not ldplayer14.supplement([])


def test_upgrade_plain_device_once_preserving_other_emulators(local):
    plain = SimpleNamespace(address="emulator-5554", config={})
    other = SimpleNamespace(address="127.0.0.1:16384", config={"extras": {"mumu": {"enable": True}}})
    devices = ldplayer14.supplement([other, plain, plain])
    assert len(devices) == 2 and devices[0] is other and ldplayer9.version(devices[1]) == 14
    assert ldplayer14.supplement(devices) == devices
    other.address = plain.address
    assert ldplayer14.supplement([other]) == [other]


def test_missing_native_library_keeps_lossless_adb_and_fine_touch(local):
    (local.root / "ldopengl64.dll").unlink()
    device, = ldplayer14.supplement([])
    assert not device.screencap_methods & Shot.EmulatorExtras
    assert device.screencap_methods & Shot.Encode
    assert device.input_methods & Input.MinitouchAndAdbKey


def test_no_registration_or_failed_toolkit_is_nonfatal(local, monkeypatch):
    existing = [object()]
    with monkeypatch.context() as missing:
        missing.setattr(ldplayer14, "_install_dir", lambda: None)
        assert ldplayer14.supplement(existing) == existing
    monkeypatch.setattr(Toolkit, "find_adb_devices", Mock(side_effect=RuntimeError))
    _, devices = run_live._discover_targets(init_toolkit=False)
    assert [d.address for d in devices] == ["emulator-5554"]


@pytest.mark.skipif(os.name != "nt", reason="Windows 注册表")
@pytest.mark.parametrize("admin", [True, False])
def test_registry_fallback_does_not_trust_user_command_when_elevated(tmp_path, monkeypatch, admin):
    import ctypes
    import winreg
    from contextlib import nullcontext

    root = tmp_path / "Custom 14"
    root.mkdir()
    for name in ("ldconsole.exe", "dnplayer.exe", "adb.exe"):
        (root / name).touch()

    def fake_open(hive, path, reserved, access):
        assert path == r"SOFTWARE\leidian\LDPlayer14"
        if hive == winreg.HKEY_LOCAL_MACHINE:
            raise FileNotFoundError
        assert not admin and hive == winreg.HKEY_CURRENT_USER
        return nullcontext(42)

    monkeypatch.setattr(ctypes.windll.shell32, "IsUserAnAdmin", lambda: admin)
    monkeypatch.setattr(winreg, "OpenKey", fake_open)
    monkeypatch.setattr(winreg, "QueryValueEx", lambda key, name: (str(root), winreg.REG_SZ))
    assert ldplayer14._install_dir() == (None if admin else root)


@pytest.mark.parametrize("use_registry", [False, True])
def test_toolkit_native_admin_scan_keeps_capabilities_and_labels_v14(local, monkeypatch, use_registry):
    root = local.root if use_registry else Path("F:/leidian/LDPlayer14")
    ld = {"enable": True, "index": 0, "path": root.as_posix(), "pid": 61532}
    native = AdbDevice("雷电模拟器-LDPlayer", root / "adb.exe", "emulator-5554",
                       Shot.EmulatorExtras, 2**64 - 9, {"extras": {"ld": ld}, "keep": 7})
    monkeypatch.setattr(Toolkit, "find_adb_devices", lambda: [native])
    if not use_registry:
        monkeypatch.setattr(ldplayer14, "_install_dir", lambda: None)
    _, devices = run_live._discover_targets(init_toolkit=False)
    device, = devices
    assert ldplayer9.version(device) == 14 and device.name == "雷电 14 #0 · 雷电模拟器"
    assert device.config == {**native.config, "ldplayer_version": 14}
    assert device.input_methods == native.input_methods and device.screencap_methods == native.screencap_methods
    assert device.adb_path == native.adb_path
    assert ldplayer14.supplement(devices) == devices
    assert "ldplayer_version" not in native.config


@pytest.mark.parametrize("pid,enabled", [(77777, True), (61532, False)])
def test_rebuilds_stale_native_from_current_inventory(local, pid, enabled):
    ld = {"enable": enabled, "index": 0, "path": str(local.root), "pid": pid}
    stale = AdbDevice("雷电14", local.root / "adb.exe", "emulator-5554", Shot.EmulatorExtras,
                      Input.Maatouch, {"extras": {"ld": ld}})
    fresh, = ldplayer14.supplement([stale])
    assert fresh.config["extras"]["ld"] == {**ld, "pid": 61532, "enable": True}
    assert fresh.address == stale.address and fresh is not stale
    # The old controller must not be reused when rematching is inconclusive.
    local.ports = LISTEN.replace("61532", "77777")
    assert not ldplayer14.supplement([fresh, stale])
    local.ports = ""
    assert not ldplayer14.supplement([stale])


@pytest.mark.parametrize("rows", [
    STOPPED, LIST2.replace(",1,59140", ",0,59140"), LIST2.replace("61532", "0"),
    LIST2.replace("61532", "invalid"),
    LIST2 + STOPPED, STOPPED + LIST2, LIST2 + LIST2.replace("61532", "77777") + LIST2,
], ids=["stopped", "stopping", "zero_pid", "invalid_pid", "later_stop", "later_start", "pid_conflict"])
def test_rejected_index_retires_native_even_if_previous_pid_still_listens(local, rows):
    cached, = ldplayer14.supplement([])
    local.rows = rows
    assert ldplayer14.supplement([cached]) == []
    local.ports = LISTEN.replace("61532", "77777")
    assert ldplayer14.supplement([cached]) == []


@pytest.mark.parametrize("rows", ["", "unexpected command output"])
def test_missing_inventory_requires_independent_native_confirmation(local, rows):
    cached, = ldplayer14.supplement([])
    local.rows = rows
    assert ldplayer14.supplement([cached]) == [cached]
    assert not ldplayer14.supplement([])  # A listener alone cannot create a device.
    foreign = LISTEN.replace("61532", "77777")
    for ports in ("", foreign, LISTEN + foreign):
        local.ports = ports
        assert not ldplayer14.supplement([cached])


@pytest.mark.parametrize("old_pid", ["61532", "77777"])
@pytest.mark.parametrize("old_rows", ["", STOPPED, LIST2 + STOPPED], ids=["absent", "stopped", "conflict"])
def test_retired_index_cannot_be_replaced_by_another_running_instance(local, old_pid, old_rows):
    cached, = ldplayer14.supplement([])
    local.rows = old_rows + "2,小号,111,222,1,6999,7000,1280,720,200\n"
    local.ports = LISTEN.replace("61532", old_pid) + " TCP 127.0.0.1:5559 0.0.0.0:0 LISTENING 7000\n"
    local.devices += "emulator-5558 device\n"
    devices = ldplayer14.supplement([cached])
    assert [d.address for d in devices] == ["emulator-5558"]
    assert not ldplayer9.scan(devices, cached.address)[0]
    assert ldplayer9.scan(devices, "emulator-5558") == (devices, "")


def test_confirmed_native_keeps_capabilities_without_netstat(local):
    cached, = ldplayer14.supplement([])
    local.rows += LIST2
    local.ports = ""
    device, = ldplayer14.supplement([cached])
    assert device is cached
    assert not ldplayer14.supplement([])


def test_inactive_install_does_not_probe_ports_or_retire_other_installs(local, monkeypatch):
    cached, = ldplayer14.supplement([])
    path = Path("F:/another/LDPlayer14")
    ld = {"enable": True, "index": 0, "path": str(path), "pid": 77777}
    other = AdbDevice("雷电 14 #0", path / "adb.exe", cached.address, Shot.EmulatorExtras,
                      Input.Maatouch, {"extras": {"ld": ld}, "ldplayer_version": 14})
    output = Mock(return_value=STOPPED)
    monkeypatch.setattr(ldplayer14, "_output", output)
    monkeypatch.setattr(generic_adb, "statuses", Mock(side_effect=AssertionError))
    assert ldplayer14.supplement([cached, other]) == [other]
    output.assert_called_once_with(local.root / "ldconsole.exe", "list2")
    output.reset_mock()
    output.return_value = ""
    assert ldplayer14.supplement([other]) == [other]
    output.assert_called_once_with(local.root / "ldconsole.exe", "list2")


def test_native_v9_keeps_existing_name_and_channel(local):
    ld = {"enable": True, "index": 1, "path": "F:/leidian/LDPlayer9", "pid": 7890}
    old = AdbDevice("雷电 9", Path(ld["path"]) / "adb.exe", "emulator-5556",
                    Shot.EmulatorExtras, 2**64 - 9, {"extras": {"ld": ld}})
    nine, fourteen = ldplayer14.supplement([old])
    assert nine is old and ldplayer9.version(nine) == 9
    assert ldplayer9.version(fourteen) == 14


@pytest.fixture
def nat_pair(local):
    local.ports = LISTEN.replace("61532", "8000")
    common = dict(ParentProcessId=123, SessionId=1)
    vm = dict(common, ProcessId=61532, ExecutablePath=r"C:\Program Files\ldplayer9box\Ld9BoxHeadless.exe",
              CommandLine="vm --comment leidian0 --startvm abc")
    nat = dict(common, ProcessId=8000, ExecutablePath=r"C:\Program Files\ldplayer9box\VBoxNetNAT.exe",
               CommandLine="nat --network LdNatNetwork0 --trunk-type whatever")
    local.processes = [vm, nat]
    return vm, nat


def test_nat_forwarding_keeps_vm_pid_for_capture(local, nat_pair):
    device, = ldplayer14.supplement([])
    assert device.address == "emulator-5554"
    assert device.config["extras"]["ld"]["pid"] == 61532
    assert ldplayer14.supplement([device]) == [device]
    local.devices = "emulator-5554 offline"
    assert not ldplayer14.supplement([])


@pytest.mark.parametrize("which,field,value", [
    (0, "CommandLine", "vm --comment leidian01"),
    (1, "CommandLine", "nat --network LdNatNetwork01"),
    (1, "ParentProcessId", 456),
    (1, "SessionId", 2),
    (1, "SessionId", None),
    (1, "ExecutablePath", r"C:\other\VBoxNetNAT.exe"),
    (0, "ExecutablePath", None),
])
def test_nat_requires_matching_instance_and_processes(local, nat_pair, which, field, value):
    nat_pair[which][field] = value
    assert not ldplayer14.supplement([])


@pytest.mark.parametrize("case", ["stopped", "ambiguous", "direct"])
def test_nat_skips_unnecessary_queries(local, monkeypatch, case):
    probe = Mock(side_effect=AssertionError)
    monkeypatch.setattr(ldplayer14, "_nat_processes", probe)
    if case == "stopped":
        local.rows = STOPPED
    if case == "ambiguous":
        local.ports += LISTEN.replace("61532", "8000")
    assert bool(ldplayer14.supplement([])) == (case == "direct")
    probe.assert_not_called()
