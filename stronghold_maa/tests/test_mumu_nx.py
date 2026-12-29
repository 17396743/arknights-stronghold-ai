
"""无需设备。只允许管理器查询状态，并用已在线的本机端口确定 MuMu NX 实例。"""
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest
from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot
from maa.toolkit import Toolkit

import run_live
from agent import generic_adb, ldplayer14, mumu_nx


def row(index=0, pid=6112, port=16384, **changes):
    return {"index": str(index), "pid": pid, "adb_host_ip": "127.0.0.1", "adb_port": port,
            "is_process_started": True, "is_android_started": True, **changes}


def listener(port, pid):
    return f" TCP 127.0.0.1:{port} 0.0.0.0:0 LISTENING {pid}\n"


@pytest.fixture
def nx(monkeypatch, tmp_path):
    root = tmp_path / "网 易" / "MuMu 12"
    data = Obj(root=root, rows={"0": row()}, listeners=listener(16384, 6112),
               adb="127.0.0.1:16384\tdevice\n", active=1)
    monkeypatch.setattr(mumu_nx, "_install_dir", lambda: root)
    monkeypatch.setattr(mumu_nx, "_running_count", lambda: data.active)
    monkeypatch.setattr(ldplayer14, "_install_dir", lambda: None)

    def inventory(exe, *args):
        if exe.name == "netstat.exe":
            assert args == ("-ano", "-p", "TCP")
            return data.listeners
        assert exe == root / "nx_main" / "MuMuManager.exe"
        assert args == ("info", "--vmindex", "all")
        return json.dumps(data.rows)

    def adb(exe, *args):
        assert Path(exe) == root / "nx_main" / "adb.exe"
        assert args == ("devices",)
        return data.adb

    monkeypatch.setattr(generic_adb, "inventory_output", Mock(side_effect=inventory))
    monkeypatch.setattr(generic_adb, "_adb_command", Mock(side_effect=adb))
    monkeypatch.setattr(Toolkit, "find_adb_devices", Mock(return_value=[]))
    monkeypatch.setattr(Toolkit, "find_desktop_windows", Mock(return_value=[]))
    monkeypatch.delenv("STRONGHOLD_TEST_NO_DEVICES", raising=False)
    return data


def test_test_guard_precedes_every_native_call(monkeypatch):
    monkeypatch.setenv("STRONGHOLD_TEST_NO_DEVICES", "1")
    monkeypatch.setattr(mumu_nx, "_install_dir", Mock(side_effect=AssertionError()))
    kept = [object()]
    assert mumu_nx.supplement(kept) is kept
    mumu_nx._install_dir.assert_not_called()


def test_known_device_is_not_replaced_and_enhanced_methods_are_paired(nx):
    _, found = run_live._discover_targets(init_toolkit=False)
    target, = found
    assert target.address == "127.0.0.1:16384"
    assert Path(target.adb_path) == nx.root / "nx_main" / "adb.exe"
    assert target.config["extras"]["mumu"] == {"enable": True, "index": 0, "path": str(nx.root)}
    assert run_live._resolve_adb_input_methods(target) == Input.EmulatorExtras
    assert target.screencap_methods == Shot.EmulatorExtras
    generic_adb.inventory_output.reset_mock()
    assert mumu_nx.supplement(found) is found
    generic_adb.inventory_output.assert_not_called()


def test_no_running_device_does_not_start_manager_or_adb(nx):
    nx.active = 0
    assert mumu_nx.supplement([]) == []
    generic_adb.inventory_output.assert_not_called()
    generic_adb._adb_command.assert_not_called()


@pytest.mark.parametrize("bad", [
    {"is_android_started": False}, {"is_process_started": "false"}, {"index": -1}, {"index": None},
    {"error_code": 1}, {"launch_err_code": -8}, {"pid": 0}, {"adb_port": True}, {"adb_port": 65536}, {"adb_host_ip": "192.168.0.3"},
    {"adb_host_ip": ""}, {"adb_host_ip": "0.0.0.0"}, {"adb_port": "adb connect localhost:1234"},
])
def test_unverified_or_nonlocal_metadata_skipped_before_adb(nx, bad):
    nx.rows = [{**row(), **bad}]
    assert mumu_nx.supplement([]) == []
    generic_adb._adb_command.assert_not_called()


@pytest.mark.parametrize("text", ["", "bad", "null", "42", '{"name":"x"}', '["x"]'])
def test_damaged_inventory_is_inconclusive(text):
    assert mumu_nx._instances(text) == []


@pytest.mark.parametrize("conflict", ["pid", "index", "adb_port"])
def test_duplicate_instance_evidence_never_picks_a_winner(nx, conflict):
    second = row(1, 9000, 16448)
    second[conflict] = row()[conflict]
    nx.rows = [row(), second]
    nx.listeners += listener(16448, 9000)
    nx.adb += "127.0.0.1:16448\tdevice\n"
    assert not mumu_nx.supplement([])


@pytest.mark.parametrize("status", ["offline", "unauthorized", "unknown"])
def test_only_already_online_devices_qualify(nx, status):
    nx.adb = "127.0.0.1:16384\t" + status + "\n"
    assert not mumu_nx.supplement([])
    generic_adb._adb_command.assert_called_once()


@pytest.mark.parametrize("ports", ["", listener(16384, 430), listener(16384, 6112) + listener(16384, 4321)])
def test_primary_port_must_have_exactly_one_owner(nx, ports):
    nx.listeners = ports
    assert not mumu_nx.supplement([])


@pytest.mark.parametrize("reverse", [True, False])
def test_multi_instance_pairs_by_pid_not_order(nx, reverse):
    nx.active = 2
    nx.rows = [row(4, 9000, 16640), row()]
    nx.listeners += listener(16640, 9000) + listener(5555, 9000) + listener(5557, 6112)
    serials = ["emulator-5556\tdevice", "emulator-5554\tdevice"]
    nx.adb = "\n".join(reversed(serials) if reverse else serials)
    result = mumu_nx.supplement([])
    assert {d.address: d.config["extras"]["mumu"]["index"] for d in result} == {
        "emulator-5554": 4, "emulator-5556": 0,
    }
    assert run_live._select_target("auto", [], result) == ("", None)


def test_same_device_reported_twice_prefers_exact_loopback_and_keeps_unrelated_ld(nx):
    nx.listeners += listener(5555, 6112)
    nx.adb += "emulator-5554\tdevice\n"
    ld = Obj(name="雷电", address="emulator-5558", config={"extras": {"ld": {"index": 2}}})
    generic = Obj(name="模拟器", address="localhost:16384", config={})
    assert (found := mumu_nx.supplement([ld, generic]))[0] is ld
    assert len(found) == 2 and found[1].address == "127.0.0.1:16384"
    assert run_live._mumu_at_address(found, "localhost:16384") == [found[1]]


def test_other_emulator_same_count_never_used_as_fallback(nx):
    nx.adb = "emulator-5554\tdevice\n"
    nx.listeners += listener(5555, 4444)
    assert not mumu_nx.supplement([])
    nx.listeners += listener(5557, 6112) + listener(5559, 6112)
    nx.adb = "emulator-5556\tdevice\nemulator-5558\tdevice\n"
    assert not mumu_nx.supplement([])


def test_existing_conflicting_binding_is_never_replaced(nx):
    other = Obj(address="127.0.0.1:16384", config={"extras": {"ld": {"index": 3}}})
    assert mumu_nx.supplement([other]) == [other]
    assert run_live._mumu_at_address([Obj(name="MuMu", address="")], "") == []


@pytest.mark.skipif(os.name != "nt", reason="Windows 注册表")
def test_only_complete_machine_level_install_is_used(tmp_path, monkeypatch):
    import winreg
    root = tmp_path / "MuMu 模拟器"
    folder = root / "nx_main"
    folder.mkdir(parents=True)
    for name in ("MuMuManager.exe", "adb.exe"):
        (folder / name).touch()
    def opened(hive, subkey, reserved, access):
        assert hive == winreg.HKEY_LOCAL_MACHINE and subkey.endswith(r"\Uninstall\MuMuPlayer")
        return nullcontext(42)
    monkeypatch.setattr(winreg, "OpenKey", opened)
    monkeypatch.setattr(winreg, "QueryValueEx", lambda *_: (str(root), winreg.REG_SZ))
    assert mumu_nx._install_dir() is None
    (folder / "nrd_renderer_ipc.dll").touch()
    assert mumu_nx._install_dir() == root
