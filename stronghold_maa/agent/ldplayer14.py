"""补齐 MaaToolkit 尚未识别的雷电 14 实例。只读取本机已在线的设备。"""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

from . import generic_adb
from .generic_adb import inventory_output as _output, local_listener_pids as _listeners


_MAX_INDEX = (65535 - 5555) // 2
_Inventory = dict[int, tuple[int, str] | None]


def _install_dir() -> Path | None:
    if os.name != "nt":
        return None
    import ctypes
    import winreg

    # 提权启动时只信任机器级安装记录，不从用户可写的注册项启动程序。
    hives = [winreg.HKEY_LOCAL_MACHINE]
    if not ctypes.windll.shell32.IsUserAnAdmin():
        hives.append(winreg.HKEY_CURRENT_USER)
    for hive in hives:
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\leidian\LDPlayer14", 0,
                                    winreg.KEY_QUERY_VALUE | view) as key:
                    value, kind = winreg.QueryValueEx(key, "InstallDir")
                if kind not in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
                    continue
                root = Path(os.path.expandvars(value.strip().strip('"')))
                if root.is_absolute() and len(root.drive) == 2 and all(
                    (root / name).is_file() for name in ("ldconsole.exe", "dnplayer.exe", "adb.exe")
                ):
                    return root
            except OSError:
                continue
    return None


def _instances(list2: str) -> _Inventory:
    """空表表示未读到清单。保留已停机和冲突索引为 None，避免复用旧进程。"""
    result: _Inventory = {}
    for row in list2.splitlines():
        try:
            raw_index, rest = row.split(",", 1)
            # 从右切分以保留标题内的逗号。使用虚拟机 PID，前一个字段是前端 PID。
            title, _, _, started, _, raw_pid, _, _, _ = rest.rsplit(",", 8)
            index = int(raw_index)
        except ValueError:
            continue
        if not 0 <= index <= _MAX_INDEX:
            continue
        try:
            pid = int(raw_pid)
        except ValueError:
            pid = 0
        previous = result.get(index)
        conflict = index in result and (previous is None or previous[0] != pid)
        if started.strip() == "1" and pid > 0 and not conflict:
            result[index] = (pid, title.strip())
        else:
            result[index] = None
    return result


def _native_ld(device: Any, root: Path | None = None) -> dict | None:
    config = getattr(device, "config", None)
    extras = config.get("extras") if isinstance(config, dict) else None
    ld = extras.get("ld") if isinstance(extras, dict) else None
    if not isinstance(ld, dict) or not ld.get("path"):
        return None
    if root is not None and PureWindowsPath(str(ld["path"])) != PureWindowsPath(root):
        return None
    return ld


def _label_native(device: Any, root: Path | None) -> Any:
    """管理员运行时 Toolkit 已有完整增强配置，只补版本与可读标签，保留原有能力。"""
    from maa.toolkit import AdbDevice

    ld = _native_ld(device)
    if ld is None or not isinstance(device, AdbDevice) or device.config.get("ldplayer_version") == 14:
        return device
    path = PureWindowsPath(str(ld["path"]))
    if path.name.lower() != "ldplayer14" and (root is None or path != PureWindowsPath(root)):
        return device
    title = (device.name or "").removesuffix("-LDPlayer")
    name = _name(ld.get("index"), title)
    return replace(device, name=name, config={**device.config, "ldplayer_version": 14})


def _name(index: int, title: str) -> str:
    return f"雷电 14 #{index}" + (f" · {title}" if title else "")


def _stale_native(device: Any, root: Path, instances: _Inventory, owners: dict[int, set[int]]) -> bool:
    """只校验本次查询的安装目录，不影响其他版本和其他模拟器。"""
    ld = _native_ld(device, root)
    if ld is None:
        return False
    index, pid = ld.get("index"), ld.get("pid")
    if (type(index) is not int or not 0 <= index <= _MAX_INDEX
            or type(pid) is not int or pid <= 0 or ld.get("enable") is not True):
        return True
    port = 5555 + 2 * index
    if getattr(device, "address", None) != f"emulator-{port - 1}":
        return True
    if not instances:
        # list2 失败或无输出时，已有原生配置仍须由唯一监听进程独立印证。
        return owners.get(port) != {pid}
    current = instances.get(index)
    return current is None or current[0] != pid or (port in owners and owners[port] != {pid})


def _nat_processes(system: Path) -> dict[int, dict]:
    # Only query LDPlayer's VM and NAT executables, once per discovery.
    shell = system / "WindowsPowerShell/v1.0/powershell.exe"
    command = (
        "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
        "Get-CimInstance Win32_Process -Filter \"Name='Ld9BoxHeadless.exe' OR Name='VBoxNetNAT.exe'\" | "
        "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine,SessionId | ConvertTo-Json -Compress"
    )
    raw = _output(shell, "-NoProfile", "-NonInteractive", "-Command", command)
    try:
        rows = json.loads(raw)
        return {row["ProcessId"]: row for row in rows} if isinstance(rows, list) else {}
    except (ValueError, TypeError, KeyError):
        return {}


def _nat_matches(rows, index, vm_pid, nat_pid):
    vm, nat = rows.get(vm_pid), rows.get(nat_pid)
    if not vm or not nat or not vm.get("ParentProcessId") or vm.get("SessionId") is None:
        return False
    if vm["ParentProcessId"] != nat.get("ParentProcessId") or vm.get("SessionId") != nat.get("SessionId"):
        return False
    head = PureWindowsPath(vm.get("ExecutablePath") or "")
    relay = PureWindowsPath(nat.get("ExecutablePath") or "")
    if not head.is_absolute() or head.name.lower() != "ld9boxheadless.exe":
        return False
    if head.parent.name.lower() != "ldplayer9box" or relay != head.with_name("VBoxNetNAT.exe"):
        return False
    return bool(
        re.search(rf'(?:^|\s)--comment\s+"?leidian{index}"?(?=\s|$)', vm.get("CommandLine") or "")
        and re.search(rf'(?:^|\s)--network\s+"?LdNatNetwork{index}"?(?=\s|$)', nat.get("CommandLine") or "")
    )


def _resolve_nat_owners(system, instances, owners):
    rows = None
    resolved = owners.copy()
    for index, info in instances.items():
        port = 5555 + 2 * index
        listeners = owners.get(port, set())
        if info is None or len(listeners) != 1 or info[0] in listeners:
            continue
        if rows is None:
            rows = _nat_processes(system)
        if _nat_matches(rows, index, info[0], next(iter(listeners))):
            # Enhanced capture needs the VM PID, never the NAT process PID.
            resolved[port] = {info[0]}
    return resolved


def supplement(devices: list[Any]) -> list[Any]:
    """用 list2、端口所属进程和 ADB 在线状态交叉核对，不主动连接端口。"""
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return devices
    root = _install_dir()
    result = [_label_native(device, root) for device in devices]
    if root is None:
        return result
    instances = _instances(_output(root / "ldconsole.exe", "list2"))
    if not any(instances.values()):
        # 清单明确无可用实例时直接淘汰本安装的旧记录，不运行 netstat。
        if instances:
            return [device for device in result if _native_ld(device, root) is None]
        if not any(_native_ld(device, root) for device in result):
            return result

    from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot
    from maa.toolkit import AdbDevice

    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    owners = _listeners(_output(system / "netstat.exe", "-ano", "-p", "TCP"))
    owners = _resolve_nat_owners(system, instances, owners)
    result = [d for d in result if not _stale_native(d, root, instances, owners)]
    adb = root / "adb.exe"
    states = None
    for index, info in instances.items():
        if info is None:
            continue
        pid, title = info
        port = 5555 + index * 2
        serial = f"emulator-{port - 1}"
        if owners.get(port) != {pid}:
            continue
        # 保留已有的增强配置，普通 ADB 占位项则原地升级，避免同一设备出现两次。
        same = [d for d in result if getattr(d, "address", "") == serial]
        configs = [getattr(d, "config", None) or {} for d in same]
        if any(not isinstance(c, dict) or c.get("extras") for c in configs):
            continue
        if states is None:
            states = generic_adb.statuses(str(adb))
        if states.get(serial, ("", ""))[1] != "device":
            continue

        ld = {"enable": True, "index": index, "pid": pid, "path": str(root)}
        shots = Shot.RawWithGzip | Shot.Encode | Shot.EncodeToFileAndPull
        if (root / "ldopengl64.dll").is_file():
            shots |= Shot.EmulatorExtras
        inputs = Input.AdbShell | Input.MinitouchAndAdbKey | Input.Maatouch
        result = [d for d in result if getattr(d, "address", "") != serial]
        config = {"extras": {"ld": ld}, "ldplayer_version": 14}
        result.append(AdbDevice(_name(index, title), adb, serial, shots, inputs, config))
    return result
