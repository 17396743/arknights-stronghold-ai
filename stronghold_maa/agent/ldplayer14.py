"""补齐 MaaToolkit 尚未识别的雷电 14 实例。只读取本机已在线的设备。"""
from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

from . import generic_adb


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


def _output(exe: Path, *args: str) -> str:
    try:
        proc = subprocess.run(
            [str(exe), *args], cwd=exe.parent, stdin=subprocess.DEVNULL, capture_output=True,
            timeout=4, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if proc.returncode:
        return ""
    try:
        return proc.stdout.decode("utf-8-sig")
    except UnicodeDecodeError:
        return proc.stdout.decode("gb18030", "replace")


def _instances(list2: str) -> dict[int, tuple[int, str]]:
    """list2 尾部依次为两个窗口句柄、启动标记、前端 PID、虚拟机 PID、宽、高、DPI。"""
    result = {}
    conflicts = set()
    for row in list2.splitlines():
        try:
            raw_index, rest = row.split(",", 1)
            title, _, _, started, _, raw_pid, _, _, _ = rest.rsplit(",", 8)
            index, pid = int(raw_index), int(raw_pid)
        except ValueError:
            continue
        if started.strip() != "1" or pid <= 0 or not 0 <= index <= (65535 - 5555) // 2:
            continue
        if index in result and result[index][0] != pid:
            conflicts.add(index)
        result[index] = (pid, title.strip())
    return {i: info for i, info in result.items() if i not in conflicts}


def _listeners(netstat: str) -> dict[int, set[int]]:
    """只接受监听中的本机 TCP 端口。已建立的 ADB 连接和远端端口都不能证明归属。"""
    owners: dict[int, set[int]] = {}
    for line in netstat.splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] != "TCP" or fields[3] != "LISTENING":
            continue
        host, _, port = fields[1].rpartition(":")
        if host in ("127.0.0.1", "0.0.0.0") and port.isdecimal() and fields[4].isdecimal():
            owners.setdefault(int(port), set()).add(int(fields[4]))
    return owners


def _label_native(device: Any, root: Path | None) -> Any:
    """管理员运行时 Toolkit 已有完整增强配置，只补版本与可读标签，保留原有能力。"""
    from maa.toolkit import AdbDevice

    if not isinstance(device, AdbDevice) or not isinstance(device.config, dict):
        return device
    extras = device.config.get("extras")
    ld = extras.get("ld") if isinstance(extras, dict) else None
    if not isinstance(ld, dict) or not ld.get("path") or device.config.get("ldplayer_version") == 14:
        return device
    path = PureWindowsPath(str(ld["path"]))
    if path.name.lower() != "ldplayer14" and (root is None or path != PureWindowsPath(root)):
        return device
    title = (device.name or "").removesuffix("-LDPlayer")
    name = _name(ld.get("index"), title)
    return replace(device, name=name, config={**device.config, "ldplayer_version": 14})


def _name(index: int, title: str) -> str:
    return f"雷电 14 #{index}" + (f" · {title}" if title else "")


def supplement(devices: list[Any]) -> list[Any]:
    """用 list2、端口所属进程和 ADB 在线状态交叉核对，不主动连接端口。"""
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return devices
    root = _install_dir()
    result = [_label_native(device, root) for device in devices]
    if root is None:
        return result
    instances = _instances(_output(root / "ldconsole.exe", "list2"))
    if not instances:
        return result

    from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot
    from maa.toolkit import AdbDevice

    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    owners = _listeners(_output(system / "netstat.exe", "-ano", "-p", "TCP"))
    adb = root / "adb.exe"
    states = None
    for index, (pid, title) in instances.items():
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
