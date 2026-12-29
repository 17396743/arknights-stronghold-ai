
"""用 MuMu NX 的在线实例记录补齐 Toolkit 漏掉的设备，不按枚举顺序配对。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from . import generic_adb


@dataclass(frozen=True)
class _Instance:
    index: int
    pid: int
    address: str


def _install_dir() -> Path | None:
    if os.name != "nt":
        return None
    import winreg

    # 可能在管理员进程中运行。只使用本机安装记录下的固定组件。
    subkey = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MuMuPlayer"
    for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, subkey, 0, winreg.KEY_QUERY_VALUE | view) as key:
                value, kind = winreg.QueryValueEx(key, "InstallLocation")
            if kind != winreg.REG_SZ or not isinstance(value, str):
                continue
            root = Path(value.strip().strip('"'))
            if not root.is_absolute() or len(root.drive) != 2:
                continue
            if all((root / "nx_main" / f).is_file() for f in ("MuMuManager.exe", "adb.exe", "nrd_renderer_ipc.dll")):
                return root
        except (OSError, ValueError):
            continue
    return None


def _instances(output: str) -> list[_Instance]:
    try:
        data = json.loads(output)
    except (ValueError, RecursionError):
        return []
    if not isinstance(data, (list, dict)):
        return []
    result = []
    for row in data.values() if isinstance(data, dict) else data:
        if (not isinstance(row, dict) or row.get("is_process_started") is not True
                or row.get("is_android_started") is not True
                or row.get("error_code", 0) not in (0, "0") or row.get("launch_err_code", 0) not in (0, "0")
                or row.get("adb_host_ip") not in ("127.0.0.1", "localhost")):
            continue
        fields = [str(row.get(k, "")) for k in ("index", "pid", "adb_port")]
        if not all(0 < len(s) <= 10 and s.isascii() and s.isdigit() for s in fields):
            continue
        index, pid, port = map(int, fields)
        if index > 65535 or not 0 < pid <= 0xFFFFFFFF or not 0 < port <= 65535:
            continue
        result.append(_Instance(index, pid, f"127.0.0.1:{port}"))
    indexes = Counter(i.index for i in result)
    pids = Counter(i.pid for i in result)
    ports = Counter(i.address for i in result)
    return [i for i in result if indexes[i.index] == pids[i.pid] == ports[i.address] == 1]


def _address(device: Any) -> str:
    try:
        return generic_adb.local_address(str(getattr(device, "address", "") or ""))
    except ValueError:
        return ""


def _has_binding(device: Any) -> bool:
    config = getattr(device, "config", None) or {}
    return not isinstance(config, dict) or bool(config.get("extras"))


def _running_count() -> int:
    from .packet_capture import _list_running_process_names

    return sum(n.lower() == "mumunxdevice.exe" for n in _list_running_process_names())


def supplement(devices: list[Any]) -> list[Any]:
    """只查询本机正在运行的实例和已在线的 ADB，不启动模拟器，不主动 connect。"""
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return devices
    root = _install_dir()
    if root is None:
        return devices
    active = _running_count()
    if not active:
        return devices
    known = set()
    for d in devices:
        config = getattr(d, "config", None)
        extras = config.get("extras") if isinstance(config, dict) else None
        mumu = extras.get("mumu") if isinstance(extras, dict) else None
        if isinstance(mumu, dict) and mumu.get("enable") and mumu.get("index") is not None:
            known.add(str(mumu["index"]))
    if len(known) >= active:
        return devices

    folder = root / "nx_main"
    instances = _instances(generic_adb.inventory_output(folder / "MuMuManager.exe", "info", "--vmindex", "all"))
    if not instances:
        return devices
    adb = folder / "adb.exe"
    online = {key: serial for key, (serial, status) in generic_adb.statuses(str(adb)).items()
              if status == "device" and key}
    if not online:
        return devices
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    owners = generic_adb.local_listener_pids(
        generic_adb.inventory_output(system / "netstat.exe", "-ano", "-p", "TCP")
    )
    from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot
    from maa.toolkit import AdbDevice

    result = list(devices)
    for vm in instances:
        if str(vm.index) in known:
            continue
        port = int(vm.address.split(":")[1])
        if owners.get(port) != {vm.pid}:
            continue
        # emulator-N 的 ADB 服务端口是 N+1。只有同一个实例独占两个端口才认可别名。
        aliases = {addr for addr in online if addr.startswith("emulator-")
                   and owners.get(int(addr.split("-")[1]) + 1) == {vm.pid}}
        if vm.address in online:
            address = vm.address
        elif len(aliases) == 1:
            address = next(iter(aliases))
        else:
            continue
        matching = [i for i, device in enumerate(result) if _address(device) in aliases | {vm.address}]
        if len(matching) > 1 or (matching and _has_binding(result[matching[0]])):
            continue
        config = {"extras": {"mumu": {"enable": True, "index": vm.index, "path": str(root)}}}
        target = AdbDevice(f"MuMu NX #{vm.index}", adb, online[address],
                           Shot.EmulatorExtras, Input.EmulatorExtras, config)
        if matching:
            result[matching[0]] = target
        else:
            result.append(target)
    return result
