"""本机安卓模拟器的标准 ADB 通道，独立于厂商的截图和输入插件。"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AdbTarget:
    name: str
    adb_path: str
    address: str


def local_address(value: str) -> str:
    """仅接受本机模拟器序列号、回环地址或端口。空值表示自动选唯一实例。"""
    value = value.strip().lower()
    if not value:
        return ""
    match = re.fullmatch(r"(emulator-|127\.0\.0\.1:|localhost:)?([0-9]{1,5})", value)
    if not match or not 1 <= int(match[2]) <= 65535:
        raise ValueError("请填写本机 ADB 端口、127.0.0.1:端口或 emulator-编号。")
    prefix = "emulator-" if match[1] == "emulator-" else "127.0.0.1:"
    return f"{prefix}{int(match[2])}"


def inventory_output(exe: Path, *args: str) -> str:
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


def local_listener_pids(netstat: str) -> dict[int, set[int]]:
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


def _running_windows_adb() -> str:
    """有些模拟器只启动自带的 adb.exe，没有将它加入 PATH。"""
    if os.name != "nt" or os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return ""
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command",
             "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
             "Get-Process -Name adb -ErrorAction SilentlyContinue | "
             "Where-Object { $_.SessionId -eq [Diagnostics.Process]::GetCurrentProcess().SessionId } | "
             "Select-Object -ExpandProperty Path -First 1"],
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
            timeout=4, check=False, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        path = Path(result.stdout.strip())
        if path.is_absolute() and path.name.lower() == "adb.exe" and path.is_file():
            return str(path)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def _adb_binary(devices: list[Any]) -> str:
    # 只从本机配置、框架和 SDK 解析可执行文件。网页不能传入命令或可执行路径。
    override = os.environ.get("STRONGHOLD_ADB_PATH", "").strip().strip('"')
    if override:
        return override if Path(override).is_file() else ""
    for device in devices:
        path = getattr(device, "adb_path", None)
        if path and Path(path).is_file():
            return str(path)
    for key in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(key):
            path = Path(os.environ[key]) / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")
            if path.is_file():
                return str(path)
    return shutil.which("adb") or _running_windows_adb()


def _adb_command(binary: str, *args: str) -> str:
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return ""
    try:
        result = subprocess.run(
            [binary, *args], stdin=subprocess.DEVNULL, capture_output=True,
            encoding="utf-8", errors="replace", timeout=6, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def statuses(binary: str) -> dict[str, tuple[str, str]]:
    found = {}
    for line in _adb_command(binary, "devices").splitlines():
        fields = line.split()
        if len(fields) < 2 or not fields[0].startswith(("emulator-", "127.0.0.1:", "localhost:")):
            continue
        try:
            found[local_address(fields[0])] = (fields[0], fields[1])
        except ValueError:
            continue
    return found


def scan(devices: list[Any], requested: str = "") -> tuple[list[AdbTarget], str]:
    """合并 Maa 识别到的模拟器与 adb devices。仅在用户指定本机端口时主动连接。"""
    address = local_address(requested)
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return [], "测试环境已禁用实机探测。"
    binary = _adb_binary(devices)
    if not binary:
        return [], "未找到 ADB，请将 STRONGHOLD_ADB_PATH 设为模拟器自带的 adb.exe 完整路径。"
    # 框架可能返回未启动的历史实例。名称可复用，在线状态必须以本次 ADB 查询为准。
    names = {}
    for device in devices:
        raw = str(getattr(device, "address", "") or "")
        if ":" not in raw and not raw.startswith("emulator-"):
            continue
        try:
            key = local_address(raw)
        except ValueError:
            continue
        names[key] = getattr(device, "name", "")

    states = statuses(binary)
    if address.startswith("127.0.0.1:") and states.get(address, ("", ""))[1] not in ("device", "unauthorized"):
        _adb_command(binary, "connect", address)
        states = statuses(binary)
    candidates = {
        key: AdbTarget(names.get(key) or "安卓模拟器", binary, serial)
        for key, (serial, state) in states.items() if state == "device"
    }
    if address:
        if address in candidates:
            return [candidates[address]], ""
        if address in states and states[address][1] == "unauthorized":
            return [], "指定实例未授权，请在模拟器内允许本机 ADB 调试。"
        return [], "指定实例未在线，请检查模拟器 ADB 开关和本机端口。"
    if not candidates:
        if any(state == "unauthorized" for _, state in states.values()):
            return [], "模拟器未授权，请在模拟器内允许本机 ADB 调试。"
        return [], "未发现在线模拟器，请开启本地 ADB 调试后重新扫描，或填写该实例的 ADB 端口。"
    return list(candidates.values()), ""


def read_frame(controller: Any):
    """只检查本次截图，避免失败时误用旧帧。短暂黑屏允许重抓。"""
    for attempt in range(3):
        if attempt:
            time.sleep(0.25)
        try:
            job = controller.post_screencap().wait()
            if job.succeeded:
                image = job.get()
                if image is not None and image.size and image.max() > 0:
                    return image
        except Exception:
            continue
    return None


def has_frame(controller: Any) -> bool:
    return read_frame(controller) is not None


def instance_config() -> dict[str, Any]:
    """重连只检查选中实例，避免 Maa 默认重启整台机器的 ADB 服务。"""
    return {"command": {"KillServer": ["{ADB}", "-s", "{ADB_SERIAL}", "get-state"]}}


def connect(device: AdbTarget, *, native_only: bool = False):
    """使用标准无损截图和触控，失败时在同一实例上尝试兼容模式。"""
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return None
    from maa.controller import AdbController, MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot

    label = "原生 ADB" if native_only else "通用 ADB"
    inputs = Input.AdbShell if native_only else Input.Maatouch | Input.MinitouchAndAdbKey | Input.AdbShell
    profiles = (
        (Shot.RawWithGzip | Shot.Encode | Shot.EncodeToFileAndPull, inputs),
        (Shot.Encode, Input.AdbShell),
    )
    for index, (shots, method) in enumerate(profiles):
        if index:
            print(f"[{label}] 正在对同一实例重试 PNG 截图和 ADB Shell 输入…", flush=True)
        try:
            controller = AdbController(
                adb_path=device.adb_path, address=device.address,
                screencap_methods=shots, input_methods=method,
                config=instance_config(),
            )
            if not controller.post_connection().wait().succeeded:
                print(f"[{label}] 连接失败，请确认模拟器已开启本地 ADB 调试。", flush=True)
                continue
            if has_frame(controller):
                detail = "原生截图 + ADB Shell 触控" if method == Input.AdbShell else "已取得画面"
                print(f"[{label}] 已连接 {device.address}，{detail}。", flush=True)
                return controller
            print(f"[{label}] 已连接，但未取得有效画面，请检查模拟器是否处于黑屏或休眠状态。", flush=True)
        except Exception as exc:
            print(f"[{label}] 建立连接或获取截图失败（{type(exc).__name__}）。", flush=True)
    return None
