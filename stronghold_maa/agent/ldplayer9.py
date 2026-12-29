"""雷电 9 / 14 共用的截图与分段触控。只使用本次探测到的实例信息。"""
from __future__ import annotations

import os
import subprocess
from typing import Any


from . import generic_adb

TOUCH_MODES = ("auto", "minitouch", "maatouch")


def is_ldplayer(device: Any) -> bool:
    # 窗口名可以自定义，常用端口也可能被其他模拟器占用。
    config = getattr(device, "config", None)
    extras = config.get("extras") if isinstance(config, dict) else None
    return isinstance(extras, dict) and isinstance(extras.get("ld"), dict)


def version(device: Any) -> int:
    return 14 if device.config.get("ldplayer_version") == 14 else 9


def scan(devices: list[Any], requested: str = "") -> tuple[list[Any], str]:
    """只列出具备雷电实例信息且本机 ADB 在线的设备，不猜端口、不主动连接。"""
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return [], "测试环境已禁用实机探测。"
    address = generic_adb.local_address(requested)
    candidates = {}
    for device in devices:
        if not is_ldplayer(device):
            continue
        ld = device.config["extras"]["ld"]
        index, pid = ld.get("index"), ld.get("pid")
        if (ld.get("enable") is not True or not ld.get("path") or not device.adb_path
                or type(index) is not int or index < 0 or type(pid) is not int or pid <= 0):
            continue
        # 序列号由 ldconsole list2 的 index 确定。截图进程与触控实例必须一致。
        serial = device.address
        if serial != f"emulator-{5554 + 2 * index}" or (address and serial != address):
            continue
        if serial in candidates and candidates[serial].config != device.config:
            return [], f"雷电实例 {serial} 对应多个进程，请关闭冲突实例后重新扫描。"
        candidates[serial] = device
    if not candidates:
        if address:
            return [], f"未识别到指定雷电实例 {address}，请重新扫描并使用列表中的 emulator-序列号。"
        return [], "未识别到雷电 9 / 14，请启动模拟器并开启本地 ADB 调试，或改用「通用 ADB」。"

    online = []
    states = {}
    for serial, device in candidates.items():
        binary = str(device.adb_path)
        if binary not in states:
            states[binary] = generic_adb.statuses(binary)
        if states[binary].get(serial, ("", ""))[1] == "device":
            online.append(device)
    if not online:
        return [], "雷电实例未在线或未授权，请开启本地 ADB 调试并确认授权后重新扫描。"
    return online, ""


def _adb_frame(device: Any):
    """从触控所用的序列号取一帧做对照，原始图像只保留在内存中。"""
    import cv2
    import numpy as np

    try:
        result = subprocess.run(
            [str(device.adb_path), "-s", device.address, "exec-out", "screencap", "-p"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=5, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 0 and result.stdout:
            return cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, subprocess.TimeoutExpired, cv2.error):
        pass
    return None


def _frame_status(controller: Any, device: Any, native: bool) -> str:
    import cv2

    # 增强截图按 VBox PID，输入按 ADB 序列号。与其他品牌混开时序列号可能重叠。
    # 仅在连接时比较缩略图，容忍缩放、动效和短暂转场。两次明显不一致才拦截。
    for attempt in range(2):
        frame = generic_adb.read_frame(controller)
        if frame is None:
            return "mismatch" if attempt else "empty"
        if not native:
            return "ok"
        reference = _adb_frame(device)
        if reference is None or not reference.max():
            if attempt:
                return "mismatch"
            print(f"[雷电 {version(device)}] 无法取得 ADB 对照帧，请在画面自检中核对目标实例和方向。", flush=True)
            return "ok"
        shot = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
        adb = cv2.resize(reference, (32, 18), interpolation=cv2.INTER_AREA)
        delta = cv2.absdiff(shot, adb).mean()
        if delta > 12 and cv2.absdiff(shot, cv2.flip(adb, -1)).mean() < min(12, delta * 0.4):
            return "inverted"
        if delta < 45:
            return "ok"
    return "mismatch"


def connect(device: Any, touch: str = "auto"):
    """每次只启用一个输入方法，区分截图失败与触控初始化失败。自检不发送手势。"""
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return None
    from maa.controller import AdbController, MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot

    ld = device.config["extras"]["ld"]
    brand = f"雷电 {version(device)}"
    inputs = {
        "minitouch": ("Minitouch", Input.MinitouchAndAdbKey),
        "maatouch": ("MaaTouch", Input.Maatouch),
    }
    modes = [(name, method) for key, (name, method) in inputs.items()
             if (touch == "auto" or touch == key) and device.input_methods & method]
    shots = []
    if device.screencap_methods & Shot.EmulatorExtras:
        shots.append(("雷电增强截图", Shot.EmulatorExtras))
    shots.append(("ADB 无损截图", Shot.RawWithGzip | Shot.Encode | Shot.EncodeToFileAndPull))
    print(f"[{brand}] 实例 #{ld['index']} · {device.address}", flush=True)
    for shot_name, shot in shots:
        for input_name, method in modes:
            label = f"{shot_name} + {input_name}"
            try:
                controller = AdbController(
                    adb_path=device.adb_path, address=device.address,
                    screencap_methods=shot, input_methods=method,
                    config={**generic_adb.instance_config(), "extras": {"ld": ld}},
                )
                if not controller.post_connection().wait().succeeded:
                    print(f"[{brand}] {label} 初始化失败。", flush=True)
                    continue
                status = _frame_status(controller, device, shot == Shot.EmulatorExtras)
                if status == "ok":
                    print(f"[{brand}] 已连接 · {label}。分段触控将在实际拖拽时验证。", flush=True)
                    return controller
                if status == "mismatch":
                    print(f"[{brand}] 增强截图和 ADB 画面不一致，已停止连接。请检查实例冲突，画面稳定后重试。", flush=True)
                    return None
                reason = "与 ADB 画面方向相反" if status == "inverted" else "未取得有效画面"
                print(f"[{brand}] {shot_name}{reason}。", flush=True)
                # 连接已成功，保留已初始化的触控方法，只换截图方法。
                modes = [(input_name, method)]
                break
            except Exception as exc:
                print(f"[{brand}] {label} 连接异常（{type(exc).__name__}）。", flush=True)
    print(f"[{brand}] 未能建立分段触控和截图连接，请切换触控方式或改用「通用 ADB」。", flush=True)
    return None
