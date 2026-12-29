"""One validated device selection for launch, capture and manual input."""
from __future__ import annotations

from dataclasses import dataclass
import os

from .generic_adb import local_address
from .ldplayer9 import TOUCH_MODES


REPORT_ENV = "STRONGHOLD_DEVICE_REPORT"


def _window_handle(target):
    handle = getattr(target, "hwnd", None)
    return getattr(handle, "value", handle)  # Maa may expose an integer or a ctypes pointer.


def connection_result(kind: str, target, controller) -> tuple:
    """Report the endpoint actually selected by run_live, including any fallback."""
    if controller is None:
        return kind, None, 3
    tag = os.environ.get(REPORT_ENV)
    if tag:
        endpoint = _window_handle(target) if kind == "win32" else getattr(target, "address", "")
        print(f"{tag}{kind} {endpoint}", flush=True)
    return kind, controller, 0


@dataclass(frozen=True)
class DeviceTarget:
    device: str
    adb_address: str
    ld_touch: str
    win32_input: str
    window: int = 0  # Only set from the running child, never from an HTTP request.

    @classmethod
    def parse(cls, payload: dict, defaults: dict | None = None) -> DeviceTarget:
        defaults = defaults or {}
        device = str(payload.get("device") or defaults.get("device") or "auto").strip()
        if device not in ("auto", "adb", "win32", "adb-generic", "adb-native", "ldplayer9"):
            raise ValueError("未知的设备通道，请重新选择。")
        # An explicit switch while idle must never inherit another channel's endpoint.
        values = {**defaults, **payload} if device == defaults.get("device") else payload
        address = local_address(str(values.get("adb_address") or ""))
        touch = str(values.get("ld_touch") or "auto").strip()
        win32 = str(values.get("win32_input") or "seize").strip().lower()
        if device == "ldplayer9":
            if not address.startswith("emulator-"):
                raise ValueError("请先扫描并选择雷电实例。")
            if touch not in TOUCH_MODES:
                raise ValueError("无效的雷电触控方式。")
        elif touch != "auto":
            raise ValueError("只有雷电通道支持指定雷电触控方式。")
        elif address and device not in ("adb-generic", "adb-native"):
            raise ValueError("指定模拟器实例时请选择「原生 ADB」「通用 ADB」或「雷电 9 / 14」。")
        if win32 not in ("seize", "anchored_touch", "window_pos"):
            raise ValueError("无效的 PC 官服 Win32 输入方式。")
        return cls(device, address, touch, win32 if device in ("auto", "win32") else "seize")

    def config(self) -> dict[str, str]:
        fields = {"device": self.device}
        if self.adb_address:
            fields["adb_address"] = self.adb_address
        if self.device == "ldplayer9":
            fields["ld_touch"] = self.ld_touch
        if self.device in ("auto", "win32"):
            fields["win32_input"] = self.win32_input
        return fields

    def bind(self, report: str) -> DeviceTarget:
        """Pin a new manual connection to a validated child endpoint."""
        channel, _, value = report.strip().partition(" ")
        if channel == "win32" and self.device in ("auto", "win32"):
            if value.isdecimal() and 0 < int(value) < 2**64:
                return DeviceTarget(channel, "", "auto", self.win32_input, int(value))
            raise ValueError("无效的游戏窗口")
        allowed = {
            "auto": {"adb", "adb-generic", "adb-native", "ldplayer9"},
            "adb": {"adb", "adb-generic", "adb-native", "ldplayer9"},
            "adb-generic": {"adb-generic", "adb-native"},
        }
        if channel not in allowed.get(self.device, {self.device}) or channel == "win32":
            raise ValueError("实机通道与启动设置不一致")
        address = local_address(value)
        if (not address or self.adb_address and self.adb_address != address
                or channel == "ldplayer9" and not address.startswith("emulator-")):
            raise ValueError("模拟器地址与启动设置不一致")
        return DeviceTarget(channel, address, self.ld_touch, "seize")

    def connection_args(self, windows, devices) -> tuple:
        if self.window:
            windows = [w for w in windows if _window_handle(w) == self.window]
            if len(windows) != 1:
                raise ValueError("原游戏窗口已关闭或无法确认")
            return "win32", windows, [], ""
        if self.device == "adb" and self.adb_address:
            # Keep MuMu's enhanced route. A new scan cannot select a different device.
            matches = []
            for device in devices:
                try:
                    if local_address(str(getattr(device, "address", ""))) == self.adb_address:
                        matches.append(device)
                except ValueError:
                    continue
            if len(matches) != 1:
                raise ValueError("原模拟器已离线或无法确认")
            return "adb", [], matches, ""
        return self.device, windows, devices, self.adb_address
