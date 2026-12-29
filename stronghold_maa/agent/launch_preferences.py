"""工作台开局偏好。只保存表单选择，任务、游戏状态和人工指令另行处理。"""
from __future__ import annotations

import json
from pathlib import Path
import re

from .generic_adb import local_address
from .runtime import control_lock, write_control

_CHOICES = {
    "mode": ("check", "dry", "single", "auto", "advisor"),
    "brainZone": ("solo", "coop"),
    "soloBrain": ("onnx", "astra", "nana", "mcp"),
    "decisionMode": ("model", "assisted"),
    "perceptionMode": ("ocr", "packet_fast"),
    "packetEngine": ("native", "node"),
    "packetLiveSource": ("live://auto", "live://etw", "live://npcap"),
    "device": ("auto", "adb", "adb-native", "ldplayer9", "adb-generic", "win32"),
    "ldTouch": ("auto", "minitouch", "maatouch"),
    "win32Input": ("seize", "anchored_touch", "window_pos"),
    "scale": ("0.9", "1.0"),
}
_SWITCHES = {"hotkeys", "resetMemory", "autoNext", "farmBadges", "manualLockStrategy", "allowModelHandoff", "directApi"}
_NAMES = {"economyWeight", "placementWeight", "lastModelId", "lastSoloModelId", "lastCoopModelId", "preferredManualStrategy", "mapId", "ruleFocus", "targetBond", "generalBond", "routeFallbackModel"}
_VALID_NAME = re.compile(r"[\w.\-·（）() ]{0,120}")


def _name(value):
    return isinstance(value, str) and _VALID_NAME.fullmatch(value) and ".." not in value


def _names(values):
    return list(dict.fromkeys(x for x in values[:96] if _name(x) and x))


def _model_id(value):
    return isinstance(value, str) and (
        _name(value) or bool(re.fullmatch(r"models/[\w-][\w.-]{0,100}\.onnx", value) and ".." not in value)
    )


def launch_choices(data) -> dict:
    if not isinstance(data, dict):
        return {}
    settings = {}
    for k, v in data.items():
        if k in _CHOICES and v in _CHOICES[k]:
            settings[k] = v
        elif k in _SWITCHES and isinstance(v, bool):
            settings[k] = v
        elif k in ("lastModelId", "lastSoloModelId", "lastCoopModelId") and _model_id(v):
            settings[k] = v
        elif k in _NAMES and _name(v):
            settings[k] = v
        elif k == "modelPriority" and isinstance(v, list):
            from .model_registry import UNIVERSAL_ALPHAARK_IDS
            settings[k] = [m if m in UNIVERSAL_ALPHAARK_IDS else "" for m in v[:3]]
        elif k == "avoid" and isinstance(v, list):
            settings[k] = _names(v)
        elif k == "coopCustomFallbacks" and isinstance(v, dict):
            settings[k] = {bucket: _names(ids) for bucket, ids in list(v.items())[:16]
                           if _model_id(bucket) and bucket and isinstance(ids, list)}
        elif k in ("adbAddress", "ldAddress") and isinstance(v, str):
            # 与启动、接管使用同一套本机地址规则，保留用户输入的端口简写。
            try:
                address = local_address(v)
            except ValueError:
                continue
            settings[k] = address if address.startswith("emulator-") else v.strip()
    return settings


def load_launch_choices(path: Path) -> dict:
    try:
        if path.stat().st_size > 196608:
            return {}
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        return launch_choices(doc.get("settings")) if isinstance(doc, dict) and doc.get("version") == 1 else {}
    except (ValueError, OSError, RecursionError):
        return {}


def save_launch_choices(path: Path, patch) -> dict:
    changes = launch_choices(patch)
    if not changes:
        raise ValueError("没有可保存的工作台选项")
    with control_lock(path):
        prefs = load_launch_choices(path)
        prefs.update(changes)
        if "lastModelId" in changes:
            prefs.pop("lastSoloModelId", None)
            prefs.pop("lastCoopModelId", None)
        if prefs.get("farmBadges"):
            prefs["autoNext"] = True
        doc = {"version": 1, "settings": prefs}
        if len(json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")) > 180000:
            raise ValueError("工作台设置过长")
        write_control(path, doc)
        return prefs
