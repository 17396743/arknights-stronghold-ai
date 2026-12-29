"""Discover devices for the desktop and task process without starting inference."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import ldplayer14, mumu_nx
from .debug_cache import cleanup_debug_cache
from .runtime import debug_dir

_ROOT = Path(__file__).resolve().parents[1]
_TOOLKIT_INITED = False


def discover_targets(*, init_toolkit: bool = True) -> tuple[list[Any], list[Any]]:
    global _TOOLKIT_INITED
    # find_adb_devices 会启动 MuMuManager 等外部 Qt 程序，它们不支持测试用的 offscreen 平台。
    if os.environ.get("STRONGHOLD_TEST_NO_DEVICES") == "1":
        return [], []
    from maa.toolkit import Toolkit

    if init_toolkit and not _TOOLKIT_INITED:
        Toolkit.init_option(str(debug_dir(_ROOT).parent))
        _TOOLKIT_INITED = True
        # Toolkit.init_option 刚把旧 maafw.log 轮转为 maafw.bak.*.log，立刻清理超限历史轮转日志防止堆积上百 MB
        cleanup_debug_cache(debug_dir(_ROOT))
    windows = []
    try:
        all_wins = Toolkit.find_desktop_windows()
        _non_game_classes = ("Chrome_WidgetWin", "MozillaWindowClass", "CabinetWClass", "Notepad", "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS")
        for w in all_wins:
            title = getattr(w, "window_name", "") or ""
            cls = getattr(w, "class_name", "") or ""
            # 仅匹配真正的 PC 官服《明日方舟》Unity 窗口，绝不把 MuMu/雷电外层壳或浏览器标签页误当游戏抓屏！
            if any(emu in title for emu in ("MuMu", "雷电", "LDPlayer", "BlueStacks", "夜神")):
                continue
            if any(ng in cls for ng in _non_game_classes):
                continue
            is_unity = "UnityWndClass" in cls
            is_ark_title = ("明日方舟" in title) or ("Arknights" in title)
            if is_unity and is_ark_title:
                windows.insert(0, w)
    except Exception:
        pass

    adb_devices = []
    try:
        adb_devices = list(Toolkit.find_adb_devices() or [])
    except Exception:
        pass
    return windows, mumu_nx.supplement(ldplayer14.supplement(adb_devices))
