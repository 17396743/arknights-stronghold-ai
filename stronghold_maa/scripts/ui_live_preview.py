# -*- coding: utf-8 -*-
"""
StrongholdMAA 前端实时热刷新预览服务器（零入侵，不影响生产 web_ui.py 与打包锚点）。

功能：
  1. 直接读取 stronghold_maa/ui/ 下的最新 HTML/CSS/JS/PNG/SVG（强制 no-store，零缓存）；
  2. 每 600ms 自动检测 ui/ 与 ui/assets/ 文件改动：
     - 仅改 CSS 时原地热替换样式表（保留当前页签与滚动位置）；
     - 改 HTML/JS 或替换能天使头像 PNG/SVG 时自动无缓存刷新页面；
  3. 仅在预览页面右下角注入轻量「模拟局势切换条」，支持一键预览：
     待机 / 火力全开 / 防空预警 / 胜券在握 / 抓包加密降级，以及悬浮窗 HUD 实景预览；
  4. 默认监听 127.0.0.1:8789，与生产控制台（8765 / 60974）完全隔离。
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
MAA_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = MAA_ROOT.parent
UI_DIR = MAA_ROOT / "ui"
ASSETS_DIR = UI_DIR / "assets"

for _p in (str(MAA_ROOT), str(WORKSPACE_ROOT / "stronghold_rl_ai")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("STRONGHOLD_TEST_NO_DEVICES", "1")
import web_ui  # noqa: E402


def _make_demo_board() -> dict[str, Any]:
    """构造带 7×4 场上干员与出怪路线的展示级沙盘数据。"""
    cells = [
        {"col": 2, "row": 1, "name": "塞雷娅", "star": 2, "tier": 4, "is_ranged": False, "facing": "right", "equip": "重装护盾"},
        {"col": 3, "row": 1, "name": "玛恩纳", "star": 2, "tier": 5, "is_ranged": False, "facing": "right", "equip": "金酒之杯"},
        {"col": 4, "row": 1, "name": "能天使", "star": 2, "tier": 5, "is_ranged": True, "facing": "left", "equip": "突击协议"},
        {"col": 3, "row": 2, "name": "伊内丝", "star": 1, "tier": 4, "is_ranged": False, "facing": "right", "equip": ""},
        {"col": 5, "row": 2, "name": "澄闪", "star": 2, "tier": 5, "is_ranged": True, "facing": "left", "equip": "源石法杖"},
    ]
    return {
        "map_id": "m01",
        "map_locked": True,
        "shop_expanded": True,
        "cells": cells,
        "routes": [
            {"id": "upper", "lane": "upper", "cells": [[6, 0], [5, 0], [4, 0], [3, 1], [2, 1], [1, 1], [0, 1]], "threat": "high"},
            {"id": "lower", "lane": "lower", "cells": [[6, 3], [5, 3], [4, 2], [3, 2], [2, 2], [1, 2], [0, 2]], "threat": "medium"},
        ],
    }


SCENARIOS: dict[str, dict[str, Any]] = {
    "idle": {
        "label": "待机空态",
        "status": "idle",
        "metrics": {"round": "-", "money": "-", "level": "-", "steps": 0, "last_action": "等待任务启动"},
        "overlay_state": {
            "empty": True,
            "map_id": "m01",
            "map_locked": False,
            "shop_expanded": True,
            "routes": [],
            "board_cells": [],
            "exusiai_mood": "idle",
            "perception_mode": "ocr",
            "packet_status": {"state": "idle", "packets_seen": 0, "plaintext_events": 0, "fallback_recommended": False},
            "battle_prediction": None,
            "hand_advice": None,
        },
        "ai_memory": None,
    },
    "battle": {
        "label": "火力全开",
        "status": "running",
        "metrics": {"round": "9", "money": "14", "level": "5", "steps": 6, "last_action": "旁路同步 · R9 休整推演中"},
        "overlay_state": {
            "empty": False,
            "round": 9,
            "map_id": "m01",
            "map_locked": True,
            "shop_expanded": True,
            "routes": _make_demo_board()["routes"],
            "board_cells": _make_demo_board()["cells"],
            "exusiai_mood": "battle",
            "perception_mode": "packet_fast",
            "packet_status": {
                "state": "active_plaintext",
                "source_kind": "local_bridge",
                "packets_seen": 48,
                "plaintext_events": 48,
                "encrypted_packets": 0,
                "last_error": "",
                "fallback_recommended": False,
            },
            "battle_prediction": {
                "round_num": 9,
                "win_prob": 0.72,
                "expected_hp_loss": 2.4,
                "projected_hp_after": 17.6,
                "projected_clear_prob": 0.68,
                "combat_power_score": 76.0,
                "sim_basis": "exact_wave",
                "key_threats": [
                    {"code": "air_wave", "severity": "medium", "message": "上路无人机群逼近，建议补强高台速射", "lane": "upper"},
                ],
                "wave_outcomes": [],
            },
            "hand_advice": {
                "round_num": 9,
                "engine_name": "AlphaArk · 抓包实时",
                "advices": [
                    {
                        "rank": 1,
                        "kind": "deploy",
                        "title": "部署 能天使 -> (4,1) 朝左",
                        "confidence": 0.89,
                        "score_delta": 1.64,
                        "reason": "优先拦截上路无人机并覆盖中路交火点",
                        "win_prob_delta": 0.16,
                        "board_arrow": {"from_kind": "bench", "from_slot": 0, "from_cell": None, "to_cell": [4, 1], "facing": "left"},
                    },
                    {
                        "rank": 2,
                        "kind": "buy",
                        "title": "买入 #2 维什戴尔 (5金)",
                        "confidence": 0.68,
                        "score_delta": 0.78,
                        "reason": "拉高群体溅射清杂能力，缓解下路堆怪",
                        "win_prob_delta": 0.09,
                        "board_arrow": {"from_kind": "shop", "from_slot": 1, "from_cell": None, "to_cell": [4, 2], "facing": "left"},
                    },
                    {
                        "rank": 3,
                        "kind": "upgrade",
                        "title": "升级调度等级至 6 本",
                        "confidence": 0.44,
                        "score_delta": 0.25,
                        "reason": "提前解锁高阶干员池，保持后半程上限",
                        "win_prob_delta": 0.03,
                        "board_arrow": None,
                    },
                ],
                "recommended_placements": [],
            },
        },
        "ai_memory": {
            "round": 9,
            "perception_mode": "packet_fast",
            "exusiai_mood": "battle",
            "ocr": {"round": 9, "money": 14, "level": 5, "hp": 20, "is_rest_phase": True},
            "board": _make_demo_board(),
            "shop": [
                {"slot": 0, "name": "能天使", "cost": 4, "owned": True},
                {"slot": 1, "name": "维什戴尔", "cost": 5, "owned": False},
                {"slot": 2, "name": "提丰", "cost": 4, "owned": False},
            ],
            "bench": [
                {"slot": 0, "name": "能天使", "star": 1},
                {"slot": 1, "name": "伊内丝", "star": 1},
            ],
        },
    },
    "alert": {
        "label": "防空预警",
        "status": "running",
        "metrics": {"round": "13", "money": "8", "level": "6", "steps": 9, "last_action": "高危预警 · 上路防空缺口"},
        "overlay_state": {
            "empty": False,
            "round": 13,
            "map_id": "m01",
            "map_locked": True,
            "shop_expanded": True,
            "routes": _make_demo_board()["routes"],
            "board_cells": _make_demo_board()["cells"],
            "exusiai_mood": "alert",
            "perception_mode": "packet_fast",
            "packet_status": {
                "state": "active_plaintext",
                "source_kind": "local_bridge",
                "packets_seen": 91,
                "plaintext_events": 91,
                "encrypted_packets": 0,
                "last_error": "",
                "fallback_recommended": False,
            },
            "battle_prediction": {
                "round_num": 13,
                "win_prob": 0.34,
                "expected_hp_loss": 8.5,
                "projected_hp_after": 3.5,
                "projected_clear_prob": 0.29,
                "combat_power_score": 54.0,
                "sim_basis": "exact_wave",
                "key_threats": [
                    {"code": "boss_pressure", "severity": "high", "message": "Boss 与高防飞行单位同步压境，预计漏怪破血！", "lane": "upper"},
                    {"code": "lower_leak", "severity": "medium", "message": "下路阻挡位不足，建议补重装或移防", "lane": "lower"},
                ],
                "wave_outcomes": [],
            },
            "hand_advice": {
                "round_num": 13,
                "engine_name": "AlphaArk · 紧急救援",
                "advices": [
                    {
                        "rank": 1,
                        "kind": "reposition",
                        "title": "移防 玛恩纳 (3,1) -> (2,2) 朝右",
                        "confidence": 0.94,
                        "score_delta": 2.35,
                        "reason": "双路拦截 Boss 与下路先锋，直接止损 5 血",
                        "win_prob_delta": 0.28,
                        "board_arrow": {"from_kind": "board", "from_slot": 0, "from_cell": [3, 1], "to_cell": [2, 2], "facing": "right"},
                    },
                    {
                        "rank": 2,
                        "kind": "equip",
                        "title": "给 能天使 装配 突击协议",
                        "confidence": 0.79,
                        "score_delta": 1.12,
                        "reason": "迅速击破空中护盾防止漏飞怪",
                        "win_prob_delta": 0.15,
                        "board_arrow": {"from_kind": "equip", "from_slot": 0, "from_cell": None, "to_cell": [4, 1], "facing": "left"},
                    },
                    {
                        "rank": 3,
                        "kind": "refresh",
                        "title": "刷新商店寻找高台对空火力",
                        "confidence": 0.52,
                        "score_delta": 0.41,
                        "reason": "剩余 8 金可搏关键三连或防空六星",
                        "win_prob_delta": 0.07,
                        "board_arrow": None,
                    },
                ],
                "recommended_placements": [],
            },
        },
        "ai_memory": {
            "round": 13,
            "perception_mode": "packet_fast",
            "exusiai_mood": "alert",
            "ocr": {"round": 13, "money": 8, "level": 6, "hp": 12, "is_rest_phase": True},
            "board": _make_demo_board(),
            "shop": [],
            "bench": [],
        },
    },
    "victory": {
        "label": "胜券在握",
        "status": "running",
        "metrics": {"round": "14", "money": "22", "level": "6", "steps": 4, "last_action": "阵型大成 · 稳保满血"},
        "overlay_state": {
            "empty": False,
            "round": 14,
            "map_id": "m01",
            "map_locked": True,
            "shop_expanded": True,
            "routes": _make_demo_board()["routes"],
            "board_cells": _make_demo_board()["cells"],
            "exusiai_mood": "victory",
            "perception_mode": "packet_fast",
            "packet_status": {
                "state": "active_plaintext",
                "source_kind": "local_bridge",
                "packets_seen": 136,
                "plaintext_events": 136,
                "encrypted_packets": 0,
                "last_error": "",
                "fallback_recommended": False,
            },
            "battle_prediction": {
                "round_num": 14,
                "win_prob": 0.96,
                "expected_hp_loss": 0.0,
                "projected_hp_after": 22.0,
                "projected_clear_prob": 0.94,
                "combat_power_score": 95.0,
                "sim_basis": "exact_wave",
                "key_threats": [],
                "wave_outcomes": [],
            },
            "hand_advice": {
                "round_num": 14,
                "engine_name": "AlphaArk · 终盘收官",
                "advices": [
                    {
                        "rank": 1,
                        "kind": "end",
                        "title": "阵型已满编，直接进入战斗",
                        "confidence": 0.96,
                        "score_delta": 0.95,
                        "reason": "预计零扣血通关本波，留足资金准备 R15 决战",
                        "win_prob_delta": 0.0,
                        "board_arrow": None,
                    },
                    {
                        "rank": 2,
                        "kind": "buy",
                        "title": "买入 塞雷娅 凑三连精锐",
                        "confidence": 0.71,
                        "score_delta": 0.52,
                        "reason": "进一步拉高前排奶盾硬度",
                        "win_prob_delta": 0.02,
                        "board_arrow": {"from_kind": "shop", "from_slot": 0, "from_cell": None, "to_cell": [2, 1], "facing": "right"},
                    },
                    {
                        "rank": 3,
                        "kind": "freeze",
                        "title": "冻结商店备战终局",
                        "confidence": 0.35,
                        "score_delta": 0.11,
                        "reason": "保留关键六星下回合补全",
                        "win_prob_delta": 0.01,
                        "board_arrow": None,
                    },
                ],
                "recommended_placements": [],
            },
        },
        "ai_memory": {
            "round": 14,
            "perception_mode": "packet_fast",
            "exusiai_mood": "victory",
            "ocr": {"round": 14, "money": 22, "level": 6, "hp": 22, "is_rest_phase": True},
            "board": _make_demo_board(),
            "shop": [],
            "bench": [],
        },
    },
    "tls_fallback": {
        "label": "TLS降级演示",
        "status": "running",
        "metrics": {"round": "3", "money": "10", "level": "3", "steps": 1, "last_action": "检测到加密流 · 建议切回 OCR"},
        "overlay_state": {
            "empty": False,
            "round": 3,
            "map_id": "m01",
            "map_locked": False,
            "shop_expanded": True,
            "routes": [],
            "board_cells": [],
            "exusiai_mood": "alert",
            "perception_mode": "packet_fast",
            "packet_status": {
                "state": "encrypted_tls_unreadable",
                "source_kind": "passive_sniffer",
                "packets_seen": 19,
                "plaintext_events": 0,
                "encrypted_packets": 19,
                "last_error": "检测到 TLS 1.3 加密握手，纯被动监听不可解密",
                "fallback_recommended": True,
            },
            "battle_prediction": None,
            "hand_advice": None,
        },
        "ai_memory": None,
    },
}


LIVE_RELOAD_SNIPPET = r"""
<style id="__livePreviewBarCss">
#__livePreviewDock {
  position: fixed;
  right: 14px;
  bottom: 14px;
  z-index: 99999;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 10px;
  border-radius: 999px;
  background: rgba(16, 18, 27, 0.94);
  border: 1px solid rgba(255, 184, 77, 0.55);
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.55);
  font-family: "Microsoft YaHei UI", system-ui, sans-serif;
  font-size: 11.5px;
  color: #f3f5fb;
  backdrop-filter: blur(8px);
}
#__livePreviewDock .lp-dot {
  width: 8px; height: 8px; border-radius: 50%; background: #38d9a9;
  box-shadow: 0 0 8px #38d9a9;
}
#__livePreviewDock button {
  padding: 3px 8px;
  border-radius: 999px;
  border: 1px solid #39405a;
  background: #1d202d;
  color: #ccd3e4;
  font-size: 11px;
  cursor: pointer;
}
#__livePreviewDock button.active {
  background: rgba(255, 77, 79, 0.24);
  border-color: #ff4d4f;
  color: #fff;
  font-weight: 700;
}
#__livePreviewDock button:hover {
  border-color: #ffb84d;
  color: #fff;
}
#__overlayPreviewModal {
  position: fixed;
  right: 16px;
  bottom: 60px;
  z-index: 99998;
  padding: 10px;
  border-radius: 12px;
  background: rgba(13, 14, 19, 0.96);
  border: 1px solid rgba(255, 184, 77, 0.5);
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.65);
  display: none;
  flex-direction: column;
  gap: 6px;
}
#__overlayPreviewModal.open { display: flex; }
#__overlayPreviewModal img {
  width: 340px;
  border-radius: 8px;
  border: 1px solid #2d3244;
  display: block;
}
</style>
<div id="__overlayPreviewModal">
  <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;color:#ffb84d;font-weight:700;">
    <span>棋盘透明悬浮窗 HUD 实时渲染预览</span>
    <button type="button" onclick="document.getElementById('__overlayPreviewModal').classList.remove('open')" style="background:#262a3b;color:#fff;border:0;border-radius:6px;padding:2px 7px;cursor:pointer;">关闭</button>
  </div>
  <img id="__overlayPreviewImg" alt="悬浮窗 HUD 实时预览" />
</div>
<div id="__livePreviewDock" title="实时预览模式：前端或头像改动后 0.6 秒内自动刷新">
  <span class="lp-dot"></span>
  <span id="__lpStatus" style="color:#ffe3a3;font-weight:700;">实时预览</span>
  <button type="button" data-sc="idle" onclick="__setPreviewScenario('idle')">待机</button>
  <button type="button" data-sc="battle" onclick="__setPreviewScenario('battle')">战斗</button>
  <button type="button" data-sc="alert" onclick="__setPreviewScenario('alert')">预警</button>
  <button type="button" data-sc="victory" onclick="__setPreviewScenario('victory')">胜券</button>
  <button type="button" data-sc="tls_fallback" onclick="__setPreviewScenario('tls_fallback')">TLS降级</button>
  <button type="button" onclick="__toggleOverlayPreview()" style="border-color:#ffb84d;color:#ffe3a3;">悬浮窗预览</button>
</div>
<script>
(() => {
  let lastCssSig = null;
  let lastFullSig = null;
  let currentSc = "battle";

  function markScButtons(sc) {
    currentSc = sc;
    document.querySelectorAll("#__livePreviewDock button[data-sc]").forEach(b => {
      b.classList.toggle("active", b.getAttribute("data-sc") === sc);
    });
  }

  window.__setPreviewScenario = async function(sc) {
    try {
      const r = await fetch("/__preview__/scenario", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({scenario: sc}),
      });
      if (!r.ok) return;
      markScButtons(sc);
      if (sc === "idle") {
        if (typeof setPerceptionMode === "function") setPerceptionMode("ocr", {skipSave: true, silent: true});
      } else {
        if (typeof setPerceptionMode === "function") setPerceptionMode("packet_fast", {skipSave: true, silent: true});
      }
      if (typeof pollOverlayState === "function") await pollOverlayState();
      if (typeof pollStatus === "function") await pollStatus();
      const modal = document.getElementById("__overlayPreviewModal");
      if (modal && modal.classList.contains("open")) {
        document.getElementById("__overlayPreviewImg").src = "/__preview__/overlay.png?t=" + Date.now();
      }
    } catch (_e) {}
  };

  window.__toggleOverlayPreview = function() {
    const modal = document.getElementById("__overlayPreviewModal");
    if (!modal) return;
    const open = modal.classList.toggle("open");
    if (open) {
      document.getElementById("__overlayPreviewImg").src = "/__preview__/overlay.png?t=" + Date.now();
    }
  };

  function hotReloadCss(ts) {
    document.querySelectorAll('link[rel="stylesheet"]').forEach(link => {
      const base = (link.getAttribute("href") || "").split("?")[0];
      if (base.startsWith("/ui/")) {
        link.setAttribute("href", base + "?v=" + ts);
      }
    });
  }

  async function pollVersion() {
    try {
      const r = await fetch("/__preview__/version", {cache: "no-store"});
      if (!r.ok) return;
      const d = await r.json();
      if (d.scenario && d.scenario !== currentSc) markScButtons(d.scenario);
      if (lastFullSig === null) {
        lastFullSig = d.full_sig;
        lastCssSig = d.css_sig;
        markScButtons(d.scenario || "battle");
        return;
      }
      if (d.full_sig !== lastFullSig) {
        location.reload();
        return;
      }
      if (d.css_sig !== lastCssSig) {
        lastCssSig = d.css_sig;
        hotReloadCss(Date.now());
        const st = document.getElementById("__lpStatus");
        if (st) {
          st.textContent = "样式已热更新";
          setTimeout(() => { st.textContent = "实时预览"; }, 1200);
        }
      }
    } catch (_e) {}
  }

  setInterval(pollVersion, 600);
  pollVersion();
})();
</script>
"""


def _compute_ui_signatures() -> tuple[str, str]:
    """分别计算纯 CSS 签名与 HTML/JS/图片资源签名，支持 CSS 原地热更新与图片/HTML 自动重载。"""
    css_parts: list[str] = []
    full_parts: list[str] = []
    for fp in sorted(UI_DIR.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(UI_DIR).as_posix()
        try:
            st = fp.stat()
            item = f"{rel}:{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            continue
        if fp.suffix.lower() == ".css":
            css_parts.append(item)
        else:
            full_parts.append(item)
    return "|".join(css_parts), "|".join(full_parts)


_OVERLAY_CACHE: dict[tuple[str, str], bytes] = {}


def _render_overlay_png_direct(ov_state: dict[str, Any]) -> bytes:
    """必须在主线程运行：用真实 StrongholdOverlayWindow 离屏绘制 HUD 预览图（不弹窗，保留系统字体）。"""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication
    import overlay_window

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    win = overlay_window.StrongholdOverlayWindow(api_base="http://127.0.0.1:1", assets_dir=ASSETS_DIR)
    img = QImage(340, 220, QImage.Format.Format_ARGB32)
    img.fill(0xFF1A1E2A)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    win._draw_exusiai_hud(p, ov_state, 0, -40, 1280, 720)
    p.end()

    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba.data())


def _render_overlay_preview_png(scenario_name: str) -> bytes:
    """通过隔离短子进程在主线程安全渲染悬浮窗 HUD，并按代码/头像 mtime 缓存热更新。"""
    ov_py = MAA_ROOT / "overlay_window.py"
    _, full_sig = _compute_ui_signatures()
    ov_mtime = ov_py.stat().st_mtime_ns if ov_py.is_file() else 0
    cache_key = (scenario_name, f"{ov_mtime}:{full_sig}")
    cached = _OVERLAY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--render-overlay", scenario_name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"悬浮窗预览渲染失败 (rc={proc.returncode}): {err}")
    if len(_OVERLAY_CACHE) > 12:
        _OVERLAY_CACHE.clear()
    _OVERLAY_CACHE[cache_key] = proc.stdout
    return proc.stdout


def create_preview_server(host: str, port: int, initial_scenario: str = "battle") -> ThreadingHTTPServer:
    ctrl = web_ui.StrongholdWebController()
    meta_cache = ctrl.get_meta()
    state_lock = threading.Lock()
    state = {
        "scenario": initial_scenario if initial_scenario in SCENARIOS else "battle",
        "overlay_running": False,
    }

    class PreviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, data: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, code: int = 200) -> None:
            self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html = (UI_DIR / "index.html").read_text(encoding="utf-8")
                if "</body>" in html:
                    html = html.replace("</body>", LIVE_RELOAD_SNIPPET + "\n</body>", 1)
                else:
                    html += LIVE_RELOAD_SNIPPET
                self._send(html.encode("utf-8"), "text/html; charset=utf-8")
                return

            if re.fullmatch(r"/ui/[A-Za-z0-9_-]+\.(?:js|css)", path):
                name = path.rsplit("/", 1)[1]
                fp = UI_DIR / name
                if not fp.is_file():
                    self._send(b"missing", "text/plain", 404)
                    return
                mime = "text/css; charset=utf-8" if name.endswith(".css") else "text/javascript; charset=utf-8"
                self._send(fp.read_bytes(), mime)
                return

            if path == "/api/theme-asset":
                name = (parse_qs(parsed.query).get("name") or [""])[0]
                data, code, err = ctrl.read_theme_asset(name)
                if data is None:
                    self._send_json({"ok": False, "error": err}, code)
                    return
                mime = "image/png" if name.lower().endswith(".png") else "image/svg+xml; charset=utf-8"
                self._send(data, mime)
                return

            if path == "/api/op-avatar":
                op_name = (parse_qs(parsed.query).get("name") or [""])[0]
                av = ctrl.read_operator_avatar(op_name)
                if av is None:
                    self._send(b"", "image/png", 404)
                    return
                self._send(av, "image/png")
                return

            if path == "/__preview__/version":
                css_sig, full_sig = _compute_ui_signatures()
                with state_lock:
                    sc = state["scenario"]
                self._send_json({"css_sig": css_sig, "full_sig": full_sig, "scenario": sc})
                return

            if path == "/__preview__/overlay.png":
                with state_lock:
                    sc_name = state["scenario"]
                try:
                    png = _render_overlay_preview_png(sc_name)
                    self._send(png, "image/png")
                except Exception as exc:
                    self._send(str(exc).encode("utf-8"), "text/plain; charset=utf-8", 500)
                return

            if path == "/api/meta":
                self._send_json(meta_cache)
                return

            if path == "/api/devices":
                self._send_json({"ok": True, "win32": [], "adb": [{"name": "MuMu12 (预览模拟)", "address": "127.0.0.1:16384"}], "message": ""})
                return

            if path == "/api/overlay-state":
                with state_lock:
                    sc = SCENARIOS[state["scenario"]]
                self._send_json(sc["overlay_state"])
                return

            if path == "/api/overlay/status":
                with state_lock:
                    running = state["overlay_running"]
                self._send_json({
                    "available": True,
                    "running": running,
                    "click_through": True,
                    "window_match_kind": "preview_mock",
                    "error": "",
                })
                return

            if path == "/api/status":
                with state_lock:
                    sc = SCENARIOS[state["scenario"]]
                ov = sc["overlay_state"]
                mem = sc["ai_memory"]
                if isinstance(mem, dict):
                    mem = {
                        **mem,
                        "battle_prediction": ov.get("battle_prediction"),
                        "hand_advice": ov.get("hand_advice"),
                        "packet_status": ov.get("packet_status"),
                    }
                self._send_json({
                    "status": sc["status"],
                    "syncing": False,
                    "config": {},
                    "metrics": sc["metrics"],
                    "manual": ctrl.get_manual_control(),
                    "preset_summary": {"enabled": False, "active_id": "", "count": 0},
                    "active_preset": None,
                    "ai_memory": mem,
                    "cache_mb": 0.0,
                    "screenshot_ts": 0,
                    "screenshot_time": "",
                    "last_seq": 1,
                    "log_session": "live-preview",
                    "logs": [{"seq": 1, "ts": time.strftime("%H:%M:%S"), "level": "info", "text": f"[实时预览模式] 当前模拟局势：{sc['label']}"}],
                })
                return

            if path == "/api/presets":
                self._send_json(ctrl.get_presets_payload())
                return

            if path == "/api/ai-memory":
                with state_lock:
                    sc = SCENARIOS[state["scenario"]]
                self._send_json(sc["ai_memory"] or {"empty": True})
                return

            self._send_json({"ok": False, "error": "not found"}, 404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            ln = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}

            if path == "/__preview__/scenario":
                sc = str(body.get("scenario") or "").strip()
                if sc not in SCENARIOS:
                    self._send_json({"ok": False, "error": f"未知场景：{sc}"}, 400)
                    return
                with state_lock:
                    state["scenario"] = sc
                self._send_json({"ok": True, "scenario": sc})
                return

            if path == "/api/overlay/toggle":
                with state_lock:
                    state["overlay_running"] = not state["overlay_running"]
                    running = state["overlay_running"]
                self._send_json({
                    "ok": True,
                    "running": running,
                    "status": {
                        "available": True,
                        "running": running,
                        "click_through": True,
                        "window_match_kind": "preview_mock",
                        "error": "",
                    },
                })
                return

            self._send_json({"ok": True, "message": "预览模式已响应"})

    return ThreadingHTTPServer((host, port), PreviewHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="StrongholdMAA 前端实时热刷新预览服务器")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8789)
    parser.add_argument("--scenario", default="battle", choices=sorted(SCENARIOS.keys()))
    parser.add_argument("--render-overlay", default="", help="仅离屏渲染指定场景的悬浮窗 HUD PNG 并输出到 stdout")
    args = parser.parse_args()

    if args.render_overlay:
        sc = SCENARIOS.get(args.render_overlay, SCENARIOS["battle"])
        sys.stdout.buffer.write(_render_overlay_png_direct(sc["overlay_state"]))
        sys.stdout.buffer.flush()
        return 0

    srv = create_preview_server(args.host, args.port, initial_scenario=args.scenario)
    url = f"http://{args.host}:{args.port}/"
    print(f"[UI Live Preview] 服务已启动：{url}（初始场景：{args.scenario}，支持自动热刷新）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
