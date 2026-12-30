"""
Stage 2 跨模块黑盒端到端发布级验收测试（test_release_acceptance_e2e.py）。
验证抓包快速回放 -> ai_memory_state.json -> web_ui HTTP API -> 透明悬浮窗渲染 -> QtWebEngine 控制台联动全链路。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from unittest import mock
import xml.etree.ElementTree as ET

import pytest

MAA_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = MAA_ROOT.parent
RL_DIR = WORKSPACE_ROOT / "stronghold_rl_ai"
for _p in (str(MAA_ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_live  # noqa: E402
import web_ui  # noqa: E402
from overlay_window import StrongholdOverlayWindow, Win32WindowInfo  # noqa: E402


class _MockOverlayWin32Backend:
    """离屏渲染专用 Win32 后端替身，提供 1280x720 模拟游戏客户区且不触及真实桌面窗口。"""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.rect = (0, 0, width, height)
        self.ex_styles: dict[int, int] = {}

    def enum_windows(self) -> list[Win32WindowInfo]:
        return [
            Win32WindowInfo(
                hwnd=1001,
                title="明日方舟",
                class_name="UnityWndClass",
                width=self.rect[2],
                height=self.rect[3],
                visible=True,
                iconic=False,
                client_rect_px=self.rect,
            )
        ]

    def enum_child_windows(self, _parent_hwnd: int) -> list[Win32WindowInfo]:
        return []

    def get_client_rect_screen(self, hwnd: int) -> tuple[int, int, int, int] | None:
        return self.rect if hwnd == 1001 else None

    def is_window(self, hwnd: int) -> bool:
        return hwnd == 1001

    def is_window_visible(self, hwnd: int) -> bool:
        return hwnd == 1001

    def is_iconic(self, _hwnd: int) -> bool:
        return False

    def get_dpi_for_window(self, _hwnd: int) -> int:
        return 96

    def apply_click_through(self, hwnd: int, enabled: bool) -> bool:
        if enabled:
            self.ex_styles[hwnd] = 0x80020
        else:
            self.ex_styles[hwnd] = 0x80000
        return True

    def register_hotkey(self, _hwnd: int, _hotkey_id: int, _modifiers: int, _vk: int) -> bool:
        return True

    def unregister_hotkey(self, _hwnd: int, _hotkey_id: int) -> bool:
        return True


def _write_replay_jsonl(path: Path) -> None:
    events = [
        {
            "seq": 1,
            "kind": "round_sync",
            "payload": {
                "round": 4,
                "map_id": "m01",
                "strategy_id": "band_bonus",
                "money": 12,
                "level": 3,
                "hp": 25,
                "deploy_cap": 6,
                "upgrade_cost": 6,
                "refresh_cost": 2,
                "is_rest_phase": True,
                "shop_expanded": True,
                "shop_cards": [
                    {"slot": 0, "name": "char_103_angel", "kind": "operator", "price": 4, "bought": False},
                    {"slot": 1, "name": "克洛丝", "kind": "operator", "price": 3, "bought": False},
                ],
                "units": [
                    {"col": 3, "row": 1, "name": "char_103_angel", "elite": True, "facing": "right", "equips": []},
                    {"col": 4, "row": 2, "name": "芬", "elite": False, "facing": "right", "equips": []},
                ],
                "bench": [
                    {"slot": 0, "name": "杜宾", "elite": False},
                ],
            },
        }
    ]
    path.write_text("\n".join(json.dumps(ev, ensure_ascii=False) for ev in events) + "\n", encoding="utf-8")


def _build_local_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_release_acceptance_full_chain_blackbox_e2e(tmp_path: Path) -> None:
    """黑盒全链路验收：真实 web_ui + replay:// 抓包快速推演 + SVG 主题资产 + 悬浮窗离屏抓图 + QtWebEngine 联动。"""
    # 记录工作区 debug/ai_memory_state.json 基线，确保绝对零污染
    ws_state_file = MAA_ROOT / "debug" / "ai_memory_state.json"
    ws_state_before = ws_state_file.read_bytes() if ws_state_file.is_file() else None

    # 1. 构造隔离运行根目录并启动真实 StrongholdWebController + ThreadingHTTPServer
    root = tmp_path / "isolated_release_root"
    (root / "debug").mkdir(parents=True, exist_ok=True)
    (root / "presets").mkdir(parents=True, exist_ok=True)
    (root / "models").mkdir(parents=True, exist_ok=True)
    shutil.copytree(MAA_ROOT / "ui", root / "ui", dirs_exist_ok=True)

    ctrl = web_ui.StrongholdWebController(root_dir=root)
    srv = web_ui.create_server("127.0.0.1", 0, controller=ctrl)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    opener = _build_local_opener()

    try:
        # 2. 通过 run_live.run_task(mode="advisor", perception_mode="packet_fast", packet_source="replay://...") 写入隔离状态
        jsonl_path = tmp_path / "acceptance_replay.jsonl"
        _write_replay_jsonl(jsonl_path)

        with mock.patch.dict(
            os.environ,
            {
                "STRONGHOLD_TEST_RUNTIME": str(root),
                "STRONGHOLD_TEST_NO_DEVICES": "1",
            },
        ), mock.patch.object(
            run_live, "_register_local_resource", side_effect=AssertionError("packet_fast 严禁注册 OCR 资源")
        ), mock.patch.object(
            run_live, "_connect_target", side_effect=AssertionError("advisor 零触控回放不得连接模拟器")
        ):
            rc = run_live.run_task(
                "advisor",
                brain_mode="rule",
                perception_mode="packet_fast",
                packet_source=f"replay://{jsonl_path}",
            )
        assert rc == 0

        state_file = root / "debug" / "ai_memory_state.json"
        assert state_file.is_file(), "隔离 debug/ai_memory_state.json 未生成"
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        trace = state_data.get("packet_trace") or {}
        assert trace.get("confirm_view_clicks") == 0
        assert trace.get("post_action_verify_calls") == 0
        assert trace.get("ocr_calls") == 0

        # 确认工作区 debug/ai_memory_state.json 未被写入或改动
        ws_state_after = ws_state_file.read_bytes() if ws_state_file.is_file() else None
        assert ws_state_after == ws_state_before, "隔离验收期间禁止改动工作区 debug/ai_memory_state.json"

        # 3. 校验 GET /api/overlay-state 与 GET /api/theme-asset?name=exusiai_<mood>.svg
        with opener.open(f"{base_url}/api/overlay-state", timeout=5.0) as resp:
            assert resp.status == 200
            ov = json.loads(resp.read().decode("utf-8"))

        assert ov["empty"] is False
        assert isinstance(ov["routes"], list) and len(ov["routes"]) >= 1
        assert isinstance(ov["board_cells"], list) and len(ov["board_cells"]) >= 1
        assert isinstance(ov["battle_prediction"], dict) and "win_prob" in ov["battle_prediction"]
        from agent.model_registry import BUNDLED_POLICIES

        advice = ov["hand_advice"]
        assert isinstance(advice, dict) and advice["engine_name"] == "啊噗噜派 0.6"
        if "uabq_gf_split" in BUNDLED_POLICIES:
            assert 1 <= len(advice["advices"]) <= 3
            assert not advice.get("notice")
        else:
            assert advice["advices"] == []
            assert "未安装啊噗噜派" in advice["notice"]
            assert advice.get("ready_rank") is None and advice.get("ready_probability") is None
        mood = ov["exusiai_mood"]
        assert mood in ("idle", "battle", "alert", "victory")

        asset_name = f"exusiai_{mood}.svg"
        with opener.open(f"{base_url}/api/theme-asset?name={asset_name}", timeout=5.0) as resp_svg:
            assert resp_svg.status == 200
            ctype = resp_svg.headers.get("Content-Type", "")
            assert "image/svg+xml" in ctype
            svg_text = resp_svg.read().decode("utf-8")

        assert "\x7e" not in svg_text
        svg_root = ET.fromstring(svg_text)
        assert svg_root.tag.endswith("svg")
        assert svg_root.attrib.get("viewBox")

        # 4. 校验 StrongholdOverlayWindow 在 QT_QPA_PLATFORM=offscreen 下消费真实 /api/overlay-state 并 grab() 出非空像素图
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication

        qt_app = QApplication.instance() or QApplication([])
        ov_win = StrongholdOverlayWindow(
            api_base=base_url,
            win32_backend=_MockOverlayWin32Backend(1280, 720),
            enable_timers=False,
        )
        try:
            assert ov_win.poll_once() is True
            assert ov_win.current_state.get("empty") is False
            ov_win.sync_to_target_window()
            ov_win.resize(1280, 720)
            ov_win.show()
            qt_app.processEvents()
            pixmap = ov_win.grab()
            assert not pixmap.isNull()
            assert pixmap.width() == 1280 and pixmap.height() == 720
            qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_ARGB32)
            pixel_sum = sum(bytes(qimg.constBits()))
            assert pixel_sum > 0, "StrongholdOverlayWindow.grab() 不得为全空像素"
        finally:
            ov_win.close()
            qt_app.processEvents()

        # 5. 在独立 QtWebEngineView 子进程中真实打开控制台页面并校验标题、零报错、能天使头像与 #advisorPanel
        probe_script = r"""
import gc
import json
import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QTWEBENGINE_DISABLE_SANDBOX"] = "1"
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--disable-gpu --no-sandbox"
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "127.0.0.1,localhost"

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer, QUrl
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView

base_url = sys.argv[1]
out_path = sys.argv[2]

app = QApplication([])
console_errors = []

class _Page(QWebEnginePage):
    def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
        if int(getattr(level, "value", level)) >= 2:
            console_errors.append(f"[{lineNumber}] {sourceID}: {message}")

view = QWebEngineView()
page = _Page(view)
view.setPage(page)
view.resize(1366, 900)
view.show()

loaded = []
load_loop = QEventLoop()
view.loadFinished.connect(lambda ok: (loaded.append(bool(ok)), load_loop.quit()))
view.load(QUrl(f"{base_url}/"))
QTimer.singleShot(12000, load_loop.quit)
load_loop.exec()

def eval_js(expr, timeout_ms=4000):
    box = []
    lp = QEventLoop()
    wrapped = f"JSON.stringify((() => {{ try {{ return ({expr}); }} catch (e) {{ return {{__err: String(e)}}; }} }})())"
    page.runJavaScript(wrapped, lambda val: (box.append(val), lp.quit()))
    QTimer.singleShot(timeout_ms, lp.quit)
    lp.exec()
    if not box or box[0] is None:
        return None
    return json.loads(box[0]) if isinstance(box[0], str) else box[0]

def wait_ms(ms):
    lp = QEventLoop()
    QTimer.singleShot(ms, lp.quit)
    lp.exec()

for _ in range(40):
    wait_ms(120)
    ok_ready = eval_js(
        "Boolean(metadataReady && document.querySelector('#advisorEngineTag')?.textContent.includes('啊噗噜派 0.6') "
        "&& (document.querySelector('#advisorList .adv-card') "
        "|| document.querySelector('#advisorList .advisor-empty-note')?.textContent.includes('未安装啊噗噜派')) "
        "&& document.getElementById('exusiaiAvatarImg') && document.getElementById('exusiaiAvatarImg').complete "
        "&& document.getElementById('exusiaiAvatarImg').naturalWidth > 0)"
    )
    if ok_ready:
        break

web_info = eval_js('''(() => {
  const img = document.getElementById('exusiaiAvatarImg');
  const panel = document.getElementById('advisorPanel');
  const winProb = document.getElementById('advWinProb');
  const settingsFirst = document.getElementById('decisionSettings').clientHeight > 0
    && document.getElementById('consoleApp').hidden && !panel.offsetHeight;
  document.getElementById('btnLogs').click();
  const logsOpened = document.getElementById('terminal').clientHeight > 0 && document.getElementById('decisionSettings').hidden;
  document.getElementById('btnLogs').click();
  document.getElementById('btnDetails').click();
  document.getElementById('dtabAdvisor').click();
  return {
    settingsFirst, logsOpened,
    title: document.title,
    avatarComplete: Boolean(img && img.complete),
    avatarNaturalWidth: img ? Number(img.naturalWidth || 0) : 0,
    advisorVisible: Boolean(panel && panel.getBoundingClientRect().height > 20),
    winProbText: winProb ? String(winProb.textContent || '').trim() : '',
    advCardCount: document.querySelectorAll('#advisorList .adv-card').length,
    advisorName: document.getElementById('advisorEngineTag')?.textContent || '',
    advisorNotice: document.querySelector('#advisorList .advisor-empty-note')?.textContent || '',
    advFirstTitle: (document.querySelector('#advisorList .adv-card') || {}).textContent || '',
  };
})()''')

Path(out_path).write_text(json.dumps({
    "loaded": loaded,
    "console_errors": console_errors,
    "web_info": web_info,
}, ensure_ascii=False), encoding="utf-8")

view.stop()
view.setPage(None)
page.deleteLater()
view.deleteLater()
page = None
view = None
QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
app.processEvents()
gc.collect()
app.processEvents()
"""
        out_json = tmp_path / "qt_acceptance_out.json"
        err_log = tmp_path / "qt_acceptance_err.log"
        env = dict(os.environ)
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["QTWEBENGINE_DISABLE_SANDBOX"] = "1"
        env["QTWEBENGINE_CHROMIUM_FLAGS"] = "--disable-gpu --no-sandbox"
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            env.pop(k, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"

        with err_log.open("w", encoding="utf-8") as ef:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-c",
                    probe_script,
                    base_url,
                    str(out_json),
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=ef,
                stderr=subprocess.STDOUT,
                timeout=45.0,
            )

        err_txt = err_log.read_text(encoding="utf-8", errors="replace") if err_log.is_file() else ""
        assert proc.returncode == 0, f"离屏 QtWebEngine 验收子进程异常退出 (rc={proc.returncode}):\n{err_txt}"
        assert out_json.is_file(), f"未生成验收结果 JSON:\n{err_txt}"
        res = json.loads(out_json.read_text(encoding="utf-8"))

        assert res["loaded"] == [True], f"控制台页面加载失败: {res}"
        assert res["console_errors"] == [], f"存在控制台 JS 错误: {res['console_errors']}"

        web_info = res["web_info"]
        assert isinstance(web_info, dict)
        assert web_info["title"] == "卫戍助手 · 作战台"
        assert web_info["avatarComplete"] is True
        assert web_info["avatarNaturalWidth"] > 0
        assert web_info["settingsFirst"] and web_info["logsOpened"]
        assert web_info["advisorVisible"] is True
        assert re.search(r"\d+%", web_info["winProbText"]), f"预测胜率格式异常: {web_info['winProbText']!r}"
        assert advice["engine_name"] in web_info["advisorName"]
        assert web_info["advCardCount"] == len(advice["advices"])
        assert web_info["advisorNotice"] == (advice.get("notice") or "")
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)
