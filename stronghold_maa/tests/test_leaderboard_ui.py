# -*- coding: utf-8 -*-
"""工作台内置榜单页签与离线排行榜路由单元测试（TDD）。"""

from __future__ import annotations

from http import HTTPStatus
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

MAA_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = MAA_ROOT.parent
UI_DIR = MAA_ROOT / "ui"
for _p in (str(MAA_ROOT), str(WORKSPACE_ROOT / "stronghold_rl_ai")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import web_ui  # noqa: E402
from web_ui import StrongholdWebController, create_server  # noqa: E402


def _start_test_server(ctrl: StrongholdWebController):
    srv = create_server("127.0.0.1", 0, controller=ctrl)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port


class TestWorkbenchLeaderboardUi(unittest.TestCase):
    """验证 /leaderboard 离线静态路由、缺失兜底与前端无障碍页签接线。"""

    def test_leaderboard_route_serves_html_and_allows_same_origin_iframe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ui = root / "ui"
            ui.mkdir(parents=True, exist_ok=True)
            sample_html = (
                "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
                "<title>卫戍协议 · 单人模拟排行榜</title></head>"
                "<body><h1>单人模拟排行榜</h1><div>V8-DeID</div></body></html>"
            )
            (ui / "leaderboard.html").write_text(sample_html, encoding="utf-8")
            (ui / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            ctrl = StrongholdWebController(root_dir=root)
            srv, port = _start_test_server(ctrl)
            try:
                for route in ("/leaderboard", "/leaderboard?theme=dark", "/leaderboard.html"):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{route}", timeout=5) as resp:
                        self.assertEqual(resp.status, HTTPStatus.OK)
                        ctype = (resp.headers.get("Content-Type") or "").lower()
                        self.assertIn("text/html", ctype)
                        xfo = (resp.headers.get("X-Frame-Options") or "").upper()
                        self.assertNotEqual(xfo, "DENY")
                        body = resp.read().decode("utf-8")
                        self.assertIn("单人模拟排行榜", body)
                        self.assertIn("V8-DeID", body)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_leaderboard_route_returns_friendly_404_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ui = root / "ui"
            ui.mkdir(parents=True, exist_ok=True)
            (ui / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")

            ctrl = StrongholdWebController(root_dir=root)
            with mock.patch.object(web_ui, "_ROOT", root):
                srv, port = _start_test_server(ctrl)
                try:
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/leaderboard", timeout=5)
                    self.assertEqual(ctx.exception.code, HTTPStatus.NOT_FOUND)
                    body = ctx.exception.read().decode("utf-8")
                    self.assertIn("排行榜", body)
                finally:
                    srv.shutdown()
                    srv.server_close()

    def test_index_selects_and_css_wire_leaderboard_tab_and_lazy_iframe(self) -> None:
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        selects_js = (UI_DIR / "selects.js").read_text(encoding="utf-8")
        workbench_css = (UI_DIR / "workbench.css").read_text(encoding="utf-8")

        # 顶栏页签与面板无障碍契约（遵循 Modern Web Guidance tabs 规范）
        self.assertIn('id="tabLeaderboard"', html)
        self.assertIn("switchMainTab('leaderboard')", html)
        self.assertIn('id="panelLeaderboard"', html)
        self.assertIn('role="tabpanel"', html)
        self.assertIn('aria-labelledby="tabLeaderboard"', html)
        self.assertRegex(
            html,
            r'<div[^>]*id="panelLeaderboard"[^>]*class="tab-panel-shell"[^>]*hidden="until-found"',
        )
        # 懒加载 iframe 与工具条
        self.assertIn('id="leaderboardFrame"', html)
        self.assertIn('data-src="/leaderboard?theme=dark"', html)
        self.assertIn("reloadLeaderboardFrame()", html)
        self.assertIn('class="leaderboard-shell"', html)

        # selects.js 页签注册与懒加载控制
        self.assertIn('["leaderboard", "tabLeaderboard", "panelLeaderboard"]', selects_js)
        self.assertIn("ensureLeaderboardLoaded", selects_js)
        self.assertIn("function reloadLeaderboardFrame", selects_js)

        # 样式存在且严守无裸波浪号与无 transition: all 红线
        self.assertIn(".leaderboard-shell", workbench_css)
        self.assertIn(".leaderboard-frame", workbench_css)
        for text in (html, selects_js, workbench_css):
            self.assertNotIn("\x7e", text)
            self.assertNotIn("transition: all", text)
            self.assertNotIn("aria-controls=", text)

        node_bin = shutil.which("node")
        if node_bin:
            proc = subprocess.run(
                [node_bin, "--check", str(UI_DIR / "selects.js")],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
