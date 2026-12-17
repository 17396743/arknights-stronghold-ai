"""
===============================================================================
AlphaArk 单人模式（mode_single_20）Web 前端、后端路由与防回退单元测试
===============================================================================
纯离线 stub 单元测试：
  - 不依赖真实 AlphaArk 权重安装文件；
  - 不连设备、不触控、不真实启动任何实机子进程；
  - 覆盖懒加载、list_available_models、portable.default、严格白名单与拒绝、
    命令行参数完整透传、HTTP API、记忆重算不回退、前端契约与打包脚本锚点校验。
"""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from ui_sources import workbench_sources
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
RL_DIR = WORKSPACE / "stronghold_rl_ai"
for _p in (str(ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import web_ui  # noqa: E402
from web_ui import (  # noqa: E402
    ALPHAARK_DISPLAY_NAME,
    ALPHAARK_MODEL_ID,
    StrongholdWebController,
    create_server,
)


class _DummyProc:
    """轻量伪子进程，绝不执行真实 run_live.py。"""

    def __init__(self) -> None:
        self.stdout = io.StringIO("")
        self._handle = 0

    def poll(self) -> int:
        return 0

    def wait(self, timeout=None) -> int:
        return 0


def _stub_runtime_module(status_fn):
    mod = types.ModuleType("agent.alphaark_runtime")
    mod.alphaark_status = status_fn
    return mod


def _prepare_temp_root(td: str, *, with_onnx: bool = True, portable_default: bool = False) -> Path:
    root = Path(td)
    (root / "models" / "coop").mkdir(parents=True, exist_ok=True)
    (root / "debug").mkdir(parents=True, exist_ok=True)
    (root / "presets").mkdir(parents=True, exist_ok=True)
    if with_onnx:
        (root / "models" / "generalist_v7_2801.onnx").write_bytes(b"stub-gen")
        (root / "models" / "best.onnx").write_bytes(b"stub-best")
    if portable_default:
        marker = root / "models" / "alphaark" / "portable.default"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("default=alphaark\n", encoding="utf-8")
    return root


def _write_enabled_preset(ctrl: StrongholdWebController, name: str = "测试自编预设") -> None:
    ctrl.presets_file.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "version": 1,
        "active_id": "preset_test_1",
        "enabled": True,
        "presets": [
            {
                "id": "preset_test_1",
                "name": name,
                "map_id": "m01",
                "mode": "assist",
                "lock_positions": True,
                "auto_sell_non_preset": False,
                "buy_extra_copies": True,
                "units": [],
                "reserve_ops": ["烈夏"],
                "notes": "",
            }
        ],
    }
    ctrl.presets_file.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


class TestAlphaArkWebIntegration(unittest.TestCase):
    """AlphaArk 工作台入口、状态核验、路由护栏与前端契约测试。"""

    def test_lazy_status_missing_unavailable_and_error_do_not_break_other_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td)
            wctrl = StrongholdWebController(root_dir=root)

            # 1) 模块不存在时：懒加载返回不可用且不影响其他模型扫描
            with mock.patch("importlib.import_module", side_effect=ModuleNotFoundError("No module named 'agent.alphaark_runtime'", name="agent.alphaark_runtime")):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertTrue(bool(st["error"]))
                models = wctrl.list_available_models()
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in models])
                self.assertIn("models/generalist_v7_2801.onnx", [m["id"] for m in models])
                self.assertIsNone(wctrl._resolve_allowed_model_rel(ALPHAARK_MODEL_ID))

            # 2) alphaark_status() 返回 available=False 时：不出现在模型列表中
            stub_off = _stub_runtime_module(lambda: {"available": False, "error": "缺少经济权重文件"})
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertEqual(st["error"], "缺少经济权重文件")
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in wctrl.list_available_models()])

            # 3) alphaark_status() 抛异常或返回非法类型时：安全兜底不崩
            stub_boom = _stub_runtime_module(lambda: (_ for _ in ()).throw(RuntimeError("probe boom")))
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_boom}):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertIn("probe boom", st["error"])
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in wctrl.list_available_models()])

            stub_bad = _stub_runtime_module(lambda: "not-a-dict")
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_bad}):
                st = wctrl.get_alphaark_status()
                self.assertFalse(st["available"])
                self.assertNotIn(ALPHAARK_MODEL_ID, [m["id"] for m in wctrl.list_available_models()])

    def test_available_model_entry_metadata_and_portable_default_behavior(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        stub_off = _stub_runtime_module(lambda: {"available": False, "error": "未安装权重"})

        # A) 本机无 portable.default：列出 alphaark，但不改变默认模型（仍为 generalist）
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True, portable_default=False)
            wctrl = StrongholdWebController(root_dir=root)
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                meta = wctrl.get_meta()
                ids = [m["id"] for m in meta["models"]]
                self.assertEqual(ids[0], "models/generalist_v7_2801.onnx")
                self.assertIn(ALPHAARK_MODEL_ID, ids)
                self.assertEqual(meta["coop_models"], [])
                self.assertTrue(meta["alphaark"]["available"])
                self.assertFalse(meta["alphaark"]["portable_default"])
                self.assertEqual(meta["default_model_id"], "")

                aa_entry = next(m for m in meta["models"] if m["id"] == ALPHAARK_MODEL_ID)
                self.assertEqual(aa_entry["display_name"], ALPHAARK_DISPLAY_NAME)
                self.assertEqual(aa_entry["preferred_strategies"], ["二重奏(复奏)"])
                self.assertEqual(aa_entry["first_choice"], "二重奏(复奏)")
                self.assertIn("v0.3.0", aa_entry["desc"])
                self.assertIn("v0.1.0", aa_entry["desc"])
                self.assertEqual(wctrl._model_display_label(ALPHAARK_MODEL_ID), ALPHAARK_DISPLAY_NAME)
                self.assertEqual(wctrl._resolve_allowed_model_rel(ALPHAARK_MODEL_ID), ALPHAARK_MODEL_ID)

        # B) 分发包存在 portable.default 且引擎可用：返回 portable_default=True 与 default_model_id="alphaark"
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True, portable_default=True)
            wctrl = StrongholdWebController(root_dir=root)
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                meta = wctrl.get_meta()
                self.assertTrue(meta["alphaark"]["portable_default"])
                self.assertEqual(meta["default_model_id"], ALPHAARK_MODEL_ID)

                # 服务器不改变其他显式选择
                captured: list[list[str]] = []
                with mock.patch("web_ui.subprocess.Popen", side_effect=lambda cmd, **kw: (captured.append(list(cmd)), _DummyProc())[1]):
                    ok_gen, _ = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "models/generalist_v7_2801.onnx"})
                    self.assertTrue(ok_gen)
                    self.assertEqual(captured[-1][captured[-1].index("--model") + 1], "models/generalist_v7_2801.onnx")

                    ok_nana, _ = wctrl.start_task({"mode": "dry", "brain": "nana"})
                    self.assertTrue(ok_nana)
                    self.assertEqual(captured[-1][captured[-1].index("--brain") + 1], "nana")

            # portable.default 存在但引擎不可用时：portable_default 必须为 False
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}):
                meta_off = wctrl.get_meta()
                self.assertFalse(meta_off["alphaark"]["available"])
                self.assertFalse(meta_off["alphaark"]["portable_default"])
                self.assertEqual(meta_off["default_model_id"], "")

    def test_start_task_alphaark_passthrough_preserves_exact_args(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=False)
            wctrl = StrongholdWebController(root_dir=root)
            captured: list[list[str]] = []

            def _fake_popen(cmd, **_kwargs):
                captured.append(list(cmd))
                return _DummyProc()

            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}), \
                    mock.patch("web_ui.subprocess.Popen", side_effect=_fake_popen):
                for mode in ("check", "dry", "single", "auto"):
                    ok, msg = wctrl.start_task({
                        "mode": mode,
                        "device": "win32",
                        "brain": "onnx",
                        "zone": "solo",
                        "game_mode": "mode_single_20",
                        "model_path": "alphaark",
                        "strategy_id": "band_bonus",
                        "map_id": "m01",
                        "avoid_covenants": ["阿戈尔"],
                        "prefer_hotkeys": False,
                        "auto_next": False,
                        "ui_scale": 0.9,
                    })
                    self.assertTrue(ok, f"mode={mode} 应允许启动: {msg}")
                    cmd = captured[-1]
                    self.assertEqual(cmd[cmd.index("--mode") + 1], mode)
                    self.assertEqual(cmd[cmd.index("--device") + 1], "win32")
                    self.assertEqual(cmd[cmd.index("--brain") + 1], "onnx")
                    self.assertEqual(cmd[cmd.index("--model") + 1], "alphaark")
                    self.assertNotIn("models/alphaark", cmd)
                    self.assertNotIn("alphaark.onnx", cmd)
                    self.assertEqual(cmd[cmd.index("--strategy") + 1], "band_bonus")
                    self.assertEqual(cmd[cmd.index("--map") + 1], "m01")
                    self.assertEqual(cmd[cmd.index("--ui-scale") + 1], "0.90")
                    self.assertEqual(cmd[cmd.index("--avoid-covenants") + 1], "阿戈尔")
                    self.assertIn("--no-hotkeys", cmd)
                    self.assertIn("--no-auto-next", cmd)
                    self.assertEqual(wctrl._current_cfg["model_path"], "alphaark")

                logs_text = "\n".join(x["text"] for x in wctrl.get_status()["logs"])
                self.assertIn(ALPHAARK_DISPLAY_NAME, logs_text)

    def test_start_task_rejects_invalid_variants_coop_scripts_preset_and_unavailable_without_fallback(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        stub_off = _stub_runtime_module(lambda: {"available": False, "error": "权重未就绪"})

        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True)
            wctrl = StrongholdWebController(root_dir=root)

            # 1) 引擎可用时的所有非法路由/形态必须明确拒绝且绝不触发 Popen
            bad_payloads = [
                ({"mode": "dry", "brain": "onnx", "model_path": "ALPHAARK"}, "精确小写"),
                ({"mode": "dry", "brain": "onnx", "model_path": "models/alphaark"}, "models/"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark.onnx"}, ".onnx"),
                ({"mode": "dry", "brain": "onnx", "model_path": "models/alphaark.onnx"}, ".onnx"),
                ({"mode": "dry", "brain": "onnx", "model_path": "models/coop/alphaark"}, "联机"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "zone": "coop"}, "联机"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "coop": True}, "联机"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "game_mode": "mode_coop_20"}, "mode_single_20"),
                ({"mode": "dry", "brain": "alphaark", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "nana", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "astra", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "rule", "model_path": "alphaark"}, "onnx"),
                ({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "focus_faction": "维多利亚"}, "focus_faction"),
            ]
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}), \
                    mock.patch("web_ui.subprocess.Popen") as popen_mock:
                for payload, kw in bad_payloads:
                    ok, msg = wctrl.start_task(payload)
                    self.assertFalse(ok, f"应拒绝非法请求 {payload!r}")
                    self.assertIn(kw, msg, f"错误信息不明确: {msg!r}")
                    popen_mock.assert_not_called()

                # 白名单同样拒绝非法形态
                for bad_id in ("ALPHAARK", "models/alphaark", "alphaark.onnx", "models/coop/alphaark", "../alphaark", "alphaark:炎"):
                    self.assertIsNone(wctrl._resolve_allowed_model_rel(bad_id))

            # 2) 开启自定义预设阵容时：拒绝 AlphaArk，但不影响原模式与切回原模式
            _write_enabled_preset(wctrl, "炎六核预设")
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}), \
                    mock.patch("web_ui.subprocess.Popen", side_effect=lambda cmd, **kw: _DummyProc()) as popen_mock:
                ok_aa, msg_aa = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "alphaark"})
                self.assertFalse(ok_aa)
                self.assertIn("预设", msg_aa)
                popen_mock.assert_not_called()

                # 切回原 ONNX 模型与 nana 均正常可用
                ok_orig, _ = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "models/generalist_v7_2801.onnx"})
                self.assertTrue(ok_orig)
                ok_nana, _ = wctrl.start_task({"mode": "dry", "brain": "nana"})
                self.assertTrue(ok_nana)

            # 3) 关闭预设后，但启动前 alphaark_status() 变为不可用时：明确拒绝，不回退 best.onnx
            wctrl.activate_preset({"enabled": False})
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}), \
                    mock.patch("web_ui.subprocess.Popen") as popen_mock:
                ok_off, msg_off = wctrl.start_task({"mode": "dry", "brain": "onnx", "model_path": "alphaark"})
                self.assertFalse(ok_off)
                self.assertIn("权重未就绪", msg_off)
                popen_mock.assert_not_called()

    def test_predict_brain_and_http_routes_never_fallback(self) -> None:
        stub_ok = _stub_runtime_module(lambda: {"available": True, "error": ""})
        stub_off = _stub_runtime_module(lambda: {"available": False, "error": "模型缺失"})

        with tempfile.TemporaryDirectory() as td:
            root = _prepare_temp_root(td, with_onnx=True, portable_default=True)
            wctrl = StrongholdWebController(root_dir=root)

            # 1) _resolve_predict_brain 对不可用/冲突 alphaark 直接抛错，不静默回退 rule:auto
            fake_agent = mock.MagicMock()
            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_off}):
                with self.assertRaises(ValueError) as ctx:
                    wctrl._resolve_predict_brain(fake_agent, {"brain": "onnx", "model_path": "alphaark"})
                self.assertIn("模型缺失", str(ctx.exception))
                fake_agent._get_brain.assert_not_called()

                ok_patch, status_code, resp = wctrl.apply_ai_memory_patch({
                    "patch": {"ocr": {"money": 10}},
                    "trigger_predict": True,
                    "predict_config": {"brain": "onnx", "model_path": "alphaark"},
                })
                self.assertFalse(ok_patch)
                self.assertEqual(status_code, 409)
                self.assertIn("模型缺失", resp["error"])

            with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                wctrl._resolve_predict_brain(fake_agent, {"brain": "onnx", "model_path": "alphaark"})
                fake_agent._get_brain.assert_called_once_with("onnx", "alphaark")

            # 2) 本地 HTTP 接口联调（绕过系统代理，绝不联网、不真实启进程）
            server = create_server("127.0.0.1", 0, controller=wctrl)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with mock.patch.dict(sys.modules, {"agent.alphaark_runtime": stub_ok}):
                    with opener.open(f"http://127.0.0.1:{port}/api/meta", timeout=5) as r:
                        meta = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(meta["alphaark"]["available"])
                    self.assertTrue(meta["alphaark"]["portable_default"])
                    self.assertEqual(meta["default_model_id"], "alphaark")
                    self.assertIn("alphaark", [m["id"] for m in meta["models"]])

                    # 非法联机请求返回 409 且明确说明原因
                    req_bad = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/start",
                        data=json.dumps({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "zone": "coop"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with mock.patch("web_ui.subprocess.Popen") as popen_mock:
                        with self.assertRaises(urllib.error.HTTPError) as http_err:
                            opener.open(req_bad, timeout=5)
                        self.assertEqual(http_err.exception.code, 409)
                        err_body = json.loads(http_err.exception.read().decode("utf-8"))
                        self.assertFalse(err_body["ok"])
                        self.assertIn("联机", err_body["message"])
                        popen_mock.assert_not_called()

                    # 合法 dry 预览返回 200（Popen 已 stub）
                    captured_http: list[list[str]] = []
                    req_ok = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/start",
                        data=json.dumps({"mode": "dry", "brain": "onnx", "model_path": "alphaark", "zone": "solo"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with mock.patch("web_ui.subprocess.Popen", side_effect=lambda cmd, **kw: (captured_http.append(list(cmd)), _DummyProc())[1]):
                        with opener.open(req_ok, timeout=5) as r:
                            start_body = json.loads(r.read().decode("utf-8"))
                        self.assertTrue(start_body["ok"])
                        self.assertEqual(captured_http[-1][captured_http[-1].index("--model") + 1], "alphaark")

                    # 手动暂停与急停接口保持正常可用
                    req_pause = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/manual/settings",
                        data=json.dumps({"paused": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with opener.open(req_pause, timeout=5) as r:
                        pause_body = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(pause_body["ok"])
                    self.assertTrue(pause_body["manual"]["paused"])

                    req_stop = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/stop",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with opener.open(req_stop, timeout=5) as r:
                        stop_body = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(stop_body["ok"])
            finally:
                server.shutdown()
                server.server_close()

    def test_frontend_contract_redlines_and_portable_builder_anchors(self) -> None:
        html = workbench_sources(ROOT / "ui")
        web_py = (ROOT / "web_ui.py").read_text(encoding="utf-8")
        this_py = Path(__file__).read_text(encoding="utf-8")

        # 1) 前端文案与交互契约
        for token in (
            "AlphaArk · 单人 20（实验）",
            "v0.3.0",
            "v0.1.0",
            "非实机胜率",
            "不承诺支持全部动作",
            "band_bonus",
            "二重奏(复奏)",
            "禁用组",
            "自编",
            "人工接管",
            "画面自检",
            "演练预览",
            "alphaArkInlineCard",
            "validateAlphaArkStart",
            "portable_default",
        ):
            self.assertIn(token, html, f"ui/index.html 缺少必需内容: {token}")

        # #selBrain 保持 ["onnx", "astra", "nana"]，不新增独立 brain 项
        m_sel = re.search(r'<select\s+id="selBrain"[^>]*>(.*?)</select>', html, flags=re.S)
        self.assertIsNotNone(m_sel)
        opts = re.findall(r'<option\s+value="([^"]+)"', m_sel.group(1))
        self.assertEqual(opts, ["onnx", "astra", "nana"])

        # 2) 红线：零 ASCII 波浪号、零 transition: all、零 aria-controls=
        for label, content in (("web_ui.py", web_py), ("ui/index.html", html), ("test_alphaark_web.py", this_py)):
            self.assertNotIn("\x7e", content, f"{label} 存在 ASCII 波浪号")
        self.assertNotIn("transition: all", html)
        self.assertNotIn("aria-controls=", html)

        # 3) build_portable_release.py 对 web_ui.py、主页和单人模式开关的关键锚点仍精确命中 1 次
        web_anchors = (
            '    _VIRTUAL_PIVOT_LABELS: dict[str, str] = {\n'
            '        "pivot_coop": "动态转型接力（先规则等核 → 4人叠层AI）",\n'
            '        "pivot_solo": "动态转型接力（先规则等核 → 单人V7 AI）",\n'
            '    }',
            '        elif len(parts) == 3 and parts[0] == "models" and parts[1] == "coop":\n'
            '            sub_dir = "models/coop"\n'
            '            fname = parts[2]',
            '    def list_coop_models(self) -> list[dict[str, Any]]:\n'
            '        """扫描 models/coop/ 目录的多人联机叠层 Boss 专精 ONNX 模型（不影响单人 models 列表）。"""\n'
            '        coop_dir = self.root_dir / "models" / "coop"',
            'self.model_path = self.root_dir / "models" / "best.onnx"',
            '                        model_sel = "models/best.onnx"',
            '                    model_sel = resolved_rel or "models/best.onnx"',
        )
        for anchor in web_anchors:
            self.assertEqual(web_py.count(anchor), 1, f"web_ui.py 打包锚点未精确命中 1 次:\n{anchor}")

        html_anchors = (
            '<div class="brain-zone-switch" id="brainZoneSwitch" role="group" aria-label="组队模式">',
            '<label id="lblModelSelect" for="selModel">单人兜底模型</label>',
            '<div class="dock-coop-sec" id="coopCompareSection">',
            "<body>",
            'const soloPackage = document.body.dataset.soloPackage === "true";',
            'const next = !soloPackage && zone === "coop" ? "coop" : "solo";',
            'function hasSpecialistOptions() {',
            'pivotSoloOpt.value = "pivot_solo";',
            'autoOpt.value = "auto";',
        )
        for anchor in html_anchors:
            self.assertEqual(html.count(anchor), 1, f"ui/index.html 打包锚点未精确命中 1 次:\n{anchor}")


if __name__ == "__main__":
    unittest.main()
