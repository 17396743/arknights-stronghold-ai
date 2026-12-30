"""
Milestone M4 主控集成、CLI 与 Web API 路由端到端回归测试（test_integration_packet_advisor.py）。
覆盖：
  1. run_live.py CLI 参数解析与 packet_fast 模式下 advisor / dry / check 回放端到端刷出 ai_memory_state.json
     （断言 confirm_view_clicks == 0、post_action_verify_calls == 0、ocr_calls == 0，且含预测与手操建议）；
  2. agent/main.py build_ai_memory_snapshot 向后兼容富化与异常安全降级；
  3. web_ui.py GET /api/overlay-state（冷启动空态与回放实况态）、GET /api/overlay/status、
     POST /api/overlay/config、POST /api/overlay/toggle、GET /api/theme-asset（临时目录回退与白名单/穿越拦截）、
     start_task 校验 perception_mode 与非法 packet_source 拦截；
  4. web_ui.py 与本测试文件零裸 ASCII 波浪号红线校验。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
RL_DIR = WORKSPACE / "stronghold_rl_ai"
for _p in (str(ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_live  # noqa: E402
import web_ui  # noqa: E402
from agent.main import StrongholdAgentController  # noqa: E402
from agent.packet_capture import LINKTYPE_NULL  # noqa: E402
from agent.vision import DetailPanelReading, LiveScreenState, ShopSlotReading  # noqa: E402


def _http_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _ip_checksum(hdr: bytes) -> int:
    if len(hdr) % 2 == 1:
        hdr += b"\x00"
    total = sum(struct.unpack("!%dH" % (len(hdr) // 2), hdr))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return total ^ 0xFFFF


def _build_null_tcp_pcap(payload: bytes) -> bytes:
    tcp_hdr = struct.pack("!HHIIHHHH", 19850, 52000, 1000, 1, 0x5018, 65535, 0, 0)
    total_len = 20 + len(tcp_hdr) + len(payload)
    pseudo = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, total_len, 1, 0, 64, 6, 0,
        socket.inet_aton("127.0.0.1"), socket.inet_aton("127.0.0.1"),
    )
    csum = _ip_checksum(pseudo)
    ip_pkt = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, total_len, 1, 0, 64, 6, csum,
        socket.inet_aton("127.0.0.1"), socket.inet_aton("127.0.0.1"),
    ) + tcp_hdr + payload
    frame = struct.pack("<I", 2) + ip_pkt
    ghdr = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, LINKTYPE_NULL)
    phdr = struct.pack("<IIII", 1700000000, 0, len(frame), len(frame))
    return ghdr + phdr + frame


def _write_sample_jsonl(path: Path) -> None:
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


class _DummyProc:
    def __init__(self, pid: int = 42424) -> None:
        self.pid = pid
        self.stdout = None
        self._terminated = False
        self.terminated_calls = 0

    def poll(self):
        return 0 if self._terminated else None

    def terminate(self) -> None:
        self.terminated_calls += 1
        self._terminated = True

    def kill(self) -> None:
        self._terminated = True

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self._terminated = True
        return 0


class IntegrationPacketAdvisorTests(unittest.TestCase):
    def test_redlines_no_ascii_tilde_in_web_ui_and_this_test(self) -> None:
        web_src = (ROOT / "web_ui.py").read_text(encoding="utf-8")
        run_src = (ROOT / "run_live.py").read_text(encoding="utf-8")
        this_src = Path(__file__).read_text(encoding="utf-8")
        self.assertNotIn("\x7e", web_src)
        self.assertNotIn("\x7e", this_src)
        self.assertIn("--perception-mode", run_src)
        self.assertIn("--packet-source", run_src)

    def test_run_live_cli_packet_fast_advisor_and_dry_replay_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt_dir = Path(td) / "rt"
            rt_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = Path(td) / "sample_match.jsonl"
            _write_sample_jsonl(jsonl_path)

            with mock.patch.dict(
                os.environ,
                {"STRONGHOLD_TEST_RUNTIME": str(rt_dir), "STRONGHOLD_TEST_NO_DEVICES": "1"},
            ), mock.patch.object(
                run_live, "_register_local_resource", side_effect=AssertionError("packet_fast 不得注册 OCR 资源")
            ), mock.patch.object(
                run_live, "_connect_target", side_effect=AssertionError("advisor/dry 零触控不应连接设备")
            ):
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "run_live.py",
                        "--mode", "advisor",
                        "--perception-mode", "packet_fast",
                        "--packet-source", f"replay://{jsonl_path}",
                        "--brain", "rule",
                    ],
                ):
                    rc_adv = run_live.main()
                self.assertEqual(rc_adv, 0)

                state_file = rt_dir / "debug" / "ai_memory_state.json"
                self.assertTrue(state_file.is_file(), "advisor 回放后必须写出 ai_memory_state.json")
                snap = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(snap["perception_mode"], "packet_fast")
                self.assertEqual(snap["packet_status"]["state"], "active_plaintext")
                self.assertEqual(snap["packet_trace"]["confirm_view_clicks"], 0)
                self.assertEqual(snap["packet_trace"]["post_action_verify_calls"], 0)
                self.assertEqual(snap["packet_trace"]["ocr_calls"], 0)
                self.assertEqual(snap["match"]["map_id"], "m01")
                self.assertEqual(snap["ocr"]["round"], 4)
                self.assertEqual(snap["ocr"]["money"], 12)
                self.assertIsInstance(snap["battle_prediction"], dict)
                self.assertGreaterEqual(snap["battle_prediction"]["win_prob"], 0.0)
                self.assertLessEqual(snap["battle_prediction"]["win_prob"], 1.0)
                self.assertIsInstance(snap["hand_advice"], dict)
                from agent.model_registry import BUNDLED_POLICIES
                advice = snap["hand_advice"]
                self.assertEqual(advice["engine_name"], "啊噗噜派 0.6")
                if "uabq_gf_split" in BUNDLED_POLICIES:
                    self.assertGreaterEqual(len(advice["advices"]), 1)
                    self.assertLessEqual(len(advice["advices"]), 3)
                    self.assertFalse(advice.get("notice"))
                else:
                    self.assertEqual(advice["advices"], [])
                    self.assertIn("未安装啊噗噜派", advice["notice"])
                    self.assertIsNone(advice.get("ready_rank"))
                    self.assertIsNone(advice.get("ready_probability"))
                self.assertIn(snap["exusiai_mood"], ("idle", "battle", "alert", "victory"))

                # dry 模式 + pcap:// 回放同样零 OCR / 零点查
                pcap_path = Path(td) / "sample_loopback.pcap"
                line = json.dumps(
                    {
                        "seq": 1,
                        "kind": "round_sync",
                        "payload": {
                            "round": 5,
                            "map_id": "m01",
                            "money": 9,
                            "level": 3,
                            "hp": 22,
                            "units": [{"col": 3, "row": 1, "name": "能天使", "facing": "right"}],
                        },
                    },
                    ensure_ascii=False,
                ).encode("utf-8") + b"\n"
                pcap_path.write_bytes(_build_null_tcp_pcap(line))
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "run_live.py",
                        "--mode", "dry",
                        "--perception-mode", "packet_fast",
                        "--packet-source", f"pcap://{pcap_path}",
                        "--brain", "rule",
                    ],
                ):
                    rc_dry = run_live.main()
                self.assertEqual(rc_dry, 0)
                snap_dry = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(snap_dry["ocr"]["round"], 5)
                self.assertEqual(snap_dry["packet_trace"]["confirm_view_clicks"], 0)
                self.assertEqual(snap_dry["packet_trace"]["post_action_verify_calls"], 0)
                self.assertEqual(snap_dry["packet_trace"]["ocr_calls"], 0)

    def test_build_ai_memory_snapshot_enriches_advisor_and_degrades_safely(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbg = Path(td) / "debug"
            ctrl = StrongholdAgentController(
                preview_path=dbg / "last_self_check.png",
                control_path=dbg / "manual_control.json",
                state_path=dbg / "ai_memory_state.json",
                override_path=dbg / "memory_override.json",
            )
            brain = ctrl._get_brain("rule", "rule:auto")
            ctrl.match_map_id = "m01"
            ctrl.board_unit_records = {(3, 1): "能天使"}
            ctrl.board_unit_meta = {
                (3, 1): {"name": "能天使", "elite": False, "facing": "right", "equips": [], "source": "ocr"}
            }
            ctrl.occupied_board_cells = {(3, 1)}
            ctrl._last_live_state = LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                round_num=3,
                money=8,
                level=2,
                hp=25,
                shop_cards={0: ShopSlotReading(slot=0, name="芬", kind="operator", bought=False, price=2)},
            )
            snap = ctrl.build_ai_memory_snapshot(phase="休整期")
            self.assertEqual(snap["perception_mode"], "ocr")
            self.assertIsInstance(snap["battle_prediction"], dict)
            self.assertIsInstance(snap["hand_advice"], dict)
            self.assertIn(snap["exusiai_mood"], ("idle", "battle", "alert", "victory"))

            # 同回合改朝向 / 精锐 / 装备缓存时，_advisor_advice_cache 必须立即失效重算
            advisor_obj = ctrl._get_battle_advisor()
            with mock.patch.object(
                advisor_obj, "advise_hand_play", wraps=advisor_obj.advise_hand_play
            ) as spy_advise:
                # 未变更状态再次读取：命中缓存（0 次调用）
                ctrl.build_ai_memory_snapshot(phase="休整期")
                self.assertEqual(spy_advise.call_count, 0)

                # 仅修改棋盘干员朝向：缓存失效，触发重算
                ctrl.board_unit_meta[(3, 1)]["facing"] = "left"
                ctrl.build_ai_memory_snapshot(phase="休整期")
                self.assertEqual(spy_advise.call_count, 1)

                # 仅修改棋盘干员精锐态：缓存失效，触发重算
                ctrl.board_unit_meta[(3, 1)]["elite"] = True
                ctrl.build_ai_memory_snapshot(phase="休整期")
                self.assertEqual(spy_advise.call_count, 2)

                # 仅修改装备栏缓存：缓存失效，触发重算
                ctrl._inspected_equip_cache[0] = DetailPanelReading(
                    name="老旧铁锤", kind="equipment", confidence=1.0, equip_role="dps", elite=0
                )
                ctrl._last_detected_equip_occ = [0]
                ctrl.build_ai_memory_snapshot(phase="休整期")
                self.assertEqual(spy_advise.call_count, 3)

            # 异常安全降级：即使 advisor 抛异常也绝不破坏原有快照结构
            with mock.patch.object(ctrl, "_get_battle_advisor", side_effect=RuntimeError("boom")):
                snap_safe = ctrl.build_ai_memory_snapshot(phase="休整期")
                self.assertIn("board", snap_safe)
                self.assertIn("ocr", snap_safe)
                self.assertEqual(snap_safe["perception_mode"], "ocr")

    def test_live_channel_uses_the_current_child_start_time(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctrl = web_ui.StrongholdWebController(root_dir=root)
            replay = root / "synthetic.jsonl"
            replay.write_text("", encoding="utf-8")
            proc = _DummyProc()
            config = {
                "mode": "advisor", "brain": "rule", "perception_mode": "packet_fast",
                "packet_source": f"replay://{replay}", "reset_memory": False,
            }
            packet = {"state": "error", "last_error": "测试用异常"}
            snap = {"perception_mode": "packet_fast", "packet_status": packet, "ocr": {"round": 15}}
            with mock.patch("web_ui.subprocess.Popen", return_value=proc), \
                    mock.patch.object(ctrl, "_pump_process_output"), \
                    mock.patch.object(ctrl, "get_ai_memory_state", return_value=snap):
                ok, message = ctrl.start_task(config)
                self.assertTrue(ok, message)
                try:
                    start = ctrl._task_started_at
                    self.assertIsNotNone(start)
                    for ts in (None, "unknown", "NaN", "inf", start - 0.001):
                        with self.subTest(ts=ts):
                            snap["ts"] = ts
                            status = ctrl.get_status()
                            self.assertIsNone(status["live_packet_status"])
                            self.assertEqual(status["ai_memory"]["packet_status"], packet)
                            self.assertIsNone(ctrl.get_overlay_state()["packet_status"])
                    snap["ts"] = start
                    self.assertEqual(ctrl.get_status()["live_packet_status"], packet)
                    self.assertEqual(ctrl.get_overlay_state()["packet_status"], packet)
                    snap["perception_mode"] = "ocr"
                    self.assertIsNone(ctrl.get_status()["live_packet_status"])
                    snap["perception_mode"] = "packet_fast"
                    proc.terminate()
                    self.assertIsNone(ctrl.get_overlay_state()["packet_status"])
                    self.assertIsNone(ctrl.get_status()["live_packet_status"])
                finally:
                    ctrl.stop_task()

    def test_web_ui_overlay_routes_theme_assets_and_start_task_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ui" / "assets").mkdir(parents=True, exist_ok=True)
            (root / "ui" / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
            (root / "debug").mkdir(parents=True, exist_ok=True)
            (root / "presets").mkdir(parents=True, exist_ok=True)
            (root / "models").mkdir(parents=True, exist_ok=True)
            (root / "overlay_window.py").write_text("# stub\n", encoding="utf-8")

            custom_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6"/></svg>'
            (root / "ui" / "assets" / "exusiai_idle.svg").write_text(custom_svg, encoding="utf-8")
            (root / "ui" / "assets" / "evil_outside.svg").write_text(custom_svg, encoding="utf-8")

            # 另建临时 bundled _ROOT，验证当 ctrl.ui_dir/assets 缺失时回退读取 _ROOT/ui/assets
            bundled_root = Path(td) / "bundled"
            (bundled_root / "ui" / "assets").mkdir(parents=True, exist_ok=True)
            fallback_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect width="24" height="24"/></svg>'
            (bundled_root / "ui" / "assets" / "exusiai_victory.svg").write_text(fallback_svg, encoding="utf-8")

            ctrl = web_ui.StrongholdWebController(root_dir=root)
            srv = web_ui.create_server("127.0.0.1", 0, controller=ctrl)
            port = int(srv.server_address[1])
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            opener = _http_opener()
            base = f"http://127.0.0.1:{port}"
            local_headers = {"Origin": base, "Content-Type": "application/json"}

            try:
                # 1. GET /api/overlay-state 冷启动空态
                with opener.open(f"{base}/api/overlay-state", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    cold = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(cold["empty"])
                self.assertEqual(cold["map_id"], "")
                self.assertEqual(cold["routes"], [])
                self.assertEqual(cold["board_cells"], [])
                self.assertIsNone(cold["battle_prediction"])
                self.assertIsNone(cold["hand_advice"])
                self.assertEqual(cold["exusiai_mood"], "idle")
                self.assertEqual(cold["perception_mode"], "ocr")
                self.assertEqual(cold["overlay_config"]["offset_x"], 0)
                self.assertEqual(cold["overlay_config"]["offset_y"], 0)
                self.assertTrue(cold["overlay_config"]["click_through"])

                # 2. 写入回放生成的 ai_memory_state.json 后，GET /api/overlay-state 返回实况数据与路线
                jsonl_path = Path(td) / "live_replay.jsonl"
                _write_sample_jsonl(jsonl_path)
                with mock.patch.dict(
                    os.environ,
                    {"STRONGHOLD_TEST_RUNTIME": str(root), "STRONGHOLD_TEST_NO_DEVICES": "1"},
                ):
                    rc = run_live.run_task(
                        "advisor",
                        brain_mode="rule",
                        perception_mode="packet_fast",
                        packet_source=f"replay://{jsonl_path}",
                    )
                self.assertEqual(rc, 0)

                with opener.open(f"{base}/api/overlay-state", timeout=5) as resp:
                    live_st = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(live_st["empty"])
                self.assertEqual(live_st["map_id"], "m01")
                self.assertTrue(live_st["map_locked"])
                self.assertGreaterEqual(len(live_st["routes"]), 1)
                self.assertEqual(len(live_st["board_cells"]), 28)
                self.assertEqual(live_st["perception_mode"], "packet_fast")
                self.assertEqual(live_st["packet_trace"]["ocr_calls"], 0)
                self.assertIsInstance(live_st["battle_prediction"], dict)
                self.assertIsInstance(live_st["hand_advice"], dict)

                # 3. GET /api/overlay/status（含缺少 PySide6 时安全返回 available=False）
                with mock.patch.object(web_ui, "_check_overlay_available", return_value=False):
                    with opener.open(f"{base}/api/overlay/status", timeout=5) as resp:
                        st_no_qt = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(st_no_qt["available"])
                    self.assertFalse(st_no_qt["running"])

                    req_tog_fail = urllib.request.Request(
                        f"{base}/api/overlay/toggle", data=b"{}", headers=local_headers, method="POST"
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        opener.open(req_tog_fail, timeout=5)
                    self.assertEqual(ctx.exception.code, 503)

                # 4. POST /api/overlay/config 校验与持久化 + 跨站 Origin 拦截
                req_bad_origin = urllib.request.Request(
                    f"{base}/api/overlay/config",
                    data=json.dumps({"offset_x": 10}).encode("utf-8"),
                    headers={"Origin": "http://evil.example", "Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_org:
                    opener.open(req_bad_origin, timeout=5)
                self.assertEqual(ctx_org.exception.code, 403)

                req_bad_val = urllib.request.Request(
                    f"{base}/api/overlay/config",
                    data=json.dumps({"offset_x": "bad"}).encode("utf-8"),
                    headers=local_headers,
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_val:
                    opener.open(req_bad_val, timeout=5)
                self.assertEqual(ctx_val.exception.code, 400)

                req_cfg = urllib.request.Request(
                    f"{base}/api/overlay/config",
                    data=json.dumps(
                        {"offset_x": 14, "offset_y": -6, "click_through": False, "target_filter": "MuMu"}
                    ).encode("utf-8"),
                    headers=local_headers,
                    method="POST",
                )
                with opener.open(req_cfg, timeout=5) as resp:
                    cfg_resp = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(cfg_resp["ok"])
                self.assertEqual(cfg_resp["config"]["offset_x"], 14)
                self.assertEqual(cfg_resp["config"]["offset_y"], -6)
                self.assertFalse(cfg_resp["config"]["click_through"])
                self.assertEqual(cfg_resp["config"]["target_filter"], "MuMu")
                self.assertTrue((root / "debug" / "overlay_config.json").is_file())

                # 即时反映到 /api/overlay/status 与 /api/overlay-state（热同步）
                with opener.open(f"{base}/api/overlay/status", timeout=5) as resp:
                    st_after_cfg = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st_after_cfg["offset_x"], 14)
                self.assertEqual(st_after_cfg["offset_y"], -6)
                self.assertFalse(st_after_cfg["click_through"])
                self.assertEqual(st_after_cfg["target_filter"], "MuMu")

                with opener.open(f"{base}/api/overlay-state", timeout=5) as resp:
                    ov_after_cfg = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ov_after_cfg["overlay_config"]["offset_x"], 14)
                self.assertEqual(ov_after_cfg["overlay_config"]["offset_y"], -6)
                self.assertFalse(ov_after_cfg["overlay_config"]["click_through"])
                self.assertEqual(ov_after_cfg["overlay_config"]["target_filter"], "MuMu")

                # 5. POST /api/overlay/toggle 启停子进程
                dummy_overlay = _DummyProc()
                with mock.patch.object(web_ui, "_check_overlay_available", return_value=True), mock.patch(
                    "web_ui.subprocess.Popen", return_value=dummy_overlay
                ) as popen_mock:
                    req_on = urllib.request.Request(
                        f"{base}/api/overlay/toggle", data=b"{}", headers=local_headers, method="POST"
                    )
                    with opener.open(req_on, timeout=5) as resp:
                        on_resp = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(on_resp["ok"])
                    self.assertTrue(on_resp["running"])
                    launched_cmd = popen_mock.call_args.args[0]
                    self.assertIn("--offset-x", launched_cmd)
                    self.assertEqual(launched_cmd[launched_cmd.index("--offset-x") + 1], "14")
                    self.assertEqual(launched_cmd[launched_cmd.index("--offset-y") + 1], "-6")

                    req_off = urllib.request.Request(
                        f"{base}/api/overlay/toggle", data=b"{}", headers=local_headers, method="POST"
                    )
                    with opener.open(req_off, timeout=5) as resp:
                        off_resp = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(off_resp["ok"])
                    self.assertFalse(off_resp["running"])
                    self.assertEqual(dummy_overlay.terminated_calls, 1)

                # 6. GET /api/theme-asset 白名单、临时目录回退与路径穿越拦截
                with opener.open(f"{base}/api/theme-asset?name=exusiai_idle.svg", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("image/svg+xml", resp.headers.get("Content-Type", ""))
                    self.assertIn("<svg", resp.read().decode("utf-8"))

                with mock.patch.object(web_ui, "_ROOT", bundled_root):
                    with opener.open(f"{base}/api/theme-asset?name=exusiai_victory.svg", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn("<rect", resp.read().decode("utf-8"))

                for bad_name, expected_code in (
                    ("evil_outside.svg", 400),
                    ("../web_ui.py", 400),
                    ("pl_halo_emblem.svg", 404),  # 白名单内但磁盘未放置时返回 404
                ):
                    with mock.patch.object(web_ui, "_ROOT", bundled_root):
                        with self.assertRaises(urllib.error.HTTPError) as ctx_ta:
                            opener.open(f"{base}/api/theme-asset?name={bad_name}", timeout=5)
                        self.assertEqual(ctx_ta.exception.code, expected_code)

                # 7. start_task 校验 perception_mode / advisor / packet_source 白名单防注入
                captured: list[list[str]] = []
                with mock.patch(
                    "web_ui.subprocess.Popen",
                    side_effect=lambda cmd, **kw: (captured.append(list(cmd)), _DummyProc())[1],
                ):
                    ok_adv, msg_adv = ctrl.start_task(
                        {
                            "mode": "advisor",
                            "brain": "rule",
                            "perception_mode": "packet_fast",
                            "packet_source": f"replay://{jsonl_path}",
                        }
                    )
                    self.assertTrue(ok_adv, msg_adv)
                    self.assertEqual(captured[-1][captured[-1].index("--mode") + 1], "advisor")
                    self.assertEqual(captured[-1][captured[-1].index("--perception-mode") + 1], "packet_fast")
                    self.assertEqual(
                        captured[-1][captured[-1].index("--packet-source") + 1], f"replay://{jsonl_path}"
                    )
                    ctrl.stop_task()

                for bad_payload in (
                    {"mode": "advisor", "brain": "rule", "perception_mode": "frida_hook"},
                    {"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast", "packet_source": "http://evil.com/p"},
                    {"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast", "packet_source": "udp://127.0.0.1:19850; calc.exe"},
                    {"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast", "packet_source": "replay://"},
                    {"mode": "advisor", "brain": "rule", "perception_mode": "packet_fast", "packet_source": "replay://" + ("a" * 600)},
                ):
                    ok_bad, _ = ctrl.start_task(bad_payload)
                    self.assertFalse(ok_bad, f"非法参数必须被拒绝: {bad_payload}")
            finally:
                ctrl.stop_task()
                ctrl.stop_overlay()
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
