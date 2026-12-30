"""
Milestone M5 能天使（Exusiai）主题、Q 版矢量素材与前端联动单元测试与无头渲染核验。
覆盖：
  1. docs/EXUSIAI_THEME_ASSETS.md 与 5 个原创 Q 版矢量 SVG 合规/XML/viewBox 校验；
  2. ui_sources.py 全资源红线（零裸 ASCII 波浪号、零 transition: all、零 aria-controls=）、
     #selBrain 选项锁定与 build_portable_release.py 精确锚点完整性；
  3. node --check（若可用）全 JS 语法核查；
  4. PySide6 QWebEngineView 离屏真实加载控制台页面（1440×900 与 1280×800）：
     - 零 Console Error / 零 404 / 所有 <img> naturalWidth > 0 / 零水平滚动条；
     - 感知模式切换（OCR <-> 抓包快速）、加密流一键切回 OCR、advisor 模式、
       日志主视图、局内战斗预测和手操建议坐标、独立悬浮窗开关。
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.parse import parse_qs, urlparse
import xml.etree.ElementTree as ET

from ui_sources import workbench_sources

MAA_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = MAA_ROOT.parent
UI_DIR = MAA_ROOT / "ui"
ASSETS_DIR = UI_DIR / "assets"
DOC_PATH = WORKSPACE_ROOT / "docs" / "EXUSIAI_THEME_ASSETS.md"

for _p in (str(MAA_ROOT), str(WORKSPACE_ROOT / "stronghold_rl_ai")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SVG_ASSETS: tuple[str, ...] = (
    "pl_halo_emblem.svg",
    "exusiai_idle.svg",
    "exusiai_battle.svg",
    "exusiai_alert.svg",
    "exusiai_victory.svg",
)
PNG_ASSETS: tuple[str, ...] = (
    "pl_halo_emblem.png",
    "exusiai_idle.png",
    "exusiai_battle.png",
    "exusiai_alert.png",
    "exusiai_victory.png",
)


class TestExusiaiThemeUi(unittest.TestCase):
    """能天使主题资产、合规说明、前端契约与无头渲染核验。"""

    def test_assets_and_compliance_documentation(self) -> None:
        self.assertTrue(DOC_PATH.is_file(), f"缺少合规说明文档: {DOC_PATH}")
        doc = DOC_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\x7e", doc)
        for token in (
            "鹰角网络",
            "Hypergryph",
            "非商业",
            "能天使",
            "pl_halo_emblem.svg",
            "exusiai_idle.svg",
            "exusiai_battle.svg",
            "exusiai_alert.svg",
            "exusiai_victory.svg",
        ):
            self.assertIn(token, doc, f"合规文档缺少关键字: {token}")

        for fname in SVG_ASSETS:
            fp = ASSETS_DIR / fname
            self.assertTrue(fp.is_file(), f"缺少原创矢量资产: {fp}")
            raw = fp.read_text(encoding="utf-8")
            self.assertNotIn("\x7e", raw, f"{fname} 存在裸波浪号")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), f"{fname} 根节点非 svg: {root.tag}")
            self.assertTrue(root.attrib.get("viewBox"), f"{fname} 缺少 viewBox")
            elems = [
                el for el in root.iter()
                if el.tag.rsplit("}", 1)[-1] in ("path", "circle", "ellipse", "rect", "polygon")
            ]
            self.assertGreaterEqual(len(elems), 6, f"{fname} 矢量图形元素过少: {len(elems)}")

        for pname in PNG_ASSETS:
            pfp = ASSETS_DIR / pname
            self.assertTrue(pfp.is_file(), f"缺少 Q 版头像 PNG 资产: {pfp}")
            self.assertTrue(pfp.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"{pname} 非合法 PNG")

    def test_frontend_redlines_anchors_and_exusiai_controls(self) -> None:
        all_ui = workbench_sources(UI_DIR)
        this_py = Path(__file__).read_text(encoding="utf-8")

        self.assertIn("exusiai.css", (UI_DIR / "index.html").read_text(encoding="utf-8"))
        self.assertIn("advisor.js", (UI_DIR / "index.html").read_text(encoding="utf-8"))
        self.assertNotIn("\x7e", all_ui, "ui/* 中严禁出现裸 ASCII 波浪号")
        self.assertNotIn("\x7e", this_py, "测试文件中严禁出现裸 ASCII 波浪号")
        self.assertNotIn("transition: all", all_ui, "ui/* 中严禁出现 transition: all")
        self.assertNotIn("aria-controls=", all_ui, "ui/* 中严禁出现 aria-controls=")

        # #selBrain 选项必须严格保持 ["onnx", "astra", "nana", "mcp"]
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        m_sel = re.search(r'<select\s+id="selBrain"[^>]*>(.*?)</select>', html, flags=re.S)
        self.assertIsNotNone(m_sel)
        opts = re.findall(r'<option\s+value="([^"]+)"', m_sel.group(1))
        self.assertEqual(opts, ["onnx", "astra", "nana", "mcp"])

        # 精确单次命中锚点与必含/禁含契约
        self.assertIn("<title>卫戍助手 · 作战台</title>", html)
        self.assertIn("<h1>卫戍助手</h1>", html)
        exact_once_anchors = (
            '<div class="brain-zone-switch" id="brainZoneSwitch" role="group" aria-label="对局模式">',
            '<label id="lblModelSelect" for="selModel">通用 AI 模型</label>',
            '<div class="dock-coop-sec" id="coopCompareSection">',
            "<body>",
            'const soloPackage = document.body.dataset.soloPackage === "true";',
            'const next = !soloPackage && zone === "coop" ? "coop" : "solo";',
            '<script src="/ui/workbench.js"></script>',
        )
        for anchor in exact_once_anchors:
            self.assertEqual(all_ui.count(anchor), 1, f"精确锚点计数异常 ({all_ui.count(anchor)} != 1): {anchor}")

        for req in (
            "chkAutoPickStrategy",
            "阿戈尔",
            "/api/start",
            "ALPHAARK_BLOODWOLF_ID",
            "validateAlphaArkStart",
            "portable_default",
            "play_mode: playMode",
            "strategy_fallbacks",
            "exusiaiMascotCard",
            "exusiaiAvatarImg",
            "perceptionSwitch",
            "btnPerceptOcr",
            "btnPerceptPacket",
            "packetProbeCard",
            "packetProbeBadge",
            "packetProbeSummary",
            "btnProbeRefresh",
            "packetPresetSwitch",
            "btnPktAuto",
            "btnPktEtw",
            "btnPktNpc",
            "packetAdvancedFold",
            "inpPacketSource",
            "packetStatusBar",
            "btnFallbackOcr",
            "live://auto",
            "live://etw",
            "live://npcap",
            "/api/packet/probe",
            "btnOverlayToggle",
            "advisorPanel",
            "advisorList",
            "consoleApp",
            "workbench.js",
            "workbench.css",
            "logSearch",
            'data-mode="advisor"',
        ):
            self.assertIn(req, all_ui, f"前端缺少必需控件或符号: {req}")

        for forb in (
            "memBoardGrid", "twinAdviceSvg", "tacticalTwin", "renderLiveBoardTwin",
            "btnSyncModel",
            "/api/sync-model",
            "chkCoopModelHandoff",
            "--no-model-handoff",
            "严格锁定复奏",
            'pivotCoopOpt.value = "pivot_coop"',
        ):
            self.assertNotIn(forb, all_ui, f"前端出现禁用字符串: {forb}")

    def test_all_ui_js_syntax_with_node_if_available(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("当前环境未安装 node")
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "node_check.log"
            for js_file in sorted(UI_DIR.glob("*.js")):
                with out_path.open("w", encoding="utf-8") as fp:
                    proc = subprocess.run(
                        [node_bin, "--check", str(js_file)],
                        stdin=subprocess.DEVNULL,
                        stdout=fp,
                        stderr=subprocess.STDOUT,
                        timeout=10,
                    )
                err_txt = out_path.read_text(encoding="utf-8", errors="replace")
                self.assertEqual(proc.returncode, 0, f"{js_file.name} JS 语法错误:\n{err_txt}")

    def test_advisor_snapshot_authority_and_overlay_fallback(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("当前环境未安装 node")

        vm_script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const code = fs.readFileSync(process.argv[1], "utf8");

function makeStubEl() {
  const classes = new Set();
  return {
    textContent: "",
    title: "",
    className: "",
    hidden: false,
    innerHTML: "",
    src: "",
    dataset: {},
    classList: {
      add(...items) { items.forEach(x => classes.add(x)); },
      remove(...items) { items.forEach(x => classes.delete(x)); },
      toggle(name, force) {
        const on = force === undefined ? !classes.has(name) : Boolean(force);
        if (on) classes.add(name); else classes.delete(name);
        return on;
      },
      contains(name) { return classes.has(name); },
    },
  };
}

// 1) 极简沙盒校验：仅提供 byId(advisorBasisPill, advWinProb, advisorEngineTag), latestAdvisorData, currentPerceptionMode
const minEls = {
  advisorBasisPill: makeStubEl(),
  advWinProb: makeStubEl(),
  advisorEngineTag: makeStubEl(),
};
const minCtx = vm.createContext({
  byId: id => minEls[id] || null,
  latestAdvisorData: null,
  currentPerceptionMode: "ocr",
});
vm.runInContext(code, minCtx);

const memR1Empty = {
  ocr: { round: 1, is_rest_phase: true },
  match: { map_id: "m01" },
  battle_prediction: null,
  hand_advice: null,
};
const ovR14Stale = {
  round: 14,
  map_id: "m12",
  battle_prediction: { round_num: 14, win_prob: 0.99, projected_hp_after: 9 },
  hand_advice: {
    round_num: 14,
    engine_name: "old-R14",
    advices: [{ rank: 1, kind: "buy", title: "购买旧局干员", confidence: 0.9 }],
  },
  exusiai_mood: "victory",
  packet_status: { state: "active_plaintext", plaintext_events: 8 },
};

// 跨局晚到旧 ov 不得覆盖已明确清空的 R1 mem
minCtx.renderBattleAdvisor(memR1Empty, ovR14Stale);
assert.equal(minEls.advisorBasisPill.textContent, "等待对局数据");
assert.equal(minEls.advWinProb.textContent, "-");
assert.equal(minEls.advisorEngineTag.textContent, "影子推演");
assert.equal(minCtx.latestAdvisorData, null);
assert.equal(minCtx.inferExusiaiMood(memR1Empty, ovR14Stale), "idle");

// 2) 含吉祥物与抓包状态栏的联动沙盒校验
const els = {
  advisorBasisPill: makeStubEl(),
  advWinProb: makeStubEl(),
  advisorEngineTag: makeStubEl(),
  exusiaiMascotCard: makeStubEl(),
  exusiaiAvatarImg: makeStubEl(),
  exusiaiMoodTag: makeStubEl(),
  exusiaiSpeech: makeStubEl(),
  packetStatusBar: makeStubEl(),
  packetStatusText: makeStubEl(),
};
const ctx = vm.createContext({
  byId: id => els[id] || null,
  latestAdvisorData: null,
  latestAiMemory: null,
  latestOverlayState: ovR14Stale,
  currentPerceptionMode: "ocr",
});
vm.runInContext(code, ctx);

// 跨局：吉祥物与顾问同步清空，迟到的悬浮窗数据不得重新点亮实时通道。
ctx.syncAdvisorWithMemory(memR1Empty);
assert.equal(els.advisorBasisPill.textContent, "等待对局数据");
assert.equal(els.advWinProb.textContent, "-");
assert.equal(els.advisorEngineTag.textContent, "影子推演");
assert.equal(els.exusiaiMoodTag.textContent, "待命中");
assert.equal(els.exusiaiMascotCard.classList.contains("mood-idle"), true);
assert.equal(els.exusiaiMascotCard.classList.contains("mood-victory"), false);
assert.equal(els.packetStatusBar.hidden, true);
assert.doesNotMatch(els.packetStatusText.textContent, /已处理 8 帧/);
ctx.currentPerceptionMode = "packet_fast";
const runningTask = {status: "running", config: {perception_mode: "packet_fast"}};
ctx.syncPacketTask({...runningTask, live_packet_status: ovR14Stale.packet_status});
assert.equal(els.packetStatusBar.hidden, false);
assert.match(els.packetStatusText.textContent, /已处理 8 帧/);
ctx.syncPacketTask({...runningTask, live_packet_status: null, ai_memory: ovR14Stale});
assert.match(els.packetStatusText.textContent, /等待本次任务/);
ctx.syncPacketTask(null);
assert.match(els.packetStatusText.textContent, /服务断开/);
ctx.syncPacketTask({status: "running", config: {perception_mode: "ocr"}, ai_memory: ovR14Stale});
assert.match(els.packetStatusText.textContent, /当前任务使用 OCR/);
ctx.syncPacketTask({status: "idle", ai_memory: ovR14Stale});
ctx.syncAdvisorWithMemory(memR1Empty);
assert.match(els.packetStatusText.textContent, /待命中/);
ctx.currentPerceptionMode = "ocr";

// 同轮同图显式 null：不得被异步旧 ov 填回
const memR14ExplicitNull = {
  ocr: { round: 14, is_rest_phase: true },
  match: { map_id: "m12" },
  battle_prediction: null,
  hand_advice: null,
};
ctx.renderBattleAdvisor(memR14ExplicitNull, ovR14Stale);
ctx.renderExusiaiMascot(memR14ExplicitNull, ovR14Stale);
assert.equal(els.advisorBasisPill.textContent, "等待对局数据");
assert.equal(els.advWinProb.textContent, "-");
assert.equal(els.advisorEngineTag.textContent, "影子推演");
assert.equal(ctx.latestAdvisorData, null);
assert.equal(ctx.inferExusiaiMood(memR14ExplicitNull, ovR14Stale), "idle");
assert.equal(els.exusiaiMoodTag.textContent, "待命中");

// 部分清空 & 新预测不配旧建议（hand_advice 显式 null 或未提供该键，均不得拼旧建议/旧情绪）
const predR1New = {
  round_num: 1,
  win_prob: 0.58,
  expected_hp_loss: 1.5,
  projected_hp_after: 23.5,
  combat_power_score: 36,
};
const ovR1OldAdvice = {
  round: 1,
  map_id: "m01",
  battle_prediction: { round_num: 1, win_prob: 0.96, projected_hp_after: 25, combat_power_score: 88 },
  hand_advice: {
    round_num: 1,
    engine_name: "stale-R1-engine",
    advices: [{ rank: 1, kind: "upgrade", title: "旧升本建议", confidence: 0.8 }],
  },
  exusiai_mood: "victory",
};
for (const memPartial of [
  { ocr: { round: 1, is_rest_phase: true }, match: { map_id: "m01" }, battle_prediction: predR1New, hand_advice: null },
  { ocr: { round: 1, is_rest_phase: true }, match: { map_id: "m01" }, battle_prediction: predR1New },
]) {
  for (const ovCand of [ovR14Stale, ovR1OldAdvice]) {
    ctx.renderBattleAdvisor(memPartial, ovCand);
    ctx.renderExusiaiMascot(memPartial, ovCand);
    assert.equal(els.advisorBasisPill.textContent, "R1 · 轮次加权推演");
    assert.equal(els.advWinProb.textContent, "58%");
    assert.equal(els.advisorEngineTag.textContent, "影子推演");
    assert.equal(ctx.latestAdvisorData, null);
    assert.equal(ctx.inferExusiaiMood(memPartial, ovCand), "battle");
    assert.equal(els.exusiaiMoodTag.textContent, "火力全开");
    assert.doesNotMatch(els.exusiaiSpeech.textContent, /旧升本建议|购买旧局干员|苹果派时间到/);
  }
}

// 反向部分清空：battle_prediction 为 null 但保留新 hand_advice 时，不得填回旧预测或旧情绪
const memAdviceOnly = {
  ocr: { round: 1, is_rest_phase: true },
  match: { map_id: "m01" },
  battle_prediction: null,
  hand_advice: {
    round_num: 1,
    engine_name: "Rule-R1",
    advices: [{ rank: 1, kind: "buy", title: "购买 #2 拜松", confidence: 0.85 }],
  },
};
els.advisorReadyPill = makeStubEl();
ctx.renderBattleAdvisor({ ...memAdviceOnly, hand_advice: {
  ...memAdviceOnly.hand_advice, ready_probability: 0.00284, ready_rank: 15,
}}, ovR1OldAdvice);
assert.equal(els.advisorReadyPill.hidden, false);
assert.equal(els.advisorReadyPill.textContent, "准备 0.28% · 可用候选第 15 名");
ctx.renderBattleAdvisor(memAdviceOnly, ovR1OldAdvice);
assert.equal(els.advisorReadyPill.hidden, true);
assert.equal(els.advisorReadyPill.textContent, "");
ctx.renderExusiaiMascot(memAdviceOnly, ovR1OldAdvice);
assert.equal(els.advisorBasisPill.textContent, "等待对局数据");
assert.equal(els.advWinProb.textContent, "-");
assert.equal(els.advisorEngineTag.textContent, "建议引擎：Rule-R1");
assert.equal(ctx.latestAdvisorData, memAdviceOnly.hand_advice);
assert.equal(ctx.inferExusiaiMood(memAdviceOnly, ovR1OldAdvice), "idle");

// 无 mem 或空内存时：有效 ov 正常单独渲染兜底
for (const emptyMem of [null, undefined, {}, { empty: true }]) {
  ctx.renderBattleAdvisor(emptyMem, ovR14Stale);
  ctx.renderExusiaiMascot(emptyMem, ovR14Stale);
  assert.equal(els.advisorBasisPill.textContent, "R14 · 轮次加权推演");
  assert.equal(els.advWinProb.textContent, "99%");
  assert.equal(els.advisorEngineTag.textContent, "建议引擎：old-R14");
  assert.equal(ctx.latestAdvisorData, ovR14Stale.hand_advice);
  assert.equal(ctx.inferExusiaiMood(emptyMem, ovR14Stale), "victory");
  assert.equal(els.exusiaiMoodTag.textContent, "胜券在握");
}

// 历史内存兼容：未提供顾问字段时，仅同回合且地图未冲突允许回退，跨回合或跨地图均拦截
const legacySame = { ocr: { round: 14, is_rest_phase: true }, match: { map_id: "m12" } };
ctx.renderBattleAdvisor(legacySame, ovR14Stale);
assert.equal(els.advWinProb.textContent, "99%");
assert.equal(els.advisorEngineTag.textContent, "建议引擎：old-R14");
assert.equal(ctx.inferExusiaiMood(legacySame, ovR14Stale), "victory");

for (const legacyConflict of [
  { ocr: { round: 1, is_rest_phase: true }, match: { map_id: "m12" } },
  { ocr: { round: 14, is_rest_phase: true }, match: { map_id: "m01" } },
]) {
  ctx.renderBattleAdvisor(legacyConflict, ovR14Stale);
  ctx.renderExusiaiMascot(legacyConflict, ovR14Stale);
  assert.equal(els.advisorBasisPill.textContent, "等待对局数据");
  assert.equal(els.advWinProb.textContent, "-");
  assert.equal(els.advisorEngineTag.textContent, "影子推演");
  assert.equal(ctx.latestAdvisorData, null);
  assert.equal(ctx.inferExusiaiMood(legacyConflict, ovR14Stale), "idle");
}
"""
        proc = subprocess.run(
            [node_bin, "-e", vm_script, str(UI_DIR / "advisor.js")],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, f"advisor.js 快照隔离回归测试失败:\n{proc.stdout}\n{proc.stderr}")

    def test_headless_qtwebengine_render_and_interactions(self) -> None:
        try:
            import PySide6.QtWebEngineWidgets  # noqa: F401
        except Exception as exc:
            self.skipTest(f"当前环境未提供 PySide6.QtWebEngineWidgets: {exc}")

        from web_ui import StrongholdWebController

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "models").mkdir(parents=True, exist_ok=True)
            (root / "presets").mkdir(parents=True, exist_ok=True)
            (root / "debug").mkdir(parents=True, exist_ok=True)
            ctrl = StrongholdWebController(root_dir=root)
            meta_json = ctrl.get_meta()

            overlay_state_box: dict[str, object] = {
                "empty": False,
                "map_id": "m01",
                "map_locked": True,
                "shop_expanded": True,
                "routes": [],
                "board_cells": [],
                "exusiai_mood": "victory",
                "perception_mode": "packet_fast",
                "packet_status": {
                    "state": "active_plaintext",
                    "source_kind": "local_bridge",
                    "packets_seen": 12,
                    "plaintext_events": 12,
                    "encrypted_packets": 0,
                    "last_error": "",
                    "fallback_recommended": False,
                },
                "battle_prediction": {
                    "round_num": 7,
                    "win_prob": 0.92,
                    "expected_hp_loss": 0.0,
                    "projected_hp_after": 22.0,
                    "projected_clear_prob": 0.88,
                    "combat_power_score": 84.5,
                    "sim_basis": "exact_wave",
                    "key_threats": [
                        {
                            "code": "lane_leak_pressure",
                            "severity": "low",
                            "message": "下路推进较快，注意保持拦截",
                            "lane": "lower",
                        }
                    ],
                    "wave_outcomes": [],
                },
                "hand_advice": {
                    "round_num": 7,
                    "engine_name": "AlphaArk",
                    "advices": [
                        {
                            "rank": 1,
                            "kind": "deploy",
                            "title": "部署 能天使 -> (4,1) 朝左",
                            "confidence": 0.91,
                            "score_delta": 1.85,
                            "reason": "补足高台对空与交叉火力",
                            "win_prob_delta": 0.14,
                            "board_arrow": {
                                "from_kind": "bench",
                                "from_slot": 0,
                                "from_cell": None,
                                "to_cell": [4, 1],
                                "facing": "left",
                            },
                        },
                        {
                            "rank": 2,
                            "kind": "buy",
                            "title": "购买 #1 玛恩纳 (5金)",
                            "confidence": 0.64,
                            "score_delta": 0.42,
                            "reason": "提升地面主力输出",
                            "win_prob_delta": 0.05,
                            "board_arrow": {
                                "from_kind": "shop",
                                "from_slot": 1,
                                "from_cell": None,
                                "to_cell": [3, 2],
                                "facing": "right",
                            },
                        },
                        {
                            "rank": 3,
                            "kind": "upgrade",
                            "title": "升级调度等级至 5 本",
                            "confidence": 0.41,
                            "score_delta": 0.12,
                            "reason": "提前解锁高阶干员池",
                            "win_prob_delta": None,
                            "board_arrow": None,
                        },
                    ],
                    "recommended_placements": [],
                },
            }
            overlay_running_box = {"running": False}
            captured_starts: list[dict[str, object]] = []
            probe_requests: list[str] = []
            probe_payload_box: dict[str, object] = {
                "ok": True,
                "capturer_ready": True,
                "npcap_ready": True,
                "etw_ready": True,
                "is_admin": False,
                "recommended_backend": "etw",
                "recommended_source": "live://etw",
                "recommended_label": "已识别 Meta TUN -> 推荐免驱动 ETW 全网卡",
                "ports_spec": "6000-6009,6100-6109",
                "egress_ip": "198.18.0.1",
                "tun_detected": True,
                "tun_name": "Meta Tunnel",
                "emulator_detected": True,
                "emulator_name": "MuMu12",
                "adapters": [
                    {
                        "index": 82,
                        "name": "Meta Tunnel",
                        "desc": "Clash Meta TUN",
                        "ip": "198.18.0.1",
                        "up": True,
                        "virtual": True,
                        "recommended": True,
                        "backend": "etw",
                    }
                ],
                "error": "",
            }

            class _TestHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:
                    return

                def _send(self, data: bytes, ctype: str, code: int = 200) -> None:
                    self.send_response(code)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def _send_json(self, obj: object, code: int = 200) -> None:
                    self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

                def do_GET(self) -> None:
                    parsed = urlparse(self.path)
                    path = parsed.path
                    if path in ("/", "/index.html"):
                        self._send((UI_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                        return
                    if re.fullmatch(r"/ui/[A-Za-z0-9_-]+\.(?:js|css)", path):
                        name = path.rsplit("/", 1)[1]
                        fp = UI_DIR / name
                        if not fp.is_file():
                            self._send(b"missing", "text/plain", 404)
                            return
                        mime = "text/css" if name.endswith(".css") else "text/javascript"
                        self._send(fp.read_bytes(), mime + "; charset=utf-8")
                        return
                    if path == "/api/theme-asset":
                        qs = parse_qs(parsed.query)
                        name = (qs.get("name") or [""])[0]
                        if name in PNG_ASSETS:
                            self._send((ASSETS_DIR / name).read_bytes(), "image/png")
                            return
                        if name in SVG_ASSETS:
                            self._send((ASSETS_DIR / name).read_bytes(), "image/svg+xml; charset=utf-8")
                            return
                        self._send(b"missing", "text/plain", 404)
                        return
                    if path == "/api/meta":
                        self._send_json(meta_json)
                        return
                    if path == "/api/devices":
                        self._send_json({"ok": True, "win32": [], "adb": [], "message": ""})
                        return
                    if path == "/api/status":
                        self._send_json({
                            "status": "idle",
                            "syncing": False,
                            "config": {},
                            "metrics": {"round": "7", "money": "12", "level": "4", "steps": 2, "last_action": "等待启动"},
                            "manual": ctrl.get_manual_control(),
                            "preset_summary": {"enabled": False, "active_id": "", "count": 0},
                            "active_preset": None,
                            "ai_memory": None,
                            "cache_mb": 0.0,
                            "screenshot_ts": 0,
                            "screenshot_time": "",
                            "last_seq": 0,
                            "log_session": "test-session",
                            "logs": [],
                        })
                        return
                    if path == "/api/packet/probe":
                        probe_requests.append(self.path)
                        self._send_json(probe_payload_box)
                        return
                    if path == "/api/overlay-state":
                        self._send_json(overlay_state_box)
                        return
                    if path == "/api/overlay/status":
                        self._send_json({
                            "available": True,
                            "running": overlay_running_box["running"],
                            "click_through": True,
                            "window_match_kind": "not_found",
                            "error": "",
                        })
                        return
                    self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

                def do_POST(self) -> None:
                    path = urlparse(self.path).path
                    ln = int(self.headers.get("Content-Length") or "0")
                    body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
                    if path == "/api/overlay/toggle":
                        overlay_running_box["running"] = not overlay_running_box["running"]
                        st_obj = {
                            "available": True,
                            "running": overlay_running_box["running"],
                            "click_through": True,
                            "window_match_kind": "not_found",
                            "error": "",
                        }
                        self._send_json({
                            "ok": True,
                            "running": overlay_running_box["running"],
                            "status": st_obj,
                        })
                        return
                    if path == "/api/start":
                        captured_starts.append(body)
                        self._send_json({"ok": True, "message": "ok"})
                        return
                    self._send_json({"ok": True})

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
            port = int(srv.server_address[1])
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()

            probe_script = r"""
import json
import os
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import QEventLoop, QTimer, QUrl
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView

url = sys.argv[1]
out_path = sys.argv[2]
app = QApplication([])
errors = []

class _Page(QWebEnginePage):
    def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
        if int(level) >= 2:
            errors.append(f"console[{level}] {sourceID}:{lineNumber} {message}")

view = QWebEngineView()
page = _Page(view)
view.setPage(page)
view.resize(1440, 900)
view.show()

def run_js(expr, timeout_ms=4000):
    box = []
    loop = QEventLoop()
    wrapped = f"JSON.stringify((() => {{ try {{ return ({expr}); }} catch (e) {{ return {{__js_err: String(e && e.stack || e)}}; }} }})())"
    page.runJavaScript(wrapped, lambda val: (box.append(val), loop.quit()))
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    if not box or box[0] is None:
        return None
    return json.loads(box[0]) if isinstance(box[0], str) else box[0]

def wait_ms(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()

def resize_and_wait(vw, vh):
    view.resize(vw, vh)
    for _ in range(25):
        wait_ms(80)
        dims = run_js("[window.innerWidth, window.innerHeight]")
        if dims == [vw, vh]:
            break
    wait_ms(100)

load_loop = QEventLoop()
loaded = []
view.loadFinished.connect(lambda ok: (loaded.append(bool(ok)), load_loop.quit()))
view.load(QUrl(url))
QTimer.singleShot(10000, load_loop.quit)
load_loop.exec()

# 等待 loadMeta + pollOverlayState + SVG 图片加载完成
for _ in range(25):
    wait_ms(120)
    ready = run_js("Boolean(metadataReady && document.querySelectorAll('#advisorList .adv-card').length === 3)")
    if ready:
        break

layout_1440 = run_js('''(() => {
  const imgs = [...document.querySelectorAll('img')].filter(i => i.offsetParent !== null);
  const broken = imgs.filter(i => !i.complete || i.naturalWidth <= 0).map(i => i.id || i.src);
  const logsHidden = document.getElementById('consoleApp').hidden;
  document.getElementById('btnLogs').click();
  const log = document.getElementById('terminal').getBoundingClientRect();
  document.getElementById('btnLogs').click();
  const status = document.querySelector('.session-strip').getBoundingClientRect();
  return {
    scrollW: document.documentElement.scrollWidth,
    innerW: window.innerWidth,
    imgCount: imgs.length,
    brokenImgs: broken,
    moodTag: document.getElementById('exusiaiMoodTag').textContent,
    avatarSrc: document.getElementById('exusiaiAvatarImg').getAttribute('src'),
    winProb: document.getElementById('advWinProb').textContent,
    advCards: document.querySelectorAll('#advisorList .adv-card').length,
    logsHidden, logH: log.height,
    logBelowStatus: status.bottom <= log.top,
    removed: !document.querySelector('#memBoardGrid, #twinAdviceSvg, #btnViewTwin'),
  };
})()''')

resize_and_wait(1380, 900)
layout_1380 = run_js('''(() => ({
  scrollW: document.documentElement.scrollWidth,
  innerW: window.innerWidth,
  innerH: window.innerHeight,
  startBtnBottom: document.getElementById('btnStart').getBoundingClientRect().bottom,
}))()''')

resize_and_wait(1024, 720)
layout_1024 = run_js('''(() => ({
  scrollW: document.documentElement.scrollWidth,
  innerW: window.innerWidth,
  innerH: window.innerHeight,
  startBtnBottom: document.getElementById('btnStart').getBoundingClientRect().bottom,
}))()''')

resize_and_wait(390, 844)
layout_390 = run_js('''(() => ({
  scrollW: document.documentElement.scrollWidth,
  innerW: window.innerWidth,
  innerH: window.innerHeight,
  startBtnBottom: document.getElementById('btnStart').getBoundingClientRect().bottom,
}))()''')

resize_and_wait(1280, 800)
layout_1280 = run_js('''(() => ({
  scrollW: document.documentElement.scrollWidth,
  innerW: window.innerWidth,
  innerH: window.innerHeight,
  startBtnBottom: document.getElementById('btnStart').getBoundingClientRect().bottom,
  startBtnH: document.getElementById('btnStart').getBoundingClientRect().height,
}))()''')

# 交互测试：切换抓包模式、自动免填端口探测、3 预设切换、高级折叠自定义源兼容、建议卡坐标、悬浮窗与加密流切回 OCR
run_js('''(() => {
  window.__interRes = null;
  (async () => {
    try {
      const waitStartEnabled = async () => {
        for (let i = 0; i < 40; i++) {
          if (!document.getElementById('btnStart').disabled && !pendingTask && !pollingInFlight) return;
          if (!pollingInFlight && lastTaskStatus === 'running') {
            await pollStatus();
          }
          await new Promise(r => setTimeout(r, 40));
        }
      };
      const waitProbeReady = async () => {
        for (let i = 0; i < 40; i++) {
          if (latestPacketProbe && !packetProbeInFlight) return;
          await new Promise(r => setTimeout(r, 40));
        }
      };

      document.getElementById('btnPerceptPacket').click();
      await waitProbeReady();

      const srcVisibleAfterPacket = !document.getElementById('packetSourceRow').hidden;
      const advCollapsedByDefault = !document.getElementById('packetAdvancedFold').open;
      const fallbackHiddenWhenHealthy = getComputedStyle(document.getElementById('btnFallbackOcr')).display === 'none';
      const badgePacket = document.getElementById('topPerceptionBadge').textContent;
      const probeBadgeTxt = document.getElementById('packetProbeBadge').textContent;
      const probeSummaryTxt = document.getElementById('packetProbeSummary').textContent;
      const idlePacketSpeech = buildExusiaiSpeech('idle', null, null, null);

      document.getElementById('btnDetails').click();
      document.getElementById('dtabAdvisor').click();
      const card = document.querySelector('#advisorList .adv-card');
      const targetVisible = card.getBoundingClientRect().height > 0 && card.textContent.includes('目标 (4, 1)');
      document.getElementById('utilityDock').close();

      await toggleDesktopOverlay();
      const overlayLabel = document.getElementById('overlayToggleLabel').textContent;

      // 验证空输入时按 live://auto 提交
      document.querySelector('.mode-opt[data-mode="advisor"]').click();
      const advisorModeSelected = currentMode === 'advisor';
      await waitStartEnabled();
      await startTask();
      await waitStartEnabled();

      // 验证 3 个实机抓包预设切换（ETW 全网卡 / Npcap）
      document.getElementById('btnPktEtw').click();
      await startTask();
      await waitStartEnabled();

      document.getElementById('btnPktNpc').click();
      await startTask();
      await waitStartEnabled();

      // 验证点击重检刷新探针接口
      await probePacketEnvironment(true);

      // 验证显式写入 #inpPacketSource 时优先发送自定义源（兼容既有脚本与离线回放）
      document.getElementById('inpPacketSource').value = 'udp://127.0.0.1:19850';
      await startTask();
      await waitStartEnabled();

      // 切回自动预设时清空自定义源覆盖
      document.getElementById('btnPktAuto').click();
      const inpClearedAfterPreset = document.getElementById('inpPacketSource').value === '';
      const effectiveAfterAuto = resolveEffectivePacketSource();

      // 探针返回空对象/不可用时静默容错
      renderPacketProbeCard(null);
      const probeFallbackSummary = document.getElementById('packetProbeSummary').textContent;
      renderPacketProbeCard({
        ok: true,
        capturer_ready: true,
        npcap_ready: true,
        etw_ready: false,
        recommended_backend: 'npcap',
        recommended_label: 'Npcap 就绪 · 进局自动识别',
      });
      const probeNpcapSummary = document.getElementById('packetProbeSummary').textContent;

      renderPacketStatus({
        state: 'encrypted_tls_unreadable',
        last_error: 'TLS Handshake',
        fallback_recommended: true,
      });
      const fbShown = !document.getElementById('btnFallbackOcr').hidden;
      document.getElementById('btnFallbackOcr').click();
      const modeAfterFallback = currentPerceptionMode;

      window.__interRes = {
        srcVisibleAfterPacket,
        advCollapsedByDefault,
        fallbackHiddenWhenHealthy,
        badgePacket,
        probeBadgeTxt,
        probeSummaryTxt,
        idlePacketSpeech,
        inpClearedAfterPreset,
        effectiveAfterAuto,
        probeFallbackSummary,
        probeNpcapSummary,
        targetVisible,
        fbShown,
        modeAfterFallback,
        overlayLabel,
        advisorModeSelected,
      };
    } catch (err) {
      window.__interRes = { __async_err: String(err && err.stack || err) };
    }
  })();
  return true;
})()''')

interactions = None
for _ in range(80):
    wait_ms(100)
    interactions = run_js("window.__interRes")
    if interactions:
        break

# 在抓包快速模式展开状态下复核 5 视口首屏 #btnStart 边界与零水平溢出
run_js("(setPerceptionMode('packet_fast', { silent: true }), true)")
wait_ms(200)
packet_viewports = {}
for vp_key, (vw, vh) in (
    ("packet_1440", (1440, 900)),
    ("packet_1380", (1380, 900)),
    ("packet_1280", (1280, 800)),
    ("packet_1024", (1024, 720)),
    ("packet_390", (390, 844)),
):
    resize_and_wait(vw, vh)
    packet_viewports[vp_key] = run_js('''(() => ({
      scrollW: document.documentElement.scrollWidth,
      innerW: window.innerWidth,
      innerH: window.innerHeight,
      startBtnBottom: document.getElementById('btnStart').getBoundingClientRect().bottom,
      startBtnH: document.getElementById('btnStart').getBoundingClientRect().height,
    }))()''')

with open(out_path, "w", encoding="utf-8") as _f:
    _f.write(json.dumps({
        "loaded": loaded,
        "errors": errors,
        "layout_1440": layout_1440,
        "layout_1380": layout_1380,
        "layout_1024": layout_1024,
        "layout_390": layout_390,
        "layout_1280": layout_1280,
        "packet_viewports": packet_viewports,
        "interactions": interactions,
    }, ensure_ascii=False))
"""
            out_file = root / "qtweb_out.json"
            err_file = root / "qtweb_err.log"
            try:
                env = dict(os.environ)
                env["QT_QPA_PLATFORM"] = "offscreen"
                env["QTWEBENGINE_CHROMIUM_FLAGS"] = "--no-sandbox --disable-gpu"
                with err_file.open("w", encoding="utf-8") as ef:
                    proc = subprocess.run(
                        [sys.executable, "-X", "utf8", "-c", probe_script, f"http://127.0.0.1:{port}/", str(out_file)],
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=ef,
                        stderr=subprocess.STDOUT,
                        timeout=35,
                    )
            finally:
                srv.shutdown()
                srv.server_close()

            err_log = err_file.read_text(encoding="utf-8", errors="replace") if err_file.is_file() else ""
            self.assertEqual(proc.returncode, 0, f"QtWebEngine 探测子进程失败:\n{err_log}")
            self.assertTrue(out_file.is_file(), f"未产出探测结果 JSON:\n{err_log}")
            res = json.loads(out_file.read_text(encoding="utf-8"))

            self.assertEqual(res["loaded"], [True], f"页面未正常加载: {res}")
            self.assertEqual(res["errors"], [], f"存在控制台 JS 报错: {res['errors']}")

            l1440 = res["layout_1440"]
            self.assertIsInstance(l1440, dict, f"layout_1440 非字典: {res}")
            self.assertLessEqual(l1440["scrollW"], l1440["innerW"], f"1440×900 存在水平溢出: {l1440}")
            self.assertGreaterEqual(l1440["imgCount"], 2)
            self.assertEqual(l1440["brokenImgs"], [], f"存在破图: {l1440['brokenImgs']}")
            self.assertEqual(l1440["moodTag"], "胜券在握")
            self.assertIn("exusiai_victory.png", l1440["avatarSrc"])
            self.assertEqual(l1440["winProb"], "92%")
            self.assertEqual(l1440["advCards"], 3)
            self.assertTrue(l1440["logsHidden"])
            self.assertGreater(l1440["logH"], 400)
            self.assertTrue(l1440["removed"])
            self.assertTrue(l1440["logBelowStatus"])

            l1280 = res["layout_1280"]
            self.assertIsInstance(l1280, dict, f"layout_1280 非字典: {res}")
            self.assertLessEqual(l1280["scrollW"], l1280["innerW"], f"1280×800 存在水平溢出: {l1280}")
            self.assertGreater(l1280["startBtnH"], 25)
            self.assertLessEqual(l1280["startBtnBottom"], l1280["innerH"], f"1280×800 首屏超出: {l1280}")

            for vp_name in ("layout_1380", "layout_1024", "layout_390"):
                vp = res[vp_name]
                self.assertIsInstance(vp, dict, f"{vp_name} 非字典: {res}")
                self.assertLessEqual(vp["scrollW"], vp["innerW"], f"{vp_name} 存在水平溢出: {vp}")
                self.assertLessEqual(vp["startBtnBottom"], vp["innerH"], f"{vp_name} btnStart 超出首屏: {vp}")

            inter = res["interactions"]
            self.assertIsInstance(inter, dict, f"interactions 非字典: {res}")
            self.assertNotIn("__async_err", inter, f"前端交互异步异常: {inter}")
            self.assertTrue(inter["srcVisibleAfterPacket"])
            self.assertTrue(inter["advCollapsedByDefault"])
            self.assertTrue(inter["fallbackHiddenWhenHealthy"])
            self.assertEqual(inter["badgePacket"], "感知: 抓包快速")
            self.assertIn("6000–6009", inter["probeBadgeTxt"])
            self.assertIn("MuMu12", inter["probeSummaryTxt"])
            self.assertIn("Meta TUN", inter["probeSummaryTxt"])
            self.assertIn("ETW", inter["probeSummaryTxt"])
            self.assertIn("免填端口", inter["idlePacketSpeech"])
            self.assertIn("MuMu12", inter["idlePacketSpeech"])
            self.assertIn("PC 官服", inter["idlePacketSpeech"])
            self.assertTrue(inter["inpClearedAfterPreset"])
            self.assertEqual(inter["effectiveAfterAuto"], "live://auto")
            self.assertIn("免填端口", inter["probeFallbackSummary"])
            self.assertIn("Npcap 就绪", inter["probeNpcapSummary"])
            self.assertTrue(inter["targetVisible"])
            self.assertTrue(inter["fbShown"])
            self.assertEqual(inter["modeAfterFallback"], "ocr")
            self.assertTrue(inter["advisorModeSelected"])
            self.assertEqual(inter["overlayLabel"], "悬浮窗: 开")
            self.assertTrue(
                any(req.endswith("?refresh=1") for req in probe_requests),
                f"未检测到 /api/packet/probe?refresh=1 请求: {probe_requests}",
            )
            self.assertEqual(
                [item.get("packet_source") for item in captured_starts],
                ["live://auto", "live://etw", "live://npcap", "udp://127.0.0.1:19850"],
                f"/api/start 提交的 packet_source 序列异常: {captured_starts}",
            )
            self.assertEqual(captured_starts[-1].get("mode"), "advisor")
            self.assertEqual(captured_starts[-1].get("perception_mode"), "packet_fast")
            self.assertEqual(captured_starts[-1].get("packet_source"), "udp://127.0.0.1:19850")

            pkt_vps = res.get("packet_viewports") or {}
            for vp_name in ("packet_1440", "packet_1380", "packet_1280", "packet_1024", "packet_390"):
                vp = pkt_vps.get(vp_name)
                self.assertIsInstance(vp, dict, f"{vp_name} 非字典: {pkt_vps}")
                self.assertLessEqual(vp["scrollW"], vp["innerW"], f"{vp_name} 抓包模式存在水平溢出: {vp}")
                self.assertLessEqual(vp["startBtnBottom"], vp["innerH"], f"{vp_name} 抓包模式 btnStart 超出首屏: {vp}")


if __name__ == "__main__":
    unittest.main()
