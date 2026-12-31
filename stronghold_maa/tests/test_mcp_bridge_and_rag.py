"""阶段 4 集成测试：外部大模型 MCP stdio 服务、本地桥接、BM25 攻略检索与前端接口。"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.guide_rag import LocalGuideIndex  # noqa: E402
from agent.mcp_bridge import (  # noqa: E402
    McpDecisionBridge,
    build_decision_brief,
    validate_submitted_action,
)
from agent.launch_preferences import launch_choices  # noqa: E402
from agent.main import StrongholdAgentController  # noqa: E402
from mcp_server import MCP_TOOLS, StdioMcpServer  # noqa: E402
import web_ui  # noqa: E402


def _rpc_post(base_url: str, endpoint: str, payload: dict) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        base_url.rstrip("/") + endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_guide_rag_builtin_catalog_and_import(tmp_path: Path) -> None:
    idx = LocalGuideIndex(ROOT, index_path=tmp_path / "guides.json")
    stats0 = idx.stats()
    assert stats0["builtin_docs"] >= 5
    assert stats0["imported_docs"] == 0

    # 内置图鉴检索
    op_res = idx.catalog.inspect_operator("拉普兰德")
    assert op_res["found"] is True
    assert len(op_res["results"]) >= 1

    # 导入 Markdown 攻略
    md_bytes = (
        "# 叙拉古速升五本连胜思路\n"
        "主盟约：叙拉古 副盟约：精准 指挥官：特勤\n"
        "核心干员：拉普兰德、德克萨斯、能天使\n"
        "前期用叙拉古与拉普兰德过渡保血，6 回合冲五本找高阶核心。\n"
    ).encode("utf-8")
    imp_md = idx.import_bytes(md_bytes, "siracusa_rush.md")
    assert imp_md["imported_count"] == 1

    # 导入 JSON 攻略数组
    js_bytes = json.dumps([
        {
            "id": "custom_victoria_01",
            "title": "维多利亚护盾铁桶流",
            "bonds": ["维多利亚", "精准"],
            "commander": "复奏",
            "core_ops": ["风笛", "号角", "维娜"],
            "body": "前期攒维多利亚凑 4 盟约，中后期靠风笛与号角叠层打穿首领。",
        }
    ], ensure_ascii=False).encode("utf-8")
    imp_js = idx.import_bytes(js_bytes, "victoria.json")
    assert imp_js["imported_count"] == 1
    assert idx.stats()["imported_docs"] == 2

    hits = idx.search_guides("叙拉古 拉普兰德 五本", k=3)
    assert hits and "叙拉古" in hits[0]["title"]

    full = idx.get_guide("custom_victoria_01")
    assert full["found"] is True
    assert "风笛" in full["text"]

    lineups = idx.bond_lineups("维多利亚")
    assert lineups["matched_guides"] >= 1
    ctx = idx.guide_context(round_num=6, bonds=["叙拉古"], commander="特勤", owned=["拉普兰德"])
    assert ctx["mode"] == "context" and ctx["round"] == 6
    assert ctx["recommendations"]


def test_decision_brief_merge_detection_and_validation() -> None:
    state = {
        "round": 5,
        "hp": 22,
        "money": 10,
        "level": 4,
        "board": [{"name": "拉普兰德", "elite": False}],
        "bench": [{"name": "拉普兰德", "elite": False}],
        "shop": [{"slot": 0, "name": "拉普兰德", "kind": "operator", "price": 3, "sold": False}],
        "bonds": [{"name": "叙拉古", "count": 4}],
    }
    legal = [{"id": 0, "act": 0, "name": "买#0 拉普兰德"}, {"id": 99, "act": 99, "name": "结束休整"}]
    brief = build_decision_brief(state, legal)
    assert brief["mergeOpportunities"]
    assert "★可合精锐" in brief["mergeOpportunities"][0]

    ok, act = validate_submitted_action({"actionId": 0}, legal)
    assert ok is True and act["id"] == 0

    ok_bad, err = validate_submitted_action({"actionId": 777}, legal)
    assert ok_bad is False and "不在本次" in str(err)

    ok_ready, r_act = validate_submitted_action({"name": "ready"}, legal)
    assert ok_ready is True and r_act["name"] == "ready"


def test_mcp_bridge_live_roundtrip_evaluate_and_unblock(tmp_path: Path) -> None:
    sess = tmp_path / "mcp_session.json"
    bridge = McpDecisionBridge(ROOT, session_file=sess, guide_index=LocalGuideIndex(ROOT, index_path=tmp_path / "g.json"))
    try:
        url = bridge.mark_session_active()
        assert sess.is_file()

        result_holder: dict = {}

        def _worker():
            result_holder["ans"] = bridge.request_decision(
                {"round": 4, "hp": 24, "money": 9, "level": 3, "board": [], "bench": [], "shop": []},
                [{"id": 2, "act": 2, "name": "买#2 能天使"}],
                evaluator=lambda plans: {"baseline": {"avgHpLoss": 2.0}, "plans": [{"planIndex": i, "appliedActions": p} for i, p in enumerate(plans)]},
                timeout_sec=15.0,
            )

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        dec = _rpc_post(url, "/next_decision", {"wait": 5})
        assert dec["status"] == "decision"
        dec_id = dec["decisionId"]

        ev = _rpc_post(url, "/evaluate_lineup", {"decisionId": dec_id, "plans": [[2]]})
        assert ev["ok"] is True and ev["supported"] is True
        assert ev["plans"][0]["appliedActions"] == [2]

        sub = _rpc_post(url, "/submit_action", {"decisionId": dec_id, "action": {"actionId": 2}})
        assert sub["ok"] is True

        t.join(timeout=5.0)
        assert not t.is_alive()
        assert result_holder["ans"]["id"] == 2

        # 确认点击停止(end)立即解除阻塞等待
        err_holder: list[Exception] = []

        def _blocked():
            try:
                bridge.request_decision({"round": 5}, [{"id": 1, "act": 1, "name": "刷新"}], timeout_sec=30.0)
            except Exception as exc:
                err_holder.append(exc)

        t2 = threading.Thread(target=_blocked, daemon=True)
        t2.start()
        time.sleep(0.15)
        bridge.end("测试强制停止")
        t2.join(timeout=3.0)
        assert not t2.is_alive()
        assert err_holder and isinstance(err_holder[0], RuntimeError)
    finally:
        bridge.close()


def test_stdio_mcp_server_subprocess_protocol(tmp_path: Path) -> None:
    """真实拉起 mcp_server.py 子进程走 stdin/stdout JSON-RPC 2.0 全链路验证。"""
    env = os.environ.copy()
    env["STRONGHOLD_MCP_SESSION"] = str(tmp_path / "no_session.json")
    proc = subprocess.Popen(
        [sys.executable, "-X", "utf8", "-u", str(ROOT / "mcp_server.py")],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None

        def _send(obj: dict) -> dict:
            proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, "MCP Server 未返回响应"
            return json.loads(line)

        r_init = _send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r_init["result"]["protocolVersion"] == "2024-11-05"

        r_list = _send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in r_list["result"]["tools"]}
        assert len(names) == len(MCP_TOOLS) == 15
        assert {"next_decision", "choose_action", "evaluate_lineup", "search_guides", "inspect_operator"} <= names

        r_op = _send({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "inspect_operator", "arguments": {"query": "拉普兰德"}},
        })
        payload = json.loads(r_op["result"]["content"][0]["text"])
        assert payload["found"] is True

        r_idle = _send({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "next_decision", "arguments": {"wait": 0}},
        })
        idle_payload = json.loads(r_idle["result"]["content"][0]["text"])
        assert idle_payload["status"] == "idle"

        # 工具参数错误只能返回 isError 结果，不能终止 stdio 进程；后续请求仍可响应
        r_bad = _send({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "guide_context", "arguments": {"round": "not-a-number"}},
        })
        assert r_bad["result"]["isError"] is True
        bad_payload = json.loads(r_bad["result"]["content"][0]["text"])
        assert bad_payload["ok"] is False and "ValueError" in bad_payload["error"]
        r_after = _send({"jsonrpc": "2.0", "id": 6, "method": "ping"})
        assert r_after["result"] == {}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_stdio_mcp_tool_exception_and_non_object_result_isolated(tmp_path: Path, monkeypatch) -> None:
    srv = StdioMcpServer(session_file=tmp_path / "no_session.json")
    request = {"jsonrpc": "2.0", "id": 11, "method": "tools/call",
               "params": {"name": "inspect_operator", "arguments": {"query": "拉普兰德"}}}

    monkeypatch.setattr(srv, "_call_tool", lambda name, args: ["not", "a", "dict"])
    reply = srv.handle_message(request)
    payload = json.loads(reply["result"]["content"][0]["text"])
    assert reply["result"]["isError"] is True
    assert payload["ok"] is False and "list" in payload["error"]

    def _boom(name, args):
        raise RuntimeError("index broken")

    monkeypatch.setattr(srv, "_call_tool", _boom)
    reply = srv.handle_message(request)
    payload = json.loads(reply["result"]["content"][0]["text"])
    assert reply["result"]["isError"] is True
    assert payload["ok"] is False and "RuntimeError" in payload["error"] and "index broken" in payload["error"]


def test_stdio_mcp_main_isolates_per_message_failures(monkeypatch, capsys) -> None:
    import mcp_server

    def fake_handle(self, req):
        if req.get("id") == "boom":
            raise RuntimeError("unexpected")
        return {"jsonrpc": "2.0", "id": req.get("id"), "result": {"echo": req.get("method")}}

    monkeypatch.setattr(StdioMcpServer, "handle_message", fake_handle)
    lines = [
        "{not json",
        "[]",
        json.dumps({"jsonrpc": "2.0", "id": "boom", "method": "tools/call"}),
        json.dumps({"jsonrpc": "2.0", "id": "after", "method": "ping"}),
    ]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(lines) + "\n"))
    assert mcp_server.main() == 0
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [r["id"] for r in replies] == [None, None, "boom", "after"]
    assert replies[0]["error"]["code"] == -32700
    assert replies[1]["error"]["code"] == -32600
    assert replies[2]["error"]["code"] == -32603
    assert replies[3]["result"] == {"echo": "ping"}


def test_mcp_launch_prefs_web_controller_and_ui(tmp_path: Path) -> None:
    prefs = launch_choices({"soloBrain": "mcp"})
    assert prefs["soloBrain"] == "mcp"
    assert StrongholdAgentController._normalize_brain_mode("mcp") == "mcp"

    ctrl = web_ui.StrongholdWebController(ROOT)
    ctrl._mcp_bridge = McpDecisionBridge(
        ROOT,
        session_file=tmp_path / "web_mcp_session.json",
        guide_index=LocalGuideIndex(ROOT, index_path=tmp_path / "web_guides.json"),
    )
    try:
        prompt_res = ctrl.get_mcp_prompt()
        assert prompt_res["ok"] is True
        assert "mcp_server.py" in prompt_res["prompt"]
        assert "next_decision" in prompt_res["prompt"]

        ok, code, imp = ctrl.import_mcp_guides({
            "filename": "note.md",
            "content": "# 精准稳健运营\n主盟约：精准\n稳健上本。",
        })
        assert ok is True and code == 200 and imp["imported_count"] == 1
        st = ctrl.get_mcp_status()
        assert st["guides"]["imported_docs"] == 1
    finally:
        ctrl._mcp_bridge.close()

    html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    js_console = (ROOT / "ui" / "console.js").read_text(encoding="utf-8")
    js_models = (ROOT / "ui" / "models.js").read_text(encoding="utf-8")
    assert 'value="mcp"' in html
    assert 'id="mcpInlineCard"' in html
    assert 'id="btnCopyMcpPrompt"' in html
    assert 'id="mcpCopyStatus"' in html and 'role="status"' in html
    assert 'id="mcpPromptFallback"' in html
    assert "async function copyMcpAgentPrompt()" in js_console
    assert "async function onMcpGuideFilePicked(" in js_console
    assert "function isMcpEngine(" in js_models
