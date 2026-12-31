"""《明日方舟·卫戍协议》作战台独立 stdio MCP Server（JSON-RPC 2.0，协议 2024-11-05）。

零第三方依赖，可由 Codex / Claude Code / Antigravity 直接通过 stdio 拉起。
运行时优先通过 logs/mcp_session.json（或环境变量 STRONGHOLD_MCP_SESSION）连接作战台
McpDecisionBridge；即使作战台尚未启动，图鉴查询与本地攻略 RAG 工具仍可离线直接响应。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent.guide_rag import LocalGuideIndex  # noqa: E402
from agent.mcp_bridge import post_bridge as _post_bridge, read_session_url  # noqa: E402


PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "stronghold-ai-mcp", "version": (_ROOT / "VERSION").read_text("ascii").strip()}

READONLY_TOOL_NAMES = frozenset({
    "inspect_operator", "inspect_bond", "inspect_enemy", "inspect_item",
    "search_guides", "get_guide", "bond_lineups", "guide_context",
})

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "next_decision",
        "description": "等待并读取下一条待决策对局简报与 legalActions。返回 idle/waiting 时继续等待。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "wait": {"type": "integer", "minimum": 0, "maximum": 20, "default": 20},
                "after": {"type": "string", "description": "上次已处理的 decisionId"},
            },
        },
    },
    {
        "name": "choose_action",
        "description": "从当前 legalActions 中按编号 actionId 提交一个游戏动作。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decisionId": {"type": "string"},
                "actionId": {"type": "integer"},
            },
            "required": ["decisionId", "actionId"],
        },
    },
    {
        "name": "move",
        "description": "仅当本次 legalActions 提供完全匹配的 move 指令时，移动棋子。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decisionId": {"type": "string"},
                "uid": {"type": "integer"},
                "to": {"type": "object"},
                "dir": {"type": "string", "enum": ["LEFT", "RIGHT", "UP", "DOWN"]},
            },
            "required": ["decisionId", "uid", "to"],
        },
    },
    {
        "name": "equip",
        "description": "仅当本次 legalActions 提供完全匹配的 equip 指令时，给指定干员穿戴装备。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decisionId": {"type": "string"},
                "itemUid": {"type": "integer"},
                "targetUid": {"type": "integer"},
            },
            "required": ["decisionId", "itemUid", "targetUid"],
        },
    },
    {
        "name": "destroy",
        "description": "仅当本次 legalActions 提供完全匹配的 destroy 指令时，销毁指定装备。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decisionId": {"type": "string"},
                "uid": {"type": "integer"},
            },
            "required": ["decisionId", "uid"],
        },
    },
    {
        "name": "ready",
        "description": "仅当本次 legalActions 允许准备时，结束本回合准备。",
        "inputSchema": {
            "type": "object",
            "properties": {"decisionId": {"type": "string"}},
            "required": ["decisionId"],
        },
    },
    {
        "name": "evaluate_lineup",
        "description": "只读推演本回合的最多 3 组采购动作编号。每组不超过 32 步，不支持预测刷新后的未知商品。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decisionId": {"type": "string"},
                "plans": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
            },
            "required": ["decisionId"],
        },
    },
    {
        "name": "inspect_operator",
        "description": "按中文名或目录 ID 查询干员面板、盟约与卫戍特质。",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "inspect_bond",
        "description": "查询盟约激活人数档位与效果说明。",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "inspect_enemy",
        "description": "查询敌怪血量、攻防抗性与飞行特性。",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "inspect_item",
        "description": "查询装备品阶与效果说明。",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "search_guides",
        "description": "使用本地 BM25 索引检索攻略与内置运营要点，支持按盟约/指挥官/干员过滤。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 15},
                "bond": {"type": "string"},
                "commander": {"type": "string"},
                "operator": {"type": "string"},
                "full": {"type": "boolean"},
            },
        },
    },
    {
        "name": "get_guide",
        "description": "按 guideId 读取单篇攻略的完整分阶段内容。",
        "inputSchema": {
            "type": "object",
            "properties": {"guideId": {"type": "string"}},
            "required": ["guideId"],
        },
    },
    {
        "name": "bond_lineups",
        "description": "统计某主盟约在本地攻略库中的常见副盟约、核心干员与指挥官分布。",
        "inputSchema": {
            "type": "object",
            "properties": {"bond": {"type": "string"}},
            "required": ["bond"],
        },
    },
    {
        "name": "guide_context",
        "description": "按当前回合、盟约、指挥官和已有干员生成精简运营简报。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "round": {"type": "integer", "minimum": 1, "maximum": 15},
                "guideId": {"type": "string"},
                "bonds": {"type": "array", "items": {"type": "string"}},
                "commander": {"type": "string"},
                "owned": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
]


_session_url = read_session_url


class StdioMcpServer:
    """无状态 JSON-RPC 2.0 分发器，便于直接集成测试和 stdio 运行。"""

    def __init__(self, *, root_dir: Path = _ROOT, session_file: Path | None = None) -> None:
        self.root_dir = Path(root_dir)
        env_sess = os.environ.get("STRONGHOLD_MCP_SESSION", "").strip()
        self.session_file = session_file or (Path(env_sess) if env_sess else self.root_dir / "logs" / "mcp_session.json")
        self._offline_guides: LocalGuideIndex | None = None

    def _guides(self) -> LocalGuideIndex:
        if self._offline_guides is None:
            self._offline_guides = LocalGuideIndex(self.root_dir)
        return self._offline_guides

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        url = _session_url(self.session_file)
        if name == "next_decision":
            if not url:
                return {"status": "idle", "message": "作战台尚未启动 MCP 会话"}
            query = {"wait": args.get("wait", 20), "after": args.get("after", "")}
            reply = _post_bridge(url, "/next_decision", query, timeout=35.0)
            current = _session_url(self.session_file)
            if current and current != url and reply.get("status") != "decision":
                return _post_bridge(current, "/next_decision", {**query, "wait": 0})
            return reply
        if name == "evaluate_lineup":
            if not url:
                return {"ok": False, "error": "作战台未运行 MCP 对局，无法推演当前阵容"}
            return _post_bridge(url, "/evaluate_lineup", {"decisionId": args.get("decisionId", ""), "plans": args.get("plans") or []})
        if name in ("choose_action", "move", "equip", "destroy", "ready"):
            if not url:
                return {"ok": False, "error": "作战台未运行 MCP 对局"}
            dec_id = str(args.get("decisionId") or "")
            if name == "choose_action":
                action_body: dict[str, Any] = {"actionId": args.get("actionId")}
            else:
                if "name" in args or "actionId" in args:
                    return {"ok": False, "error": "该工具不接受动作类型覆盖"}
                action_body = {"name": name, **{k: v for k, v in args.items() if k != "decisionId"}}
            return _post_bridge(url, "/submit_action", {"decisionId": dec_id, "action": action_body})
        if name in READONLY_TOOL_NAMES:
            if url:
                res = _post_bridge(url, "/tool", {"name": name, "arguments": args}, timeout=15.0)
                if res.get("ok") is not False:
                    return res
            # 离线兜底：直接查本机图鉴与攻略索引
            g = self._guides()
            if name == "inspect_operator":
                return g.catalog.inspect_operator(str(args.get("query") or ""))
            if name == "inspect_bond":
                return g.catalog.inspect_bond(str(args.get("query") or ""))
            if name == "inspect_enemy":
                return g.catalog.inspect_enemy(str(args.get("query") or ""))
            if name == "inspect_item":
                return g.catalog.inspect_item(str(args.get("query") or ""))
            if name == "search_guides":
                return {"results": g.search_guides(str(args.get("query") or ""), k=int(args.get("k") or 5), bond=args.get("bond"), commander=args.get("commander"), operator=args.get("operator"), full=bool(args.get("full", False)))}
            if name == "get_guide":
                return g.get_guide(str(args.get("guideId") or ""))
            if name == "bond_lineups":
                return g.bond_lineups(str(args.get("bond") or ""))
            if name == "guide_context":
                return g.guide_context(round_num=int(args.get("round") or 1), guide_id=args.get("guideId"), bonds=args.get("bonds"), commander=args.get("commander"), owned=args.get("owned"))
        return {"ok": False, "error": f"未知 MCP 工具：{name}"}

    def handle_message(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = str(req.get("method") or "")
        req_id = req.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
        if method == "tools/call":
            params = req.get("params") or {}
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            try:
                out = self._call_tool(name, args if isinstance(args, dict) else {})
                if not isinstance(out, dict):
                    out = {"ok": False, "error": f"工具返回了非对象结果：{type(out).__name__}"}
                text = json.dumps(out, ensure_ascii=False)
            except Exception as exc:
                out = {"ok": False, "error": f"工具执行异常：{type(exc).__name__}: {exc}"}
                text = json.dumps(out, ensure_ascii=False)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": bool(out.get("ok") is False),
                },
            }
        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unsupported method: {method}"},
        }


def _write_reply(reply: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    srv = StdioMcpServer()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            _write_reply({"jsonrpc": "2.0", "id": None,
                          "error": {"code": -32700, "message": "Parse error"}})
            continue
        if not isinstance(req, dict):
            _write_reply({"jsonrpc": "2.0", "id": None,
                          "error": {"code": -32600, "message": "Invalid Request"}})
            continue
        try:
            reply = srv.handle_message(req)
        except Exception as exc:
            print(f"[stronghold-mcp] 处理消息失败: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            req_id = req.get("id")
            reply = None if req_id is None else {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {type(exc).__name__}"},
            }
        if reply is not None:
            try:
                _write_reply(reply)
            except (TypeError, ValueError) as exc:
                print(f"[stronghold-mcp] 响应序列化失败: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
