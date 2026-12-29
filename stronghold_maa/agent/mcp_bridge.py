"""外部大模型 MCP 接管本地桥接服务（长轮询决策、战力方案推演与一键提示词生成）。

架构与安全边界：
  - 仅监听 127.0.0.1 随机端口，使用 24 字节高熵随机 Token 路径，不暴露至局域网；
  - 会话令牌写入 logs/mcp_session.json（支持环境变量 STRONGHOLD_MCP_SESSION 覆写），
    由独立 stdio MCP Server（stronghold_maa/mcp_server.py）读取并与本桥接通信；
  - 点击停止任务或退出作战台时立即唤醒阻塞中的长轮询与决策等待，杜绝假死。
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from .guide_rag import LocalGuideIndex


DEFAULT_DECISION_TIMEOUT_SEC = 180.0
_BRIDGE_URL = re.compile(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})(/mcp/[A-Za-z0-9_-]{32})")


def post_bridge(base_url: str, endpoint: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    """本地 stdio 客户端和工作台共用直连方式，不经代理或 HTTP 重定向。"""
    match = _BRIDGE_URL.fullmatch(base_url)
    if not match or int(match[1]) > 65535:
        return {"ok": False, "error": "本地 MCP 会话地址无效"}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        with closing(HTTPConnection("127.0.0.1", int(match[1]), timeout=timeout)) as conn:
            conn.request("POST", match[2] + endpoint, body, {"Content-Type": "application/json"})
            with conn.getresponse() as resp:
                result = json.loads(resp.read())
                if isinstance(result, dict) and (resp.status == 200 or result.get("ok") is False):
                    return result
                return {"ok": False, "error": f"本地 MCP 会话响应异常（HTTP {resp.status}）"}
    except (OSError, HTTPException, ValueError) as exc:
        return {"ok": False, "error": f"无法连接本地作战台 MCP 桥接：{type(exc).__name__}"}


def read_session_url(path: Path) -> str:
    """Only contact the loopback endpoint format written by this bridge."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(url, str):
        return ""
    match = _BRIDGE_URL.fullmatch(url)
    return url if match and int(match[1]) <= 65535 else ""


def build_decision_brief(state: dict[str, Any], legal_actions: list[dict[str, Any]]) -> dict[str, Any]:
    """将当前实机/影子状态压成面向外部大模型的紧凑中文简报（含合精锐机会检测）。"""
    rnd = state.get("round")
    hp = state.get("hp")
    funds = state.get("money")
    level = state.get("level")
    board = list(state.get("board") or ())
    bench = list(state.get("bench") or ())
    shop = list(state.get("shop") or ())
    equips = list(state.get("bag") or ())
    bonds = list(state.get("bonds") or ())
    banned = list(state.get("banned_core") or ())
    deploy_tiles = list(state.get("deploy_tiles") or ())

    # 检测商店合精锐机会（同基础干员持有 + 商店可买 >= 3 张）
    held_counts: Counter[str] = Counter()
    for p in board + bench:
        if isinstance(p, dict) and p.get("name") and not p.get("elite"):
            held_counts[str(p["name"])] += 1
    shop_by_name: dict[str, list[dict[str, Any]]] = {}
    for card in shop:
        if (isinstance(card, dict) and card.get("name") and not card.get("sold")
                and not card.get("uncertain") and card.get("kind") != "equipment"):
            shop_by_name.setdefault(str(card["name"]), []).append(card)
    merges: list[str] = []
    occupied = max(len(bench), int(state.get("occupied_bench") or 0))
    hand_free = 0 if state.get("hand_full") else max(0, 10 - occupied)
    two_merge = set(state.get("two_merge") or ())
    for nm, offers in shop_by_name.items():
        have = held_counts.get(nm, 0)
        required = 2 if nm in two_merge else 3
        need = required - have
        if 1 <= need <= len(offers):
            prices = sorted(c["price"] for c in offers if type(c.get("price")) is int and c["price"] >= 0)
            if len(prices) < need:
                tag = "价格待核实"
            else:
                cost = sum(prices[:need])
                # The final purchase merges immediately, even at a full bench.
                free_needed = need - 1
                can_buy = funds is not None and funds >= cost and hand_free >= free_needed
                tag = f"★可合精锐（买完余 {funds - cost} 金）" if can_buy else f"需 {cost} 金 / {free_needed} 空位"
            merges.append(f"{nm}（持有 {have}/{required}，店补 {need} 张，{tag}）")

    return {
        "round": rnd,
        "hp": hp,
        "money": funds,
        "level": level,
        "handFree": hand_free,
        "strategy": state.get("strategy_name") or state.get("strategy_id") or "",
        "mapId": state.get("map_id") or "",
        "bannedCore": banned,
        "board": board,
        "bench": bench,
        "bag": equips,
        "shop": shop,
        "bonds": bonds,
        "deployTiles": deploy_tiles,
        "mergeOpportunities": merges,
        "legalCount": len(legal_actions),
    }


def validate_submitted_action(
    action: dict[str, Any],
    legal_actions: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any] | str]:
    """校验外部 Agent 提交的动作是否属于本次 legal_actions 或合法的布局/穿装/就绪指令。"""
    if not isinstance(action, dict):
        return False, "动作负载必须为 JSON 对象"
    if "actionId" in action and action["actionId"] is not None:
        aid = action["actionId"]
        if type(aid) not in (int, str):
            return False, "actionId 的类型无效"
        for item in legal_actions:
            if item.get("id") == aid:
                return True, dict(item)
        return False, f"actionId={aid!r} 不在本次 legalActions 列表中"

    name = str(action.get("name") or "").strip()
    if name == "ready":
        # Older clients omit endsTurn. A new decision always carries the live mask.
        if any("endsTurn" in row for row in legal_actions) and not any(
            row.get("endsTurn") for row in legal_actions
        ):
            return False, "当前步骤不允许开打"
        return True, {"name": "ready"}
    for item in legal_actions:
        if item.get("command") == action:
            return True, dict(item)
        if name and name not in {"move", "equip", "destroy"} and item.get("name") == name:
            return True, dict(item)
    return False, f"未识别或当前不可用的动作：{action!r}"


class McpDecisionBridge:
    """运行在本地工作台进程内的私密 HTTP 桥接（连接实机任务与外部 stdio MCP Server）。"""

    def __init__(
        self,
        root_dir: Path,
        *,
        session_file: Path | None = None,
        guide_index: LocalGuideIndex | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.session_file = session_file or (self.root_dir / "logs" / "mcp_session.json")
        self.guides = guide_index or LocalGuideIndex(self.root_dir)

        self._cond = threading.Condition()
        self._token = secrets.token_urlsafe(24)
        self._prefix = f"/mcp/{self._token}"
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._base_url: str = ""

        self._running: bool = False
        self._ended: bool = False
        self._failure: str = ""
        self._last_contact: float = 0.0
        self._pending: dict[str, Any] | None = None
        self._evaluator: Callable[[list[list[int]]], dict[str, Any]] | None = None
        self._answer: dict[str, Any] | None = None
        self._last_action_summary: str = ""
        self._closed: bool = False

    def ensure_started(self) -> str:
        """懒启动本地 127.0.0.1 HTTP 桥接并写入 session 文件，返回完整私密基础 URL。"""
        with self._cond:
            if self._server is not None and not self._closed:
                # Reclaim the file after a child exited, but never overwrite its
                # live session merely because the user copied the prompt.
                if not self.session_file.exists():
                    self._write_session_file()
                return f"{self._base_url}{self._prefix}"
            self._closed = False
            bridge = self

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: Any) -> None:
                    return

                def _reply(self, payload: dict[str, Any], code: int = HTTPStatus.OK) -> None:
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(int(code))
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_POST(self) -> None:
                    if not self.path.startswith(bridge._prefix + "/"):
                        self._reply({"ok": False, "error": "unauthorized"}, HTTPStatus.FORBIDDEN)
                        return
                    action_path = self.path[len(bridge._prefix):]
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        raw = self.rfile.read(min(length, 4 * 1024 * 1024)) if length > 0 else b"{}"
                        body = json.loads(raw.decode("utf-8")) if raw else {}
                    except Exception:
                        self._reply({"ok": False, "error": "JSON 解析失败"}, HTTPStatus.BAD_REQUEST)
                        return
                    if not isinstance(body, dict):
                        self._reply({"ok": False, "error": "请求体必须为 JSON 对象"}, HTTPStatus.BAD_REQUEST)
                        return
                    code, resp = bridge._handle_rpc(action_path, body)
                    self._reply(resp, code)

            self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            self._base_url = f"http://127.0.0.1:{self._server.server_port}"
            self._thread = threading.Thread(
                target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True,
            )
            self._thread.start()
            self._write_session_file()
            return f"{self._base_url}{self._prefix}"

    def _write_session_file(self) -> None:
        self.session_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.session_file.with_suffix(f".{uuid4().hex}.tmp")
        doc = {
            "url": f"{self._base_url}{self._prefix}",
            "pid": os.getpid(),
            "updated_at": round(time.time(), 3),
        }
        tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.session_file)

    @property
    def connected(self) -> bool:
        return bool(self._last_contact and (time.monotonic() - self._last_contact) < 45.0)

    def mark_session_active(self) -> str:
        url = self.ensure_started()
        with self._cond:
            self._write_session_file()
            self._running = True
            self._ended = False
            self._failure = ""
            self._pending = None
            self._answer = None
            self._cond.notify_all()
        return url

    def handoff(self) -> None:
        """唤醒当前挂起在空闲桥接上的长轮询，便于 mcp_server 立即重读新子进程会话。"""
        with self._cond:
            self._running = True
            self._ended = False
            self._handoff_gen = getattr(self, "_handoff_gen", 0) + 1
            self._cond.notify_all()

    def end(self, reason: str = "") -> None:
        with self._cond:
            self._running = False
            self._ended = True
            self._failure = str(reason or "")
            self._pending = None
            self._evaluator = None
            self._answer = None
            self._cond.notify_all()

    def close(self) -> None:
        self.end("bridge closed")
        with self._cond:
            self._closed = True
            srv, self._server = self._server, None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        try:
            if read_session_url(self.session_file) == f"{self._base_url}{self._prefix}":
                self.session_file.unlink(missing_ok=True)
        except OSError:
            pass

    def status_snapshot(self) -> dict[str, Any]:
        with self._cond:
            rem = 0.0
            dec_id = ""
            if self._pending is not None:
                dec_id = str(self._pending["decisionId"])
                rem = max(0.0, self._pending["deadline"] - time.monotonic())
            state = "idle"
            if self._pending is not None:
                state = "waiting_decision"
            elif self._running:
                state = "connected" if self.connected else "waiting_agent"
            return {
                "state": state,
                "running": self._running,
                "connected": self.connected,
                "decision_id": dec_id,
                "remaining_sec": round(rem, 1),
                "last_action": self._last_action_summary,
                "failure": self._failure,
                "session_file": str(self.session_file),
                "guides": self.guides.stats(),
            }

    def request_decision(
        self,
        state: dict[str, Any],
        legal_actions: list[dict[str, Any]],
        *,
        evaluator: Callable[[list[list[int]]], dict[str, Any]] | None = None,
        timeout_sec: float = DEFAULT_DECISION_TIMEOUT_SEC,
        check_active: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """由实机决策循环调用：挂起等待外部 Agent 提交一条合法动作。"""
        self.ensure_started()
        brief = build_decision_brief(state, legal_actions)
        decision_id = f"dec-{uuid4().hex[:10]}"
        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        with self._cond:
            self._running = True
            self._ended = False
            self._answer = None
            self._evaluator = evaluator
            self._pending = {
                "decisionId": decision_id,
                "brief": brief,
                "legalActions": list(legal_actions),
                "deadline": deadline,
            }
            self._cond.notify_all()

            while True:
                if check_active is not None:
                    try:
                        check_active()
                    except Exception:
                        self._pending = self._answer = self._evaluator = None
                        self._cond.notify_all()
                        raise
                if self._answer is not None:
                    ans = dict(self._answer)
                    self._pending = None
                    self._evaluator = None
                    self._answer = None
                    self._last_action_summary = str(ans.get("label") or ans.get("name") or ans.get("id") or "已提交")
                    return ans
                if self._ended or self._closed:
                    raise RuntimeError(self._failure or "对局已停止，MCP 决策等待已解除")
                left = deadline - time.monotonic()
                if left <= 0:
                    self._pending = None
                    self._evaluator = None
                    raise TimeoutError(f"等待外部大模型决策超时（>{int(timeout_sec)} 秒）")
                self._cond.wait(timeout=min(left, 1.0))

    def _handle_rpc(self, action_path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if action_path in ("/next_decision", "/submit_action", "/evaluate_lineup", "/tool"):
            with self._cond:
                self._last_contact = time.monotonic()

        if action_path == "/next_decision":
            wait = max(0, min(20, int(body.get("wait") or 0)))
            after = str(body.get("after") or "").strip()
            deadline = time.monotonic() + wait
            with self._cond:
                start_handoff = getattr(self, "_handoff_gen", 0)
                while True:
                    if getattr(self, "_handoff_gen", 0) != start_handoff:
                        return HTTPStatus.OK, {"status": "waiting"}
                    if self._running and self._pending is None:
                        current = read_session_url(self.session_file)
                        if current and current != f"{self._base_url}{self._prefix}":
                            return HTTPStatus.OK, {"status": "waiting", "handoff": True}
                    if self._pending is not None and self._pending["decisionId"] != after:
                        rem = max(0.0, self._pending["deadline"] - time.monotonic())
                        bonds = [b.get("name") for b in (self._pending["brief"].get("bonds") or ()) if isinstance(b, dict) and b.get("name")]
                        recs = self.guides.guide_context(
                            round_num=int(self._pending["brief"].get("round") or 1),
                            bonds=bonds[:2],
                            commander=self._pending["brief"].get("strategy") or None,
                        ).get("recommendations", [])[:2]
                        return HTTPStatus.OK, {
                            "status": "decision",
                            "decisionId": self._pending["decisionId"],
                            "remainingSec": round(rem, 1),
                            "brief": self._pending["brief"],
                            "legalActions": self._pending["legalActions"],
                            "guideRecommendations": recs,
                        }
                    if self._ended:
                        return HTTPStatus.OK, {"status": "ended", "reason": self._failure or "本局已结束"}
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return HTTPStatus.OK, {"status": "waiting" if self._running else "idle"}
                    self._cond.wait(timeout=min(left, 0.5))

        if action_path == "/submit_action":
            dec_id = str(body.get("decisionId") or "").strip()
            action = body.get("action")
            with self._cond:
                if self._pending is None or self._pending["decisionId"] != dec_id:
                    return HTTPStatus.CONFLICT, {"ok": False, "error": "decisionId 已失效或当前无待决策局面，请重新调用 next_decision"}
                if self._answer is not None:
                    return HTTPStatus.CONFLICT, {"ok": False, "error": "本次决策已提交"}
                ok, validated = validate_submitted_action(action, self._pending["legalActions"])
                if not ok:
                    return HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(validated)}
                self._answer = validated  # type: ignore[assignment]
                self._cond.notify_all()
                return HTTPStatus.OK, {"ok": True, "decisionId": dec_id, "accepted": validated}

        if action_path == "/evaluate_lineup":
            dec_id = str(body.get("decisionId") or "").strip()
            plans = body.get("plans") or []
            if not isinstance(plans, list) or len(plans) > 3 or any(
                not isinstance(plan, list) or len(plan) > 32 or any(type(i) is not int for i in plan)
                for plan in plans
            ):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "plans 须为最多 3 组动作编号列表"}
            with self._cond:
                if self._pending is None or self._pending["decisionId"] != dec_id:
                    return HTTPStatus.CONFLICT, {"ok": False, "error": "decisionId 已失效，无法推演阵容"}
                ev_fn = self._evaluator
            if ev_fn is None:
                return HTTPStatus.OK, {"ok": True, "supported": False, "message": "当前阶段（如开局或首领战）暂不提供单波快速推演"}
            try:
                res = ev_fn(plans)
                with self._cond:
                    if (self._pending is None or self._pending["decisionId"] != dec_id
                            or self._answer is not None):
                        return HTTPStatus.CONFLICT, {"ok": False, "error": "推演期间决策已失效"}
                return HTTPStatus.OK, {"ok": True, "supported": True, **res}
            except Exception as exc:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"阵容推演失败：{exc}"}

        if action_path == "/status":
            return HTTPStatus.OK, self.status_snapshot()

        if action_path == "/end":
            self.end(str(body.get("reason") or "外部请求结束会话"))
            return HTTPStatus.OK, {"ok": True}

        if action_path == "/tool":
            name = str(body.get("name") or "").strip()
            args = body.get("arguments") or {}
            if not isinstance(args, dict):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "arguments 必须为 JSON 对象"}
            return HTTPStatus.OK, self.call_readonly_tool(name, args)

        return HTTPStatus.NOT_FOUND, {"ok": False, "error": f"未知桥接路由：{action_path}"}

    def call_readonly_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """执行本地图鉴与攻略 RAG 只读查询工具。"""
        if name == "inspect_operator":
            return self.guides.catalog.inspect_operator(str(args.get("query") or ""))
        if name == "inspect_bond":
            return self.guides.catalog.inspect_bond(str(args.get("query") or ""))
        if name == "inspect_enemy":
            return self.guides.catalog.inspect_enemy(str(args.get("query") or ""))
        if name == "inspect_item":
            return self.guides.catalog.inspect_item(str(args.get("query") or ""))
        if name == "search_guides":
            return {
                "results": self.guides.search_guides(
                    str(args.get("query") or ""),
                    k=int(args.get("k") or 5),
                    bond=args.get("bond"),
                    commander=args.get("commander"),
                    operator=args.get("operator"),
                    full=bool(args.get("full", False)),
                )
            }
        if name == "get_guide":
            return self.guides.get_guide(str(args.get("guideId") or ""))
        if name == "bond_lineups":
            return self.guides.bond_lineups(str(args.get("bond") or ""))
        if name == "guide_context":
            return self.guides.guide_context(
                round_num=int(args.get("round") or 1),
                guide_id=args.get("guideId"),
                bonds=args.get("bonds"),
                commander=args.get("commander"),
                owned=args.get("owned"),
            )
        return {"ok": False, "error": f"未知只读工具：{name}"}

    def connection_prompt(self) -> str:
        """生成面向 Claude Code / Codex / Antigravity 的一键接入提示词。"""
        self.ensure_started()
        from .external_llm import client_instructions
        instructions = client_instructions(self.root_dir)
        return (
            "请作为我的《明日方舟·卫戍协议》作战台 MCP 决策 Agent 参与本局。\n"
            "先检查你当前原生 MCP 工具列表中是否已有 stronghold-ai 的 next_decision；如已挂载请直接使用。\n"
            "若尚未挂载，请按你的宿主任选一种方式注册本机 stdio MCP 服务（PowerShell）：\n"
            f"- Codex：{instructions['codex']}\n"
            f"- Claude Code：{instructions['claude']}\n"
            f"- Antigravity 等支持 mcpServers 的客户端：{instructions['antigravity']}\n\n"
            "工作流程：\n"
            "1. 持续调用 next_decision(wait=20) 等待局面；若返回 idle 或 waiting 请继续轮询，返回 ended 或我要求停止时结束。\n"
            "2. 拿到 decisionId 后，先阅读 brief 中的资金、本数、合精锐机会、盟约进度与敌情。\n"
            "3. 需要查干员/盟约/敌人/装备详情时调用 inspect_operator / inspect_bond / inspect_enemy / inspect_item；\n"
            "   需要查思路时调用 search_guides / bond_lineups / guide_context；\n"
            "   需要对比最多 3 组买卖方案的实战战力时调用 evaluate_lineup(decisionId, plans=[[...]])。\n"
            "4. 每次从 legalActions 选择一个动作并调用 choose_action(decisionId, actionId)。\n"
            "   允许结束时可用 ready。仅当列表明确提供对应 command 时才可提交 move / equip / destroy。\n"
            "5. 提交成功后使用 next_decision(wait=20, after=刚提交的decisionId) 等待下一步，不要直接操作模拟器或窗口。"
        )
