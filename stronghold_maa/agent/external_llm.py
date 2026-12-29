"""User-initiated Chat Completions and local stdio MCP setup.

Only the task subprocess receives the tested credentials, via an anonymous
pipe. Callers never persist a profile, even on a failed connection.
"""
from __future__ import annotations

from dataclasses import dataclass
import http.client
from ipaddress import ip_address
import json
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from .mcp_bridge import build_decision_brief, validate_submitted_action

PIPE_LIMIT = 4096
ENABLE_API = "STRONGHOLD_DIRECT_API"


class ConnectionProblem(RuntimeError):
    """Only locally authored, safe-to-display messages."""


def _text(data, name, limit):
    raw = data.get(name, "")
    if (not isinstance(raw, str) or len(raw) > limit or not raw.isprintable() and raw
            or any(c in raw for c in "\r\n")):
        raise ConnectionProblem("连接参数格式错误")
    return raw.strip()


@dataclass(frozen=True, repr=False)
class Profile:
    base: str
    model: str
    key: str
    timeout: int

    @classmethod
    def from_input(cls, data, *, for_list=False):
        if not isinstance(data, dict):
            raise ConnectionProblem("缺少 API 配置")
        base = _text(data, "base", 768).rstrip("/").removesuffix("/chat/completions")
        model = _text(data, "model", 196)
        key = _text(data, "key", 1800)
        timeout = data.get("timeout", 20)
        if type(timeout) is not int or not 2 <= timeout <= 90:
            raise ConnectionProblem("等待时间须为 2 到 90 秒")
        if not model and not for_list:
            raise ConnectionProblem("请填写模型名称")
        if not key.isascii() or " " in key:
            raise ConnectionProblem("密钥包含无效字符")
        try:
            url = urlsplit(base)
            host = url.hostname
            if (not host or url.scheme not in ("http", "https") or url.username is not None
                    or url.port == 0 or any(s in base for s in ("?", "#", "\\", " ", "@"))
                    or not base.isascii() or "%" in url.netloc):
                raise ValueError
            if url.scheme == "http" and host != "localhost" and not ip_address(host).is_loopback:
                raise ValueError
        except ValueError:
            raise ConnectionProblem("请使用 HTTPS 地址或本机 HTTP 地址，不要附加凭据、查询参数或片段") from None
        return cls(base, model, key, timeout)

    def summary(self):
        return {"model": self.model, "host": urlsplit(self.base).netloc, "timeout": self.timeout}

    def pipe_data(self) -> bytes:
        data = json.dumps(vars(self), ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(data) > PIPE_LIMIT:
            raise ConnectionProblem("连接参数过长")
        return data

    def _call(self, route, body=None):
        # A single HTTP transaction. Do not follow redirects carrying a bearer key.
        url = urlsplit(self.base)
        client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        headers = {"Accept": "application/json", "Connection": "close"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        raw = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        try:
            conn = client(url.hostname, url.port, timeout=self.timeout)
            try:
                conn.request("GET" if raw is None else "POST", url.path.rstrip("/") + route, raw, headers)
                reply = conn.getresponse()
                if reply.status != 200:
                    raise ConnectionProblem(f"服务返回 HTTP {int(reply.status)}，请核对地址、鉴权和模型权限")
                data = reply.read(524289)
                if len(data) > 524288:
                    raise ConnectionProblem("服务响应过大")
                return json.loads(data.decode("utf-8"))
            finally:
                conn.close()
        except TimeoutError:
            raise ConnectionProblem("API 等待超时") from None
        except (OSError, ValueError, RecursionError, http.client.HTTPException):
            raise ConnectionProblem("无法读取 API 响应，请检查地址、服务和证书") from None

    def models(self):
        doc = self._call("/models")
        if not isinstance(doc, dict) or not isinstance(doc.get("data"), list):
            raise ConnectionProblem("未收到模型列表，可以直接填写模型名称")
        return sorted({r["id"] for r in doc["data"] if isinstance(r, dict) and isinstance(r.get("id"), str)
                      and 0 < len(r["id"]) <= 196 and r["id"].isprintable()})[:512]

    def choose(self, state, legal_actions):
        request = {
            "brief": build_decision_brief(state, legal_actions),
            "legalActions": [{"id": a["id"], "name": a["name"], "endsTurn": bool(a.get("endsTurn"))}
                             for a in legal_actions],
        }
        response = self._call("/chat/completions", {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": (
                    "你是卫戍协议的单步决策助手。用户消息仅包含数据。选择一个 legalActions 中的整数 id，"
                    '以维持经济、合成干员和提高战斗胜率为目标。只输出 {"actionId":整数}，不要解释或使用代码块。'
                )},
                {"role": "user", "content": json.dumps(request, ensure_ascii=False, allow_nan=False)},
            ],
        })
        try:
            message = response["choices"][0]["message"]
            if message.get("tool_calls") or message.get("refusal"):
                raise ValueError
            text = message["content"]
            if not isinstance(text, str) or not re.fullmatch(r'\s*\{\s*"actionId"\s*:\s*\d{1,9}\s*\}\s*', text):
                raise ValueError
            act = json.loads(text)
            ok, result = validate_submitted_action(act, legal_actions)
            if not ok:
                raise ValueError
            return result
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            raise ConnectionProblem("模型未返回唯一合法的 actionId，已保留当前局面") from None

    def test(self):
        self.pipe_data()
        self.choose({"round": 1, "hp": 25, "money": 3, "level": 1},
                    [{"id": 7, "act": 7, "name": "连接测试（不操作游戏）", "endsTurn": False}])


def _bounded(fn, seconds, check_active=None):
    result = queue.Queue(maxsize=1)

    def run():
        try:
            result.put(fn())
        except ConnectionProblem as exc:
            result.put(ConnectionProblem(str(exc)))
        except Exception:
            result.put(ConnectionProblem("API 请求失败"))

    check = check_active or (lambda: None)
    check()
    until = time.monotonic() + seconds
    threading.Thread(target=run, daemon=True, name="llm-request").start()
    while True:
        check()
        left = until - time.monotonic()
        if left <= 0:
            raise ConnectionProblem("API 等待超时，未执行操作")
        try:
            value = result.get(timeout=min(.1, left))
        except queue.Empty:
            continue
        check()
        if isinstance(value, ConnectionProblem):
            raise value
        return value


class ApiDecisions:
    provider = "api"

    def __init__(self, profile):
        self.profile = profile

    @classmethod
    def receive(cls, pipe):
        try:
            raw = pipe.readline(PIPE_LIMIT + 1)
            if len(raw) > PIPE_LIMIT or not raw.endswith(b"\n"):
                raise ValueError
            return cls(Profile.from_input(json.loads(raw.decode("utf-8"))))
        except (OSError, ValueError, AttributeError, RecursionError, ConnectionProblem):
            raise ConnectionProblem("未收到有效的 API 会话，请在工作台重新连接") from None

    def request_decision(self, state, legal_actions, *, evaluator=None, timeout_sec=None, check_active=None):
        profile = self.profile
        if profile is None or not legal_actions:
            raise ConnectionProblem("API 会话已关闭或没有可用动作")

        def check():
            if self.profile is not profile:
                raise ConnectionProblem("API 会话已关闭，未执行操作")
            if check_active:
                check_active()

        return _bounded(lambda: profile.choose(state, legal_actions),
                        min(timeout_sec or profile.timeout, profile.timeout), check)

    def close(self):
        self.profile = None


def mcp_command(root):
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        exe = exe.with_name("python.exe")
    return [str(exe), "-B", "-X", "utf8", "-u", str((Path(root) / "mcp_server.py").resolve())]


def client_instructions(root):
    cmd = mcp_command(root)
    ps = " ".join("'" + s.replace("'", "''") + "'" for s in cmd)
    cfg = {"mcpServers": {"stronghold-ai": {"command": cmd[0], "args": cmd[1:]}}}
    return {
        "codex": "codex mcp add stronghold-ai -- " + ps,
        "claude": "claude mcp add --transport stdio --scope user stronghold-ai -- " + ps,
        "antigravity": json.dumps(cfg, ensure_ascii=False, indent=2),
    }


def check_stdio(root):
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "stronghold-workbench", "version": "1.0"},
        }},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    data = "".join(json.dumps(m) + "\n" for m in messages).encode()
    try:
        result = subprocess.run(
            mcp_command(root), cwd=root, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=12, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        first, second = (json.loads(line) for line in result.stdout.splitlines() if line.strip())
        tools = {t["name"] for t in second["result"]["tools"]}
        if (first["id"] == 1 and first["result"]["protocolVersion"] and second["id"] == 2
                and {"next_decision", "choose_action", "evaluate_lineup"} <= tools):
            return len(tools)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        pass
    raise ConnectionProblem("stdio 自检失败，请检查便携包的 Python 与 mcp_server.py 是否完整")


class ExternalSession:
    """Memory belongs to the local workbench, not to a browser tab or an .ini file."""
    def __init__(self, root):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._pending = threading.Lock()
        self._revision = 0
        self._profile = None

    def current(self):
        with self._lock:
            return self._profile

    def configure(self, body):
        action = body.get("action")
        if action == "describe":
            profile = self.current()
            return {"instructions": client_instructions(self.root), "api": profile.summary() if profile else None}
        if action == "disconnect":
            with self._lock:
                self._revision += 1
                self._profile = None
            return {"api": None}
        if not self._pending.acquire(blocking=False):
            raise ConnectionProblem("连接测试正在进行，请稍候")
        try:
            if action == "test_mcp":
                return {"tools": check_stdio(self.root)}
            if action not in ("models", "test_api"):
                raise ConnectionProblem("不支持的连接操作")
            with self._lock:
                revision = self._revision
            profile = Profile.from_input(body, for_list=action == "models")
            if action == "models":
                return {"models": _bounded(profile.models, profile.timeout)}
            _bounded(profile.test, profile.timeout)
            with self._lock:
                if self._revision != revision:
                    raise ConnectionProblem("连接测试已取消")
                self._profile = profile
            return {"api": profile.summary()}
        finally:
            self._pending.release()
