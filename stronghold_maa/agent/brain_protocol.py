"""SBP v1 本机脑接入。只交换规范局面和动作，不给引擎设备控制接口。"""
from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Protocol
import weakref

from .brain_snapshot import GameSnapshot
from .windows_job import WindowsJobGuard

PROTOCOL = "sbp:1"
MAX_BYTES = 256 * 1024
CAPABILITY = {"prep": "economy", "promo": "economy", "placement": "placement", "reward": "reward"}
DIRECTIONS = ("left", "right", "up", "down")
KINDS = {
    "buy_shop": ("slot",), "refresh_shop": (), "toggle_lock_shop": (), "level_up": (),
    "deploy": ("uid",), "move_or_swap": ("uid", "row", "col", "dir"),
    "retreat_to_bench": ("uid",), "sell": ("uid",), "equip": ("item_uid", "target_uid"),
    "choose_reward": ("index",), "use_strategy_skill": (), "end_prep": (),
    "set_formation": ("placements",), "link": ("uid", "target_uid"),
}


class ProtocolError(RuntimeError):
    """不完整的回包、超时和越界一律不进入触控层。"""


class StaleDecision(ProtocolError):
    """上次决策所属的局面已失效，只允许重新观察。"""


def _int(n, low=0, high=2 ** 32 - 1):
    return type(n) is int and low <= n <= high


def _position(row: dict):
    return (isinstance(row, dict) and set(row) == {"uid", "col", "row", "dir"}
            and _int(row.get("uid"), 1) and _int(row.get("col"), 0, 6) and _int(row.get("row"), 0, 3)
            and row.get("dir") in DIRECTIONS)


@dataclass(frozen=True)
class ActionPrimitive:
    kind: str
    fields: dict = field(default_factory=dict)
    score: float | None = None

    @classmethod
    def parse(cls, row: dict) -> ActionPrimitive:
        kind = row.get("kind") if isinstance(row, dict) else None
        if not isinstance(kind, str) or kind not in KINDS:
            raise ProtocolError("未知的标准动作")
        args = {k: v for k, v in row.items() if k not in ("kind", "score")}
        expected = set(KINDS[kind])
        if kind == "use_strategy_skill":
            if args.get("target_uid") is None:
                args.pop("target_uid", None)
            else:
                expected.add("target_uid")
        if kind == "deploy" and set(args) != {"uid"}:
            expected.update(("col", "row", "dir"))
        if set(args) != expected:
            raise ProtocolError("动作参数缺失或含有未知字段")
        for key in expected:
            if key.endswith("uid") and not _int(args[key], 1):
                raise ProtocolError("无效的实体编号")
            if key in {"slot", "index"} and not _int(args[key], 0, 5):
                raise ProtocolError("槽位或奖励越界")
        if "col" in args and not _position(args):
            raise ProtocolError("目标格子或朝向越界")
        if kind == "set_formation":
            plan = args["placements"]
            if (not isinstance(plan, list) or not 1 <= len(plan) <= 12 or not all(map(_position, plan))
                    or len({r["uid"] for r in plan}) != len(plan)
                    or len({(r["col"], r["row"]) for r in plan}) != len(plan)):
                raise ProtocolError("目标阵型无效或有重复格子")
        score = row.get("score")
        if score is not None and (type(score) not in (int, float) or not -1e30 <= score <= 1e30):
            raise ProtocolError("评分必须是有限数")
        return cls(kind, args, score)

    def to_dict(self):
        return {"kind": self.kind, **self.fields, **({"score": self.score} if self.score is not None else {})}

    def permitted(self, doc: dict) -> bool:
        """有可执行列表时，模型只能选择列表中的已核实引用。"""
        if not self.legal(doc):
            return False
        choices = doc.get("legal_actions")
        if choices is None or doc["phase"] == "placement":
            return True
        if self.kind == "deploy":
            return any(a.get("kind") == "deploy" and self.fields["uid"] == a.get("uid") for a in choices)
        return {"kind": self.kind, **self.fields} in choices

    def legal(self, doc: dict) -> bool:
        """第一层引用检查，后续仍须经过游戏可行动作及触控回执校验。"""
        kind, a = self.kind, self.fields
        phase = doc["phase"]
        if phase in ("promo", "reward"):
            key, i = ("promo_choices", "slot") if phase == "promo" else ("reward_choices", "index")
            return kind == "choose_reward" and any(x.get(i) == a["index"] for x in doc[key])
        board = {x["uid"] for x in doc["board"]}
        bench = {x["uid"] for x in doc["bench"]}
        incoming = doc.get("incoming_uid")
        if phase == "placement":
            if kind not in ("set_formation", "move_or_swap", "deploy"):
                return False
        elif kind in ("set_formation", "move_or_swap", "choose_reward"):
            return False
        if kind == "buy_shop":
            return any(x["slot"] == a["slot"] and x.get("bought") is False for x in doc["shop"])
        if kind == "sell":
            return a["uid"] in board | bench
        if kind == "retreat_to_bench":
            return a["uid"] in board
        if kind == "equip":
            return a["target_uid"] in board | bench and a["item_uid"] in {x["uid"] for x in doc["equip_bag"]}
        if kind == "link":
            return a["uid"] != a["target_uid"] and {a["uid"], a["target_uid"]} <= board | bench
        if kind == "use_strategy_skill":
            skill = (doc.get("strategy") or {}).get("skill") or {}
            return skill.get("ready") is True and (
                (skill.get("interaction") == "click" and not a)
                or (skill.get("interaction") == "drag_target" and a.get("target_uid") in board | bench))
        if kind in ("set_formation", "deploy", "move_or_swap"):
            if kind == "deploy" and (a["uid"] not in bench or (phase == "placement" and incoming != a["uid"])):
                return False
            if kind == "deploy" and "col" not in a:
                return phase == "prep"
            if kind == "move_or_swap" and (a["uid"] not in board or incoming is not None):
                return False
            plan = a.get("placements", [a])
            if kind == "set_formation":
                expected = board if incoming is None else {incoming}
                if {x["uid"] for x in plan} != expected or (incoming is not None and incoming not in bench):
                    return False
            cells = {(x["col"], x["row"]) for x in plan}
            tiles = {(p[0], p[1]) for p in doc.get("tiles") or []}
            blocked = {(u["col"], u["row"]) for u in doc.get("unknown_regions") or [] if u["area"] == "board"}
            if incoming is not None or kind == "deploy":
                blocked.update((u["col"], u["row"]) for u in doc["board"])
            return (not tiles or cells <= tiles) and not (cells & blocked)
        return kind in ("refresh_shop", "toggle_lock_shop", "level_up", "end_prep")


def native_primitive(row: dict, *, slots=None, rewards=None) -> ActionPrimitive | None:
    """模型返回的压缩序号只能在本次观测的映射表内反查。"""
    kind = row.get("kind")
    simple = {"end": "end_prep", "refresh": "refresh_shop", "level": "level_up", "freeze": "toggle_lock_shop"}
    if kind in simple:
        result = dict(kind=simple[kind])
    elif kind in ("buy", "offer", "card"):
        idx = row["idx"]
        source = rewards if kind == "card" else slots
        if source is not None:
            idx = source[idx]
        result = dict(kind="buy_shop", slot=idx) if kind == "buy" else dict(kind="choose_reward", index=idx)
    elif kind in ("bench", "sell", "field"):
        result = dict(kind={"bench": "retreat_to_bench", "sell": "sell", "field": "deploy"}[kind], uid=row["uid"])
    elif kind == "equip":
        result = dict(kind="equip", item_uid=row["item"], target_uid=row["target"])
    elif kind == "strategy_skill":
        result = dict(kind="use_strategy_skill", target_uid=row.get("target_uid"))
    elif kind == "link":
        result = dict(kind="link", uid=row["source"], target_uid=row["target"])
    else:
        return None
    return ActionPrimitive.parse(result)


@dataclass(frozen=True)
class Decision:
    match_id: str
    request_id: str
    state_seq: int
    candidates: tuple[ActionPrimitive, ...]
    deadline: float
    source: Any = field(repr=False, compare=False, default=None)

    def ensure_current(self, current: int):
        if self.state_seq != current or time.monotonic() > self.deadline:
            raise StaleDecision("脑回复过期，等待重新观察")

    def valid(self, snapshot: GameSnapshot):
        self.ensure_current(snapshot.state_seq)
        state = snapshot.to_dict()
        return [(i, action) for i, action in enumerate(self.candidates) if action.permitted(state)]


class Brain(Protocol):
    capabilities: frozenset[str]

    def decide(self, snapshot: GameSnapshot) -> Decision: ...
    def feedback(self, decision: Decision, index: int, ok: bool, reason: str) -> None: ...
    def close(self) -> None: ...

_clients = weakref.WeakSet()


@atexit.register
def _stop_children():
    for client in list(_clients):
        client.abort()


def _no_dupes(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ProtocolError("回包含重复字段")
        result[key] = value
    return result


def _bad_number(_):
    raise ProtocolError("回包含非法数字")


class SbpStdioClient:
    """有界的同步请求。调用方必须先验证程序和信任级别，通信错误后不自动重启。"""

    def __init__(self, argv, cwd, *, startup_ms: int = 5000):
        if (not argv or not Path(argv[0]).is_absolute() or not Path(cwd).is_dir()
                or not _int(startup_ms, 1, 30_000)):
            raise ProtocolError("本机引擎启动参数无效")
        self.proc = None
        self.job = None
        self.match_id = None
        self._seq = self._nonce = 0
        self._lock = threading.RLock()
        self._startup_ms = startup_ms
        self.capabilities = frozenset()
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}}
        env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        cmd = list(map(str, argv))
        if os.name == "nt":
            # 先启动只等待许可字节的本机引导程序。成功加入作业后才能派生目标进程。
            cmd = [sys.executable, "-I", "-B", "-u", "-X", "utf8",
                   str(Path(__file__).with_name("brain_child.py").resolve()), *cmd]
            self.job = WindowsJobGuard()
        try:
            self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, start_new_session=os.name != "nt",
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            _clients.add(self)
            if self.job is not None:
                if not self.job.bind(self.proc):
                    raise ProtocolError("无法限制外部进程的生命周期")
                self.proc.stdin.write(b"1")
                self.proc.stdin.flush()
            hello = self._request("hello", "hello_ack", startup_ms)
            caps = hello.get("capabilities")
            if (not isinstance(caps, list) or not caps or not all(isinstance(c, str) and c in CAPABILITY.values()
                                                                for c in caps)
                    or not isinstance(hello.get("engine_id"), str) or not 1 <= len(hello["engine_id"]) <= 96
                    or not isinstance(hello.get("game_versions"), list)
                    or not all(isinstance(v, str) for v in hello["game_versions"])):
                raise ProtocolError("外部引擎未声明有效能力或游戏版本")
            self.hello = hello
            self.capabilities = frozenset(caps)
        except BaseException:
            self.abort()
            raise

    def abort(self):
        job, self.job = self.job, None
        proc, self.proc = self.proc, None
        _clients.discard(self)
        if job is not None:
            job.close()
        if proc is None:
            return
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGKILL)
            elif proc.poll() is None:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=0.5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for fp in (proc.stdin, proc.stdout):
            try:
                if fp is not None:
                    fp.close()
            except OSError:
                pass

    def _request(self, kind, reply_kind, timeout, **body):
        with self._lock:
            self._nonce += 1
            request_id = str(self._nonce)
            envelope = dict(protocol=PROTOCOL, type=kind, request_id=request_id, **body)
            data = json.dumps(envelope, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode() + b"\n"
            if len(data) > MAX_BYTES:
                raise ProtocolError("发送数据过长")
            proc = self.proc
            if proc is None:
                raise ProtocolError("插件已停止")
            inbox = queue.Queue(maxsize=1)

            def exchange():
                try:
                    proc.stdin.write(data)
                    proc.stdin.flush()
                    value = proc.stdout.readline(MAX_BYTES + 1)
                except (OSError, ValueError):
                    value = None
                inbox.put_nowait(value)

            deadline = time.monotonic() + timeout / 1000
            threading.Thread(target=exchange, name="sbp-io", daemon=True).start()
            try:
                line = inbox.get(timeout=max(0, deadline - time.monotonic()))
                if not line or len(line) > MAX_BYTES or not line.endswith(b"\n"):
                    raise ProtocolError("插件退出、回复过长或不完整")
                reply = json.loads(line.decode("utf-8"), object_pairs_hook=_no_dupes, parse_constant=_bad_number)
                if (not isinstance(reply, dict) or reply.get("protocol") != PROTOCOL
                        or reply.get("type") != reply_kind or reply.get("request_id") != request_id):
                    raise ProtocolError("插件协议、回复类型或请求号不符")
                if ("match_id" in body and reply.get("match_id") != body["match_id"]
                        or "state_seq" in body and (type(reply.get("state_seq")) is not int
                                                   or reply["state_seq"] != body["state_seq"])):
                    raise StaleDecision("插件回复来自其他对局或其他局面")
                if time.monotonic() > deadline:
                    raise queue.Empty
                return reply
            except queue.Empty:
                self.abort()
                raise StaleDecision("插件等待超时，已结束子进程") from None
            except ProtocolError:
                self.abort()
                raise
            except (TypeError, ValueError, RecursionError, OverflowError):
                self.abort()
                raise ProtocolError("插件回复不是有效的单行 JSON") from None

    def start(self, match_id: str, **options):
        with self._lock:
            if self.match_id is not None or not isinstance(match_id, str) or not 0 < len(match_id) <= 96:
                raise ProtocolError("对局生命周期不符")
            visible = {k: options.get(k) for k in ("mode", "difficulty", "strategy_id", "banned_bonds", "diy_pool", "seed")}
            self._request("session_start", "session_ack", self._startup_ms, match_id=match_id, **visible)
            self.match_id, self._seq = match_id, 0

    def decide(self, snapshot: GameSnapshot) -> Decision:
        with self._lock:
            start = time.monotonic()
            doc = snapshot.to_dict()
            if self.match_id is None or doc["state_seq"] <= self._seq:
                raise StaleDecision("尚未开局或重复提交了旧局面")
            if CAPABILITY[doc["phase"]] not in self.capabilities or doc["game_version"] not in self.hello["game_versions"]:
                raise ProtocolError("插件不支持本阶段或版本")
            self._seq = doc["state_seq"]
            reply = self._request("decide", "decision", doc["timeout_ms"], match_id=self.match_id,
                                  state_seq=self._seq, phase=doc["phase"], timeout_ms=doc["timeout_ms"], snapshot=doc)
            try:
                rows = reply.get("candidates")
                if not isinstance(rows, list) or len(rows) > 512:
                    raise ProtocolError("候选列表不合法")
                actions = tuple(ActionPrimitive.parse(row) for row in rows)
                result = Decision(self.match_id, reply["request_id"], self._seq, actions,
                                  start + doc["timeout_ms"] / 1000, self)
                result.ensure_current(self._seq)
                return result
            except ProtocolError:
                self.abort()
                raise

    def feedback(self, decision: Decision, index: int, ok: bool, reason: str):
        with self._lock:
            if (decision.source is not self or decision.match_id != self.match_id or type(ok) is not bool
                    or not _int(index, 0, len(decision.candidates) - 1) or not isinstance(reason, str)
                    or not reason.isascii() or not reason.replace("_", "").isalnum() or len(reason) > 48):
                raise ProtocolError("动作回执缺少有效关联")
            self._request("action_feedback", "feedback_ack", 400, match_id=self.match_id,
                          decision_id=decision.request_id, action_index=index, state_seq=decision.state_seq,
                          ok=ok, reason_code=reason)

    def end(self):
        with self._lock:
            if self.match_id is not None and self.proc is not None:
                self._request("session_end", "session_ended", 500, match_id=self.match_id)
            self.match_id = None

    def close(self):
        try:
            self.end()
            if self.proc is not None:
                self._request("shutdown", "shutdown_ack", 500)
        except ProtocolError:
            pass
        finally:
            self.abort()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CompositeBrain:
    """按声明能力选脑。只会路由到显式传入的对象，不按插件返回值加载文件。"""

    def __init__(self, primary: Brain, fallback: Brain | None = None):
        self.brains = (primary,) if fallback is None or fallback is primary else (primary, fallback)
        self.capabilities = frozenset().union(*(b.capabilities for b in self.brains))

    def for_phase(self, phase: str):
        cap = CAPABILITY[phase]
        return next((b for b in self.brains if cap in b.capabilities), None)

    def decide(self, snapshot: GameSnapshot):
        brain = self.for_phase(snapshot.phase)
        if brain is None:
            raise ProtocolError("没有适配本阶段的决策引擎")
        decision = brain.decide(snapshot)
        if (brain is self.brains[0] and len(self.brains) > 1
                and CAPABILITY[snapshot.phase] in self.brains[1].capabilities and not decision.valid(snapshot)):
            # 无可用动作只委托同一局面，不能拿旧回复复用，也不延长请求时限。
            remaining = int((decision.deadline - time.monotonic()) * 1000)
            if remaining < 1:
                raise StaleDecision("混搭决策已超时")
            short = GameSnapshot.freeze(dict(snapshot.to_dict(), timeout_ms=min(remaining, snapshot.timeout_ms)))
            return self.brains[1].decide(short)
        return decision

    def feedback(self, decision: Decision, index: int, ok: bool, reason: str):
        for brain in self.brains:
            if decision.source is brain:
                brain.feedback(decision, index, ok, reason)
                return
        raise ProtocolError("回执未关联到本次决策的引擎")

    def close(self):
        for brain in self.brains:
            brain.close()


class BrainRouter:
    """调用方可在观察到新的实机状态时使在途请求失效，执行前还会核对一次。"""

    def __init__(self, brain: Brain, *, unchanged: Callable[[], bool] | None = None):
        self.brain = brain
        self._current = self._spent = 0
        self._snapshot = self._decision = None
        self._lock = threading.Lock()
        self.unchanged = unchanged

    def invalidate(self):
        with self._lock:
            self._spent = self._current
            return self._current + 1

    def ensure_current(self, decision: Decision):
        with self._lock:
            decision.ensure_current(self._current)
            if self._spent == self._current or self._decision is not decision:
                raise StaleDecision("该决策已执行、被替换或作废")
        if self.unchanged is not None and not self.unchanged():
            raise StaleDecision("决策期间局面已变化")

    def decide(self, snapshot: GameSnapshot):
        with self._lock:
            seq = snapshot.state_seq
            if seq <= self._current:
                raise StaleDecision("过期的请求序号")
            self._current = seq
            self._snapshot, self._decision = snapshot, None
        decision = self.brain.decide(snapshot)
        with self._lock:
            if self._current != seq or decision.state_seq != seq:
                raise StaleDecision("局面与返回的序号不符")
            self._decision = decision
        self.ensure_current(decision)
        return decision

    def execute(self, decision: Decision, index: int, apply: Callable[[ActionPrimitive], bool]):
        """派发前复核局面和候选，成功状态必须来自真实回执。"""
        if not _int(index, 0, len(decision.candidates) - 1):
            raise ProtocolError("候选号无效")
        self.ensure_current(decision)
        with self._lock:
            decision.ensure_current(self._current)
            if self._spent == self._current or self._decision is not decision:
                raise StaleDecision("该决策已执行、被替换或作废")
            if self._snapshot is None or not decision.candidates[index].permitted(self._snapshot.to_dict()):
                raise ProtocolError("动作不在当前局面的合法候选内")
            self._spent = self._current
        ok = False
        try:
            ok = apply(decision.candidates[index]) is True
            return ok
        finally:
            self.brain.feedback(decision, index, ok, "confirmed" if ok else "unconfirmed")
