"""Translate end-of-prep swaps into the existing, receipt-checked live gestures."""
from __future__ import annotations

from dataclasses import dataclass

from .alphaark_runtime import AlphaArkError


def _identity(unit):
    return (unit["name"], bool(unit.get("elite")), bool(unit.get("is_stand_in")),
            tuple((i["name"], bool(i.get("elite"))) for i in unit.get("items", ())))


def _roster(seat):
    return {p["uid"]: _identity(seat.identity(p["uid"]))
            for group in ("board", "bench") for p in seat.state[group]}


def _same_state(seat):
    q = seat.state
    return (q["round"], q.get("map"), q["level"], q["money"], q["free"], q["cap"])


@dataclass
class SwapPlan:
    """Only carry out disjoint pairs from one final engine recommendation."""
    pairs: list[tuple[int, int]]
    roster: dict
    state: tuple
    decision: dict
    stage: str = "start"
    landing: int | None = None

    def record(self, kind, uid, dest):
        if self.stage == "done":
            return
        if self.stage == "withdrawing" and kind == "bench" and uid == self.pairs[0][1]:
            if type(dest) is int and 100 <= dest < 110 and dest not in self.roster:
                self.roster[dest] = self.roster.pop(uid)
                self.stage = "deploy"
                return
        if self.stage == "deploying" and kind == "field" and uid == self.pairs[0][0]:
            if dest == self.landing and dest not in self.roster:
                self.roster[dest] = self.roster.pop(uid)
                self.pairs.pop(0)
                self.stage = "start"
                return
        self.stage = "interrupted"

    def next(self, brain, seat, st, locked, blocked):
        from .alphaark_policy import Choice, Seat, _bench_is_full
        if self.stage not in ("start", "deploy"):
            raise AlphaArkError("换人尚未收到对应的移动回执，等待复核")
        if (not _eligible(seat, st, locked, blocked)
                or _same_state(seat) != self.state or _roster(seat) != self.roster):
            raise AlphaArkError("换人时阵容、装备或阶段变化，重新核对后再继续")
        q = seat.state
        if not self.pairs:
            self.stage = "done"
            return Choice("end", "换人完成，按当前阵容摆位", {"kind": "end"})
        incoming, outgoing = self.pairs[0]
        if self.stage == "deploy":
            if not any(p["uid"] == incoming and p["slot"] + 100 == incoming for p in q["bench"]):
                raise AlphaArkError("换人目标已离开原整备位置")
            choice = brain._candidate(dict(kind="field", uid=incoming), seat, st, locked, blocked, False)
            if isinstance(choice, str):
                raise AlphaArkError("换人等待上场条件恢复：" + choice)
            self.landing = brain.board_uid(choice.placement["cell"])
            self.stage = "deploying"
            return choice

        # Dry-plan a legal landing first. Never open a slot by selling.
        if _bench_is_full(q, st):
            return None
        after = Seat({**q, "board": [p for p in q["board"] if p["uid"] != outgoing]},
                     pieces={uid: row for uid, row in seat.pieces.items() if uid != outgoing})
        if len(after.state["board"]) + 1 != len(q["board"]):
            return None
        try:
            plan = brain.layout(after, incoming)["plan"]
        except AlphaArkError:
            return None
        if len(plan) != 1 or plan[0].get("uid") != incoming:
            return None
        choice = brain._candidate(dict(kind="bench", uid=outgoing), seat, st, locked, blocked, False)
        if isinstance(choice, str):
            return None
        self.stage = "withdrawing"
        return choice


def _eligible(seat, st, locked, blocked):
    from .onnx_brain import ACT_REFRESH
    q = seat.state
    return (1 <= q["round"] <= 13 and not q["promo"] and not seat.unknown_board
            and not q["unknown_bench"] and not q.get("links") and bool(q.get("tiles"))
            and not {"bench", "board", "shop"} & set(locked) and ACT_REFRESH not in blocked
            and not any(isinstance(b, tuple) and b and b[0] == "unverified" for b in blocked)
            and not any(getattr(st, k, False) for k in ("is_ready", "is_battle", "is_spectating", "in_promo_pick"))
            and not any(p.get("is_stand_in") or p.get("is_summon") for p in seat.pieces.values()))


def finish_step(brain, seat, st, locked, blocked, end=None):
    from .alphaark_policy import Choice, _bench_is_full
    plan = brain._swap_plan
    q = seat.state
    if plan is None:
        if (end is None or not _eligible(seat, st, locked, blocked) or _bench_is_full(q, st)
                or not q["bench"] or not q["board"] or len(q["board"]) > q["cap"]):
            return end
        swaps = brain.runner.request("swaps", q).get("swaps")
        if not isinstance(swaps, list) or not 1 <= len(swaps) <= 3:
            return end
        hand = {p["uid"] for p in q["bench"] if p["uid"] == p["slot"] + 100}
        board = {p["uid"] for p in q["board"]}
        pairs = []
        for pair in swaps:
            if (not isinstance(pair, list) or len(pair) != 2 or not all(type(n) is int for n in pair)
                    or pair[0] not in hand or pair[1] not in board):
                return end
            hand.remove(pair[0])
            board.remove(pair[1])
            pairs.append(tuple(pair))
        plan = SwapPlan(pairs, _roster(seat), _same_state(seat), dict(brain.last_decision))
    choice = plan.next(brain, seat, st, locked, blocked)
    if choice is None:
        brain._swap_plan = None
        return end or Choice("end", "换人条件不足，按现有阵容摆位", {"kind": "end"})
    brain._swap_plan = None if plan.stage == "done" else plan
    brain.last_decision = dict(plan.decision, action=choice.kind, label=choice.label,
                               reason="AlphaArk 0.4.0 采购结束后换人", phase="swaps")
    return choice
