"""Rerank only host-verified economy candidates, keeping the native board and layout executor."""
from __future__ import annotations

import math
from pathlib import Path

from .brain_protocol import GameSnapshot, ProtocolError, native_primitive


def _logsum(scores):
    high = max(scores)
    if not all(math.isfinite(x) for x in scores):
        raise ProtocolError("经济策略评分无效")
    return high + math.log(math.fsum(math.exp(x - high) for x in scores))


def _identity(action):
    return action.kind, tuple(sorted(action.fields.items()))


class EconomyReranker:
    def __init__(self, model, data_dir: Path, label: str):
        self.model = model
        self.data_dir = data_dir
        self.label = label
        self.seq = 0

    def rank(self, seat, screen, env, ranked, candidates):
        self.seq += 1
        snapshot = GameSnapshot.from_native(dict(seat.state, op="rank"), self.seq,
                                            seat=seat, screen=screen, env=env, data_dir=self.data_dir)
        allowed = {}
        legal = []
        for i, choice in candidates:
            if isinstance(choice, str):
                continue
            if ranked[i]["kind"] not in {"buy", "offer", "freeze", "refresh", "end", "level", "sell"}:
                continue
            action = native_primitive(ranked[i], slots=seat.slots)
            if action is None or _identity(action) in allowed:
                continue
            allowed[_identity(action)] = i
            legal.append(action.to_dict())
        if not legal:
            return ranked
        context = self.model.context(env, screen) if hasattr(self.model, "context") else {}
        snapshot = GameSnapshot.freeze({**snapshot.to_dict(), **context, "legal_actions": legal})
        decision = self.model.decide(snapshot)
        predictions = {}
        for _, action in decision.valid(snapshot):
            i = allowed.get(_identity(action))
            if i is not None and action.score is not None:
                predictions[i] = float(action.score)
        if len(predictions) < 2:
            return ranked
        # Keep the original total probability of the supported subset. Scores
        # from two networks have unrelated scales and must not be added raw.
        shift = _logsum([float(ranked[i]["logit"]) for i in predictions]) - _logsum(list(predictions.values()))
        result = [dict(row, logit=predictions[i] + shift) if i in predictions else row
                  for i, row in enumerate(ranked)]
        return sorted(result, key=lambda row: -float(row["logit"]))


def for_profile(key, root):
    from .weight_bank import V440, SP3, requested, sp3_file
    cfg = requested(key)
    if cfg and cfg["economy"] == V440:
        from .alpha_stronghold import AlphaStronghold, LABEL
        data = root / "data"
        return EconomyReranker(AlphaStronghold(root.parents[1], data), data, LABEL)
    if cfg and cfg["economy"] == SP3:
        from .garrison_sp3 import GarrisonSP3
        data = root / "data"
        return EconomyReranker(GarrisonSP3(sp3_file(root.parents[1]), data), data, "SP3")
    return None
