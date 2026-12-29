"""CPU-only inference for AlphaStronghold v440 on already approved economic actions.

The upstream MIT encoder is fixed build data. QuickJS receives JSON only and
has no file, process, game or network bindings. No checkpoint is deserialized.
"""
from __future__ import annotations

from collections import defaultdict
from importlib import util
import json
import math
from pathlib import Path
import threading
import time

from .brain_protocol import ActionPrimitive, Decision, ProtocolError

LABEL = "AlphaStronghold v440"
BIN = "weights/economy/alpha_stronghold_v440/v440.onnx"
ENGINE = "alpha_stronghold"
PINNED = {
    BIN: "49f3ac6b425b5e6cc213a0101f180358fd115d91b9be40a232892a5677231666",
    ENGINE + "/_quickjs.pyd": "f958522ab7f6299aba1588e748b3a82449ebefffcb9ef586977a1a54c86f811b",
    ENGINE + "/encode.js": "75192b5a6db9b4df9432f91492762f3d4b704ac4c30efb9863b799154df2ff0d",
    ENGINE + "/vocab.json": "78f7144ca47f96e6f4915c80f22bb6c7e5cac546b5411d01e1f110982b3d67f1",
}
TABLES = ("chess", "items", "config", "bonds", "enemies", "garrisons", "tokens")


def check_files(app: Path, *, force=False):
    from .engine_profiles import _check_digest, _signature
    from .model_store import _plain
    for rel, digest in PINNED.items():
        p = app
        for part in rel.split("/"):
            p /= part
            if not _plain(p):
                raise ValueError("v440 数据路径无效")
        if not p.is_file() or p.stat().st_size > 48 * 1024**2:
            raise ValueError("v440 组件缺失或过大")
        verify = _check_digest.__wrapped__ if force else _check_digest
        verify(p, digest, _signature(p))


def batch(raw: dict):
    """Single-seat equivalent of the upstream packed batch for inference."""
    import numpy as np

    integers = np.array(raw["ints"], dtype="int64").reshape(-1, 5)
    n = len(integers)
    floats = np.array(raw["floats"], dtype="float32").reshape(n, 24)
    candidates = np.array(raw["ci"], dtype="int64").reshape(-1, 4)
    c = len(candidates)
    cand_f = np.array(raw["cf"], dtype="float32").reshape(c, 16)
    context = np.array(raw["ctx"], dtype="int64").reshape(2)
    if (not 0 < n <= 512 or integers[0, 0] != 0 or not 0 < c <= 256 or c != len(raw["index"]) or
            context[0] not in (3, 4) or not 0 <= context[1] <= 7 or
            np.any(integers[:, 0] == 9) or not np.isfinite(floats).all() or
            not np.isfinite(cand_f).all() or np.any(candidates[:, 0] < 0) or
            np.any(candidates[:, 0] >= 24) or np.any(candidates[:, 3] < 0) or
            np.any(candidates[:, 3] >= 4096)):
        raise ProtocolError("v440 观测不合法")

    eq = integers[:, 0] == 4
    core = ~eq
    size = int(core.sum())
    remap = np.full(n, -1, dtype="int64")
    remap[core] = np.arange(size)
    for col in (1, 2):
        ref = candidates[:, col]
        if np.any((ref >= n) | (ref < -1)):
            raise ProtocolError("v440 动作引用越界")
        valid = ref >= 0
        ref[valid] = remap[ref[valid]]
    owners = np.zeros((size, max(1, n - size)), dtype="float32")
    if eq.any():
        refs = integers[eq, 3]
        if (refs < 0).any() or (refs >= n).any() or (remap[refs] < 0).any():
            raise ProtocolError("v440 装备归属无效")
        owners[remap[refs], np.arange(len(refs))] = 1
        equip_i, equip_f = integers[eq], floats[eq]
    else:
        # The neutral column avoids zero-sized attention inputs on CPU.
        equip_i = np.zeros((1, 5), dtype="int64")
        equip_f = np.zeros((1, 24), dtype="float32")
    return dict(rec_i=integers[core], rec_f=floats[core], equip_i=equip_i, equip_f=equip_f,
                owners=owners, cand_i=candidates, cand_f=cand_f, context=context)


def collapse(actions, indices, logits):
    """Pool the layout variants of READY. They authorize no new input."""
    grouped = defaultdict(list)
    for index, score in zip(indices, logits, strict=True):
        if type(index) is not int or index not in range(len(actions)) or not math.isfinite(score):
            raise ProtocolError("v440 评分无效")
        grouped[index].append(float(score))
    result = []
    for idx, scores in grouped.items():
        original = ActionPrimitive.parse(actions[idx])
        if len(scores) > 1 and (original.kind != "end_prep" or len(scores) != 4):
            raise ProtocolError("v440 动作重复")
        top = max(scores)
        logit = top + math.log(math.fsum(math.exp(s - top) for s in scores))
        result.append(ActionPrimitive(original.kind, original.fields, logit))
    return tuple(sorted(result, key=lambda a: -a.score))


class AlphaStronghold:
    capabilities = frozenset({"economy"})
    trust_tier = "trusted_pinned"

    @staticmethod
    def context(env, screen):
        diff = str(getattr(env, "difficulty_mode", "") or "")
        modes = {"mode_multi_normal": 5, "mode_multi_hard": 6, "mode_multi_abyss": 7,
                 **{f"mode_single_{n}": i for i, n in enumerate((1, 5, 10, 15, 20))}}
        return dict(mode_id=modes.get(diff), refresh_cost=getattr(screen, "refresh_cost", None))

    def __init__(self, app: Path, data_dir: Path):
        import onnxruntime as ort

        check_files(app, force=True)
        self.root = app / ENGINE
        self.tables = data_dir
        self.cache = threading.local()
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 2
        session_options.inter_op_num_threads = 1
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.model = ort.InferenceSession(str(app / BIN), sess_options=session_options,
                                          providers=["CPUExecutionProvider"])

    def _encoder(self):
        if hasattr(self.cache, "fn"):
            return self.cache.fn
        check_files(self.root.parent, force=True)
        spec = util.spec_from_file_location("_quickjs", self.root / "_quickjs.pyd")
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ctx = module.Context()
        ctx.set_memory_limit(64 * 1024 ** 2)
        ctx.set_max_stack_size(768 * 1024)
        ctx.set_time_limit(0.7)
        tables = {name: json.loads((self.tables / (name + ".json")).read_bytes()) for name in TABLES}
        ctx.set("TABLES", ctx.parse_json(json.dumps(tables, ensure_ascii=False)))
        ctx.set("VOCAB", ctx.parse_json((self.root / "vocab.json").read_text(encoding="utf-8")))
        ctx.eval((self.root / "encode.js").read_text(encoding="utf-8"))
        self.cache.ctx = ctx
        self.cache.fn = ctx.get("makeFrame")
        return self.cache.fn

    def frame(self, doc):
        if doc.get("unknown_regions") or doc.get("phase") not in ("prep", "promo"):
            raise ProtocolError("v440 无法确认全部局面")
        try:
            return json.loads(self._encoder()(json.dumps(doc, ensure_ascii=False, allow_nan=False)))
        except Exception as exc:
            raise ProtocolError("v440 无法编码此观测") from exc

    def decide(self, snapshot):
        deadline = time.monotonic() + snapshot.timeout_ms / 1000
        doc = snapshot.to_dict()
        raw = self.frame(doc)
        ranked = ()
        if raw is not None:
            try:
                logits, = self.model.run(["logits"], batch(raw))
                ranked = collapse(doc["legal_actions"], raw["index"], logits)
            except Exception as exc:
                raise ProtocolError("v440 本轮推理无效") from exc
        return Decision("offline", str(snapshot.state_seq), snapshot.state_seq, ranked, deadline, self)
