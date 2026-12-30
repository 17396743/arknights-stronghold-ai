"""Garrison SP3 离线经济脑。只加载已固定摘要的 ONNX 数据，摆位和装备留给主引擎。"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

from .brain_protocol import ActionPrimitive, Decision, ProtocolError

MODEL_SHA = "edd257a279676217e0be88e55efa824de73b106015e5e3631edf5c30a1bbc672"
# 按训练版本的六份有序 ID 表核验，避免数据更新导致下标整体移动。
ID_HASHES = {
    "chess": "93b021f92d70b37ee9f27f60bf4cb3fb7645bf8fe1b94c7ae05645ef05de4c10",
    "items": "f3e60570a84ba1d840c747db6e0cc5beede7084196293e932533b9e4ea5d37c8",
    "bands": "90d21bfc4c146525c9e10e3d5a795059f49ddf38a22525411dc56482679a77b4",
    "bonds": "57721449c9c2474f1921deecf150dff797c24b5fd15cd2e424689ebbae91d6c4",
    "bosses": "e39fdca6d4550195c820f77ea9026acfa99217d55760616d695f88fb88886eae",
    "stages": "b6b1649acc1188c7ee634dfa3b10aa2292f154f6a22bfe25f9c7d1c208513ab3",
}
VOCAB_INPUTS = {"unit_op", "unit_items", "shop", "offer", "hand", "item"}


class GarrisonSP3:
    capabilities = frozenset({"economy"})
    trust_tier = "trusted_pinned"

    def __init__(self, file: Path, data_dir: Path):
        from . import gpu_settings as gpu
        ort = gpu.runtime()
        import numpy as np

        if file.stat().st_size > 64 * 1024 ** 2:
            raise ProtocolError("SP3 文件过大")
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA:
            raise ProtocolError("SP3 推理图不匹配")
        self.vocab = {}
        for table, expected in ID_HASHES.items():
            rows = json.loads((data_dir / f"{table}.json").read_bytes())
            ids = [key for key, row in rows.items()
                   if not row.get("isGolden") and key != "chess_char_1_20_a"]
            if hashlib.sha256("\n".join(ids).encode()).hexdigest() != expected:
                raise ProtocolError(f"SP3 的 {table} 编号表已变化")
            self.vocab[table] = {key: i for i, key in enumerate(ids)}
            if table == "bonds":
                self.thresholds = {k: row.get("thresholds") or [1] for k, row in rows.items()}
        self.enemies = json.loads((data_dir / "enemies.json").read_bytes())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.model = gpu.session('policy', data, options)
        types = {"tensor(int64)": np.int64, "tensor(float)": np.float32, "tensor(bool)": bool}
        self.template = {node.name: np.full(node.shape, -1 if node.name in VOCAB_INPUTS else 0, types[node.type])
                         for node in self.model.get_inputs()}

    def _preview(self, rows):
        count = flying = elite = boss = upper = lower = when = hp = attack = defense = resistance = 0
        ids = set()
        for row in rows:
            key = row["id"]
            ids.add(key)
            meta = self.enemies.get(key) or {}
            stats = meta.get("stats") or meta.get("attributes") or {}
            n = row.get("count") or 1
            count += n
            flying += n * bool(row.get("fly") or meta.get("isFlying"))
            elite += n * bool(row.get("elite") or meta.get("levelType") == "ELITE")
            boss = int(boss or row.get("boss") or meta.get("levelType") == "BOSS")
            upper += n * (row.get("gate") == "upper")
            lower += n * (row.get("gate") == "lower")
            when = max(when, row.get("t") or 0)
            hp += n * (stats.get("maxHp") or 0)
            attack = max(attack, stats.get("atk") or 0)
            defense += n * (stats.get("def") or 0)
            resistance += n * (stats.get("res") or stats.get("magicResistance") or 0)
        return [count / 60, flying / 20, elite / 10, boss, upper / 40, lower / 40, when / 120, len(ids) / 10,
                math.log10(1 + hp) / 7, math.log10(1 + attack) / 4, defense / max(count, 1) / 1000,
                resistance / max(count, 1) / 100]

    def encode(self, doc):
        batch = {k: v.copy() for k, v in self.template.items()}
        x = {k: v[0] for k, v in batch.items()}
        units = doc["board"] + doc["bench"]
        equipment = doc["equip_bag"]
        if len(units) > 20 or len(equipment) > 5 or doc["phase"] not in ("prep", "promo"):
            raise ProtocolError("SP3 不支持此阵容或阶段")
        location = {}
        copies = Counter(u.get("base_id") for u in units)
        ops, items = self.vocab["chess"], self.vocab["items"]
        for i, unit in enumerate(units):
            base = unit.get("base_id")
            x["unit_op"][i] = ops.get(base, -1)
            if base in ops:
                location[unit["uid"]] = 1 + i
            x["unit_f"][i] = [bool(unit["elite"]), len(unit["items"]) / 2, copies[base] / 3,
                              1, i < len(doc["board"]), 0]
            for j, item in enumerate(unit["items"][:2]):
                x["unit_items"][i, j] = items.get(item.get("base_id"), -1)
        for i, item in enumerate(equipment):
            x["hand"][i] = items.get(item.get("base_id"), -1)
            x["hand_adv"][i] = bool(item["elite"])

        offers, purchases = {}, {}
        for i, card in enumerate(doc["promo_choices"][:3]):
            op = ops.get(card.get("base_id"), -1)
            if op >= 0 and card["kind"] == "operator":
                x["offer"][i] = op
                offers[card["slot"]] = (5, 47 + i)
        by_slot = {c["slot"]: c for c in doc["shop"]}
        for i, slot in enumerate(doc["shop_slots"]):
            card = by_slot.get(slot)
            if not card or card["bought"]:
                continue
            key = card.get("base_id")
            if card["kind"] == "operator" and key in ops:
                x["shop"][i] = ops[key]
                purchases[slot] = (0, 21 + i)
            elif card["kind"] == "equipment" and key in items:
                x["item"][0] = items[key]
                purchases[slot] = (7, 55)

        counts, tiers = doc.get("bond_counts") or {}, doc.get("bond_stages") or {}
        layers, banned = doc.get("bonds") or {}, doc.get("banned_bonds") or []
        active = 0
        for key, idx in self.vocab["bonds"].items():
            thresholds = self.thresholds[key]
            tier, stack = tiers.get(key, 0), layers.get(key, 0)
            x["cov"][idx] = [min(3, counts.get(key, 0) / max(1, thresholds[0])), stack / 100,
                             tier > 0, tier / len(thresholds), key in banned]
            if tier:
                active += stack
        strategy = doc.get("strategy") or {}
        start = max(doc.get("start_hp") or doc.get("hp") or 1, 1)
        previous = (doc.get("recent_battles") or [])[:3]
        run = []
        mid = doc.get("map_id") or ""
        if mid.startswith("m"):
            mid = "act3autochess_" + mid
        for table, name in (("bands", strategy.get("id")), ("bosses", doc.get("boss_id")), ("stages", mid)):
            run.extend(int(key == name) for key in self.vocab[table])
        for battle in previous + [None] * (3 - len(previous)):
            run.extend([battle.get("lost", 0), min(1, battle.get("leaks", 0) / 20)] if battle else [0, 0])
        run.extend([sum(bool(p["elite"]) for p in units) / 8, min(2, active / 500),
                    start / 45, min(2, active / 350)])
        x["run"][:] = run
        x["preview"][:] = self._preview(doc.get("enemies") or [])
        h = doc.get("history") or {}
        x["g"][:] = [doc["round"] / 15, max(0, doc["hp"]) / start, doc["money"] / 10,
                     doc["level"] / 6, max(0, doc.get("upgrade_cost") or 0) / 10, (doc.get("deploy_cap") or 8) - 8,
                     len(units) / 18, len(equipment) / 5, (h.get("steps") or 0) / 20,
                     (h.get("buys") or 0) / 5, (h.get("refreshes") or 0) / 5, min(3, doc.get("free_refreshes") or 0) / 3,
                     len(doc["board"]) / 8, min(10, doc.get("pending_funds") or 0) / 5,
                     bool((strategy.get("skill") or {}).get("ready")), bool(doc["promo_choices"]), bool(doc["shop_locked"])]
        # SP3 训练端的经济动作子集。禁止将链接、装备或摆位请求挤进近似的动作编号。
        supported = []
        simple = {"refresh_shop": (2, 0), "level_up": (3, 0), "end_prep": (4, 0)}
        if doc.get("shop_locked") is False:
            simple["toggle_lock_shop"] = (10, 0)
        for row in doc["legal_actions"]:
            action = ActionPrimitive.parse(row)
            if not action.legal(doc):
                continue
            tok = simple.get(action.kind)
            if action.kind == "buy_shop":
                tok = purchases.get(row["slot"])
            elif action.kind == "choose_reward":
                tok = offers.get(row["index"])
            elif action.kind == "sell" and row["uid"] in location:
                tok = (1, location[row["uid"]])
            if tok is not None:
                i = len(supported)
                if i >= 128:
                    raise ProtocolError("SP3 可选动作超过上限")
                x["kind"][i], x["ptr"][i, 0] = tok
                x["amask"][i] = True
                supported.append(action)
        return batch, supported

    def decide(self, snapshot):
        deadline = time.monotonic() + snapshot.timeout_ms / 1000
        batch, actions = self.encode(snapshot.to_dict())
        result = []
        if actions:
            logits = self.model.run(["logits"], batch)[0][0]
            for i, action in enumerate(actions):
                if not math.isfinite(logits[i]):
                    raise ProtocolError("SP3 评分无效")
                result.append(ActionPrimitive(action.kind, action.fields, float(logits[i])))
            result.sort(key=lambda a: -a.score)
        return Decision("offline", str(snapshot.state_seq), snapshot.state_seq, tuple(result), deadline, self)

    def feedback(self, *_):
        pass

    def close(self):
        self.model = None
