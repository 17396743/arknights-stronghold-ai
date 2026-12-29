"""Framed Solo20 worker. Run only as a child, never load Core in the UI process."""
from __future__ import annotations

import json
from pathlib import Path
import sys

if __name__ == "__main__":
    # Python -I ignores cwd, user site and PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.solo20_adapter import SOLO20_SPECS, Solo20PolicyRuntime, append_active_command_candidates, solo20_difficulty, solo20_dir
from agent.solo20_assets import CORE_PACKAGES, GAME_DATA, RUNTIME_DIR, SOURCE, runtime_ready


# Solo regulation 20 measurements from ArkHarness v0.7.0 harness/engine.py.
ENEMY_SCALE = (
    (1.2, 1, 1.1, 10), (1.44, 1, 1.21, 15), (1.44, 1.3, 1.21, 15), (1.73, 1.3, 1.33, 15),
    (2.25, 1.3, 1.33, 15), (2.7, 1.3, 1.46, 15), (3.23, 1.3, 1.61, 15), (3.88, 1.3, 1.77, 15),
    (4.85, 1.3, 1.77, 15), (6.31, 1.3, 1.77, 15), (7.57, 1.3, 1.95, 25), (9.84, 1.3, 1.95, 25),
    (10.23, 1.3, 1.95, 30), (12.28, 1.3, 2.14, 30), (15.96, 1.3, 2.14, 30),
)


class Solo20Engine:
    def __init__(self, root: Path, bond: str, difficulty_mode: str = "mode_single_20"):
        self.default_mode = solo20_difficulty(difficulty_mode)
        if not runtime_ready(root, verify=True):
            raise ValueError("Solo20 运行库校验失败，请重新导入 ArkHarness v0.7.0 原版包")
        base = solo20_dir(root) / RUNTIME_DIR
        sys.path.insert(0, str(base / CORE_PACKAGES))
        from arkguardrl_core.live import LiveEngine

        if Path(sys.modules["arkguardrl_core.live"].__file__).resolve().parent != (
            base / CORE_PACKAGES / "arkguardrl_core"
        ).resolve():
            raise ValueError("加载的 Core 路径与已验证的运行库不一致")
        source, data = base / SOURCE, base / GAME_DATA
        self._live_engine = LiveEngine
        self._source, self._data = source, data
        self.mode = self.default_mode
        self.core = LiveEngine(source, data, mode=self.mode)
        self.policy = Solo20PolicyRuntime(solo20_dir(root) / SOLO20_SPECS[bond].filename, bond_id=bond)
        self.bonds = {r["name"]: key for key, r in json.loads((data / "bonds.json").read_bytes()).items()}
        self.labels = {}
        # ArkHarness command_targets checks the event on the current piece,
        # including the golden variant. A star level alone is not eligibility.
        garrisons = json.loads((data / "garrisons.json").read_bytes())
        self.gain_targets = set()
        for kind, name in (("chess", "chess.json"), ("item", "items.json")):
            for key, row in json.loads((data / name).read_bytes()).items():
                if not row.get("isDiy"):
                    self.labels[kind, row["name"], bool(row["isGolden"])] = key
                    if kind == "chess" and any(garrisons.get(gid, {}).get("eventType") == "SERVER_GAIN"
                                               for gid in row.get("garrisonIds") or ()):
                        self.gain_targets.add(key)
        self.picks = {}
        pool = {r["name"]: r for r in json.loads((source / "data/pool/diy_pool.json").read_bytes())["pool"]}
        for slot, name in enumerate(self.policy.spec.squad_picks, start=1):
            record = pool[name]
            for elite, suffix in ((False, "a"), (True, "b")):
                self.labels["chess", name, elite] = f"chess_char_5_diy{slot}_{suffix}"
            self.picks[self.labels["chess", name, False]] = dict(
                charId=record["charId"], skillIndex=record["skill"] - 1, uniEquipId=record.get("module"),
            )

    def _id(self, kind, row):
        name = row.get("canonical_name") if row.get("is_stand_in") else row["name"]
        key = self.labels.get((kind, name, bool(row.get("elite"))))
        if not key:
            raise ValueError(f"Solo20 无法校验{kind}身份：{name}")
        return key

    def _piece(self, row, kind="chess"):
        unit = dict(kind=kind, id=self._id(kind, row), uid=row["uid"])
        if kind == "chess":
            unit["items"] = [self._id("item", item) for item in row.get("items", ())]
        if "cell" in row:
            col, r = row["cell"]
            unit.update(row=12 - r, col=3 + col, dir=str(row.get("dir") or "right").upper())
        return unit

    def state(self, q, phase):
        band = q["band"]
        if band not in self.policy.spec.commanders:
            raise ValueError(f"{self.policy.spec.bond_name} Solo20 不支持指挥官 {band}")
        rnd = q["round"]
        if type(rnd) is not int or not 1 <= rnd <= len(ENEMY_SCALE):
            raise ValueError("Solo20 回合号无效")
        disabled = [self.bonds.get(b, b) for b in q.get("bans", ())]
        if self.policy.bond_id in disabled:
            raise ValueError("当前目标盟约已禁用")
        match = dict(round=rnd, disabledBonds=disabled)
        if q.get("map"):
            match["stageId"] = "act3autochess_" + q["map"].removeprefix("act3autochess_")
        if q.get("boss_id"):
            match["hiddenBossId" if rnd == 15 else "bossId"] = q["boss_id"]
        if phase == "card":
            match["sp"] = {"cards": q["cards"]}
        hand, temp = [None] * 10, [None] * 5
        for piece in q.get("bench", ()):
            hand[piece["slot"]] = self._piece(piece)
        for item in q.get("bag", ()):
            temp[4 - item["slot"]] = self._piece(item, "item")
        full_hand = len(q.get("bench", ())) + len(q.get("unknown_bench", ())) >= 10
        full_bag = len(q.get("bag", ())) + len(q.get("unknown_bag", ())) >= 5
        slots = [None] * q.get("width", 0)
        for row in q.get("shop", ()):
            kind = "item" if row["kind"] == "equipment" else "chess"
            price = 0 if phase == "offer" else row.get("price")
            if phase == "econ" and (price is None or (full_bag if kind == "item" else full_hand)):
                continue
            slots[row["idx"]] = dict(kind=kind, id=self._id(kind, row), price=price)
        if phase == "econ" and q.get("shop") and not any(slots) and not (full_hand or full_bag):
            raise ValueError("Solo20 未确认商品价格，停止采购并等待复核")
        shop = dict(level=q["level"], frozen=bool(q.get("frozen")), freeRefreshes=q.get("free", 0),
                    slots=slots if phase == "econ" else [])
        if q.get("upgrade") is not None and 0 <= q["upgrade"] < 999:
            shop["upgradePrice"] = q["upgrade"]
        if phase == "offer":
            shop["rewardOffer"] = {"slots": slots}
        own = dict(
            bandId=band, funds=q["money"], lp=q["hp"], deployCap=q["cap"], shop=shop,
            diy=self.picks, board=[self._piece(r) for r in q["board"]], hand=hand, temp=temp,
            bonds=[{"bondId": self.bonds.get(k, k), "layers": v} for k, v in q.get("layers", {}).items()],
            deployTiles={f"{12-r},{3+c}": {} for c, r, high in q.get("tiles", ())},
            nextEnemies=q.get("wave_enemies", []),
        )
        return {"match": match, "self": own}

    def rank(self, q):
        phase = "card" if q.get("op") == "card" else ("offer" if q.get("promo") else "econ")
        view = self.state(q, phase)
        mode = solo20_difficulty(q.get("difficulty_mode", self.default_mode))
        if mode != self.mode:
            if "mode_single_20" in (mode, self.default_mode):
                raise ValueError("Solo20 对局模式与启动配置不一致")
            self.core = self._live_engine(self._source, self._data, mode=mode)
            self.mode = mode
        # ArkHarness applies the measured +20 multipliers only in solo.
        scale = ENEMY_SCALE[q["round"] - 1] if mode == "mode_single_20" else None
        inputs, actions = self.core.inputs(
            view, phase, enemyScale=scale, exclude=["chess_item_5_06"],
            stats={key: q.get(key, 0) for key in ("steps", "buys", "sells", "refreshes")},
            frozen=bool(q.get("froze")), fielded=q.get("fielded", []), benched=q.get("benched", []),
        )
        if phase == "econ" and q.get("strategy_skill_ready") and q["band"] == "band_gain":
            own = view["self"]
            targets = tuple(row["uid"] for row in own["board"] + own["hand"]
                            if row and row["id"] in self.gain_targets)
            if targets:
                inputs, actions = append_active_command_candidates(
                    inputs, actions, target_uids=targets, effect_id="aceffect_band_97",
                )
        if not actions:
            raise ValueError(f"Solo20 {phase} 没有可执行候选")
        prediction = self.policy.rank_inputs(inputs)
        rows = []
        for i in prediction["order"]:
            row = dict(actions[i], logit=prediction["logits"][i])
            if row["kind"] == "buy":
                row["price"] = view["self"]["shop"]["slots"][row["idx"]]["price"]
            if row["kind"] == "command":
                row.update(kind="strategy_skill", target_uid=row["targetUid"])
            rows.append(row)
        return dict(phase=phase, ranked=rows, value=prediction["value"], tokens=len(inputs["ti"]),
                    bond=self.policy.bond_id, mode=mode)


def main(root, bond, difficulty_mode="mode_single_20"):
    try:
        engine = Solo20Engine(Path(root), bond, difficulty_mode)
        error = None
    except Exception as exc:
        error = str(exc)
    for line in sys.stdin.buffer:
        try:
            if error is not None:
                raise RuntimeError(error)
            q = json.loads(line)
            if q["op"] == "status":
                result = {"bond": bond, "device": "cpu", "engine": "solo20", "mode": engine.default_mode}
            elif q["op"] in ("rank", "card"):
                result = engine.rank(q)
            else:
                raise ValueError("未知 Solo20 请求")
            reply = json.dumps({"api": 1, "result": result}, allow_nan=False)
        except Exception as exc:
            reply = json.dumps({"api": 1, "error": f"Solo20: {exc}"})
        print(reply, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
