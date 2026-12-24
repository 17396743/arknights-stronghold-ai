"""Convert the workbench's *observed* pieces into one AlphaArk seat.

This module does not run an RL step, synthesize a shop, sort a lineup or invoke
the workbench's policy. Slots and IDs are deliberately kept separate: even two
identical operators can have different items and different target positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import copy, deepcopy
import json
import re
import unicodedata
from typing import Any

from .alphaark_runtime import (
    AlphaArkError,
    BLOODWOLF_ROOT,
    DAMAZTIC_ROOT,
    ROOT,
    bloodwolf_runtime,
    damaztic_runtime,
    runtime,
)
from .onnx_brain import (
    ACT_BUY_START, ACT_FREEZE, ACT_REFRESH, ACT_UPGRADE,
    EquipInst, OnnxStrongholdBrain, PlacedUnit, UnitInst, compute_attack_cells,
)

ID = "alphaark"
BLOODWOLF_ID = "alphaark_bloodwolf"
DAMAZTIC_ID = "alphaark_damaztic"
LABEL = "AlphaArk · 经济 v0.3.2 / 摆位 v0.2.0 / 评分 v0.1.0"
BLOODWOLF_LABEL = "AlphaArk · 血狼电表倒转超叠版（P2 速杀超叠 / 原版摆位+评分）"
DAMAZTIC_LABEL = "AlphaArk · 血狼变形者集群专精版（同构体广度微调 / 原版摆位+评分）"
BAND = "band_bonus"
DAMAZTIC_BAND = "band_damaztic"
# 保留旧 14 非复奏策略元组供外部导入兼容
BLOODWOLF_BANDS: tuple[str, ...] = (
    "band_harold",
    "band_damaztic",
    "band_amiya",
    "band_sarkazb",
    "band_ioleta",
    "band_jesica",
    "band_weakness",
    "band_bond",
    "band_kjerag",
    "band_mlynar",
    "band_smith",
    "band_lmlee",
    "band_pepe",
    "band_cannot",
)
# 原版与新版血狼默认开局策略顺位（复奏优先，但支持全策略运行与自由顺延）
ALPHAARK_DEFAULT_BANDS: tuple[str, ...] = (
    BAND,
    "band_amiya",
    "band_ioleta",
    "band_sarkazb",
    "band_weakness",
    "band_cannot",
    "band_smith",
    "band_lmlee",
    "band_harold",
    "band_damaztic",
    "band_jesica",
    "band_kjerag",
    "band_mlynar",
    "band_pepe",
    "band_bond",
)
BLOODWOLF_DEFAULT_BAND = BAND
FACING = {"left", "right", "up", "down"}


@dataclass
class Seat:
    state: dict
    slots: dict[int, int] = field(default_factory=dict)  # native index -> physical shop column
    pieces: dict[int, dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    unknown_board: set[tuple[int, int]] = field(default_factory=set)

    def identity(self, uid: int) -> dict:
        if uid not in self.pieces:
            raise AlphaArkError("引擎返回了过期的干员或装备编号")
        return self.pieces[uid]

    def add(self, area: str, row: dict):
        uid = row["uid"]
        if uid in self.pieces:
            raise AlphaArkError("整备区或场上出现重复编号")
        self.pieces[uid] = row
        self.state[area].append(row)


@dataclass
class Choice:
    kind: str
    label: str
    raw: dict
    slot: int | None = None
    placement: dict | None = None


class AlphaArkBrain(OnnxStrongholdBrain):
    """Inherit the public OCR ledger and control interface only."""

    is_alphaark = True

    def __init__(self, *, data_dir=None, runner=None, variant: str = ID):
        super().__init__(brain_mode="onnx", model_path=None, data_dir=data_dir)
        self.teacher = None
        self.enable_lookahead_placement = False
        self.auto_flip_ethan = False
        if variant == DAMAZTIC_ID:
            self.variant = DAMAZTIC_ID
            self._asset_root = DAMAZTIC_ROOT
            default_runner = damaztic_runtime
            init_band = DAMAZTIC_BAND
        elif variant == BLOODWOLF_ID:
            self.variant = BLOODWOLF_ID
            self._asset_root = BLOODWOLF_ROOT
            default_runner = bloodwolf_runtime
            init_band = BAND
        else:
            self.variant = ID
            self._asset_root = ROOT
            default_runner = runtime
            init_band = BAND
        self.runner = default_runner if runner is None else runner
        self.device_info = self.runner.request("status")
        names = self.runner.request("catalog")
        self.ops = frozenset(names["operators"])
        self.gear = frozenset(names["items"])
        self.diy_names = self._load_diy()
        self._new_round(None)
        self.set_strategy(init_band)

    @property
    def active_engine_name(self):
        if self.variant == DAMAZTIC_ID:
            return DAMAZTIC_LABEL
        return BLOODWOLF_LABEL if self.variant == BLOODWOLF_ID else LABEL

    def set_strategy(self, strategy_id: str) -> None:
        """支持 AlphaArk 全量策略（含复奏及任意 band_* 策略），避免被工作台 STRAT_META 白名单静默丢弃。"""
        sid = str(strategy_id or "").strip()
        if sid in BLOODWOLF_BANDS or sid == BAND:
            self.env.strategy_id = sid
            self.env.in_strategy_pick = False
            return
        super().set_strategy(sid)
        if sid.startswith("band_") and getattr(self.env, "strategy_id", None) != sid:
            self.env.strategy_id = sid
            self.env.in_strategy_pick = False

    def _load_diy(self):
        """Add missing T5 forms to this ledger only, without changing other models' vocabularies."""
        missing = self.ops - self.env.catalog.operators.keys()
        if not missing:
            return ()
        from env import OperatorSpec

        table = json.loads((self._asset_root / "diy_v3_1_1.json").read_bytes())
        catalog = copy(self.env.catalog)
        catalog.operators = dict(catalog.operators)
        added = []
        for rec in table["tiers"]["5"]["cands"]:
            name = rec["name"]
            if name not in missing:
                continue
            base = rec["forms"][0]["rec"]
            covs = tuple({"victoriaShip": "维多利亚", "yanShip": "炎"}[k] for k in base["bonds"])
            fields = {}
            for form in rec["forms"]:
                row = form["rec"]
                stats = row["stats"]
                prefix = "e_" if row["isGolden"] else "n_"
                attrs = dict(atk=stats["atk"], hp=stats["maxHp"], res=stats["res"], block=stats["blockCnt"],
                             aspd=stats["aspd"], interval=stats["bat"], range_id=row["rangeId"],
                             range_offsets=tuple((c, -r) for r, c in row["rangeGrid"]), skill_factor=1.0,
                             stack_rules=())
                attrs["def"] = stats["def"]
                fields.update({prefix+k: v for k, v in attrs.items()})
            # This record is used for display and legality only. The original engine
            # evaluates the equipped skills, attributes and placement of each form.
            catalog.operators[name] = OperatorSpec(
                name=name, tier=5, profession=base["profession"], sub_profession=base["subProfessionId"],
                core_covenants=covs, additional_covenants=(), all_covenants=covs, is_diy=True,
                is_melee=base["position"] == "MELEE", is_healer=False, is_arts=base["dmgType"] == "arts",
                anti_air=base["canHitFly"], max_targets=1, normal_power=0, elite_power=0,
                is_banker=False, **fields)
            added.append(name)
        self.env.catalog = catalog
        return tuple(added)

    def activate_vision(self, vision):
        if not self.diy_names or hasattr(vision, "_pre_alphaark_names"):
            return
        from .vision import _clean_text

        vision._pre_alphaark_names = vision.matcher, vision._op_tiers
        matcher = vision.matcher = deepcopy(vision.matcher)
        vision._op_tiers = dict(vision._op_tiers)
        for name in self.diy_names:
            code = _clean_text(name)
            matcher.op_names.add(name)
            matcher.shop_op_names.add(name)
            vision._op_tiers[name] = matcher.op_tiers[name] = 5
            matcher.clean_to_entry[code] = matcher.shop_clean_to_entry[code] = (name, "operator")
            matcher.clean_keys.append(code)
            matcher.shop_clean_keys.append(code)

    def set_custom_preset(self, preset):
        if preset:
            raise AlphaArkError("AlphaArk 不使用工作台阵容脚本，请先关闭预设")
        self.custom_preset = None

    def _advance_shadow_layers(self, rounds_elapsed):
        # OCR and explicit corrections are the only sources of persistent layers.
        return

    def _refresh_wave_preview(self, round_num, enemy_key=None):
        # Do not simulate an enemy wave when the screen gives no spawn list.
        return

    def predict_opening_strategy(self, candidate_ids, *, preferred_ids=()):
        cands = list(candidate_ids or ())
        if self.variant == DAMAZTIC_ID:
            if DAMAZTIC_BAND not in cands:
                raise AlphaArkError("未找到变形者集群专精版要求的「变形者集群」策略（band_damaztic），请手动选择")
            return DAMAZTIC_BAND, 0.0
        if not cands:
            raise AlphaArkError("未识别到可选的开局策略，请手动选择")
        for pid in preferred_ids or ():
            if pid in cands:
                return pid, 0.0
        if BAND in cands:
            return BAND, 0.0
        for bid in ALPHAARK_DEFAULT_BANDS:
            if bid in cands:
                return bid, 0.0
        return cands[0], 0.0

    def _predict_action_impl(self):
        raise AlphaArkError("AlphaArk 必须使用实机观测，禁止调用工作台策略")

    predict_action = _predict_action_impl

    def predict_live_action(self, blocked):
        return self._predict_action_impl()

    def _new_round(self, rnd):
        self._round = rnd
        self.counts = {"steps": 0, "buys": 0, "sells": 0, "refreshes": 0}
        self._paid_slots: set[int] = set()
        self._equipment_slot: int | None = None
        self.froze = False
        self.fielded: set[int] = set()
        self.benched: set[int] = set()
        self.links: dict[int, int] = {}
        self._placed: tuple = ()
        self.last_seat: Seat | None = None
        self.last_layout: dict = {}

    def reset_for_new_match(self):
        super().reset_for_new_match()
        self._new_round(None)
        if self.variant == DAMAZTIC_ID:
            self.set_strategy(DAMAZTIC_BAND)
        else:
            self.set_strategy(BAND)

    def plan_board_deployment(self, *args, **kwargs):
        return self._placed

    def preview_correction(self, owner):
        """Re-evaluate a user-corrected camera snapshot. Never run the live executor."""
        from .vision import LiveScreenState

        st = deepcopy(owner._last_live_state) if owner._last_live_state is not None else LiveScreenState(1280, 720)
        locked = set(self._override_locked_fields) | set(owner._override_locked_fields)
        owner._reconcile_live_state_with_locks(st, self)
        if "shop" in locked:
            st.shop_expanded = True
        self.sync_live_state(st, map_id=owner.match_map_id)
        seat = self.observe(owner, st, locked)
        # Manual locks describe the supplied observations. This is advice only.
        choice = self.decide(seat, st, auto_equip=owner.read_manual_control()["auto_equip"])
        return dict(action=self.last_decision["rank"], desc=choice.label, engine=self.active_engine_name,
                    confidence=0, logit=round(self.last_decision["logit"], 4), is_v7=False,
                    native_action=choice.kind)

    def pick_reward(self, reading):
        # Workbench labels can be ordered by its heuristic. Restore screen order
        # before inferring and never pass its score to the network.
        raw_opts = [o for o in (reading.options or ()) if getattr(o, "available", True)]
        options = sorted(raw_opts, key=lambda x: x.col_idx)
        is_coop_layout = str(getattr(reading, "layout", "") or "").startswith("coop_")
        min_needed = 1 if is_coop_layout else 2
        if len(options) < min_needed or len({o.col_idx for o in options}) != len(options):
            raise AlphaArkError("奖励候选不完整，请手动选择")
        data = json.loads((ROOT / "data/choices.json").read_bytes())["cards"]
        if reading.kind == "bounty":
            rows = [dict(c, id=c["effectId"], kind="bounty") for c in data["bounty"]]
        else:
            rows = [dict(c, id=c["effectId"], kind="tactic", tacticKind=c.get("kind"))
                    for c in data["tactic"]]
            items = json.loads((ROOT / "data/items.json").read_bytes())
            rows.extend(dict(kind="item", id=c["id"], name=c["name"], tier=c.get("tier") or 1,
                             desc=c.get("desc", "")) for c in items.values() if c.get("name")
                        and (not c.get("isGolden") or c["name"] != items.get(c["baseId"], {}).get("name")))

        from difflib import SequenceMatcher

        def norm(s):
            return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s or "")).lower()

        def best_by_desc(pool, text):
            stripped = re.sub(r"^.*?(?=为自身|之后)", "", text)
            scored = []
            for r in pool:
                desc_n = norm(r.get("desc", "")).replace("击倒者", "击倒")
                if len(desc_n) < 6:
                    continue
                nm = norm(r.get("name", ""))
                body = (text.replace(nm, "", 1) if nm and nm in text else stripped).replace("击倒者", "击倒")
                scored.append((SequenceMatcher(None, body, desc_n).ratio(), r))
            scored.sort(key=lambda item: item[0], reverse=True)
            if (scored and scored[0][0] >= 0.82
                    and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.025)):
                return [scored[0][1]]
            return []

        cards = []
        for opt in options:
            text = norm(getattr(opt, "raw_text", "") or opt.label)
            matches = [r for r in rows if norm(r["name"]) and norm(r["name"]) in text]
            if matches:
                longest = max(len(norm(r["name"])) for r in matches)
                matches = [r for r in matches if len(norm(r["name"])) == longest]
            if reading.kind == "bounty" and len(matches) == 1:
                desc_only = re.sub(r"^.*?(?=为自身|之后)", "", text).replace("击倒者", "击倒")
                cand_desc = norm(matches[0].get("desc", "")).replace("击倒者", "击倒")
                if len(desc_only) >= 12 and len(cand_desc) >= 6:
                    if SequenceMatcher(None, desc_only, cand_desc).ratio() < 0.70:
                        matches = []
            if len(matches) != 1:
                m14 = [r for r in (matches or rows) if len(norm(r.get("desc"))) >= 6
                       and norm(r.get("desc"))[:14] in text]
                if len(m14) == 1:
                    matches = m14
            if len(matches) != 1:
                hit = best_by_desc(matches, text) if matches else []
                if not hit:
                    hit = best_by_desc(rows, text)
                if hit:
                    matches = hit
            if len(matches) != 1:
                print(
                    f"  [奖励匹配失败] 列#{opt.col_idx+1} kind={reading.kind} raw={getattr(opt, 'raw_text', '')!r}",
                    flush=True,
                )
                raise AlphaArkError(f"奖励第 {opt.col_idx+1} 列无法唯一匹配，未套用工作台评分，请手动选择")
            cards.append(matches[0])
        q = dict(self.last_seat.state) if self.last_seat is not None else {
            "round": self.env.round_num, "level": self.env.level, "money": self.env.money, "hp": self.env.hp,
        }
        q.update(cards=cards, shop=[], promo=False)
        ranked = self.runner.request("card", q)["ranked"]
        if not ranked or ranked[0]["kind"] != "card" or ranked[0]["idx"] not in range(len(options)):
            raise AlphaArkError("奖励决策无效，未点击")
        return options[ranked[0]["idx"]]

    def apply_shadow_action(self, action: int):
        """Only verified purchase receipts get here. Never simulate a purchase or merge."""
        slot = action - ACT_BUY_START
        if not 0 <= slot < len(self.env.shop):
            raise AlphaArkError("工作台不能代替 AlphaArk 推进回合")
        self.env.shop[slot].bought = True
        if self.last_seat is not None and not self.last_seat.state["promo"]:
            self._paid_slots.add(slot)
        self.record("buy")

    def record(self, kind: str, *, uid: int | None = None, dest: int | None = None):
        self.counts["steps"] += 1
        if kind in ("buy", "sell", "refresh"):
            key = {"buy": "buys", "sell": "sells", "refresh": "refreshes"}[kind]
            self.counts[key] += 1
        if kind == "freeze":
            self.froze = True
        if kind == "refresh":
            self._paid_slots.clear()
            self._equipment_slot = None
        if kind == "link":
            self.links[uid] = dest
        elif uid is not None:
            # Identities are addresses in the next camera frame. Do not transfer a sold
            # piece's locks or links to the next occupant of the same square.
            self.fielded.discard(uid)
            self.benched.discard(uid)
            self.links = {s: t for s, t in self.links.items() if uid not in (s, t)}
            if kind == "field":
                self.fielded.add(dest)
            if kind == "bench":
                self.benched.add(dest)
        self.env.steps_this_round = self.counts["steps"]
        self.env.refreshes_this_round = self.counts["refreshes"]

    @staticmethod
    def board_uid(cell):
        return 200 + cell[1] * 7 + cell[0]

    def _unit(self, name, uid, meta):
        items = []
        for item in meta.get("equip_items") or meta.get("equips") or []:
            entry = item if isinstance(item, dict) else {"name": str(item)}
            if entry.get("name") not in self.gear:
                raise AlphaArkError(f"「{name}」的装备无法映射，请检查详情")
            items.append({"name": entry["name"], "elite": bool(entry.get("elite"))})
        return dict(name=name, uid=uid, elite=bool(meta.get("elite")), items=items)

    def _mirror_unit(self, row):
        unit = UnitInst(self.env.catalog.operators[row["name"]], elite=row["elite"])
        unit.equips = [EquipInst(self.env.catalog.equipments[x["name"]], elite=x["elite"])
                       for x in row["items"] if x["name"] in self.env.catalog.equipments]
        return unit

    def _read_roster(self, seat, owner, locked):
        q = seat.state
        blocked = set(owner.occupied_board_cells) | set(owner.summon_board_cells)
        mp = self.env.catalog.maps.get(q["map"])
        for cell, name in sorted(owner.board_unit_records.items()):
            meta = owner.board_unit_meta.get(cell, {})
            if cell in owner.summon_board_cells:
                continue
            if (name not in self.ops or name not in self.env.catalog.operators or meta.get("uncertain")
                    or meta.get("name") not in (None, "", name)):
                blocked.add(cell)
                seat.notes.append(f"场上 {cell} 的「{name or '?'}」身份待核对")
                continue
            if mp is not None and cell not in mp.tiles:
                raise AlphaArkError(f"记录的「{name}」不在当前地图内，请重新识别地图")
            unit = self._unit(name, self.board_uid(cell), meta)
            direction = str(meta.get("facing", "")).lower()
            seat.add("board", dict(unit, cell=list(cell), dir=direction if direction in FACING else "right"))
            blocked.discard(cell)
        seat.unknown_board = blocked - set(owner.summon_board_cells)
        if mp is not None:
            q["tiles"] = [[c, r, tile.is_high] for (c, r), tile in sorted(mp.tiles.items()) if (c, r) not in blocked]
        occ = set(owner._last_detected_bench_occ)
        if "bench" in locked or q["promo"]:
            occ.update(slot for slot, _ in owner.live_bench_slots)
        for slot, name in sorted(owner.live_bench_slots):
            meta = owner.live_bench_meta.get(slot, {})
            if slot not in occ or slot in owner.live_bench_summon_slots or meta.get("is_summon"):
                continue
            if (name not in self.ops or name not in self.env.catalog.operators or meta.get("uncertain")
                    or meta.get("name") not in (None, "", name)):
                seat.notes.append(f"整备 #{slot} 的「{name or '?'}」待核对")
                continue
            seat.add("bench", dict(self._unit(name, 100 + slot, meta), slot=slot))
        q["unknown_bench"] = sorted(occ.difference(x["slot"] for x in q["bench"]))
        bag = set(owner._last_detected_equip_occ)
        occluded_now: set[int] = set()
        probe_occluded: set[int] = set()
        if "equip_bag" in locked:
            bag = set(owner._locked_equip_slots())
        else:
            occluded_now = {
                int(r.slot)
                for r in getattr(owner, "_last_equip_readings", ())
                if getattr(r, "occluded", False)
            }
            if occluded_now:
                confirmed_occ = set(getattr(owner, "_confirmed_occluded_equip_slots", ()))
                probe_set = set(getattr(owner, "_occluded_equip_probe_slots", ()))
                cached_occ = {
                    s
                    for s, rd in owner._inspected_equip_cache.items()
                    if rd is not None
                    and rd.kind == "equipment"
                    and rd.name in self.gear
                    and owner._equip_inspect_status.get(s) not in {"failed", "uncertain"}
                }
                known_occluded = occluded_now & (confirmed_occ | probe_set | cached_occ)
                probe_occluded = occluded_now & probe_set
                bag |= known_occluded
        for slot in sorted(bag):
            if slot in probe_occluded:
                continue
            rd = owner._inspected_equip_cache.get(slot)
            if (rd is not None and rd.kind == "equipment" and rd.name in self.gear
                    and owner._equip_inspect_status.get(slot) not in {"failed", "uncertain"}):
                seat.add("bag", dict(name=rd.name, slot=slot, uid=300 + slot, elite=bool(rd.elite)))
        q["unknown_bag"] = sorted(bag.difference(x["slot"] for x in q["bag"]))
        if "board" not in locked:
            self.env.board = [self._mirror_unit(p) for p in q["board"]]
        if "bench" not in locked:
            self.env.bench = [self._mirror_unit(p) for p in q["bench"]]
        if "equip_bag" not in locked:
            self.env.equip_bag = [EquipInst(self.env.catalog.equipments[x["name"]], elite=x["elite"])
                                  for x in q["bag"] if x["name"] in self.env.catalog.equipments]

    def _read_shop(self, seat, st):
        q = seat.state
        promo = q["promo"]
        width = int(st.shop_capacity or (4 if q["level"] == 1 else 5 if q["level"] < 4 else 6))
        if not 4 <= width <= 6:
            raise AlphaArkError("商店列数不在 4–6 范围内")
        # An expanded or frozen shop can add a new operator LEFT of the
        # retained item. Keep physical holes and translate the item to the
        # engine's last index, remembering its column if it is sold.
        columns = list(range(6 - width, 6))
        if not promo:
            items = [pos for pos, rd in st.shop_cards.items()
                     if pos in columns and rd.slot == pos and rd.kind == "equipment"
                     and not rd.uncertain and pos not in st.uncertain_shop_slots
                     and rd.name in self.gear and self.env.shop[pos].name == rd.name
                     and self.env.shop[pos].kind == rd.kind]
            if len(items) > 1:
                raise AlphaArkError("商店出现多个装备列，无法核实槽位")
            if items:
                self._equipment_slot = items[0]
            item_col = self._equipment_slot if self._equipment_slot in columns else columns[0]
            columns.remove(item_col)
            columns.append(item_col)
        for pos, rd in sorted(st.shop_cards.items()):
            if rd.bought:
                continue
            if (pos in st.uncertain_shop_slots or rd.uncertain or rd.slot != pos or pos not in range(6)
                    or rd.kind not in ("operator", "equipment")
                    or rd.name not in (self.ops if rd.kind == "operator" else self.gear)):
                seat.notes.append(f"跳过未确认卡位 #{pos}「{rd.name}」")
                continue
            shadow = self.env.shop[pos]
            if shadow.bought or (shadow.kind, shadow.name) != (rd.kind, rd.name):
                seat.notes.append(f"商店 #{pos}「{rd.name}」与识别记录不符")
                continue
            if promo:
                idx = len(seat.slots)
            else:
                idx = columns.index(pos) if pos in columns else -1
                if idx < 0 or (rd.kind == "equipment") != (idx == width - 1):
                    seat.notes.append(f"卡位 #{pos} 与商店等级不符")
                    continue
            if idx in seat.slots:
                raise AlphaArkError("商店槽位冲突，无法反查点击位置")
            seat.slots[idx] = pos
            row = dict(idx=idx, kind=rd.kind, name=rd.name)
            if (
                self.variant == BLOODWOLF_ID
                and self.env.strategy_id == "band_kjerag"
                and rd.kind == "operator"
                and rd.price is not None
            ):
                row["price"] = int(rd.price)
            q["shop"].append(row)
        q["width"] = max(1, len(seat.slots)) if promo else width
        if promo and not seat.slots:
            raise AlphaArkError("晋升页未识别到可核实的卡牌")
        if not promo and not seat.slots:
            # An OCR miss looks exactly like an empty shop. Require a receipt or
            # an explicit sold marker for every slot before accepting a sellout.
            sold = (
                self._paid_slots
                | {pos for pos, card in st.shop_cards.items() if card.bought}
                | set(getattr(st, "sold_shop_slots", ()) or ())
            )
            if (st.uncertain_shop_slots or any(not c.bought for c in st.shop_cards.values())
                    or not set(range(6 - width, 6)).issubset(sold)):
                raise AlphaArkError("商店卡牌均未确认，已阻止刷新与就绪")

    def observe(self, owner, st, locked=(), *, map_id=None):
        e = self.env
        rnd = 15 if st.is_question_round else st.round_num
        if rnd is None or not 1 <= rnd <= 15:
            raise AlphaArkError("未确认回合")
        if not st.in_promo_pick and (st.money is None or st.level is None or not st.shop_expanded):
            raise AlphaArkError("未确认余额、等级或商店展开状态，未执行交易或就绪")
        if self._round != rnd:
            self._new_round(rnd)
        mid = e.map_data.map_id if "map_id" in locked else (map_id or owner.match_map_id or "")
        if mid and mid not in e.catalog.maps:
            raise AlphaArkError("地图与当前版本不匹配")
        q = dict(round=rnd, map=mid, band=e.strategy_id or BAND, hp=int(e.hp),
                 level=int(st.level or e.level), money=int(st.money if st.money is not None else e.money),
                 upgrade=st.upgrade_cost if st.upgrade_cost is not None else 999,
                 free=int(st.free_refreshes or int(st.refresh_cost == 0)), frozen=bool(st.frozen),
                 cap=int(e.deploy_cap), bans=sorted(self._match_banned_core | self._match_banned_add),
                 layers={k: int(v) for k, v in e.layers.items() if v > 0}, seed=1009 * rnd + self.counts["steps"],
                 promo=bool(st.in_promo_pick), board=[], bench=[], bag=[], shop=[], **self.counts)
        seat = Seat(q)
        self._read_roster(seat, owner, locked)
        self._read_shop(seat, st)
        q.update(froze=self.froze, fielded=sorted(self.fielded), benched=sorted(self.benched),
                 linked=sorted(self.links), links=[list(v) for v in sorted(self.links.items())])
        self.last_seat = seat
        self._placed = ()
        return seat

    def layout(self, seat, incoming: int | None = None):
        q = seat.state.copy()
        if not q.get("tiles"):
            raise AlphaArkError("地图尚未确认，请在工作台选择本局地图后继续")
        if incoming is not None:
            q["field_uid"] = incoming
        reply = self.runner.request("layout", q)
        expected = {incoming} if incoming is not None else {p["uid"] for p in q["board"]}
        occupied = {tuple(p["cell"]) for p in q["board"]} if incoming is not None else set()
        mp = self.env.catalog.maps[q["map"]]
        allowed = {(c, r) for c, r, _ in q["tiles"]}
        placed = []
        for p in reply["plan"]:
            cell = tuple(p["cell"])
            uid = p["uid"]
            face = p["dir"]
            if uid not in expected or cell not in allowed or cell in occupied or face not in FACING:
                raise AlphaArkError("摆位含有未确认的身份、格子或朝向")
            expected.remove(uid)
            occupied.add(cell)
            unit = self._mirror_unit(seat.identity(uid)).to_combat_spec()
            tile = mp.tiles[cell]
            placed.append(PlacedUnit(
                unit=unit, col=cell[0], row=cell[1], facing=face, is_high=tile.is_high,
                attack_cells=compute_attack_cells(*cell, unit.range_offsets, face),
                is_sealed_ground=tile.is_sealed_ground, special_terrain=tile.special_terrain,
                skill_attack_cells=compute_attack_cells(*cell, unit.skill_range_offsets, face)
                if unit.skill_range_offsets else frozenset(),
            ))
        if expected:
            raise AlphaArkError("摆位结果缺少干员，已终止拖动")
        self._placed = tuple(placed)
        self.last_layout = reply
        return reply

    def _candidate(self, row, seat, st, locked, blocked, auto_equip, rejected_equips=()):
        kind = row["kind"]
        q = seat.state
        if q["promo"] and kind != "offer":
            return "晋升遮挡，无法安全执行其它操作"
        if kind in ("offer", "buy"):
            pos = seat.slots.get(row["idx"])
            if pos is None or q["promo"] != (kind == "offer"):
                raise AlphaArkError("引擎返回的商品位置无效")
            card = st.shop_cards[pos]
            if ACT_BUY_START + pos in blocked:
                return f"卡位 #{pos} 已屏蔽"
            if card.kind == "operator":
                if self.avoid_covenants.intersection(self.env.catalog.operators[card.name].core_covenants):
                    return f"「{card.name}」在用户避开名单中"
                if "bench" in locked:
                    return "整备区已锁定"
            if card.kind == "equipment" and "equip_bag" in locked:
                return "装备栏已锁定"
            price = int(row["price"]) if kind == "buy" else 0
            if price < 0 or price > q["money"]:
                return "余额不足"
            if kind == "buy" and card.price is not None and int(card.price) != price:
                raise AlphaArkError(
                    f"「{card.name}」画面价格 {card.price} 与模型价格 {price} 不一致，请核实后再购买")
            verb = "免费领取" if q["promo"] else "购买"
            return Choice(kind, f"{verb} #{pos}「{card.name}」({price}金)", row, slot=pos)
        if kind == "refresh":
            cost = 0 if q["free"] else (st.refresh_cost if st.refresh_cost is not None else 1)
            if ACT_REFRESH in blocked or q["money"] < cost or "shop" in locked:
                return "刷新被屏蔽、余额不足或商店已锁定"
            return Choice(kind, f"刷新商店({cost}金)", row)
        if kind == "level":
            if (ACT_UPGRADE in blocked or self.upgrade_blocked_round == q["round"]
                    or "level" in locked or st.upgrade_cost is None or q["level"] >= 6):
                return "升本不可用或费用未确认"
            return Choice(kind, f"升至 {q['level'] + 1} 本({q['upgrade']}金)", row)
        if kind == "freeze":
            if ACT_FREEZE in blocked or st.frozen is not False or "frozen" in locked:
                return "冻结状态未确认或已冻结"
            return Choice(kind, "冻结商店", row)
        if kind in ("sell", "bench", "field"):
            p = seat.identity(row["uid"])
            on_board = "cell" in p
            if "board" in locked and (on_board or kind == "field"):
                return "棋盘已锁定"
            if "bench" in locked and (not on_board or kind == "bench"):
                return "整备区已锁定"
            loc = f"场上 {tuple(p['cell'])}" if on_board else f"整备 #{p['slot']}"
            if kind == "sell":
                if on_board and len(q["board"]) <= 1:
                    return "禁止卖出场上最后一名已确认干员"
                return Choice(kind, f"卖出{loc}「{p['name']}」", row)
            if kind == "bench" and on_board:
                if len(q["bench"]) + len(q["unknown_bench"]) >= 10:
                    return "整备区没有空位"
                return Choice(kind, f"撤回{loc}「{p['name']}」", row)
            if kind == "field" and not on_board:
                if st.remaining_deploy == 0 or len(q["board"]) + len(seat.unknown_board) >= q["cap"]:
                    return "部署人数已满"
                plan = self.layout(seat, row["uid"])["plan"][0]
                return Choice(kind, f"上场{loc}「{p['name']}」→ {plan['cell']} {plan['dir']}",
                              row, slot=p["slot"], placement=plan)
            raise AlphaArkError("上场或撤回来源不匹配")
        if kind == "equip":
            eq, tgt = seat.identity(row["item"]), seat.identity(row["target"])
            if eq["name"] == "投机骰子":
                return "投机骰子会替换当前策略，已禁止装备"
            if not auto_equip or "equip_bag" in locked or ({"board"} if "cell" in tgt else {"bench"}) & locked:
                return "穿装关闭或目标已锁定"
            if (eq["slot"], row["target"]) in rejected_equips:
                return f"装备 #{eq['slot']} 对「{tgt['name']}」已拒收（目标可能满装），跳过"
            loc = str(tgt["cell"]) if "cell" in tgt else f"整备 #{tgt['slot']}"
            return Choice(kind, f"使用装备 #{eq['slot']}「{eq['name']}」→「{tgt['name']}」{loc}", row, slot=eq["slot"])
        if kind == "link":
            src, dst = seat.identity(row["source"]), seat.identity(row["target"])
            if self.links.get(row["source"]) == row["target"]:
                return "该摆位关联已建立"
            return Choice(kind, f"摆位关联「{src['name']}」→「{dst['name']}」", row)
        if kind == "end":
            return Choice(kind, "结束采购，规划站位", row)
        return f"当前客户端无法执行 {kind}"

    def decide(self, seat, st, *, locked=(), blocked=(), auto_equip=True, rejected_equips=()):
        result = self.runner.request("rank", seat.state)
        if result.get("phase") != ("offer" if seat.state["promo"] else "econ"):
            raise AlphaArkError("当前商店与模型的决策阶段不符")
        reasons = list(seat.notes)
        for i, row in enumerate(result["ranked"]):
            choice = self._candidate(row, seat, st, set(locked), blocked, auto_equip, rejected_equips)
            if isinstance(choice, str):
                reasons.append(f"{row['kind']} {choice}")
                continue
            self.last_decision = dict(
                round=seat.state["round"], action=choice.kind, label=choice.label,
                reason="AlphaArk 原版候选排序" + (" / " + " / ".join(reasons) if reasons else ""),
                rank=i + 1, logit=float(row["logit"]), value=float(result["value"]),
                phase=result["phase"], tokens=result["tokens"], engine=ID,
            )
            return choice
        raise AlphaArkError("没有可安全执行的原版候选动作。" + " / ".join(reasons))
