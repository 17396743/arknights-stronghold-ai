"""Current-round battle-simulation scoring & positional stacking helpers for AlphaArk layout candidates."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from .coop_support import coop_turn_prep_limit_sec


DEFAULT_LAYOUT_SEARCH_EVALS = 400
DEFAULT_LAYOUT_SEARCH_SECONDS = 10.0
DEFAULT_LAYOUT_SEARCH_ROUNDS = 2
DEFAULT_LAYOUT_VALIDATION_SEEDS = 3
DEFAULT_LAYOUT_VALIDATION_TOP_K = 3
COOP_LAYOUT_SECONDS = 1.0
COOP_LAYOUT_EVALS = 40
LEVEL_LABELS = {"auto": "自动", "fast": "快速", "balanced": "均衡", "deep": "深入"}
PREFERENCE_LABELS = {
    "combat": "战斗优先",
    "balanced": "均衡 · 零漏优先叠层",
    "stack": "叠层优先（纯叠层不保血）",
}
PREFERENCE_SHORT_LABELS = {
    "combat": "战斗优先",
    "balanced": "均衡叠层",
    "stack": "叠层优先",
}
DEFAULT_BATTLE_SIM_PREFERENCE = "balanced"
DEFAULT_DEFER_PLACEMENT_AFTER_ECON = True

# 站位叠层反抖动阈值（仅用于 balanced 模式战斗持平时，避免为极小收益反复搬砖）
BALANCED_CELL_MOVE_MIN_STACK_GAIN = 2.0
BALANCED_TURN_ONLY_MIN_STACK_GAIN = 0.5

# 与 combat_sim.rotate_offsets 完全一致的方向增量
_FACING_FORWARD_DELTA: dict[str, tuple[int, int]] = {
    "right": (1, 0),
    "left": (-1, 0),
    "up": (0, -1),
    "down": (0, 1),
}

# 攻击范围 / 周围八格 战斗目击型叠层特质（直接关联 combat_sim 实测目击次数）
# 格式: garrison_id -> (witness_field, target_bonds_or_None_for_self, per_trigger, base_cap)
_COMBAT_WITNESS_GARRISONS: dict[str, tuple[str, tuple[str, ...] | None, float, float]] = {
    "garrison_01_a": ("kill", ("lethaniaShip",), 2.0, 4.0),
    "garrison_01_b": ("kill", ("lethaniaShip",), 4.0, 8.0),
    "garrison_08_a": ("kill", ("lethaniaShip",), 1.0, 14.0),
    "garrison_08_b": ("kill", ("lethaniaShip",), 2.0, 28.0),
    "garrison_10_a": ("kill", ("lethaniaShip", "docShip"), 2.0, 20.0),
    "garrison_10_b": ("kill", ("lethaniaShip", "docShip"), 4.0, 40.0),
    "garrison_113_a": ("kill", ("docShip", "miraShip"), 1.0, 12.0),
    "garrison_113_b": ("kill", ("docShip", "miraShip"), 2.0, 24.0),
    "garrison_246_a": ("kill", ("swiftShip",), 1.0, 8.0),
    "garrison_246_b": ("kill", ("swiftShip",), 2.0, 16.0),
    "garrison_54_a": ("freeze", ("kjeragShip",), 1.0, 16.0),
    "garrison_54_b": ("freeze", ("kjeragShip",), 2.0, 32.0),
    "garrison_155_a": ("freeze", ("kjeragShip",), 1.0, 24.0),
    "garrison_155_b": ("freeze", ("kjeragShip",), 2.0, 48.0),
    "garrison_229_a": ("freeze", ("kjeragShip",), 1.0, 24.0),
    "garrison_229_b": ("freeze", ("kjeragShip",), 2.0, 48.0),
    "garrison_38_a": ("elem_burst", None, 1.0, 8.0),
    "garrison_38_b": ("elem_burst", None, 2.0, 16.0),
    "garrison_41_a": ("elem_burst", ("yanShip", "victoriaShip"), 1.0, 12.0),
    "garrison_41_b": ("elem_burst", ("yanShip", "victoriaShip"), 2.0, 24.0),
}

# 乌萨斯 + 迅捷双上限击杀目击（garrison_190）
_GARRISON_190_SPECS: dict[str, tuple[tuple[str, float, float], ...]] = {
    "garrison_190_a": (("ursusShip", 1.0, 16.0), ("swiftShip", 1.0, 8.0)),
    "garrison_190_b": (("ursusShip", 2.0, 32.0), ("swiftShip", 2.0, 16.0)),
}

# 身前一格静态叠层特质（帕拉斯 / 空弦 / 渡桥）
_FRONT_FLAT_GARRISONS: dict[str, float] = {
    "garrison_177_a": 9.0,
    "garrison_177_b": 18.0,
    "garrison_93_a": 3.0,
    "garrison_93_b": 6.0,
    "garrison_138_a": 2.0,
    "garrison_138_b": 4.0,
}

# 缓存各 data 目录加载的干员/盟约/特质索引
_STACKING_CATALOG_CACHE: dict[str, dict[str, Any]] = {}


def normalize_battle_sim_level(value: Any) -> str:
    return value if isinstance(value, str) and value in LEVEL_LABELS else "auto"


def normalize_battle_sim_preference(value: Any) -> str:
    return value if isinstance(value, str) and value in PREFERENCE_LABELS else DEFAULT_BATTLE_SIM_PREFERENCE


def normalize_defer_placement(value: Any) -> bool:
    if value is None:
        return DEFAULT_DEFER_PLACEMENT_AFTER_ECON
    return bool(value)


@dataclass
class LayoutControl:
    """Per-observation controls. Never send callbacks or timestamps to the runner."""

    read_control: Callable[[], Mapping[str, Any]] | None = None
    is_coop: bool = False
    turn_started: float | None = None
    stopped: Callable[[], bool] | None = None
    level: str = field(default="auto", init=False)
    preference: str = field(default="combat", init=False)
    defer_placement: bool = field(default=False, init=False)
    _next_check: float = field(default=0.0, init=False)
    _interrupted: bool = field(default=False, init=False)
    _defer_checked_at: float = field(default=0.0, init=False)

    def interrupted(self, *, force: bool = False) -> bool:
        if self.stopped is not None and self.stopped():
            return True
        if self.read_control is None:
            return False
        now = time.monotonic()
        if force or now >= self._next_check:
            self._next_check = now + 0.1
            control = self.read_control()
            if force:
                # Freeze the budget and preference for this layout only. Pause/disable still take effect mid-search.
                self.level = normalize_battle_sim_level(control.get("battle_sim_level"))
                self.preference = normalize_battle_sim_preference(control.get("battle_sim_preference"))
                self.defer_placement = normalize_defer_placement(control.get("defer_placement_after_econ"))
                self._defer_checked_at = now
            self._interrupted = bool(
                control.get("paused") or control.get("pending_commands")
                or control.get("battle_sim_rerank", True) is not True
            )
        return self._interrupted

    def defer_placement_enabled(self) -> bool:
        """实时读取「采购完再统一摆位」开关；未接入控制文件时返回当前字段值（默认 False，兼容旧单测）。"""
        if self.read_control is None:
            return bool(self.defer_placement)
        try:
            control = self.read_control()
        except Exception:
            return bool(self.defer_placement)
        if isinstance(control, Mapping):
            self.defer_placement = normalize_defer_placement(control.get("defer_placement_after_econ"))
        return bool(self.defer_placement)

    def search_limits(self) -> tuple[int, float]:
        # Without a reliable round clock keep the short cooperative budget.
        if self.level == "fast" or (self.is_coop and (self.level == "auto" or self.turn_started is None)):
            return COOP_LAYOUT_EVALS, COOP_LAYOUT_SECONDS
        if self.level == "balanced":
            return 160, 4.0
        return DEFAULT_LAYOUT_SEARCH_EVALS, DEFAULT_LAYOUT_SEARCH_SECONDS

    def deadline(self, round_num: int, started: float, seconds: float) -> float:
        # Include the initial engine request. Stop starting new predictions a
        # little early because a combat already running cannot be interrupted.
        budget = min(self.search_limits()[1], seconds)
        limit = started + budget - min(0.1, budget * 0.1)
        if not self.is_coop:
            return limit
        if self.turn_started is not None:
            turn_end = self.turn_started + coop_turn_prep_limit_sec(round_num)
            limit = min(limit, turn_end)
        return limit


def _resolve_data_root(data_root: Path | str | None) -> Path | None:
    candidates: list[Path] = []
    if data_root is not None:
        p = Path(data_root)
        candidates.append(p / "data" if (p / "data").is_dir() else p)
    here = Path(__file__).resolve().parents[1]
    candidates.extend([
        here / "models" / "alphaark" / "data",
        here / "models" / "metav3_split_d2" / "data",
        here / "models" / "unified_metav3" / "data",
        here.parent / "stronghold_rl_ai" / "data",
    ])
    for cand in candidates:
        if (cand / "chess.json").is_file() and (cand / "bonds.json").is_file():
            return cand
    return None


def _load_stacking_catalog(data_root: Path | str | None = None) -> dict[str, Any]:
    resolved = _resolve_data_root(data_root)
    cache_key = str(resolved.resolve()) if resolved is not None else "__empty__"
    cached = _STACKING_CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return cached
    empty = {
        "ops": {},
        "ops_by_name": {},
        "bonds": {},
        "bond_id_by_name": {},
        "in_battle_add_bond": frozenset(),
    }
    if resolved is None:
        _STACKING_CATALOG_CACHE[cache_key] = empty
        return empty
    try:
        chess_raw = json.loads((resolved / "chess.json").read_text(encoding="utf-8"))
        bonds_raw = json.loads((resolved / "bonds.json").read_text(encoding="utf-8"))
        garr_path = resolved / "garrisons.json"
        garr_raw = json.loads(garr_path.read_text(encoding="utf-8")) if garr_path.is_file() else {}
    except (OSError, ValueError, TypeError):
        _STACKING_CATALOG_CACHE[cache_key] = empty
        return empty

    ops: dict[tuple[str, bool], dict[str, Any]] = {}
    ops_by_name: dict[str, dict[str, Any]] = {}
    items = chess_raw.values() if isinstance(chess_raw, dict) else (chess_raw if isinstance(chess_raw, list) else ())
    for row in items:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        elite = bool(row.get("isGolden", False))
        entry = {
            "name": name,
            "elite": elite,
            "bonds": tuple(str(b) for b in (row.get("bonds") or ()) if b),
            "garrisons": tuple(str(g) for g in (row.get("garrisonIds") or ()) if g),
            "sell_price": max(1, int(row.get("sellPrice") or 1)),
        }
        ops[(name, elite)] = entry
        if not elite or name not in ops_by_name:
            ops_by_name[name] = entry

    bonds: dict[str, dict[str, Any]] = {}
    bond_id_by_name: dict[str, str] = {}
    if isinstance(bonds_raw, dict):
        for bid, b in bonds_raw.items():
            if not isinstance(b, dict):
                continue
            bname = str(b.get("name") or "").strip()
            thresholds = b.get("thresholds") or ()
            active_cnt = b.get("activeCount")
            if active_cnt is None and thresholds:
                active_cnt = thresholds[0]
            bonds[str(bid)] = {
                "name": bname,
                "active_count": max(1, int(active_cnt or 2)),
                "counts_hand": bool(b.get("countsHand", False)),
                "no_stack": bool(b.get("noStack", False)),
            }
            if bname:
                bond_id_by_name[bname] = str(bid)

    in_battle_add_bond: set[str] = set()
    if isinstance(garr_raw, dict):
        for gid, g in garr_raw.items():
            if not isinstance(g, dict):
                continue
            if g.get("eventType") == "IN_BATTLE" and g.get("effectType") == "ADD_BOND":
                in_battle_add_bond.add(str(gid))

    catalog = {
        "ops": ops,
        "ops_by_name": ops_by_name,
        "bonds": bonds,
        "bond_id_by_name": bond_id_by_name,
        "in_battle_add_bond": frozenset(in_battle_add_bond),
    }
    _STACKING_CATALOG_CACHE[cache_key] = catalog
    return catalog


def _step_cell(col: int, row: int, facing: str, *, forward: bool = True) -> tuple[int, int]:
    dc, dr = _FACING_FORWARD_DELTA.get(str(facing), (1, 0))
    if not forward:
        dc, dr = -dc, -dr
    return (col + dc, row + dr)


def _active_stackable_bonds(
    placed: Sequence[Any],
    state: Mapping[str, Any] | None,
    catalog: Mapping[str, Any],
) -> set[str]:
    ops = catalog["ops"]
    ops_by_name = catalog["ops_by_name"]
    bonds_meta = catalog["bonds"]
    bond_id_by_name = catalog["bond_id_by_name"]

    board_members: dict[str, set[str]] = {}
    for p in placed:
        unit = getattr(p, "unit", None)
        name = str(getattr(unit, "name", "") or "").strip()
        if not name:
            continue
        elite = bool(getattr(unit, "elite", False))
        info = ops.get((name, elite)) or ops_by_name.get(name)
        unit_bonds = set(info["bonds"]) if info else set()
        for cov in getattr(unit, "all_covenants", ()) or getattr(unit, "covenants", ()) or ():
            bid = bond_id_by_name.get(str(cov), str(cov))
            if bid in bonds_meta:
                unit_bonds.add(bid)
        for bid in unit_bonds:
            board_members.setdefault(bid, set()).add(name)

    hand_members: dict[str, set[str]] = {}
    for row in (state or {}).get("bench") or ():
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        elite = bool(row.get("elite", False))
        info = ops.get((name, elite)) or ops_by_name.get(name)
        if not info:
            continue
        for bid in info["bonds"]:
            hand_members.setdefault(bid, set()).add(name)

    active: set[str] = set()
    for bid, meta in bonds_meta.items():
        if meta["no_stack"]:
            continue
        names = set(board_members.get(bid, ()))
        if meta["counts_hand"]:
            names.update(hand_members.get(bid, ()))
        if len(names) >= meta["active_count"]:
            active.add(bid)
    return active


def evaluate_positional_stacking(
    plan: Sequence[Mapping[str, Any]],
    placed: Sequence[Any],
    pred: Any,
    state: Mapping[str, Any] | None,
    *,
    data_root: Path | str | None = None,
    round_num: int | None = None,
) -> dict[str, Any]:
    """数据驱动的站位叠层收益评估（严格依据 data/garrisons.json + combat_sim 实测目击/开技次数）。

    R15 终局首领波不再计入叠层权重（打完即结算，自动交回纯战斗优先）。
    """
    rnd = round_num
    if rnd is None:
        raw_r = (state or {}).get("round")
        try:
            rnd = int(raw_r) if raw_r is not None else int(getattr(pred, "round_num", 1) or 1)
        except (TypeError, ValueError):
            rnd = 1
    if rnd >= 15 or not placed:
        return {
            "score": 0.0,
            "improvable": False,
            "any_improvable": False,
            "hub_uids": (),
            "hub_slots": (),
            "details": (),
            "final_boss": rnd >= 15,
        }

    catalog = _load_stacking_catalog(data_root)
    ops = catalog["ops"]
    ops_by_name = catalog["ops_by_name"]
    bonds_meta = catalog["bonds"]
    bond_id_by_name = catalog["bond_id_by_name"]
    in_battle_add_bond = catalog["in_battle_add_bond"]

    n = len(placed)
    active_bonds = _active_stackable_bonds(placed, state, catalog)
    pos_map: dict[tuple[int, int], int] = {}
    uid_by_slot: list[int | None] = []
    op_infos: list[dict[str, Any]] = []
    slot_active_bonds: list[tuple[str, ...]] = []
    sell_prices: list[int] = []

    for i, p in enumerate(placed):
        pos_map[(int(p.col), int(p.row))] = i
        uid_val: int | None = None
        if i < len(plan) and isinstance(plan[i], Mapping):
            try:
                uid_val = int(plan[i]["uid"])
            except (KeyError, TypeError, ValueError):
                uid_val = None
        uid_by_slot.append(uid_val)
        unit = getattr(p, "unit", None)
        name = str(getattr(unit, "name", "") or "").strip()
        elite = bool(getattr(unit, "elite", False))
        info = ops.get((name, elite)) or ops_by_name.get(name) or {
            "name": name, "elite": elite, "bonds": (), "garrisons": (), "sell_price": 1,
        }
        op_infos.append(info)
        unit_bonds = list(info["bonds"])
        for cov in getattr(unit, "all_covenants", ()) or getattr(unit, "covenants", ()) or ():
            bid = bond_id_by_name.get(str(cov), str(cov))
            if bid in bonds_meta and bid not in unit_bonds:
                unit_bonds.append(bid)
        slot_active_bonds.append(tuple(b for b in unit_bonds if b in active_bonds))
        sell_prices.append(int(info.get("sell_price") or 1))

    skill_casts = tuple(getattr(pred, "avg_unit_skill_casts", ()) or ())
    kill_witness = tuple(getattr(pred, "avg_unit_kill_witness", ()) or ())
    freeze_witness = tuple(getattr(pred, "avg_unit_freeze_witness", ()) or ())
    stun_witness = tuple(getattr(pred, "avg_unit_stun_witness", ()) or ())
    elem_witness = tuple(getattr(pred, "avg_unit_elem_burst_witness", ()) or ())
    deploy_witness = tuple(getattr(pred, "avg_unit_ally_deploy_witness", ()) or ())
    has_sim_casts = len(skill_casts) >= n

    # 1) 预计算每个格位的叠层上限倍率（Mon3tr 周围八格 / 凛御银灰 自身及身前一格）、阿米娅身前加成与华法琳身前目标
    cap_mult = [1.0] * n
    amiya_bonus = [0.0] * n
    ffo_target_slots: set[int] = set()
    for i, info in enumerate(op_infos):
        gids = info["garrisons"]
        p_i = placed[i]
        c_i, r_i, f_i = int(p_i.col), int(p_i.row), str(p_i.facing)
        for gid in gids:
            if gid in ("garrison_122_a", "garrison_122_b"):
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))
                if fi is not None:
                    ffo_target_slots.add(fi)
            elif gid in ("garrison_153_a", "garrison_157_a", "garrison_153_b", "garrison_157_b"):
                add_ratio = 0.60 if gid.endswith("_b") else 0.30
                for j, p_j in enumerate(placed):
                    if j != i and abs(int(p_j.col) - c_i) <= 1 and abs(int(p_j.row) - r_i) <= 1:
                        cap_mult[j] += add_ratio
            elif gid in ("garrison_226_a", "garrison_227_a", "garrison_226_b", "garrison_228_b"):
                add_ratio = 1.50 if gid.endswith("_b") else 0.75
                targets_idx = [i]
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))
                if fi is not None:
                    targets_idx.append(fi)
                for tidx in targets_idx:
                    tbonds = op_infos[tidx]["bonds"]
                    if "kjeragShip" in tbonds or "skillfulShip" in tbonds:
                        cap_mult[tidx] += add_ratio
            elif gid in ("garrison_114_a", "garrison_114_b"):
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))
                if fi is not None:
                    amiya_bonus[fi] += 2.0 if gid.endswith("_b") else 1.0

    def _slot_own_inbattle_triggers(idx: int) -> float:
        """估算该格位干员自身战斗中叠层特质的触发次数（不含华法琳赋予的部分，避免重复计分）。"""
        gids = op_infos[idx]["garrisons"]
        total_tr = 0.0
        for gid in gids:
            if gid in _COMBAT_WITNESS_GARRISONS:
                wkind, tbonds, per, bcap = _COMBAT_WITNESS_GARRISONS[gid]
                active_t = (
                    len(slot_active_bonds[idx])
                    if tbonds is None
                    else sum(1 for b in tbonds if b in active_bonds)
                )
                if active_t <= 0:
                    continue
                wvec = {
                    "kill": kill_witness,
                    "freeze": freeze_witness,
                    "elem_burst": elem_witness,
                }[wkind]
                wval = float(wvec[idx]) if idx < len(wvec) else 0.0
                max_tr = (bcap * cap_mult[idx]) / per
                total_tr += min(wval, max_tr)
            elif gid in _GARRISON_190_SPECS:
                wval = float(kill_witness[idx]) if idx < len(kill_witness) else 0.0
                for b, per, bcap in _GARRISON_190_SPECS[gid]:
                    if b in active_bonds:
                        total_tr += min(wval, (bcap * cap_mult[idx]) / per)
            elif gid in ("garrison_64_a", "garrison_64_b"):
                if "egirShip" in active_bonds:
                    p_u = placed[idx]
                    in_rng = sum(
                        1 for j, p_j in enumerate(placed)
                        if j != idx and (int(p_j.col), int(p_j.row)) in p_u.attack_cells
                    )
                    wval = float(deploy_witness[idx]) if idx < len(deploy_witness) else 0.0
                    per = 4.0 if gid.endswith("_b") else 2.0
                    bcap = 40.0 if gid.endswith("_b") else 20.0
                    total_tr += min(max(float(in_rng), wval), (bcap * cap_mult[idx]) / per)
            elif gid in ("garrison_49_a", "garrison_49_b", "garrison_237_a", "garrison_237_b"):
                wval = float(stun_witness[idx]) if idx < len(stun_witness) else 0.0
                per = 2.0 if gid.endswith("_b") else 1.0
                bcap = 18.0 if gid.endswith("_b") else 9.0
                total_tr += min(wval, (bcap * cap_mult[idx]) / per)
            elif gid in in_battle_add_bond and gid not in (
                "garrison_122_a", "garrison_122_b", "garrison_114_a", "garrison_114_b",
                "garrison_153_a", "garrison_153_b", "garrison_157_a", "garrison_157_b",
                "garrison_226_a", "garrison_226_b", "garrison_227_a", "garrison_228_b",
            ):
                if slot_active_bonds[idx]:
                    # 其他战斗内叠层特质（如普攻/受击/开技自身叠层）
                    casts_est = float(skill_casts[idx]) if idx < len(skill_casts) else 2.0
                    total_tr += max(2.0, min(6.0, casts_est))
        return total_tr

    total_score = 0.0
    directional_improvable = False
    any_improvable = False
    hub_uids: list[int] = []
    hub_slots: list[int] = []
    hub_uid_set: set[int] = set()
    hub_slot_set: set[int] = set()
    details: list[tuple[float, str]] = []

    def _mark_hub(slot_idx: int) -> None:
        if slot_idx not in hub_slot_set:
            hub_slot_set.add(slot_idx)
            hub_slots.append(slot_idx)
        u = uid_by_slot[slot_idx]
        if u is not None and u not in hub_uid_set:
            hub_uid_set.add(u)
            hub_uids.append(u)

    for i, info in enumerate(op_infos):
        gids = info["garrisons"]
        p_i = placed[i]
        c_i, r_i, f_i = int(p_i.col), int(p_i.row), str(p_i.facing)
        name_i = info["name"] or str(getattr(p_i.unit, "name", ""))

        for gid in gids:
            # 1) 华法琳 (ffo): 身前一格开技能叠层 +1/+2 (cap 7/14)
            if gid in ("garrison_122_a", "garrison_122_b"):
                _mark_hub(i)
                per = 2.0 if gid.endswith("_b") else 1.0
                base_cap = 14.0 if gid.endswith("_b") else 7.0
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))

                def _ffo_gain(tidx: int) -> float:
                    nb = len(slot_active_bonds[tidx])
                    if nb <= 0:
                        return 0.0
                    casts = float(skill_casts[tidx]) if has_sim_casts else 3.0
                    eff_cap = base_cap * cap_mult[tidx]
                    triggers = min(casts, eff_cap / per)
                    g = min(casts * per, eff_cap) * nb + amiya_bonus[tidx] * triggers * nb
                    return g if g > 0.0 else 0.25 * nb

                gain = _ffo_gain(fi) if fi is not None else 0.0
                best_other = max((_ffo_gain(j) for j in range(n) if j != i), default=0.0)
                if gain > 0.0:
                    total_score += gain
                    tgt_nm = op_infos[fi]["name"] if fi is not None else ""
                    details.append((gain, f"{name_i}→{tgt_nm}+{gain:.1f}"))
                if best_other > 0.0 and (fi is None or gain + 0.5 < best_other):
                    directional_improvable = True
                    any_improvable = True

            # 2) 身前一格固定叠层：帕拉斯 (+9/+18) / 空弦 (+3/+6) / 渡桥 (+2/+4)
            elif gid in _FRONT_FLAT_GARRISONS:
                _mark_hub(i)
                delta = _FRONT_FLAT_GARRISONS[gid]
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))
                gain = delta * len(slot_active_bonds[fi]) if fi is not None else 0.0
                best_other = max((delta * len(slot_active_bonds[j]) for j in range(n) if j != i), default=0.0)
                if gain > 0.0:
                    total_score += gain
                    details.append((gain, f"{name_i}→{op_infos[fi]['name']}+{gain:.1f}"))
                if best_other > 0.0 and (fi is None or gain + 0.01 < best_other):
                    directional_improvable = True
                    any_improvable = True

            # 3) 旅骨 (garrison_28): 自身及身前一格叠加售出价格（精锐2倍）
            elif gid in ("garrison_28_a", "garrison_28_b"):
                _mark_hub(i)
                mult = 2.0 if gid.endswith("_b") else 1.0
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))
                gain = mult * sell_prices[fi] * len(slot_active_bonds[fi]) if fi is not None else 0.0
                best_other = max(
                    (mult * sell_prices[j] * len(slot_active_bonds[j]) for j in range(n) if j != i),
                    default=0.0,
                )
                if gain > 0.0:
                    total_score += gain
                    details.append((gain, f"{name_i}→{op_infos[fi]['name']}+{gain:.1f}"))
                if best_other > 0.0 and (fi is None or gain + 0.01 < best_other):
                    directional_improvable = True
                    any_improvable = True

            # 4) 青枳 (garrison_207): 自身及身后一格 +3/+6
            elif gid in ("garrison_207_a", "garrison_207_b"):
                _mark_hub(i)
                delta = 6.0 if gid.endswith("_b") else 3.0
                bi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=False))
                gain = delta * len(slot_active_bonds[bi]) if bi is not None else 0.0
                best_other = max((delta * len(slot_active_bonds[j]) for j in range(n) if j != i), default=0.0)
                if gain > 0.0:
                    total_score += gain
                    details.append((gain, f"{name_i}背后→{op_infos[bi]['name']}+{gain:.1f}"))
                if best_other > 0.0 and (bi is None or gain + 0.01 < best_other):
                    directional_improvable = True
                    any_improvable = True

            # 5) 阿米娅 (garrison_114): 身前一格每次战斗叠层额外 +1/+2
            elif gid in ("garrison_114_a", "garrison_114_b"):
                _mark_hub(i)
                add = 2.0 if gid.endswith("_b") else 1.0
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))
                gain = 0.0
                if fi is not None:
                    tr = _slot_own_inbattle_triggers(fi)
                    nb = len(slot_active_bonds[fi])
                    if tr > 0.0 and nb > 0:
                        gain = add * tr * nb
                        total_score += gain
                        details.append((gain, f"{name_i}增幅→{op_infos[fi]['name']}+{gain:.1f}"))
                best_other = max(
                    (
                        add * (
                            _slot_own_inbattle_triggers(j)
                            + (max(1.0, float(skill_casts[j]) if has_sim_casts else 3.0) if j in ffo_target_slots else 0.0)
                        ) * len(slot_active_bonds[j])
                        for j in range(n) if j != i
                    ),
                    default=0.0,
                )
                current_eff = gain + (
                    add * max(1.0, float(skill_casts[fi]) if has_sim_casts else 3.0) * len(slot_active_bonds[fi])
                    if (fi is not None and fi in ffo_target_slots)
                    else 0.0
                )
                if best_other > 0.0 and (fi is None or current_eff + 0.5 < best_other):
                    directional_improvable = True
                    any_improvable = True

            # 6) 罗比菈塔 (garrison_110): 同一行每名干员 +2/+4 已激活【坚守】【助力】
            elif gid in ("garrison_110_a", "garrison_110_b"):
                _mark_hub(i)
                act_cnt = sum(1 for b in ("steadShip", "deputShip") if b in active_bonds)
                if act_cnt > 0:
                    per = 4.0 if gid.endswith("_b") else 2.0
                    same_row = sum(1 for j in range(n) if j != i and int(placed[j].row) == r_i)
                    gain = per * same_row * act_cnt
                    if gain > 0.0:
                        total_score += gain
                        details.append((gain, f"{name_i}同行×{same_row}+{gain:.1f}"))
                    if same_row < n - 1:
                        directional_improvable = True
                        any_improvable = True

            # 7) 浊心斯卡蒂 (garrison_64): 攻击范围内每名我方干员部署 +2/+4 已激活【阿戈尔】
            elif gid in ("garrison_64_a", "garrison_64_b"):
                _mark_hub(i)
                if "egirShip" in active_bonds:
                    per = 4.0 if gid.endswith("_b") else 2.0
                    eff_cap = (40.0 if gid.endswith("_b") else 20.0) * cap_mult[i]
                    in_rng = sum(
                        1 for j, p_j in enumerate(placed)
                        if j != i and (int(p_j.col), int(p_j.row)) in p_i.attack_cells
                    )
                    wval = float(deploy_witness[i]) if i < len(deploy_witness) else 0.0
                    gain = min(max(float(in_rng), wval) * per, eff_cap)
                    if gain > 0.0:
                        total_score += gain
                        details.append((gain, f"{name_i}范围+{gain:.1f}"))
                    if gain + 0.01 < min(float(max(0, n - 1)) * per, eff_cap):
                        directional_improvable = True
                        any_improvable = True

            # 8) 佩佩 (garrison_49 / 237): 周围八格眩晕/沉睡使身后一格（及自身）叠层
            elif gid in ("garrison_49_a", "garrison_49_b", "garrison_237_a", "garrison_237_b"):
                _mark_hub(i)
                per = 2.0 if gid.endswith("_b") else 1.0
                eff_cap = (18.0 if gid.endswith("_b") else 9.0) * cap_mult[i]
                bi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=False))
                stuns = float(stun_witness[i]) if i < len(stun_witness) else 0.0
                base_gain = min(stuns * per, eff_cap)
                behind_nb = len(slot_active_bonds[bi]) if bi is not None else 0
                self_nb = len(slot_active_bonds[i]) if gid in ("garrison_49_a", "garrison_49_b", "garrison_237_b") else 0
                gain = base_gain * (behind_nb + self_nb)
                if gain <= 0.0 and bi is not None and behind_nb > 0:
                    gain = 0.25 * behind_nb
                if gain > 0.0:
                    total_score += gain
                    if bi is not None and behind_nb > 0:
                        details.append((gain, f"{name_i}背后→{op_infos[bi]['name']}+{gain:.1f}"))
                    else:
                        details.append((gain, f"{name_i}眩晕+{gain:.1f}"))
                best_nb = max((len(slot_active_bonds[j]) for j in range(n) if j != i), default=0)
                if best_nb > 0 and (bi is None or behind_nb < best_nb):
                    directional_improvable = True
                    any_improvable = True

            # 9) 叠层上限增幅器（Mon3tr / 凛御银灰）：除直接放大 cap_mult 外，给予轻微对齐引导分
            elif gid in ("garrison_153_a", "garrison_153_b", "garrison_157_a", "garrison_157_b"):
                _mark_hub(i)
                boosted = sum(
                    1 for j, p_j in enumerate(placed)
                    if j != i and abs(int(p_j.col) - c_i) <= 1 and abs(int(p_j.row) - r_i) <= 1
                    and any(g in in_battle_add_bond for g in op_infos[j]["garrisons"])
                )
                eligible = sum(
                    1 for j in range(n)
                    if j != i and any(g in in_battle_add_bond for g in op_infos[j]["garrisons"])
                )
                if boosted > 0:
                    gain = 1.5 * boosted
                    total_score += gain
                    details.append((gain, f"{name_i}提上限×{boosted}"))
                if eligible > boosted:
                    directional_improvable = True
                    any_improvable = True

            elif gid in ("garrison_226_a", "garrison_226_b", "garrison_227_a", "garrison_228_b"):
                _mark_hub(i)
                fi = pos_map.get(_step_cell(c_i, r_i, f_i, forward=True))
                fi_ok = (
                    fi is not None
                    and ("kjeragShip" in op_infos[fi]["bonds"] or "skillfulShip" in op_infos[fi]["bonds"])
                )
                eligible = any(
                    j != i and ("kjeragShip" in op_infos[j]["bonds"] or "skillfulShip" in op_infos[j]["bonds"])
                    for j in range(n)
                )
                if fi_ok:
                    gain = 2.0
                    total_score += gain
                    details.append((gain, f"{name_i}提上限→{op_infos[fi]['name']}"))
                elif eligible:
                    directional_improvable = True
                    any_improvable = True

            # 10) 攻击范围 / 八格 战斗目击叠层（击杀 / 冻结 / 元素爆发）
            elif gid in _COMBAT_WITNESS_GARRISONS:
                wkind, tbonds, per, bcap = _COMBAT_WITNESS_GARRISONS[gid]
                active_t = (
                    len(slot_active_bonds[i])
                    if tbonds is None
                    else sum(1 for b in tbonds if b in active_bonds)
                )
                if active_t <= 0:
                    continue
                wvec = {
                    "kill": kill_witness,
                    "freeze": freeze_witness,
                    "elem_burst": elem_witness,
                }[wkind]
                wval = float(wvec[i]) if i < len(wvec) else 0.0
                eff_cap = bcap * cap_mult[i]
                gain = min(wval * per, eff_cap) * active_t
                if gain > 0.0:
                    total_score += gain
                    details.append((gain, f"{name_i}范围+{gain:.1f}"))
                if gain + 0.5 < eff_cap * active_t:
                    any_improvable = True

            elif gid in _GARRISON_190_SPECS:
                wval = float(kill_witness[i]) if i < len(kill_witness) else 0.0
                g_sum = 0.0
                cap_sum = 0.0
                for b, per, bcap in _GARRISON_190_SPECS[gid]:
                    if b in active_bonds:
                        eff_cap = bcap * cap_mult[i]
                        g_sum += min(wval * per, eff_cap)
                        cap_sum += eff_cap
                if g_sum > 0.0:
                    total_score += g_sum
                    details.append((g_sum, f"{name_i}击杀+{g_sum:.1f}"))
                if cap_sum > 0.0 and g_sum + 0.5 < cap_sum:
                    any_improvable = True

    details.sort(key=lambda item: -item[0])
    return {
        "score": round(total_score, 2),
        "improvable": directional_improvable,
        "any_improvable": any_improvable,
        "hub_uids": tuple(hub_uids),
        "hub_slots": tuple(hub_slots),
        "details": tuple(text for _, text in details[:4]),
        "final_boss": False,
    }


def _outcome_averages(pred: Any) -> tuple[float, float]:
    outcomes = list(getattr(pred, "wave_outcomes", ()) or ())
    if not outcomes:
        return 0.0, 0.0
    boss_hp = 0.0
    kill_ratio = 0.0
    for item in outcomes:
        boss_hp += float(getattr(item, "boss_hp_remaining", 0.0) or 0.0)
        total = max(1, int(getattr(item, "total_enemies", 0) or 0))
        kill_ratio += float(getattr(item, "killed", 0) or 0) / total
    count = float(len(outcomes))
    return boss_hp / count, kill_ratio / count


def prediction_score(
    pred: Any,
    *,
    preference: str = "combat",
    stack_score: float = 0.0,
    is_final_boss: bool = False,
) -> tuple[float, ...]:
    """Higher is better. Supports combat / balanced / stack preferences."""
    boss_hp, kill_ratio = _outcome_averages(pred)
    win_prob = round(float(getattr(pred, "win_prob", 0.0) or 0.0), 4)
    neg_leaks = -round(float(getattr(pred, "expected_leaks", 0.0) or 0.0), 4)
    neg_hp_loss = -round(float(getattr(pred, "expected_hp_loss", 0.0) or 0.0), 2)
    neg_boss_hp = -round(boss_hp, 3)
    neg_deaths = -round(float(getattr(pred, "expected_operator_deaths", 0.0) or 0.0), 4)
    kr = round(kill_ratio, 4)

    pref = normalize_battle_sim_preference(preference)
    if pref == "combat" or is_final_boss:
        return (win_prob, neg_leaks, neg_hp_loss, neg_boss_hp, neg_deaths, kr)
    st = round(float(stack_score or 0.0), 2)
    if pref == "stack":
        # 叠层优先（纯叠层不保血）：R15 终局前直接以站位叠层为第一目标，同层再比胜率/漏怪/血量
        return (st, win_prob, neg_leaks, neg_hp_loss, neg_boss_hp, neg_deaths, kr)
    # 均衡 · 零漏优先叠层：先守胜率/漏怪/掉血/首领血，同等战果时以站位叠层作为首要决胜项
    return (win_prob, neg_leaks, neg_hp_loss, neg_boss_hp, st, neg_deaths, kr)


def prediction_metrics(pred: Any, *, stack_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    boss_hp, kill_ratio = _outcome_averages(pred)
    ci_low = getattr(pred, "win_prob_ci_low", None)
    ci_high = getattr(pred, "win_prob_ci_high", None)
    assumptions = [str(item) for item in (getattr(pred, "assumptions", ()) or ())]
    top_leaks = [
        item.to_dict() if hasattr(item, "to_dict") else dict(item)
        for item in (getattr(pred, "top_leaks", ()) or ())
    ]
    operator_risks = [
        item.to_dict() if hasattr(item, "to_dict") else dict(item)
        for item in (getattr(pred, "operator_risks", ()) or ())
    ]
    result = {
        "win_prob": round(float(getattr(pred, "win_prob", 0.0) or 0.0), 4),
        "expected_leaks": round(float(getattr(pred, "expected_leaks", 0.0) or 0.0), 4),
        "expected_hp_loss": round(float(getattr(pred, "expected_hp_loss", 0.0) or 0.0), 2),
        "boss_hp_remaining": round(boss_hp, 2),
        "operator_deaths": round(float(getattr(pred, "expected_operator_deaths", 0.0) or 0.0), 4),
        "kill_ratio": round(kill_ratio, 4),
        "sim_basis": str(getattr(pred, "sim_basis", "") or ""),
        "wave_match": str(getattr(pred, "wave_match", "") or ""),
        "seed_count": int(getattr(pred, "seed_count", 1) or 1),
        "win_prob_ci": (
            [round(float(ci_low), 4), round(float(ci_high), 4)]
            if ci_low is not None and ci_high is not None
            else None
        ),
        "assumptions": assumptions,
        "top_leaks": top_leaks,
        "operator_risks": operator_risks,
    }
    if isinstance(stack_info, Mapping):
        result["stack_score"] = round(float(stack_info.get("score", 0.0) or 0.0), 2)
        result["stack_details"] = list(stack_info.get("details") or ())
    return result


def plan_move_cost(
    baseline_plan: Sequence[Mapping[str, Any]],
    candidate_plan: Sequence[Mapping[str, Any]],
    *,
    ignore_baseline_cells: set[tuple[int, int]] | frozenset[tuple[int, int]] = frozenset(),
) -> tuple[int, int]:
    """返回相对基线方案的 (移动格子的干员数, 仅原地转向的干员数)，忽略本回合快捷落位的临时格。"""
    base_map: dict[int, tuple[tuple[int, int], str]] = {}
    for row in baseline_plan:
        try:
            uid = int(row["uid"])
            cell = (int(row["cell"][0]), int(row["cell"][1]))
            base_map[uid] = (cell, str(row["dir"]))
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    cell_moves = 0
    in_place_turns = 0
    for row in candidate_plan:
        try:
            uid = int(row["uid"])
            cell = (int(row["cell"][0]), int(row["cell"][1]))
            face = str(row["dir"])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        old = base_map.get(uid)
        if old is None:
            continue
        old_cell, old_face = old
        if old_cell in ignore_baseline_cells:
            continue
        if cell != old_cell:
            cell_moves += 1
        elif face != old_face:
            in_place_turns += 1
    return cell_moves, in_place_turns


def format_layout_source(layout: Mapping[str, Any]) -> str:
    """引擎评分与后续推演是两套计数，未提供数量时只报来源。"""
    label = str(layout.get("source") or "AlphaArk")
    scored = layout.get("scored")
    return f"{label} 原始候选评分 {scored} 组" if type(scored) is int and scored > 0 else label


def _metric_text(metrics: Mapping[str, Any]) -> str:
    parts = []
    for field, label, precision in (("win_prob", "胜率", ".0%"), ("expected_leaks", "漏怪", ".2f"),
                                    ("expected_hp_loss", "掉血", ".2f"), ("boss_hp_remaining", "首领血", ".1f"),
                                    ("operator_deaths", "阵亡", ".2f")):
        value = metrics.get(field)
        if type(value) in (int, float) and math.isfinite(value):
            parts.append(f"{label} {value:{precision}}")
    return "/".join(parts) or "无统计"


def format_layout_rerank_note(layout: Mapping[str, Any] | None) -> str:
    """Human-readable log line for the packet/OCR layout callers."""
    if not isinstance(layout, Mapping):
        return ""
    meta = layout.get("sim_rerank")
    if not isinstance(meta, Mapping):
        return ""
    reason = str(meta.get("reason") or "").strip()
    if not meta.get("used"):
        if reason == "interrupted_or_reserve":
            return "[AlphaArk 战斗推演] 推演中断或预留操作时间，保留当前阵型"
        if reason == "owner_lock":
            return "[AlphaArk 战斗推演] 已锁定召唤物及其所属干员，未完成朝向复核"
        if reason == "current_only":
            return "[AlphaArk 战斗推演] 推演预算已用完，保留当前阵型"
        if reason == "engine_time":
            return "[AlphaArk 战斗推演] 生成候选已用完推演预算，沿用引擎摆位"
        if reason == "coop_expired":
            return "[AlphaArk 战斗推演] 联机整备倒计时已到，停止推演"
        if reason and reason not in {"no_candidates", "disabled", "interrupted"}:
            detail = str(meta.get("error") or "").strip()
            suffix = f"（{detail[:160]}）" if detail else ""
            return f"[AlphaArk 战斗推演] 重排未启用：{reason}{suffix}"
        return ""
    # Community replays can record a facing check without any engine-scored
    # positions. Read only explicit counters, never infer wins from missing data.
    if reason == "owner_lock" and meta.get("rc2"):
        validation = meta.get("validation")
        review = validation if isinstance(validation, Mapping) else {}
        parts = ["[AlphaArk 战斗推演] 已锁定召唤物及其所属干员"]
        for count, pattern in ((review.get("unique"), "评估 {} 组朝向"),
                               (review.get("seed_count"), "每组复核 {} 次"),
                               (meta.get("total_evals"), "共模拟 {} 次")):
            if type(count) is int and count > 0:
                parts.append(pattern.format(count))
        if type(meta.get("changed")) is bool:
            parts.append("调整朝向" if meta["changed"] else "保留当前朝向")
        return "，".join(parts)

    evaluated = meta.get("candidates")
    head = "[AlphaArk 战斗推演]"
    if type(evaluated) is int and evaluated > 0:
        head += f" 评估 {evaluated} 组"
    if not any(key in meta for key in ("current_included", "search_before", "search", "picked_source")):
        original = meta.get("original") if isinstance(meta.get("original"), Mapping) else {}
        picked = meta.get("picked") if isinstance(meta.get("picked"), Mapping) else {}
        if meta.get("changed"):
            action = f"换用候选 #{meta.get('picked_candidate', '?')}"
        else:
            action = f"保留原阵（候选 #{meta.get('original_candidate', '?')}）"
        return f"{head} {action}。{_metric_text(original)} → {_metric_text(picked)}"

    original = meta.get("original") if isinstance(meta.get("original"), Mapping) else {}
    current = meta.get("current") if isinstance(meta.get("current"), Mapping) else None
    before = meta.get("search_before") if isinstance(meta.get("search_before"), Mapping) else original
    picked = meta.get("picked") if isinstance(meta.get("picked"), Mapping) else {}
    search = meta.get("search") if isinstance(meta.get("search"), Mapping) else {}
    pref = normalize_battle_sim_preference(meta.get("preference")) if "preference" in meta else "combat"
    def stack_value(metrics):
        value = metrics.get("stack_score")
        return value if type(value) in (float, int) and math.isfinite(value) else None

    show_stack = pref != "combat" or any((stack_value(item) or 0) > 0 for item in (picked, original))

    def _fmt(metrics: Mapping[str, Any]) -> str:
        text = _metric_text(metrics)
        stack = stack_value(metrics)
        if show_stack and stack is not None:
            text += f"/叠层 {stack:.1f}"
        return text

    try:
        search_evals = int(search.get("evals", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        search_evals = 0
    try:
        search_rounds = int(search.get("rounds", 1) or 1)
    except (TypeError, ValueError, OverflowError):
        search_rounds = 1
    picked_source = str(meta.get("picked_source") or "")
    baseline_source = str(meta.get("baseline_source") or "")
    if picked_source == "current_board":
        action = "保留当前阵"
    elif meta.get("changed"):
        if picked_source == "local_search":
            action = "换用搜索改进"
        else:
            action = f"换用候选 #{meta.get('picked_candidate', '?')}"
    elif baseline_source == "current_board":
        action = "保留当前阵"
    else:
        action = f"保留原阵（候选 #{meta.get('original_candidate', '?')}）"
    if meta.get("current_included"):
        head += "（含当前阵）"
    if search_evals:
        head += f"，局部搜索 {search_evals} 次"
        if search_rounds > 1:
            head += f"（{search_rounds} 轮）"
    if isinstance(meta.get("eval_limit"), int):
        label = LEVEL_LABELS[normalize_battle_sim_level(meta.get("level"))]
        head += f"，{label}档上限 {meta['eval_limit']} 次"
    if "preference" in meta:
        pref_short = PREFERENCE_SHORT_LABELS.get(pref, pref)
        if meta.get("final_boss_combat_override"):
            head += f"，偏好={pref_short}（终局切回战斗）"
        else:
            head += f"，偏好={pref_short}"
    if isinstance(meta.get("elapsed_ms"), int):
        head += f"，推演用时 {meta['elapsed_ms']} 毫秒"
    validation = meta.get("validation") if isinstance(meta.get("validation"), Mapping) else None
    if validation and type(validation.get("seed_count")) is int and validation["seed_count"] > 0:
        head += f"，终选 {validation['seed_count']} 种子复核"
    steps = []
    if current is not None:
        steps.append("当前阵 " + _fmt(current))
    steps.append("搜索前最优 " + _fmt(before))
    first = meta.get("first_search") if isinstance(meta.get("first_search"), Mapping) else None
    if first is not None and first != picked:
        steps.append("首轮最优 " + _fmt(first))
    steps.append("最终 " + _fmt(picked))
    note = f"{head}；{' → '.join(steps)}；{action}"
    stack_details = picked.get("stack_details") if isinstance(picked, Mapping) else None
    if show_stack and isinstance(stack_details, list) and stack_details:
        note += "；站位叠层：" + "、".join(str(item) for item in stack_details[:3])
    assumptions = picked.get("assumptions") if isinstance(picked, Mapping) else None
    if isinstance(assumptions, list) and assumptions:
        note += "；假设：" + "；".join(str(item) for item in assumptions[:2])
    return note
