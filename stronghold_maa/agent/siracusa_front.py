# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python port of Siracusa-AI front-tile & facing adjustment (engine/src/front.rs).

Optimizes Suzuran (铃兰) and any operator with a SERVER_PREP_START front-trigger
trait (`garrison_77_a` / `garrison_77_b`) so that operators with SERVER_GAIN
traits stand in front of her without sacrificing higher-value positional traits.

Uses workbench `(col, row)` coordinates where `row` increases downward:
  - right: (col + 1, row)
  - left:  (col - 1, row)
  - up:    (col, row - 1)
  - down:  (col, row + 1)

Sorting by `(row, col)` ascending matches upstream Rust `(-eng_r, eng_c)`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

FRONT_LAST = 14
FRONT_STEPS = 4
FRONT_SHARE = 0.5
LAYER_CAP = 999.0

DIRS: tuple[str, ...] = ("right", "up", "down", "left")
_OPPOSITE: dict[str, str] = {
    "right": "left",
    "left": "right",
    "up": "down",
    "down": "up",
}
_DVEC: dict[str, tuple[int, int]] = {
    "right": (1, 0),
    "left": (-1, 0),
    "up": (0, -1),
    "down": (0, 1),
}
_GIFT_EFFECT_KEYS = frozenset({
    "SERVER_POOL_EQUIP",
    "SERVER_POOL_CHAR",
    "SERVER_GAIN_RANDOM_EQUIP",
    "SERVER_GAIN_SPECIAL_REFRESH_BOND_CHAR",
})


def _bnum(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return num


def _sf_ids(val: Any) -> list[str]:
    if val is None:
        return []
    raw = val if isinstance(val, str) else str(val)
    return [part.strip() for part in raw.split(",") if part.strip()]


def _require_active(desc: str) -> bool:
    if "无需激活" in desc:
        return False
    return ("已激活" in desc) or ("激活且" in desc)


def _upgrade_give(bb: Mapping[str, Any], fired: float) -> float:
    fired_n = math.floor(max(0.0, fired))
    base = _bnum(bb.get("count"), 0.0)
    delta = _bnum(bb.get("delta_count"), 0.0)
    has_max = "max_count" in bb and bb.get("max_count") is not None
    cap = base + (_bnum(bb.get("max_count"), 0.0) if has_max else math.inf)
    interval = max(1.0, math.floor(_bnum(bb.get("n"), 1.0)))
    return max(0.0, min(base + math.floor(fired_n / interval) * delta, cap))


def _normalize_dict(raw: Any, id_keys: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    if isinstance(raw, dict):
        out: dict[str, dict[str, Any]] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                out[str(k)] = v
        return out
    if isinstance(raw, list):
        out = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            key = None
            for ik in id_keys:
                if item.get(ik):
                    key = str(item[ik])
                    break
            if key:
                out[key] = item
        return out
    return {}


class SiracusaFrontTables:
    """Lookup tables built from `chess.json`, `garrisons.json`, `bonds.json`, `items.json`."""

    def __init__(
        self,
        *,
        chess: dict[str, dict[str, Any]],
        garrisons: dict[str, dict[str, Any]],
        bonds: dict[str, dict[str, Any]],
        items: dict[str, dict[str, Any]],
    ) -> None:
        self.chess = chess
        self.garrisons = garrisons
        self.bonds = bonds
        self.items = items

        self._by_name_golden: dict[tuple[str, bool], str] = {}
        self._by_name_base: dict[str, str] = {}
        for cid, rec in self.chess.items():
            if rec.get("isDiy"):
                continue
            name = str(rec.get("name") or "").strip()
            if not name:
                continue
            is_g = bool(rec.get("isGolden"))
            key = (name, is_g)
            prev = self._by_name_golden.get(key)
            if prev is None or (rec.get("visible") and not self.chess[prev].get("visible")):
                self._by_name_golden[key] = cid
            if not is_g:
                prev_b = self._by_name_base.get(name)
                if prev_b is None or (rec.get("visible") and not self.chess[prev_b].get("visible")):
                    self._by_name_base[name] = cid

        self._bond_to_id: dict[str, str] = {}
        self._bond_min_cnt: dict[str, int] = {}
        self._no_layers_bonds: set[str] = set()
        self._deck_bonds: set[str] = set()
        for bid, rec in self.bonds.items():
            self._bond_to_id[bid] = bid
            bname = str(rec.get("name") or "").strip()
            if bname:
                self._bond_to_id[bname] = bid
            ths: list[int] = []
            for t in rec.get("thresholds") or ():
                if isinstance(t, dict):
                    cnt = int(_bnum(t.get("count"), 0.0))
                else:
                    cnt = int(_bnum(t, 0.0))
                if cnt > 0:
                    ths.append(cnt)
            if not ths:
                raw_th = rec.get("threshold")
                if raw_th is None:
                    raw_th = rec.get("activeCount")
                cnt = int(_bnum(raw_th, 0.0))
                if cnt > 0:
                    ths.append(cnt)
            if ths:
                self._bond_min_cnt[bid] = min(ths)
            if rec.get("noLayers") is True or (
                "layerCap" in rec and rec.get("layerCap") is not None and _bnum(rec.get("layerCap"), 1.0) == 0.0
            ):
                self._no_layers_bonds.add(bid)
            if str(rec.get("activeType") or "").upper() == "ALL" or bid in (
                "investShip",
                "visiShip",
                "miraShip",
            ):
                self._deck_bonds.add(bid)

    @classmethod
    def from_tables(
        cls,
        *,
        chess: Any,
        garrisons: Any,
        bonds: Any,
        items: Any,
    ) -> SiracusaFrontTables:
        return cls(
            chess=_normalize_dict(chess, ("chessId", "id")),
            garrisons=_normalize_dict(garrisons, ("garrisonId", "id")),
            bonds=_normalize_dict(bonds, ("bondId", "id")),
            items=_normalize_dict(items, ("itemId", "id")),
        )

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> SiracusaFrontTables | None:
        base = Path(data_dir)
        files = ("chess.json", "garrisons.json", "bonds.json", "items.json")
        if not all((base / name).is_file() for name in files):
            return None
        try:
            loaded = {
                name: json.loads((base / name).read_bytes())
                for name in files
            }
        except (OSError, ValueError):
            return None
        return cls.from_tables(
            chess=loaded["chess.json"],
            garrisons=loaded["garrisons.json"],
            bonds=loaded["bonds.json"],
            items=loaded["items.json"],
        )

    def normalize_bond_id(self, raw: str) -> str:
        clean = str(raw or "").strip()
        return self._bond_to_id.get(clean, clean)

    def resolve_chess_id(self, name: str, elite: bool) -> str | None:
        clean = str(name or "").strip()
        if not clean:
            return None
        cid = self._by_name_golden.get((clean, bool(elite)))
        if cid is not None:
            return cid
        base = self._by_name_base.get(clean)
        if base is not None:
            if elite:
                gid = self.chess[base].get("goldenId")
                if gid and str(gid) in self.chess:
                    return str(gid)
            return base
        return None

    def garrisons_of(self, cid: str) -> list[dict[str, Any]]:
        rec = self.chess.get(cid)
        if not rec:
            return []
        out: list[dict[str, Any]] = []
        for gid in rec.get("garrisonIds") or ():
            g = self.garrisons.get(str(gid))
            if isinstance(g, dict):
                out.append(g)
        return out

    def has_event(self, cid: str, event_type: str) -> bool:
        return any(g.get("eventType") == event_type for g in self.garrisons_of(cid))

    def reach(self, cid: str) -> int:
        best = 0
        for g in self.garrisons_of(cid):
            if g.get("eventType") != "SERVER_PREP_START":
                continue
            bbs = g.get("bbStr")
            if not isinstance(bbs, Mapping):
                bbs = {}
            ev = str(bbs.get("event") or "")
            if ev not in ("", "SERVER_GAIN"):
                continue
            ek = str(g.get("effectKey") or "")
            if ek == "SERVER_TRIGGER_ANOTHER" and str(bbs.get("scope") or "") == "front":
                best = max(best, 1)
            elif ek == "SERVER_TRIGGER_FRONT_COUNT":
                bb = g.get("bb") if isinstance(g.get("bb"), Mapping) else {}
                best = max(best, min(8, int(_bnum(bb.get("count"), 1.0))))
        return best

    def base_chess_id(self, cid: str) -> str:
        rec = self.chess.get(cid)
        if not rec:
            return cid
        return str(rec.get("baseId") or cid)

    def piece_bonds(self, cid: str) -> list[str]:
        rec = self.chess.get(cid)
        if not rec:
            return []
        return [str(b) for b in (rec.get("bonds") or ()) if b]

    def item_tier(self, item_id: str) -> float:
        rec = self.items.get(item_id)
        if not isinstance(rec, Mapping):
            return 0.0
        return _bnum(rec.get("tier"), 1.0)


def _ahead(cell: tuple[int, int], direction: str, n: int) -> tuple[int, int]:
    dc, dr = _DVEC[direction]
    return (cell[0] + dc * n, cell[1] + dr * n)


def _far(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _active_bonds(
    tables: SiracusaFrontTables,
    uid_to_cid: Mapping[int, str],
    plan_uids: Iterable[int],
    bans: Iterable[str] = (),
    bench_pieces: Iterable[Mapping[str, Any]] = (),
) -> set[str]:
    banned = {tables.normalize_bond_id(b) for b in bans if str(b or "").strip()}
    counts: dict[str, set[str]] = {}
    for uid in plan_uids:
        cid = uid_to_cid.get(uid)
        if not cid:
            continue
        base_id = tables.base_chess_id(cid)
        for bid in tables.piece_bonds(cid):
            if bid in banned:
                continue
            counts.setdefault(bid, set()).add(base_id)
    for piece in bench_pieces:
        if not isinstance(piece, Mapping):
            continue
        name = str(piece.get("canonical_name") or piece.get("name") or "").strip()
        cid = tables.resolve_chess_id(name, bool(piece.get("elite")))
        if not cid:
            continue
        base_id = tables.base_chess_id(cid)
        for bid in tables.piece_bonds(cid):
            if bid in tables._deck_bonds and bid not in banned:
                counts.setdefault(bid, set()).add(base_id)
    active: set[str] = set()
    for bid, bases in counts.items():
        need = tables._bond_min_cnt.get(bid)
        if need is not None and len(bases) >= need:
            active.add(bid)
    return active


def _invest_repeat(
    tables: SiracusaFrontTables,
    active_bonds: set[str],
    layers: Mapping[str, float],
) -> int:
    if "investShip" not in active_bonds:
        return 1
    bond = tables.bonds.get("investShip")
    if not isinstance(bond, Mapping):
        return 2
    bb = bond.get("bb") if isinstance(bond.get("bb"), Mapping) else {}
    raw_count = _bnum(bb.get("count"), 0.0)
    base = int(raw_count) if raw_count > 1.0 else 2
    hi: float | None = None
    milestones = bond.get("layerMilestones")
    if isinstance(milestones, list):
        for ms in milestones:
            if isinstance(ms, Mapping):
                lv = _bnum(ms.get("layer"), 0.0)
                if lv > 0.0:
                    hi = lv
                    break
    if hi is None:
        raw_layer = _bnum(bb.get("layer"), 0.0)
        hi = raw_layer if raw_layer > 0.0 else 100.0
    return base + 1 if float(layers.get("investShip", 0.0)) >= hi else base


def _fire(
    tables: SiracusaFrontTables,
    cid: str,
    active_bonds: set[str],
    layers: Mapping[str, float],
    level: int,
    repeat: int,
    next_layers: dict[str, float],
    state: dict[str, float],
    had: dict[str, float],
) -> None:
    def add_layers(bond_ids: Iterable[str], value: float, req_active: bool) -> None:
        step = math.floor(value)
        if step <= 0.0:
            return
        for bid in bond_ids:
            if bid not in tables.bonds:
                continue
            if bid in tables._no_layers_bonds:
                continue
            if req_active and bid not in active_bonds:
                continue
            cur = float(layers.get(bid, 0.0)) + float(next_layers.get(bid, 0.0))
            room = max(0.0, LAYER_CAP - cur)
            gain = min(step, room)
            if gain > 0.0:
                next_layers[bid] = next_layers.get(bid, 0.0) + gain

    for g in tables.garrisons_of(cid):
        if g.get("eventType") != "SERVER_GAIN":
            continue
        bb = g.get("bb") if isinstance(g.get("bb"), Mapping) else {}
        bbs = g.get("bbStr") if isinstance(g.get("bbStr"), Mapping) else {}
        desc = str(g.get("desc") or g.get("descRaw") or "")
        req_active = _require_active(desc)
        key = str(g.get("effectKey") or "")
        named = [tables.normalize_bond_id(b) for b in _sf_ids(bbs.get("bond"))]

        for _ in range(repeat):
            if key == "SERVER_ADD_BOND":
                add_layers(named, _bnum(bb.get("count"), 0.0), req_active)
            elif key == "SERVER_ADD_BOND_CHESS_ALL":
                add_layers(tables.piece_bonds(cid), _bnum(bb.get("count"), 0.0), req_active)
            elif key == "SERVER_ADD_BOND_METHOD" and bbs.get("add_method") == "shoplv":
                v = float(level) * _bnum(bb.get("multi"), 1.0)
                if "max" in bb and bb.get("max") is not None:
                    v = min(v, _bnum(bb.get("max"), 0.0))
                add_layers(named, v, req_active)
            elif key in ("SERVER_ADD_BOND_UPGRADE_LAYER", "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT"):
                base_id = tables.base_chess_id(cid)
                ckey = f"garrison:upgrade:{base_id}:{key}"
                fired = had.get(ckey, 0.0)
                give = _upgrade_give(bb, fired)
                had[ckey] = fired + 1.0
                if key == "SERVER_ADD_BOND_UPGRADE_LAYER":
                    add_layers(named, give, req_active)
                else:
                    state["refresh"] += math.trunc(give)
            elif key == "SERVER_GAIN_FREE_REFRESH_COUNT":
                state["refresh"] += math.trunc(_bnum(bb.get("count"), 1.0))
            elif key == "SERVER_GAIN_EQUIP":
                cnt = min(10.0, _bnum(bb.get("count"), 1.0))
                item_id = str(bbs.get("chess") or "")
                state["gifts"] += cnt * tables.item_tier(item_id)
            elif key in _GIFT_EFFECT_KEYS:
                state["gifts"] += 2.0 * _bnum(bb.get("count"), 1.0)


def next_prep(
    tables: SiracusaFrontTables,
    plan: Sequence[tuple[int, tuple[int, int], str]],
    uid_to_cid: Mapping[int, str],
    active_bonds: set[str],
    layers: Mapping[str, float],
    level: int,
) -> tuple[float, dict[str, float]]:
    """Compute what `plan` yields through Suzuran at the start of the next prep."""
    src: list[tuple[tuple[int, int], str, int, int]] = []
    for uid, cell, direction in plan:
        cid = uid_to_cid.get(uid)
        if not cid:
            continue
        r = tables.reach(cid)
        if r > 0:
            src.append((cell, direction, uid, r))
    src.sort(key=lambda x: (x[0][1], x[0][0]))

    by_cell: dict[tuple[int, int], int] = {cell: uid for uid, cell, _ in plan}
    repeat = _invest_repeat(tables, active_bonds, layers)
    next_layers: dict[str, float] = {}
    state = {"refresh": 0.0, "gifts": 0.0}
    had: dict[str, float] = {}

    for cell, direction, uid, reach in src:
        for step_k in range(1, reach + 1):
            t_uid = by_cell.get(_ahead(cell, direction, step_k))
            if t_uid is None or t_uid == uid:
                continue
            t_cid = uid_to_cid.get(t_uid)
            if not t_cid or not tables.has_event(t_cid, "SERVER_GAIN"):
                continue
            _fire(tables, t_cid, active_bonds, layers, level, repeat, next_layers, state, had)

    worth = (
        sum(v if bid in active_bonds else v * 0.5 for bid, v in next_layers.items())
        + 4.0 * state["refresh"]
        + state["gifts"]
    )
    sr = next_layers.get("siracusaShip", 0.0)
    sw = next_layers.get("swiftShip", 0.0)
    pr = next_layers.get("preciShip", 0.0)
    total_layers = sum(next_layers.values())
    summary = {
        "siracusa": round(sr, 4),
        "swift": round(sw, 4),
        "preci": round(pr, 4),
        "other": round(total_layers - sr - sw - pr, 4),
        "refresh": round(state["refresh"], 4),
        "gifts": round(state["gifts"], 4),
    }
    return worth, summary


def prep_positional(
    tables: SiracusaFrontTables,
    plan: Sequence[tuple[int, tuple[int, int], str]],
    uid_to_cid: Mapping[int, str],
    active_bonds: set[str],
) -> float:
    """Port of `teach::positional(g, plan, triggers=false)` so Suzuran is not double-counted."""
    at: list[tuple[tuple[int, int], int, str]] = []
    at_idx: dict[tuple[int, int], int] = {}
    for uid, cell, direction in plan:
        if uid not in uid_to_cid:
            continue
        if cell in at_idx:
            at[at_idx[cell]] = (cell, uid, direction)
        else:
            at_idx[cell] = len(at)
            at.append((cell, uid, direction))

    def bonds_of(uid: int) -> float:
        cid = uid_to_cid[uid]
        return float(sum(1 for b in tables.piece_bonds(cid) if b in active_bonds))

    def front_entry(cell: tuple[int, int], direction: str, n: int) -> tuple[tuple[int, int], int, str] | None:
        idx = at_idx.get(_ahead(cell, direction, n))
        return at[idx] if idx is not None else None

    def add_bond_val(g: Mapping[str, Any]) -> float:
        bbs = g.get("bbStr") if isinstance(g.get("bbStr"), Mapping) else {}
        bb = g.get("bb") if isinstance(g.get("bb"), Mapping) else {}
        cnt = _bnum(bb.get("count"), 0.0)
        matched = sum(1 for b in _sf_ids(bbs.get("bond")) if tables.normalize_bond_id(b) in active_bonds)
        return float(matched) * cnt

    def position_val(entry: tuple[tuple[int, int], int, str], g: Mapping[str, Any], amount: float) -> float:
        cell, uid, direction = entry
        total_p = bonds_of(uid) * amount
        bbs = g.get("bbStr") if isinstance(g.get("bbStr"), Mapping) else {}
        dirn = -1 if bbs.get("dir") == "behind" else 1
        other = front_entry(cell, direction, dirn)
        if other is not None and other[1] != uid:
            total_p += bonds_of(other[1]) * amount
        return total_p

    total = 0.0
    for entry in at:
        cell, uid, direction = entry
        cid = uid_to_cid[uid]
        for g in tables.garrisons_of(cid):
            key = str(g.get("effectKey") or "")
            bb = g.get("bb") if isinstance(g.get("bb"), Mapping) else {}
            if key == "SERVER_ADD_BOND_POSITION":
                total += position_val(entry, g, _bnum(bb.get("count"), 0.0))
            elif key == "SERVER_ADD_BOND_POSITION_COUNT_SELL_PRICE":
                rec = tables.chess.get(cid) or {}
                sp = _bnum(rec.get("sellPrice"), 0.0)
                if sp == 0.0:
                    sp = 1.0
                multi = _bnum(bb.get("multi"), 0.0)
                if multi == 0.0:
                    multi = 1.0
                total += position_val(entry, g, sp * multi)
            elif key in ("SERVER_FRONT_SAME_EFFECT_PREP_FIN", "SERVER_FRONT_SAME_EFFECT_PREP_START"):
                ev = "SERVER_PREP_FIN" if key.endswith("FIN") else "SERVER_PREP_START"
                other = front_entry(cell, direction, 1)
                if other is None:
                    continue
                o_cid = uid_to_cid[other[1]]
                for h in tables.garrisons_of(o_cid):
                    if h.get("eventType") != ev:
                        continue
                    hk = str(h.get("effectKey") or "")
                    hbb = h.get("bb") if isinstance(h.get("bb"), Mapping) else {}
                    if hk == "SERVER_ADD_BOND":
                        total += add_bond_val(h)
                    elif hk == "SERVER_ADD_BOND_POSITION":
                        total += position_val(entry, h, _bnum(hbb.get("count"), 0.0))
    return total


def _swapped(
    plan: list[tuple[int, tuple[int, int], str]],
    i: int,
    to_cell: tuple[int, int],
) -> list[tuple[int, tuple[int, int], str]]:
    out = list(plan)
    src_cell = plan[i][1]
    for j, (u, c, d) in enumerate(plan):
        if c == to_cell:
            out[j] = (u, src_cell, d)
            break
    out[i] = (plan[i][0], to_cell, plan[i][2])
    return out


def _tries(
    cur: list[tuple[int, tuple[int, int], str]],
    i: int,
    step: int,
    uid_to_cid: Mapping[int, str],
    tables: SiracusaFrontTables,
    allowed_cells: set[tuple[int, int]],
) -> list[tuple[int, list[tuple[int, tuple[int, int], str]]]]:
    uid, at, direction = cur[i]
    cid = uid_to_cid.get(uid)
    n = tables.reach(cid) if cid else 0
    if n <= 0:
        return []
    turns: list[tuple[str, int]] = [
        (d, 2 if d == _OPPOSITE[direction] else 1)
        for d in DIRS
        if d != direction
    ]
    out: list[tuple[int, list[tuple[int, tuple[int, int], str]]]] = []
    if step == 1:
        for d, cost in turns:
            cand = list(cur)
            cand[i] = (uid, at, d)
            out.append((cost, cand))
        return out
    targets = [
        j for j, (t_uid, _, _) in enumerate(cur)
        if j != i and t_uid in uid_to_cid and tables.has_event(uid_to_cid[t_uid], "SERVER_GAIN")
    ]
    turn_opts = turns if step == 4 else [(direction, 0)]
    for d, turn_cost in turn_opts:
        base = list(cur)
        base[i] = (uid, at, d)
        for j in targets:
            t_cell = cur[j][1]
            for k in range(1, n + 1):
                if step != 3:
                    to = _ahead(at, d, k)
                    if to in allowed_cells and t_cell != to:
                        out.append((turn_cost + _far(t_cell, to), _swapped(base, j, to)))
                if step != 2:
                    to = _ahead(t_cell, d, -k)
                    if to in allowed_cells and at != to:
                        out.append((turn_cost + _far(at, to), _swapped(base, i, to)))
    return out


def _legal_plan(
    plan: Sequence[tuple[int, tuple[int, int], str]],
    allowed_cells: set[tuple[int, int]],
    cell_legal: Callable[[int, tuple[int, int]], bool],
    expected_len: int,
) -> bool:
    if len(plan) != expected_len:
        return False
    used: set[tuple[int, int]] = set()
    for uid, cell, _ in plan:
        if cell not in allowed_cells or cell in used:
            return False
        used.add(cell)
        if not cell_legal(uid, cell):
            return False
    return True


def adjust_siracusa_front(
    tables: SiracusaFrontTables,
    seat_state: Mapping[str, Any],
    plan_rows: Sequence[Mapping[str, Any]],
    allowed_cells: Iterable[tuple[int, int]],
    cell_legal: Callable[[int, tuple[int, int]], bool],
    *,
    front_last: int = FRONT_LAST,
    front_steps: int = FRONT_STEPS,
    front_share: float = FRONT_SHARE,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Adjust `plan_rows` to align operators with SERVER_GAIN traits in front of Suzuran.

    Returns `(adjusted_plan_rows, front_info)`. When no operator on the board has a
    SERVER_PREP_START front-trigger trait (e.g. Suzuran is absent), returns a copy
    of `plan_rows` and `None`.
    """
    board_by_uid: dict[int, Mapping[str, Any]] = {}
    for p in seat_state.get("board") or ():
        if isinstance(p, Mapping) and "uid" in p:
            board_by_uid[int(p["uid"])] = p

    uid_to_cid: dict[int, str] = {}
    start: list[tuple[int, tuple[int, int], str]] = []
    for row in plan_rows:
        uid = int(row["uid"])
        cell = (int(row["cell"][0]), int(row["cell"][1]))
        direction = str(row["dir"]).lower()
        start.append((uid, cell, direction))
        piece = board_by_uid.get(uid)
        if piece is None:
            continue
        name = str(piece.get("canonical_name") or piece.get("name") or "").strip()
        cid = tables.resolve_chess_id(name, bool(piece.get("elite")))
        if cid is not None:
            uid_to_cid[uid] = cid

    rows: list[tuple[int, tuple[int, int]]] = [
        (i, cell)
        for i, (uid, cell, _) in enumerate(start)
        if uid in uid_to_cid and tables.reach(uid_to_cid[uid]) > 0
    ]
    if not rows:
        return [
            {"uid": u, "cell": [c[0], c[1]], "dir": d}
            for u, c, d in start
        ], None

    rows.sort(key=lambda x: (x[1][1], x[1][0]))

    allowed = {(int(c[0]), int(c[1])) for c in allowed_cells}
    active = _active_bonds(
        tables,
        uid_to_cid,
        (u for u, _, _ in start),
        seat_state.get("bans") or (),
        bench_pieces=seat_state.get("bench") or (),
    )
    layers = {
        tables.normalize_bond_id(str(k)): _bnum(v, 0.0)
        for k, v in (seat_state.get("layers") or {}).items()
        if _bnum(v, 0.0) > 0.0
    }
    level = int(_bnum(seat_state.get("level"), 1.0))
    rnd = int(_bnum(seat_state.get("round"), 0.0))

    first_worth, _ = next_prep(tables, start, uid_to_cid, active, layers, level)
    first_own = prep_positional(tables, start, uid_to_cid, active)
    cur = list(start)
    steps: list[int] = []
    best = first_worth
    illegal = 0

    if 1 <= rnd <= front_last:
        for i, _ in rows:
            w0, _ = next_prep(tables, cur, uid_to_cid, active, layers, level)
            p0 = prep_positional(tables, cur, uid_to_cid, active)
            found: list[tuple[float, int, list[tuple[int, tuple[int, int], str]]] | None] = []
            for step in range(1, front_steps + 1):
                cands: list[tuple[float, int, list[tuple[int, tuple[int, int], str]]]] = []
                for cost, cand in _tries(cur, i, step, uid_to_cid, tables, allowed):
                    w, _ = next_prep(tables, cand, uid_to_cid, active, layers, level)
                    if w <= w0:
                        continue
                    total = w + prep_positional(tables, cand, uid_to_cid, active) - p0
                    if total > w0:
                        cands.append((total, cost, cand))
                cands.sort(key=lambda t: (-t[0], t[1]))
                ok = None
                for item in cands:
                    if _legal_plan(item[2], allowed, cell_legal, len(start)):
                        ok = item
                        break
                    illegal += 1
                found.append(ok)
            top = w0
            for item in found:
                if item is not None and item[0] > top:
                    top = item[0]
            if top > best:
                best = top
            if w0 >= front_share * top:
                steps.append(0)
                continue
            picked_idx = next(
                idx for idx, item in enumerate(found)
                if item is not None and item[0] >= front_share * top
            )
            cur = found[picked_idx][2]
            steps.append(picked_idx + 1)

    moved = cur != start
    now_worth, now_summary = next_prep(tables, cur, uid_to_cid, active, layers, level)
    now_own = prep_positional(tables, cur, uid_to_cid, active)
    info: dict[str, Any] = {
        "moved": moved,
        "steps": steps,
        "worth": [round(first_worth, 4), round(now_worth, 4), round(best, 4)],
        "own": [round(first_own, 4), round(now_own, 4)],
        "next": now_summary,
    }
    if illegal > 0:
        info["illegal"] = illegal

    out_plan = [
        {"uid": u, "cell": [c[0], c[1]], "dir": d}
        for u, c, d in cur
    ]
    return out_plan, info
