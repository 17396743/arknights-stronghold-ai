"""构造与模型无关的只读局面。不转发账号、原始报文、设备路径或私有词表序号。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from .strategy_skills import SKILLS


@lru_cache(maxsize=8)
def _identities(root: Path, digest_key: tuple):
    lookup, names = {}, {}
    for group, filename in (("operator", "chess"), ("equipment", "items")):
        table = json.loads((root / (filename + ".json")).read_bytes())
        for row in table.values():
            name = row["name"]
            key = (group, name, bool(row.get("isGolden")))
            if key in lookup:
                # 多个甄选槽位共用一个名字，缺少本局编号时不猜测。
                lookup[key] = {}
                continue
            lookup[key] = {k: row.get(k) for k in ("chessId", "charId", "trapId", "id", "tier", "baseId")}
    for row in json.loads((root / "bands.json").read_bytes()).values():
        names[row["bandId"]] = row["name"]
    bonds = {}
    for bond in json.loads((root / "bonds.json").read_bytes()).values():
        bonds[bond["name"]] = bonds[bond["bondId"]] = (bond["bondId"], bond["name"])
    return lookup, names, bonds


def _get(v, key):
    return v.get(key) if isinstance(v, dict) else getattr(v, key, None)


def _fields(row: dict, names: tuple[str, ...]):
    return {k: row.get(k) for k in names}


def _table(root: Path | None):
    if root is None:
        return {}, {}, {}
    root = Path(root)
    files = [root / (f + ".json") for f in ("chess", "items", "bands", "bonds")]
    if not all(f.is_file() for f in files):
        return {}, {}, {}
    return _identities(root, tuple((f.stat().st_size, f.stat().st_mtime_ns) for f in files))


@dataclass(frozen=True)
class GameSnapshot:
    """每次决策冻结一份局面，发送给不同引擎时始终返回独立副本。"""
    _data: bytes

    @property
    def state_seq(self) -> int:
        return self.to_dict()["state_seq"]

    @property
    def phase(self) -> str:
        return self.to_dict()["phase"]

    @property
    def timeout_ms(self) -> int:
        return self.to_dict()["timeout_ms"]

    def to_dict(self) -> dict:
        return json.loads(self._data)

    @classmethod
    def freeze(cls, doc: dict) -> GameSnapshot:
        if (type(doc.get("state_seq")) is not int or not 0 < doc["state_seq"] < 2 ** 53
                or type(doc.get("timeout_ms")) is not int or not 1 <= doc["timeout_ms"] <= 30_000
                or doc.get("phase") not in ("prep", "placement", "promo", "reward")
                or doc.get("mode") not in ("solo", "coop")):
            raise ValueError("局面缺少有效的序号、超时、阶段或模式")
        raw = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        if len(raw) > 240 * 1024:
            raise ValueError("局面超过协议大小限制")
        return cls(raw)

    @classmethod
    def from_native(cls, q: dict, state_seq: int, *, data_dir: Path | None = None, seat=None, screen=None,
                    mode: str | None = None, timeout_ms: int = 1500, phase: str | None = None,
                    game_version: str = "v3_1_1", reward_indices=None, env=None) -> GameSnapshot:
        table, names, bonds = _table(data_dir)
        if mode is None:
            coop = getattr(getattr(seat, "layout_control", None), "is_coop", False)
            mode = "coop" if q.get("is_coop", coop) else "solo"
        if phase is None:
            phase = {"layout": "placement", "card": "reward"}.get(q.get("op"), "promo" if q.get("promo") else "prep")

        def entity(row, group, display=None):
            name = row.get("name")
            elite = row.get("elite")
            ref = table.get((group, name, bool(elite))) or table.get((group, name, False), {})
            return dict(id=ref.get("charId" if group == "operator" else "trapId") or row.get("official_id"),
                        name=name, display_name=display or name, elite=elite, tier=ref.get("tier"),
                        chess_id=ref.get("chessId") or ref.get("id"), base_id=ref.get("baseId"))

        def unit(u, board):
            p = getattr(seat, "pieces", {}).get(u["uid"], {})
            row = entity(u, "operator", p.get("name"))
            row.update(uid=u["uid"], stack=u.get("stack"),
                       items=[entity(it if isinstance(it, dict) else {"name": it}, "equipment")
                              for it in u.get("items", [])])
            if board:
                row.update(col=u["cell"][0], row=u["cell"][1], dir=u.get("dir"))
            else:
                row["slot"] = u["slot"]
            return row

        slots = getattr(seat, "slots", {})
        columns = list(getattr(seat, "shop_columns", ()) or ())
        if not columns:
            width = q.get("width")
            if width is None:
                # 只有观测明确给出等级时才可沿用游戏的标准商店宽度。出售不改变容量。
                width = max((r["idx"] for r in q.get("shop", [])), default=-1) + 1
                level = q.get("level")
                if type(level) is int and 1 <= level <= 6:
                    width = max(width, 4 if level == 1 else 5 if level < 4 else 6)
            columns = [slots.get(i, i) for i in range(width)]
        if phase == "promo":
            columns = [slots.get(i, i) for i in range(len(q.get("shop", [])))]
        if (len(columns) > 6 or len(columns) != len(set(columns)) or
                any(type(x) is not int or x not in range(6) for x in columns)):
            raise ValueError("商店槽位不完整或重复")
        shop = []
        for row in q.get("shop", []):
            idx = row["idx"]
            if type(idx) is not int or not 0 <= idx < len(columns) or columns[idx] != slots.get(idx, columns[idx]):
                raise ValueError("商店槽位无法与画面核对")
            slot = columns[idx]
            rd = (getattr(screen, "shop_cards", {}) or {}).get(slot)
            kind = "equipment" if row["kind"] == "equipment" else "operator"
            shop.append(dict(entity(row, kind, _get(rd, "name")), slot=slot, kind=kind,
                             base_cost=row.get("price"), cost=_get(rd, "price"), bought=False))
        choices = []
        for i, card in enumerate(q.get("cards", [])):
            c = {k: card[k] for k in ("id", "kind", "name", "tier", "desc", "isGolden", "coin",
                                         "enemyKey", "payout", "effectId", "tacticKind", "trapId")
                 if k in card}
            c["index"] = i if reward_indices is None else reward_indices[i]
            choices.append(c)
        band = q.get("band")
        spec = SKILLS.get(band)
        skill = getattr(screen, "strategy_skill_state", None) or {}
        active = None
        if band == "band_random":
            spec = SKILLS.get(_get(skill, "strategy_id"))
        if spec:
            if _get(skill, "strategy_id") != spec.strategy_id:
                skill = {}
            ready = _get(skill, "ready") if skill else (q.get("strategy_skill_ready") if band == "band_gain" else None)
            active = dict(ready=ready, command_id=_get(skill, "command_id"), cost=_get(skill, "cost"),
                          left=_get(skill, "left"), limit=_get(skill, "limit"), interaction=spec.interaction,
                          gesture=spec.tag, target=spec.target_label)
        blocked = getattr(seat, "unknown_board", ()) or ()
        unknown = [{"area": "board", "col": c, "row": r} for c, r in sorted(blocked)]
        for key, area in (("unknown_bench", "bench"), ("unknown_bag", "equip_bag")):
            unknown.extend({"area": area, "slot": i} for i in q.get(key, ()))
        for i in sorted(getattr(screen, "uncertain_shop_slots", ()) or ()):
            unknown.append({"area": "shop", "slot": i})
        def bond_id(key):
            if key in bonds:
                return bonds[key][0]
            if isinstance(key, str) and key.isascii() and key.isalnum():
                return key
            unknown.append({"area": "bond", "name": key})
            return None

        layers = None if q.get("layers") is None else {
            bid: n for key, n in q["layers"].items() if (bid := bond_id(key))}
        bans = None if q.get("bans") is None else [bid for k in q["bans"] if (bid := bond_id(k))]
        known_bonds = {k: bonds[k][1] for k in sorted(set(layers or ()) | set(bans or ())) if k in bonds}
        counts = stages = None
        if env is not None and not blocked and callable(getattr(env, "_covenant_counts", None)):
            live = env._covenant_counts()
            counts = {bid: n for k, n in live.items() if (bid := bond_id(k))}
            stages = {bid: n for k, n in env._active_covenants(live) if (bid := bond_id(k))}
        wave = getattr(screen, "wave_enemies", None)
        enemies = [_fields(row, ("id", "count", "elite", "boss", "gate", "fly", "t"))
                   for row in wave if isinstance(row, dict)] if isinstance(wave, (list, tuple)) else None
        doc = _fields(q, ("round", "level", "money", "hp", "exp", "exp_to_next", "seed",
                          "tiles", "links", "unknown_bench", "unknown_bag", "diy_pool"))
        doc.update(state_seq=state_seq, timeout_ms=timeout_ms, game_version=game_version, phase=phase, mode=mode,
                   map_id=q.get("map"), boss_id=q.get("boss"), deploy_cap=q.get("cap"),
                   upgrade_cost=q.get("upgrade") if q.get("upgrade") != 999 else None,
                   free_refreshes=q.get("free"), shop_locked=q.get("frozen"),
                   strategy=dict(id=band, name=names.get(band), skill=active),
                   board=[unit(u, True) for u in q.get("board", [])],
                   bench=[unit(u, False) for u in q.get("bench", [])],
                   equip_bag=[dict(entity(u, "equipment"), uid=u["uid"], slot=u["slot"]) for u in q.get("bag", [])],
                   bonds=layers, bond_names=known_bonds, banned_bonds=bans, shop_slots=columns,
                   bond_counts=counts, bond_stages=stages, enemies=enemies,
                   allow_link=False if q.get("no_link") else None,
                   shop=[] if phase == "promo" else shop, promo_choices=shop if phase == "promo" else [],
                   reward_choices=choices, unknown_regions=unknown, incoming_uid=q.get("field_uid"),
                   history=_fields(q, ("refreshes", "buys", "sells", "steps", "froze", "fielded", "benched", "linked")),
                   layout=_fields(q, ("include_current", "match_identical", "incremental_field",
                                      "move_penalty", "cycle_penalty", "turn_penalty")))
        return cls.freeze(doc)
