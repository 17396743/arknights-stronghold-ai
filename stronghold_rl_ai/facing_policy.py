"""Four-way learned facing after tile placement. Pure NumPy, no combat search at runtime."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import AbstractSet, Sequence

import numpy as np

from combat_sim import (
    FACINGS, MapData, PlacedUnit, behind_cell_of, compute_attack_cells, front_cell_of,
)

Cell = tuple[int, int]
SCHEMA = "stronghold.facing.v1"
HIDDEN = (96, 48)
# The order is part of the file format and the labels used in training.
if FACINGS != ("right", "left", "down", "up"):
    raise RuntimeError("Incompatible four-way facing order")


def refacing(p: PlacedUnit, direction: str) -> PlacedUnit:
    """Keep the exact unit, equipment, tile and terrain. Rebuild both combat footprints."""
    if direction not in FACINGS:
        raise ValueError(f"Invalid facing {direction!r}")
    basic = compute_attack_cells(p.col, p.row, p.unit.range_offsets, direction)
    skill_offsets = p.unit.skill_range_offsets
    skill = compute_attack_cells(p.col, p.row, skill_offsets, direction) if skill_offsets else basic
    return replace(p, facing=direction, attack_cells=basic, skill_attack_cells=skill)


def _context(m: MapData, placed: Sequence[PlacedUnit]):
    occupants = {(p.col, p.row): p.unit for p in placed}
    blockers = {cell for cell, u in occupants.items()
                if cell in m.route_cell_set and not u.is_healer and u.block > 0}
    ranged = {c for c, u in occupants.items() if not u.is_melee}
    wounded_risk = {c for c, u in occupants.items() if c in m.route_cell_set and not u.no_heal}
    return occupants, blockers, ranged, wounded_risk


def _coverage(m: MapData, cells, own, context):
    occupants, blockers, ranged, risk = context
    route = cells & m.route_cell_set
    air = cells & m.fly_cell_set
    tiles = [m.tiles[c] for c in route if c in m.tiles]
    distances = [t.dist_to_blue for t in tiles]
    ally = (cells & occupants.keys()) - {own}
    return (
        len(route) / 10, len(air) / 10, bool(route), bool(air),
        sum(t.route_hits for t in tiles) / 14,
        sum(t.route_hits > 1 for t in tiles) / 5,
        min(distances, default=0) / 10, max(distances, default=0) / 10,
        sum(d <= 2 for d in distances) / 4, sum(d >= 5 for d in distances) / 6,
        len(ally) / 6, len(ally & blockers) / 4, len(ally & ranged) / 5,
        len(ally & risk) / 5, sum(occupants[c].elite for c in ally) / 5,
        int(bool(m.leader_cells & cells)), len(m.leader_cells & cells) / 4,
        any(c in blockers for c in route), (7, own[1]) in cells, (-1, own[1]) in cells,
    )


def _candidates(m: MapData, p: PlacedUnit, context, rnd: int, air: bool):
    """No current facing, teacher logits, sampled enemy or simulator-only state as input."""
    u = p.unit
    own = (p.col, p.row)
    occupants, blockers, _, _ = context
    tile = m.tiles[own]
    common = (
        rnd / 15, rnd >= 14, rnd == 15, bool(m.leader_cells), air, len(occupants) / 12,
        p.col / 6, p.row / 3, p.is_high, p.is_sealed_ground, tile.on_route,
        min(12.0, tile.dist_to_blue) / 12, tile.route_hits / 2,
        u.is_melee, u.is_healer, u.incantation_medic, u.anti_air, u.is_defender,
        u.is_arts, u.elite, u.tier / 6, u.block / 4, min(4, u.max_targets) / 4,
        min(u.atk, 3000) / 3000, min(u.hp, 10000) / 10000, min(5, u.interval) / 5,
        u.periodic_skill_iv > 0, u.attacks_only_during_skill, u.skill_stops_attacks,
        u.front_ally_sp_on_skill > 0, u.witness_stun_8adj, u.name == "凛御银灰",
        len(u.range_offsets) / 24, len(u.skill_range_offsets or u.range_offsets) / 24,
        u.anti_air and air, len(blockers) / 6,
    )
    result = []
    for d in FACINGS:
        front, back = front_cell_of(*own, d), behind_cell_of(*own, d)
        ally = occupants.get(front)
        ft, bt = m.tiles.get(front), m.tiles.get(back)
        local = (
            d == "right", d == "left", d == "down", d == "up",
            front in occupants, back in occupants, front in blockers, back in blockers,
            front in m.route_cell_set, back in m.route_cell_set, front in m.fly_cell_set,
            ft is not None and (ft.is_high or ft.is_sealed_ground),
            bt is not None and (bt.is_high or bt.is_sealed_ground),
            ally is not None and ally.periodic_skill_iv > 0 and not ally.sp_on_attack,
            front in m.leader_cells, back in m.leader_cells,
        )
        normal = compute_attack_cells(*own, u.range_offsets, d)
        skill = compute_attack_cells(*own, u.skill_range_offsets, d) if u.skill_range_offsets else normal
        a = _coverage(m, normal, own, context)
        b = a if skill == normal else _coverage(m, skill, own, context)
        result.append(common + local + a + b)
    return result


N_FEATURES = 36 + 16 + 2 * 20


def features(map_data: MapData, placed: Sequence[PlacedUnit], *, round_num: int,
             has_flying: bool, indices: Sequence[int] | None = None) -> np.ndarray:
    """One [4, features] table per unit. The team snapshot is shared by all directions."""
    if indices is None:
        indices = range(len(placed))
    context = _context(map_data, placed)
    x = [_candidates(map_data, placed[i], context, round_num, has_flying) for i in indices]
    return np.asarray(x, dtype=np.float32).reshape(len(indices), 4, N_FEATURES)


def _shapes():
    a, b = HIDDEN
    return dict(w1=(N_FEATURES, a), b1=(a,), w2=(a, b), b2=(b,), w3=(b, 1), b3=(1,))


class FacingPolicy:
    """Shared, independently scored alternatives. No dependence on the provisional direction."""

    def __init__(self, weights: dict[str, np.ndarray]):
        expected = _shapes()
        if set(weights) != set(expected):
            raise ValueError("Incomplete facing weights")
        for name, shape in expected.items():
            a = weights[name]
            if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid facing weight {name}")
        self.weights = weights

    @classmethod
    def load(cls, sidecar_path: Path, *, base_path: Path) -> FacingPolicy:
        with np.load(sidecar_path, allow_pickle=False) as data:
            if set(data.files) != set(_shapes()) | {"schema", "base_sha256"}:
                raise ValueError("Unexpected facing archive")
            if data["schema"].item() != SCHEMA:
                raise ValueError("Unknown facing network version")
            if data["base_sha256"].item() != hashlib.sha256(Path(base_path).read_bytes()).hexdigest():
                raise ValueError("Facing network belongs to a different ONNX model")
            return cls({k: data[k] for k in _shapes()})

    def save(self, path: Path, *, base_path: Path) -> None:
        digest = hashlib.sha256(Path(base_path).read_bytes()).hexdigest()
        with Path(path).open("wb") as f:
            np.savez_compressed(f, schema=SCHEMA, base_sha256=digest, **self.weights)

    def logits(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 3 or x.shape[1:] != (4, N_FEATURES) or not np.isfinite(x).all():
            raise ValueError("Invalid facing features")
        w = self.weights
        h = x.reshape(-1, N_FEATURES)
        for layer in ("1", "2", "3"):
            h = h @ w["w" + layer] + w["b" + layer]
            if layer != "3":
                np.maximum(h, 0.0, out=h)
        if not np.isfinite(h).all():
            raise FloatingPointError("Non-finite facing logits")
        return h.reshape(len(x), 4)

    def orient(self, map_data: MapData, placed: Sequence[PlacedUnit], *,
               round_num: int, has_flying: bool,
               locked_cells: AbstractSet[Cell] = frozenset()) -> tuple[PlacedUnit, ...]:
        out = list(placed)
        ids = [i for i, p in enumerate(placed)
               if (p.col, p.row) not in locked_cells and p.unit.name != "__LOCKED_UNKNOWN__"]
        if ids:
            x = features(map_data, placed, round_num=round_num, has_flying=has_flying, indices=ids)
            for i, ix in zip(ids, self.logits(x).argmax(axis=1)):
                out[i] = refacing(placed[i], FACINGS[int(ix)])
        return tuple(out)
