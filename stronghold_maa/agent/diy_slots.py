"""Keep packet-confirmed DIY slots separate from a policy's ordered name list."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class LocalDiySlots:
    epoch: int
    seat: int
    entries: tuple[tuple[str, str], ...]

    @classmethod
    def from_packet(cls, payload: dict[str, Any], epoch: int, seat: int | None) -> LocalDiySlots | None:
        # diy_map is a whole-frame scan. Only local_diy_slots carries verified ownership.
        raw = payload.get("local_diy_slots")
        if (not isinstance(raw, dict) or not raw or seat is None
                or payload.get("source_msg") not in (300, 302)
                or payload.get("my_seat") != seat or payload.get("seat", seat) != seat
                or payload.get("view_seat", seat) not in (None, seat) or payload.get("is_spectating")):
            return None
        for key, value in raw.items():
            if (not isinstance(key, str) or not re.fullmatch(r"[56]:[1-9]\d*", key)
                    or not isinstance(value, str) or not re.fullmatch(r"char_\d+_[0-9a-z_]+", value)):
                return None
        return cls(epoch, seat, tuple(sorted(raw.items())))


class DiyPickOrder:
    """The bundled bridge consumes a compact list, in the order of its own slot table."""

    def __init__(self, table: dict[str, Any]) -> None:
        self._slots: dict[str, dict[str, str]] = {}
        self._names: set[str] = set()
        tiers = table.get("tiers") or {}
        limits = table.get("bringLimits") or {}
        for tier in ("5", "6"):
            spec = tiers.get(tier) or {}
            slots = spec.get("slots") or ()
            limit = limits.get(tier)
            if not isinstance(limit, int) or not 0 <= limit <= len(slots):
                self._slots.clear()
                return
            names = {rec["charId"]: rec["name"] for rec in spec.get("cands") or ()
                     if rec.get("charId") and rec.get("name")}
            self._names.update(names.values())
            for slot in slots[:limit]:
                match = re.fullmatch(rf"chess_char_{tier}_diy([1-9]\d*)_a", slot)
                if not match:
                    self._slots.clear()
                    return
                self._slots[f"{tier}:{match[1]}"] = names

    def apply(self, state: dict[str, Any], local: LocalDiySlots | None, notes: list[str]) -> None:
        if not self._slots:
            return
        visible = {piece.get("name") for area in ("board", "bench", "shop")
                   for piece in state[area]} & self._names
        slots = dict(local.entries) if isinstance(local, LocalDiySlots) else {}
        picks: list[str] = []
        # Unknown names, duplicates and placeholders are silently compacted by the
        # bridge. Only an unbroken prefix can retain every observed tier and index.
        for slot, names in self._slots.items():
            name = names.get(slots.get(slot, ""))
            if not name or name in picks:
                break
            picks.append(name)
        if picks and len(picks) == len(slots) and visible.issubset(picks):
            state["diy_picks"] = picks
        elif visible:
            notes.append("自选槽位未确认，按当前可见干员推断")
