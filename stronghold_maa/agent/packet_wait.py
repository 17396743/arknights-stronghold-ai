"""抓包动作的迟到回执。这里只消费本人服务器事件，不触控、不按 OCR 改写账本。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .packet_layout import late_layout_matches

if TYPE_CHECKING:
    from .packet_capture import PacketEvent
    from .packet_fast import PacketMatchState
    from .packet_receipts import PendingReceipt


def _inventory(event, state) -> bool:
    p = event.payload
    sync = event.kind == "round_sync" and p.get("source_msg") == 306
    action = (event.kind == "action_ack" and p.get("source_msg") == 354
              and p.get("replace_shop") is True and p.get("incremental") is False
              and type(p.get("ack_seq")) is int and p["ack_seq"] > 0)
    return ((sync or action) and p.get("inventory_observed") is True and p.get("roster_known") is True
            and p.get("is_rest_phase") is True and p.get("round_num") == state.round_num
            and type(p.get("money")) is int and p["money"] == state.money
            and type(p.get("level")) is int and p["level"] == state.level
            and all(isinstance(p.get(k), list) for k in ("bench", "units", "equip_bag", "shop_cards")))


def complete_shelf(payload: dict, state) -> bool:
    """核对原始卡位，避免字典归一化把重复、缺失和未识别的槽位掩盖掉。"""
    capacity = payload.get("shop_capacity")
    cards = payload["shop_cards"]
    free = payload.get("free_refreshes", 0)
    if (type(capacity) is not int or capacity not in (4, 5, 6) or capacity != state.shop_capacity
            or len(cards) != capacity or payload.get("shop_expanded") is False
            or type(free) is not int or free < 0 or free != state.free_refreshes
            or type(payload.get("frozen")) is not bool or payload["frozen"] != state.frozen):
        return False
    slots = set(range(6 - capacity, 6))
    for card in cards:
        if (not isinstance(card, dict) or type(card.get("slot")) is not int
                or card["slot"] not in slots or card.get("uncertain") or card.get("bought")
                or not card.get("name") or type(card.get("price")) is not int or card["price"] < 0):
            return False
        slots.remove(card["slot"])
    return True


def complete_shop_inventory(event: PacketEvent | None, state: PacketMatchState) -> bool:
    """Require a current, unambiguous personal inventory before a disputed shop input."""
    from .packet_receipts import PendingReceipt

    if event is None or event.seq != state.last_seq or not full_snapshot(event) or not _inventory(event, state):
        return False
    p = event.payload
    if (not state.my_seat or not (p.get("seat") == p.get("my_seat") == state.my_seat)
            or p.get("view_seat") not in (None, state.my_seat) or p.get("mode_id") != state.mode_id
            or p.get("ok") is False or p.get("success") is False or not complete_shelf(p, state)
            or any(p.get(k) for k in ("is_battle", "is_ready", "is_decision_phase", "is_spectating",
                                      "in_promo_pick", "unknown_ids", "error", "restored_from_cache"))
            or state.overflow_bench or state.summon_board_cells):
        return False
    for group, rows, ids in (("units", state.board_units, state.board_entity_ids),
                             ("bench", state.bench_units, state.bench_entity_ids),
                             ("equip_bag", state.equip_bag, state.equip_entity_ids)):
        if (len(p[group]) != len(rows) or ids.keys() != rows.keys()
                or any(row.get("uncertain") or PendingReceipt.inventory_id(event, group, k, row) != ids[k]
                       for k, row in rows.items())):
            return False
    return True


def full_snapshot(event: PacketEvent) -> bool:
    """Only a replacement inventory can supersede an earlier inventory in the same poll."""
    p = event.payload or {}
    return (p.get("source_msg") in (306, 354) and p.get("inventory_observed") is True
            and not p.get("incremental"))


def original_effect(r: PendingReceipt, event: PacketEvent, state: PacketMatchState, vision=None) -> bool:
    """Use the same evidence for both a prompt reply and a late one."""
    if r.kind == "refresh":
        return _refresh_settled(r, event, state)
    if r.kind == "equip":
        return equip_arrived(r, state, vision)
    return True


def equip_arrived(r: PendingReceipt, state: PacketMatchState, vision=None) -> bool:
    """An empty bag slot alone cannot distinguish who received a wearable."""
    if r.kind != "equip":
        return True
    item = r.bag.get(r.slot) or {}
    name = item.get("name")
    if not name:
        return False
    # Instant-use items are validated by their own inventory and promotion rules.
    from recruitment import TARGET_ITEMS

    consume = getattr(vision, "consumed_on_equip", None)
    elite = bool(item.get("elite"))
    if name in TARGET_ITEMS or (callable(consume) and consume(name, elite) is True):
        return True
    pos = r.recipient
    if isinstance(pos, tuple):
        units, current = r.board, state.board_units
        ids, now_ids = r.board_entity_ids, state.board_entity_ids
    elif type(pos) is int:
        units, current = r.bench, state.bench_units
        ids, now_ids = r.bench_entity_ids, state.bench_entity_ids
    else:
        return False
    before, after = units.get(pos) or {}, current.get(pos) or {}
    if (not before.get("name") or before["name"] != after.get("name")
            or before.get("elite") != after.get("elite") or before.get("is_summon") or after.get("is_summon")
            or (pos in ids and ids[pos] != now_ids.get(pos))):
        return False

    def count(row):
        return sum(entry.get("name") == name and bool(entry.get("elite")) == elite
                   for entry in row.get("equip_items") or ())

    return count(after) == count(before) + 1


def _uncharged_roll(r, event, state) -> bool:
    """Native 306 may omit the free counter and quote even when a whole roll costs no gold."""
    p = event.payload
    if (event.kind != "round_sync" or not _inventory(event, state) or not full_snapshot(event)
            or not state.is_rest_phase or state.in_promo_pick or p.get("action") not in (None, "", "refresh")
            or event.seq <= r.refresh_seq or event.seq != state.last_seq or r.seat is None
            or p.get("seat") != r.seat or p.get("my_seat") != r.seat
            or p.get("view_seat") not in (None, r.seat) or not r.mode_id or p.get("mode_id") != r.mode_id
            or not state.roster_known or not r.refresh_origin_matches(state)
            or p.get("is_rest_phase") is not True or p.get("frozen") is not False or r.frozen is True
            or any(p.get(key) for key in ("restored_from_cache", "is_spectating", "is_decision_phase",
                                          "is_battle", "is_ready", "in_promo_pick", "incremental"))
            or r.refresh_cost not in (None, 0) or "free_refreshes" in p or "refresh_cost" in p
            or state.free_refreshes != 0 or not r.shop or r.rejected):
        return False
    # A corrected label, the return of a sold slot or a mere permutation is not a reroll.
    before = {i: c.get("name") for i, c in r.shop.items() if not c.get("bought")}
    names = set(before.values())
    return (bool(before) and all(names)
            and any(i in before and before[i] != c["name"] for i, c in state.shop_cards.items())
            and sum(c["name"] not in names for c in state.shop_cards.values()) >= 2)


def _refresh_settled(r, event, state) -> bool:
    """消费和货架同时核对。净扣款为零且协议省略次数时，只认本人的完整换店快照。"""
    p = event.payload
    # Some in-flight 306 messages carry the changed shelf and balance only.
    # After a timeout observe() always requires a complete personal inventory.
    if (not isinstance(p.get("shop_cards"), list) or not p["shop_cards"] or type(p.get("money")) is not int
            or (_inventory(event, state) and not complete_shelf(p, state))
            or p.get("unknown_ids") or p.get("error") or p.get("success") is False or p.get("ok") is False
            or len(state.shop_cards) < len(r.shop) or state.in_promo_pick or r.promo or state.level != r.level
            or not any(r.shop.get(i, {}).get("name") != c.get("name") for i, c in state.shop_cards.items())
            or r.board != state.board_units or r.bench != state.bench_units or r.bag != state.equip_bag
            or type(r.money) is not int or type(r.free) is not int or r.free < 0):
        return False
    if r.free:
        return state.money == r.money and state.free_refreshes == r.free - 1
    if state.money == r.money:
        return _uncharged_roll(r, event, state)
    # Native inventory events can omit the standard one-gold refresh quote.
    cost = 1 if r.refresh_cost is None else r.refresh_cost
    return (type(cost) is int and 0 < cost <= r.money and state.money == r.money - cost
            and state.free_refreshes == 0)


@dataclass
class ReceiptWait:
    """Only the interrupted step may settle. Never advance the model from a preview or a bare ACK."""

    turn: tuple[int, int | None, int | None]
    mode: str | None
    after_seq: int
    receipt: PendingReceipt | None = None
    choice: Any = None
    confirmed: bool = False
    require_next_turn: bool = False
    confirmed_layout: tuple | None = None

    @classmethod
    def begin(cls, state, receipt=None, choice=None):
        return cls((state.match_epoch, state.round_num, state.my_seat), state.mode_id,
                   state.last_seq, receipt, choice)

    def expired(self, state: PacketMatchState) -> bool:
        # A transient ready flag may be withdrawn in the same round.
        return self.turn[:2] != (state.match_epoch, state.round_num)

    def ignores(self, event: PacketEvent) -> bool:
        """Do not apply a stale or foreign inventory to the ledger while waiting."""
        if event.seq <= self.after_seq:
            return True
        p = event.payload or {}
        if p.get("source_msg") not in (306, 328, 354) or p.get("is_spectating"):
            return False
        _, rd, seat = self.turn
        if seat is not None and (p.get("view_seat") not in (None, seat)
                                 or any(p.get(k, seat) != seat for k in ("seat", "my_seat"))):
            return True
        incoming = p.get("round_num")
        return (type(rd) is int and type(incoming) is int and incoming != rd
                and (incoming < rd or p.get("source_msg") != 306))

    def observe(self, event: PacketEvent, state: PacketMatchState, vision=None) -> None:
        p = event.payload or {}
        if self.require_next_turn or event.seq <= self.after_seq:
            return
        self.after_seq = event.seq
        seat = self.turn[2]
        if (self.expired(state) or seat is None or state.my_seat != seat or state.mode_id != self.mode
                or state.is_spectating or state.decision_active or state.is_ready or state.is_battle
                or not state.roster_known
                or not (state.is_rest_phase or state.in_promo_pick)):
            self.confirmed = False
            return
        # The scheduler can receive status events in the same poll as the receipt.
        # Never erase an already matched step just because a heartbeat followed it.
        if self.confirmed:
            moving = self.receipt is not None and self.receipt.kind in ("layout", "bench")
            if moving:
                if p.get("source_msg") != 328 or not p.get("layout_observed"):
                    if self.confirmed_layout != state.layout_snapshot():
                        self.confirmed = False
                    return
            elif not full_snapshot(event):
                return
            self.confirmed = False
        if (p.get("seat") != seat or p.get("my_seat") != seat or p.get("view_seat") not in (None, seat)
                or p.get("mode_id", self.mode) != self.mode or p.get("incremental")
                or p.get("success") is False or p.get("ok") is False
                or any(p.get(k) for k in ("error", "unknown_ids", "restored_from_cache", "is_spectating",
                                          "is_decision_phase", "is_battle", "is_ready"))):
            return
        r = self.receipt
        if r is not None and r.kind in ("layout", "bench"):
            self.confirmed = late_layout_matches(r, event, state)
            self.confirmed_layout = state.layout_snapshot() if self.confirmed else None
            return
        if not _inventory(event, state):
            return
        if r is None:
            # No input was sent. A new complete snapshot is sufficient for a fresh decision.
            self.confirmed = event.kind == "round_sync"
            return
        if r.interrupted(state) or (r.rejected and not (r.kind == "refresh" and r.refresh_retry_sent)):
            return
        self.confirmed = r.matches(event, state) and original_effect(r, event, state, vision)
