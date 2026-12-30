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


def _refresh_settled(r, event, state) -> bool:
    """一次刷新必须同时对上新货架和消费。单独的余额或站位回执均无效。"""
    if (not complete_shelf(event.payload, state)
            or state.in_promo_pick or r.promo or state.level != r.level
            or not any(r.shop.get(i, {}).get("name") != c.get("name") for i, c in state.shop_cards.items())
            or r.board != state.board_units or r.bench != state.bench_units or r.bag != state.equip_bag
            or type(r.money) is not int or type(r.free) is not int or r.free < 0):
        return False
    if r.free:
        return state.money == r.money and state.free_refreshes == r.free - 1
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

    @classmethod
    def begin(cls, state, receipt=None, choice=None):
        return cls((state.match_epoch, state.round_num, state.my_seat), state.mode_id,
                   state.last_seq, receipt, choice)

    def expired(self, state: PacketMatchState) -> bool:
        return (self.turn[:2] != (state.match_epoch, state.round_num)
                or state.is_battle or state.is_ready)

    def ignores(self, event: PacketEvent) -> bool:
        """Do not apply a stale or foreign inventory to the ledger while waiting."""
        if event.seq <= self.after_seq:
            return True
        p = event.payload or {}
        if p.get("source_msg") not in (306, 328, 354) or p.get("is_spectating"):
            return False
        _, rd, seat = self.turn
        if seat is not None and any(p.get(k, seat) != seat for k in ("seat", "my_seat")):
            return True
        incoming = p.get("round_num")
        return (type(rd) is int and type(incoming) is int and incoming != rd
                and (incoming < rd or p.get("source_msg") != 306))

    def observe(self, event: PacketEvent, state: PacketMatchState) -> None:
        p = event.payload or {}
        if self.require_next_turn or event.seq <= self.after_seq:
            return
        self.after_seq = event.seq
        seat = self.turn[2]
        if (self.expired(state) or seat is None or state.my_seat != seat or state.mode_id != self.mode
                or state.is_spectating or state.decision_active or not state.roster_known
                or not (state.is_rest_phase or state.in_promo_pick)):
            self.confirmed = False
            return
        # The scheduler can receive status events in the same poll as the receipt.
        # Never erase an already matched step just because a heartbeat followed it.
        if self.confirmed:
            return
        if (p.get("seat") != seat or p.get("my_seat") != seat or p.get("view_seat") not in (None, seat)
                or p.get("mode_id", self.mode) != self.mode or p.get("incremental")
                or p.get("success") is False or p.get("ok") is False
                or any(p.get(k) for k in ("error", "unknown_ids", "restored_from_cache", "is_spectating",
                                          "is_decision_phase", "is_battle", "is_ready"))):
            return
        r = self.receipt
        if r is not None and r.kind in ("layout", "bench"):
            self.confirmed = late_layout_matches(r, event, state)
            return
        if not _inventory(event, state):
            return
        if r is None:
            # No input was sent. A new complete snapshot is sufficient for a fresh decision.
            self.confirmed = event.kind == "round_sync"
            return
        if r.interrupted(state) or (r.rejected and not (r.kind == "refresh" and r.refresh_retry_sent)):
            return
        if r.kind == "refresh" and not _refresh_settled(r, event, state):
            return
        self.confirmed = r.matches(event, state)
