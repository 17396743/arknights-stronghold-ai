"""Evidence for completing a missed shop refresh, shared by OCR and packet play.

A matching wallet alone never authorizes a second charge. Only a complete,
unchanged shelf and a fresh, visible refresh label may authorize one retry.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

from .alphaark_runtime import AlphaArkError

_NO_REFRESH_DEBIT = "刷新后未确认扣款，已阻止重复刷新"


class _UnconfirmedShopAction(AlphaArkError):
    reason_code = "unconfirmed_shop_action"


@dataclass(frozen=True)
class Shelf:
    round: int
    level: int
    money: int
    free: int
    cost: int
    capacity: int
    offers: tuple
    sold: tuple


def shelf(st, *, require_funds=True) -> Shelf | None:
    """Read only ordinary, fully accounted-for shelves. Never fill a blank by guessing."""
    if (not st.is_rest_phase or st.is_battle or st.is_ready or not st.shop_expanded
            or st.in_promo_pick or st.upgrade_pending or st.frozen is not False
            or st.shop_layout_conflict or st.uncertain_shop_slots
            or type(st.round_num) is not int or st.round_num <= 0
            or (st.is_question_round and st.round_num != 15)
            or type(st.level) is not int or not 1 <= st.level <= 6
            or type(st.money) is not int or st.money < 0
            or type(st.free_refreshes) is not int or st.free_refreshes < 0
            or "不足" in (st.raw_ready or "")):
        return None
    cost = st.refresh_cost
    if type(cost) is not int or cost < 0 or (require_funds and cost > st.money) or (cost == 0) != bool(st.free_refreshes):
        return None
    sold = set(st.sold_shop_slots)
    offers = {}
    for slot, c in st.shop_cards.items():
        if c.slot != slot or c.uncertain or not .85 <= c.confidence <= 1:
            return None
        if c.bought:
            sold.add(slot)
        elif (not c.name or slot in sold or c.kind not in ("operator", "equipment")
              or type(c.price) is not int or c.price < 0):
            return None
        else:
            offers[slot] = (c.kind, c.name, c.price)
    capacity = st.shop_capacity
    # Non-classic layouts do not report capacity. Require an exact match
    # against every slot for the current level, including sold cards.
    if capacity is None:
        capacity = 4 if st.level == 1 else 5 if st.level < 4 else 6
    if (type(capacity) is not int or capacity not in (4, 5, 6) or not offers
            or set(offers) | sold != set(range(6 - capacity, 6))):
        return None
    return Shelf(st.round_num, st.level, st.money, st.free_refreshes, cost, capacity,
                 tuple(sorted(offers.items())), tuple(sorted(sold)))


def button(st, actor) -> tuple[int, int] | None:
    """Only use an OCR hit, close to the live viewport's refresh control."""
    point = st.refresh_button_center
    if (not isinstance(point, (list, tuple)) or len(point) != 2
            or not all(type(n) is int for n in point)
            or (st.width, st.height) != (actor.w, actor.h)):
        return None
    x, y = point
    if not 0 < x < actor.w or not 0 < y < actor.h:
        return None
    geometry = getattr(actor, "geo", None)
    if geometry is None:
        return None
    center = geometry.refresh_btn(actor.w, actor.h, actor.k)
    if abs(center.x - x) > actor.h * .065 or abs(center.y - y) > actor.h * .065:
        return None
    return x, y


def same_button(p, q) -> bool:
    return bool(p and q and all(abs(a - b) <= 6 for a, b in zip(p, q, strict=True)))


class ShopActionVerifier:
    """One receipt path for the native, ONNX and external OCR controllers."""

    def __init__(self, owner, context, controller, scale):
        self.owner, self.context, self.controller = owner, context, controller
        self.k = scale
        self.actor = None
        self._pending_refresh = None
        self._pending_freeze = False

    def begin_refresh(self, st, free):
        self.st = st
        self._pending_refresh = (st.money, free, self._shop_sig(st))
        self._remember_shop_action()
        self.owner._alpha_refresh_probe = dict(
            pending=self.owner._alpha_pending_shop, before=shelf(st),
            start=time.monotonic(), used=False,
        )

    def check(self):
        self.owner._check_auto_input()
        if self.owner.read_manual_control()["pending_commands"]:
            raise AlphaArkError("收到人工指令，暂停当前操作")

    def frame(self):
        self.check()
        img = self.controller.post_screencap().wait().get()
        if img is None or not getattr(img, "size", 0) or img.shape[:2] != (self.actor.h, self.actor.w):
            raise AlphaArkError("截图不可用或尺寸改变")
        return img

    @staticmethod
    def _shop_sig(st):
        return tuple((i, c.kind, c.name, c.bought) for i, c in sorted(st.shop_cards.items()))

    def _remember_shop_action(self):
        # A forced retry or a full reconciliation can reconstruct AlphaArkTurn.
        # Record *before* dispatch, since the input call itself may time out.
        self.owner._alpha_pending_shop = (
            self.owner._state_round_token(self.st), self._pending_refresh, self._pending_freeze,
        )
        if self._pending_refresh is not None and getattr(self.owner, "_packet_recovery_guard", None) is not None:
            bridge = getattr(self.owner, "_packet_bridge", None)
            if bridge is not None and hasattr(bridge, "begin_ocr_refresh"):
                bridge.begin_ocr_refresh(self.st, self.owner._alpha_pending_shop)

    def _shop_receipt_error(self, st, *, packet_mode):
        if self._pending_freeze:
            if not st.is_rest_phase or st.in_promo_pick or not st.shop_expanded or st.frozen is not True:
                return "未确认冻结成功，不重复切换"
            return None
        balance, free, old = self._pending_refresh
        if not st.is_rest_phase or st.in_promo_pick or not st.shop_expanded or st.money is None or balance is None:
            return "刷新后无法确认余额"
        # Disappearing cards or a blank shelf during animation are not a receipt.
        visible = {
            (i, card.kind, card.name, False) for i, card in st.shop_cards.items()
            if card.name and not card.bought and not card.uncertain and i not in st.uncertain_shop_slots
        }
        moved = bool(visible.difference(old))
        # A packet snapshot can reflect the temporary cost of a free roll
        # before the server corrects it. A vision fallback must verify payment.
        if packet_mode and moved and not getattr(st, "vision_fallback", False):
            return None
        if free and st.money < balance:
            return "免费刷新后检测到扣款，请核对"
        if not free and st.money >= balance:
            return _NO_REFRESH_DEBIT
        if not moved and not (visible and free and st.free_refreshes < free and not packet_mode):
            return "刷新后商品未更新，已阻止重复操作"
        return None

    def _stable_refresh_candidate(self, st, *, handed_back):
        """Only a complete, readable shop can retire an ambiguous paid roll.
        Never book a debit. A delayed debit needs an exact match on a new frame.
        """
        balance, free, old = self._pending_refresh
        if (free or not balance or st.money != balance or st.free_refreshes or st.refresh_cost == 0
                or st.upgrade_pending or st.uncertain_shop_slots or not st.level):
            return None
        capacity = st.shop_capacity or (4 if st.level == 1 else 5 if st.level < 4 else 6)
        if capacity not in (4, 5, 6):
            return None
        slots = set(range(6 - capacity, 6))
        sold = set(st.sold_shop_slots) | {i for i, c in st.shop_cards.items() if c.bought}
        visible = {i: (c.kind, c.name) for i, c in st.shop_cards.items()
                   if c.name and not c.uncertain and not c.bought}
        if len(visible) < 2 or sold & visible.keys() or sold | visible.keys() != slots:
            return None
        known = {i: (kind, name) for i, kind, name, bought in old if name and not bought}
        changed = sum(known[i] != visible[i] for i in known.keys() & visible.keys())
        if not handed_back and changed < 2:
            return None
        return (st.money, st.level, st.refresh_cost, self._shop_sig(st), tuple(sorted(sold)))

    def _retry_missed_refresh(self, pending, expected, frames):
        """Resolve one proven miss at a freshly read label. Never replay the hotkey."""
        from .main import _safe_print

        o = self.owner
        proof = getattr(o, "_alpha_refresh_probe", None)
        if (not proof or proof["pending"] is not pending or not proof["before"]
                or proof["used"] or len(frames) < 3 or not all(frames)
                or getattr(o, "_alpha_refresh_handoff", None) is pending
                or getattr(o, "_packet_recovery_guard", None) is not None
                or getattr(self.actor, "dry_run", False) is True
                or not o.read_manual_control().get("click_inspect_uncertain", True)):
            return None
        proof["used"] = True  # reserve once, even if the last frame or input channel fails
        if not all(same_button(frames[-1], point) for point in frames):
            return None
        # Allow a late receipt/animation to win even on fast OCR machines.
        time.sleep(max(.12, 1.4 - (time.monotonic() - proof["start"])))
        img = self.frame()
        now = o.read_live_state(self.context, img, read_shop=True, k=self.k)
        if (not now or o._state_round_token(now) != expected or o.vision.has_detail_panel(img)
                or o.vision.has_facing_prompt(self.context, img, include_sell=True, skip_mid_if_expanded=True)):
            return None
        if (not now.is_battle and not now.is_ready and self._shop_receipt_error(now, packet_mode=False) is None):
            self._clear_shop_action()
            return now, img
        point = button(now, self.actor)
        if (shelf(now) != proof["before"] or not same_button(frames[-1], point)
                or o._alpha_pending_shop is not pending or o._alpha_refresh_handoff is pending
                or {"money", "shop", "refresh_cost", "free_refreshes"} & set(o._override_locked_fields)):
            return None
        self.check()
        _safe_print(f"  [刷新恢复] R{expected} 原商店、余额和免费次数均未变，按当前刷新按钮补点一次")
        self.actor.refresh_shop(shop_expanded=True, button_center=point, force_pointer=True)
        o._invalidate_free_refresh_cache()
        img = self.frame()
        now = o.read_live_state(self.context, img, read_shop=True, k=self.k)
        if now is None:
            raise _UnconfirmedShopAction("刷新补点后未读到商店，等待复核")
        return self.verify_shop_action(self.actor, now, img)

    def _clear_shop_action(self):
        self._pending_refresh, self._pending_freeze = None, False
        self.owner._alpha_pending_shop = None
        self.owner._alpha_refresh_probe = None
        self.owner._alpha_refresh_handoff = None

    def refresh_held(self, st, *, preview=False):
        """Only the same new shelf with its exact delayed debit can release a hold."""
        o = self.owner
        rd = getattr(o, "_alpha_skip_refresh_round", None)
        if rd is None or o._state_round_token(st) not in (None, rd):
            return False
        late = getattr(o, "_alpha_delayed_refresh", None)
        if not late or preview or o._state_round_token(st) != rd:
            return True
        current = shelf(st, require_funds=False)
        if (current is not None and current.money == late.money - late.cost
                and replace(current, money=late.money) == late
                and not ({"money", "shop", "refresh_cost", "free_refreshes"} & set(o._override_locked_fields))
                and getattr(o, "_packet_recovery_guard", None) is None):
            o._check_auto_input()
            o._alpha_skip_refresh_round = o._alpha_delayed_refresh = None
            from .main import _safe_print
            _safe_print(f"  [刷新恢复] R{rd} 已确认上次刷新扣款，恢复正常模型决策")
            return False
        if current != late:
            o._alpha_delayed_refresh = None
        return True

    def verify_shop_action(self, actor, st, img):
        """Settle a pending click before OCR recovery, preserving the matching screenshot."""
        from .main import _safe_print
        self.actor = actor
        o = self.owner
        packet_mode = getattr(o, "info_source", "vision") != "vision"
        token = getattr(o, "_state_round_token", lambda s: s.round_num)
        pending = getattr(o, "_alpha_pending_shop", None)
        expected = token(st)
        if isinstance(pending, tuple):
            recorded, self._pending_refresh, self._pending_freeze = pending
            # Only a known, different rest round can retire the old guard.
            if (recorded is not None and expected is not None and recorded != expected
                    and st.is_rest_phase and not st.is_ready and not st.is_battle):
                self._clear_shop_action()
            else:
                expected = recorded
        if self._pending_refresh or self._pending_freeze:
            action = "刷新" if self._pending_refresh else "冻结"
            retries = 8 if packet_mode else (3 if self.actor is not None else 0)
            handed_back = pending is not None and getattr(o, "_alpha_refresh_handoff", None) is pending
            stable, consecutive = None, 0
            balances, retry_frames = [], []
            proof = getattr(o, "_alpha_refresh_probe", None)
            if proof and proof["pending"] is not pending:
                proof = None
            for attempt in range(retries + 1):
                if st is not None and (st.is_battle or st.is_ready or token(st) not in (None, expected)):
                    raise _UnconfirmedShopAction(f"{action}复核时回合或阶段已变化，停止操作")
                if st is None or expected is None or token(st) is None or "不足" in (st.raw_ready or ""):
                    err = f"{action}后无法确认当前回合"
                elif (img is not None and (not packet_mode or getattr(st, "vision_fallback", False))
                      and o.vision.has_detail_panel(img)):
                    err = f"{action}后画面仍被遮挡，未重复操作"
                else:
                    err = self._shop_receipt_error(st, packet_mode=packet_mode)
                if not err:
                    self._clear_shop_action()
                    break
                if self._pending_refresh:
                    balances.append(getattr(st, "money", None))
                    if proof and proof["before"] and not proof["used"] and not packet_mode:
                        if (st is None or shelf(st) != proof["before"] or token(st) != expected
                                or (img is not None and o.vision.has_detail_panel(img))):
                            # A changed shelf or a possible debit permanently vetoes a second charge.
                            proof["used"] = True
                        elif attempt and img is not None:
                            retry_frames.append(button(st, self.actor))
                # A missing/obscured frame always breaks the streak. Count only
                # newly captured frames, never the initial cached observation.
                if attempt and img is not None and err == _NO_REFRESH_DEBIT and not packet_mode:
                    view = self._stable_refresh_candidate(st, handed_back=handed_back)
                    consecutive = (consecutive + 1 if view == stable else 1) if view else 0
                    stable = view
                else:
                    stable, consecutive = None, 0
                if attempt == retries:
                    if self._pending_refresh:
                        balance, free, _ = self._pending_refresh
                        _safe_print(f"  [刷新复核] R{expected} 原余额={balance} 免费次数={free} "
                                    f"复读余额={balances} 连续稳定帧={consecutive} 交还={handed_back}")
                    if retry_frames:
                        recovered = self._retry_missed_refresh(pending, expected, retry_frames)
                        if recovered is not None:
                            return recovered
                    if consecutive >= 3 and pending is not None:
                        o._check_auto_input()
                        o._alpha_skip_refresh_round = expected
                        o._alpha_delayed_refresh = None
                        if not handed_back and proof and proof["before"] is not None:
                            late = shelf(st)
                            old = proof["before"]
                            if (late is not None and late.cost == old.cost and old.cost > 0
                                    and late.level == old.level and late.capacity == old.capacity
                                    and late.money == old.money and not late.sold):
                                o._alpha_delayed_refresh = late
                        self._clear_shop_action()
                        _safe_print(f"  [刷新保护] R{expected} 未确认扣款，等待余额同步，暂缓刷新和自动卖牌")
                        break
                    raise _UnconfirmedShopAction(err)
                time.sleep(0.20 if packet_mode else 0.14)
                try:
                    img = self.frame()
                except AlphaArkError as exc:
                    raise _UnconfirmedShopAction(f"{action}复核终止：{exc}") from exc
                # Recheck the full shelf, never replay the gesture. A controls-only
                # OCR read would turn all old cards into missing cards.
                st = o.read_live_state(self.context, img, read_shop=True, k=self.k)
        return st, img
