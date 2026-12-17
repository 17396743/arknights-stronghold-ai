"""Execute one confirmed AlphaArk decision at a time through the existing input backend."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .alphaark_policy import AlphaArkBrain, Choice, Seat
from .alphaark_runtime import AlphaArkError
from .main import (
    TARGET_ITEMS, _BoardDeployment, _CardChangedBeforeTouch, _ShopPurchase, _safe_print,
)
from .onnx_brain import ACT_BUY_START

_EQUIP_REJECTED = object()


@dataclass
class Step:
    bought_operator: bool = False
    pending: Any = None
    upgrade: dict | None = None
    recruited: str | None = None
    money: int | None = None


class AlphaArkTurn:
    def __init__(self, owner, brain: AlphaArkBrain, context, controller, scale, actions):
        self.owner, self.brain = owner, brain
        self.context, self.controller = context, controller
        self.k, self.actions = scale, actions
        self.actor = None
        self.ended = False
        self._pending_refresh = None
        self._pending_freeze = False
        self._last_offer = None
        self._preview = None
        self._resolved = set()
        self._unreadable = set()
        self._rejected_equips: set[tuple[int, int]] = set()
        self._full_equip_targets: set[int] = set()
        self._placement_notes = []

    def result(self):
        out = dict(engine=self.brain.active_engine_name, posture="alphaark",
                   actions=self.actions, gestures=len(self.actor.history) if self.actor else 0)
        if self._preview is not None:
            out.update(gestures=0, preview=self._preview)
        if self._placement_notes:
            out["placement_notes"] = self._placement_notes
        return out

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

    def current(self, *, wait_expand: bool = False, allow_promo: bool = False):
        img = self.frame()
        v = self.owner.vision
        now = v.read_state(self.context, img, read_shop=True, controls_only=True, k=self.k)
        if not self.same_rest(now) or self.owner._state_round_token(now) != self.owner._state_round_token(self.st):
            raise AlphaArkError("回合、镜头或详情遮挡发生变化，停止触控")
        if allow_promo and getattr(now, "in_promo_pick", False):
            self._last_current_promo = True
            return img
        self._last_current_promo = False
        if not now.shop_expanded or v.has_detail_panel(img):
            if wait_expand:
                return None
            raise AlphaArkError("回合、镜头或详情遮挡发生变化，停止触控")
        return img

    def _point(self, piece, *, item=False):
        geo, a = self.owner.geo, self.actor
        if "cell" in piece:
            return geo.board_cell_point(*piece["cell"], a.w, a.h, shop_expanded=True)
        if item:
            return geo.equip_slot_point(piece["slot"], a.w, a.h, shop_expanded=True)
        return geo.bench_slot_point(piece["slot"], a.w, a.h, shop_expanded=True, k=self.k)

    def _read(self, piece, *, item=False, discover=False):
        self.owner._check_auto_input("click_inspect_uncertain")
        img = self.current()
        if "cell" in piece:
            cell = tuple(piece["cell"])
            if cell not in self._deployment()._grid_frame(img).scores:
                if self.actor is not None and hasattr(self.actor, "_sleep"):
                    self.actor._sleep(140)
                    img = self.current()
                if cell not in self._deployment()._grid_frame(img).scores:
                    raise AlphaArkError(f"场上 {piece['cell']} 无法确认占用")
        elif piece["slot"] not in (self._bag(img) if item else self._hand(img)):
            area = "装备" if item else "整备"
            if discover:
                # 晋升特效或新入手的干员会暂时遮挡装备行。未命名候选消失时
                # 不点原坐标，返回上层重新观察。执行已选动作时仍须严格核对。
                _safe_print(f"  [详情跳过] {area} #{piece['slot']} 候选已消失或被遮挡，重新读屏")
                return None
            raise AlphaArkError(f"{area} #{piece['slot']} 已变化")
        if item:
            occluded_slot = any(
                int(getattr(r, "slot", -1)) == piece["slot"] and getattr(r, "occluded", False)
                for r in getattr(self.owner, "_last_equip_readings", ())
            )
            return self.owner._inspect_equip_slot_via_detail(
                self.context, self.controller, self.actor, piece["slot"],
                before_image=img, shop_expanded=True,
                label=f"AlphaArk 复核 {piece.get('name', '')}",
                occluded=occluded_slot,
            )
        return self.owner.inspect_point_via_detail(
            self.context, self.controller, self.actor, self._point(piece, item=False),
            expected_kind="operator", before_image=img,
            shop_expanded=True, label=f"AlphaArk 复核 {piece.get('name', '')}",
        )

    def _confirm(self, piece, *, item=False, sale=False):
        rd = self._read(piece, item=item)
        if (rd is None or rd.kind != ("equipment" if item else "operator") or rd.name != piece["name"]
                or rd.panel_opened is False or rd.confidence < 0.80
                or (rd.elite is not None and bool(rd.elite) != piece.get("elite", False))
                or (sale and rd.elite is None and piece.get("elite"))):
            raise AlphaArkError(f"「{piece['name']}」的身份、精英状态与原格不一致，未执行")
        if not item:
            cell = tuple(piece["cell"]) if "cell" in piece else None
            bench_slot = piece.get("slot") if cell is None else None
            synced: list[str] = []
            if hasattr(self.owner, "_sync_detail_reading_equips"):
                synced = self.owner._sync_detail_reading_equips(
                    rd, cell=cell, bench_slot=bench_slot, brain=self.brain,
                )
            max_eq = 6 if piece["name"] == "暴躁铁皮" else 2
            obs_count = max(len(synced), len(getattr(rd, "equips", None) or ()))
            if obs_count >= max_eq and piece.get("uid") is not None:
                self._full_equip_targets.add(piece["uid"])
        self.check()
        return rd

    def _hand(self, img):
        return set(self.owner.vision.detect_occupied_bench_slots(img, k=self.k))

    def _bag(self, img):
        o = self.owner
        vis = set(o._scan_equip_slots_safe(
            img, shop_expanded=True, k=self.k, occupied_bench_slots=list(self._hand(img))))
        occluded_now = {
            int(r.slot)
            for r in getattr(o, "_last_equip_readings", ())
            if getattr(r, "occluded", False)
        }
        if occluded_now:
            known = (
                set(getattr(o, "_confirmed_occluded_equip_slots", ()))
                | set(getattr(o, "_occluded_equip_probe_slots", ()))
                | {
                    s
                    for s, rd in o._inspected_equip_cache.items()
                    if rd is not None
                    and rd.kind == "equipment"
                    and rd.name in self.brain.gear
                    and o._equip_inspect_status.get(s) not in {"failed", "uncertain"}
                }
            )
            vis |= (occluded_now & known)
        return vis

    def _deployment(self):
        if self.deployment is None:
            self.deployment = _BoardDeployment(self.owner, self.context, self.controller, self.actor,
                                               self.brain, self.st, self.k, self.locked, self.same_rest)
        return self.deployment

    def _resolve_unread(self, seat):
        """Read an unknown card once. A summon or unreadable card still blocks its slot."""
        if self.st.in_promo_pick or not self.owner.read_manual_control().get("click_inspect_uncertain", True):
            return False
        o = self.owner
        for item, area, lock in ((False, "unknown_bench", "bench"), (True, "unknown_bag", "equip_bag")):
            if lock in self.locked:
                continue
            for slot in seat.state[area]:
                key = (area, slot)
                if key in self._unreadable or (not item and slot in o.live_bench_summon_slots):
                    continue
                slot_occluded = bool(
                    item
                    and any(
                        int(getattr(r, "slot", -1)) == slot and getattr(r, "occluded", False)
                        for r in getattr(o, "_last_equip_readings", ())
                    )
                )
                if slot_occluded:
                    has_evidence = (
                        slot in getattr(o, "_occluded_equip_probe_slots", ())
                        or slot in getattr(o, "_confirmed_occluded_equip_slots", ())
                        or slot in o._inspected_equip_cache
                    )
                    if not has_evidence:
                        continue
                rd = self._read({"slot": slot}, item=item, discover=True)
                self._unreadable.add(key)
                if item and rd and rd.kind == "equipment" and rd.name in self.brain.gear and rd.confidence >= 0.80 and rd.panel_opened is not False:
                    o._inspected_equip_cache[slot] = rd
                    o._equip_inspect_status[slot] = "confirmed"
                    if hasattr(o, "_occluded_equip_probe_slots"):
                        o._occluded_equip_probe_slots.discard(slot)
                    if slot_occluded and hasattr(o, "_confirmed_occluded_equip_slots"):
                        o._confirmed_occluded_equip_slots.add(slot)
                        _safe_print(f"  [遮挡装备查名确认] 装备#{slot} -> 「{rd.name}」(置信度={rd.confidence:.2f})")
                elif item and slot_occluded and rd is not None and rd.panel_opened is False and not rd.name:
                    o._inspected_equip_cache.pop(slot, None)
                    o._equip_inspect_status.pop(slot, None)
                    if hasattr(o, "_confirmed_occluded_equip_slots"):
                        o._confirmed_occluded_equip_slots.discard(slot)
                    if hasattr(o, "_occluded_equip_probe_slots"):
                        o._occluded_equip_probe_slots.discard(slot)
                elif item and slot_occluded and rd is not None and rd.kind == "operator":
                    if hasattr(o, "_occluded_equip_probe_slots"):
                        o._occluded_equip_probe_slots.discard(slot)
                elif not item and rd and rd.kind == "operator" and rd.name in self.brain.ops:
                    o.live_bench_slots = [(s, n) for s, n in o.live_bench_slots if s != slot] + [(slot, rd.name)]
                    o.live_bench_meta[slot] = dict(name=rd.name, elite=bool(rd.elite), equips=list(rd.equips or ()),
                                                  source="detail_panel", inspect_status="confirmed",
                                                  confidence=rd.confidence, uncertain=False)
                elif not item and rd and rd.name and o.vision.get_summon_meta(rd.name):
                    o._record_bench_summon(slot, rd.name)
                # Closing details may move the camera. Never act on the old frame.
                return True
        return False

    def _snapshot(self, phase):
        o = self.owner
        o._last_live_state = self.st
        o._last_planned_units = self.brain.plan_board_deployment()
        o._save_ai_memory_snapshot(phase=phase, ui_scale=self.k, min_interval=0.0, preview=self._preview)

    @staticmethod
    def _shop_sig(st):
        return tuple((i, c.kind, c.name, c.bought) for i, c in sorted(st.shop_cards.items()))

    def _verify_previous(self, st):
        if self._pending_freeze:
            if st.frozen is not True:
                raise AlphaArkError("未确认冻结成功，不重复切换")
            self._pending_freeze = False
        if self._pending_refresh:
            balance, free, old = self._pending_refresh
            if st.in_promo_pick or st.money is None:
                raise AlphaArkError("刷新后无法确认余额")
            if free and st.money < balance:
                raise AlphaArkError("免费刷新后检测到扣款，请核对")
            if not free and st.money >= balance:
                raise AlphaArkError("刷新后未确认扣款，已阻止重复刷新")
            if self._shop_sig(st) == old and st.free_refreshes >= free:
                raise AlphaArkError("刷新后商品未更新，已阻止重复操作")
            self._pending_refresh = None
        if st.in_promo_pick and self._last_offer == self._shop_sig(st):
            raise AlphaArkError("晋升页面未变化，已阻止重复领牌")
        self._last_offer = None

    def reset_after_reconcile(self):
        """全盘对账自愈后清理本步暂态标记，避免旧状态误拦截下一轮模型决策。"""
        self._pending_freeze = False
        self._pending_refresh = None
        self._last_offer = None
        self._unreadable.clear()
        self._resolved.clear()
        self.deployment = None

    def step(self, actor, st, img, locked, blocked, map_id, same_rest, *, preview=False):
        self.actor, self.st, self.locked = actor, st, set(locked)
        self.deployment, self.same_rest = None, same_rest
        self._verify_previous(st)
        brain, o = self.brain, self.owner
        seat = brain.observe(o, st, locked, map_id=map_id)
        if not preview and self._resolve_unread(seat):
            return Step()
        if not preview and not st.in_promo_pick and "money" in locked:
            raise AlphaArkError("余额被手动锁定，无法核对连续交易，请先解除")
        effective_rejected = set(self._rejected_equips)
        if self._full_equip_targets:
            for bag_eq in seat.state["bag"]:
                eq_info = seat.identity(bag_eq["uid"])
                if eq_info["name"] not in TARGET_ITEMS and not o.vision.consumed_on_equip(
                    eq_info["name"], eq_info.get("elite", False)
                ):
                    for full_uid in self._full_equip_targets:
                        effective_rejected.add((eq_info["slot"], full_uid))
        choice = brain.decide(seat, st, locked=locked, blocked=blocked,
                              auto_equip=o.read_manual_control()["auto_equip"],
                              rejected_equips=effective_rejected)
        decision = brain.last_decision
        _safe_print(f"  [AlphaArk] R{seat.state['round']} {choice.label} | {decision['reason']} "
                    f"| #{decision['rank']} logit={decision['logit']:.3f}")
        if preview:
            if choice.kind == "end" and seat.state.get("tiles") and seat.state["board"]:
                brain.layout(seat)
            self.actions.append(choice.label)
            self._preview = dict(
                actions=self.actions, money=st.money, purchased_slots=[], input_count=0,
                planned=[dict(name=x.unit.name, col=x.col, row=x.row, facing=x.facing)
                         for x in brain.plan_board_deployment()],
                reason="只读预览。后续动作需重新读屏确认", decision=decision, placement=choice.placement,
            )
            self._snapshot("AlphaArk 只读预览")
            return Step()

        self._snapshot("AlphaArk · " + choice.label)
        self.check()
        if choice.kind == "end":
            if seat.unknown_board:
                raise AlphaArkError("有身份未确认的棋盘格，请核对后就绪")
            if not seat.state["board"]:
                raise AlphaArkError("没有确认已上场的干员，已阻止空场就绪")
            if "board" not in self.locked:
                self._reposition(seat)
            self.actions.append(choice.label)
            self.ended = True
            self._snapshot("AlphaArk · 等待就绪")
            return Step()
        if choice.kind in ("buy", "offer"):
            return self._purchase(choice, img, blocked)
        step = Step()
        if choice.kind == "refresh":
            self.current()
            actor.refresh_shop(shop_expanded=True, button_center=st.refresh_button_center)
            o._invalidate_after_recruitment_use("refresh")
            self._pending_refresh = (st.money, seat.state["free"], self._shop_sig(st))
            blocked.difference_update(range(ACT_BUY_START, ACT_BUY_START + 6))
            brain.record("refresh")
        elif choice.kind == "freeze":
            self.current()
            actor.toggle_freeze(shop_expanded=True, button_center=st.freeze_button_center)
            self._pending_freeze = True
            brain.record("freeze")
        elif choice.kind == "level":
            self.current()
            actor.upgrade_shop(shop_expanded=True, upgrade_center=st.upgrade_button_center,
                               already_pending=st.upgrade_pending)
            step.upgrade = dict(level=st.level, money=st.money, waits=0, spent=False, unchanged=0)
            brain.record("level")
        elif choice.kind == "field":
            self._field(seat.identity(choice.raw["uid"]), choice.placement)
        elif choice.kind in ("sell", "bench"):
            self._remove(seat.identity(choice.raw["uid"]), sale=choice.kind == "sell")
        elif choice.kind == "equip":
            eq_res = self._equip(seat.identity(choice.raw["item"]), seat.identity(choice.raw["target"]))
            if eq_res is _EQUIP_REJECTED:
                return Step()
            step.recruited = eq_res
        elif choice.kind == "link":
            brain.record("link", uid=choice.raw["source"], dest=choice.raw["target"])
        else:
            raise AlphaArkError(f"未识别的操作 {choice.kind}")
        self.actions.append(choice.label)
        self._snapshot("AlphaArk 已执行 · " + choice.label)
        return step

    def _purchase(self, choice, img, blocked):
        o, st, slot = self.owner, self.st, choice.slot
        card = st.shop_cards[slot]
        price = int(choice.raw.get("price", 0))
        purchase = _ShopPurchase(o, self.context, self.actor, self.frame, st, card, img, price, self.locked,
                                 None if card.kind == "operator" else list(o._last_detected_equip_occ))
        try:
            receipt = purchase.run()
        except _CardChangedBeforeTouch as exc:
            # 选卡前画面不一致不代表买不了。重读后仍无法核实同一张卡时暂停，
            # 禁止屏蔽模型首选后转而卖人。不同卡或已成功交易的卡独立计数。
            identity = (slot, card.kind, card.name, price)
            if identity in self._resolved:
                raise AlphaArkError(f"{exc}，复核仍不一致，未改选其他动作") from exc
            self._resolved.add(identity)
            _safe_print(f"  [选卡复核] {exc}，重新读取商店")
            return Step()
        finally:
            o._shop_inspect_cache.pop(slot, None)
            o._shop_inspect_status.pop(slot, None)
        self._resolved.clear()
        if not receipt.confirmed:
            blocked.add(ACT_BUY_START + slot)
            if receipt.full:
                if st.in_promo_pick:
                    raise AlphaArkError("晋升界面提示满员，未自动卖人")
                return Step()
            if st.in_promo_pick or not price:
                raise AlphaArkError("免费领取后卡面和库存无法确认，不重复点击")
            return Step(pending=purchase)
        purchase.commit(receipt, self.brain)
        self._unreadable.clear()
        self.actions.append(choice.label)
        if st.in_promo_pick:
            self._last_offer = self._shop_sig(st)
        self._snapshot("AlphaArk 成交 · " + choice.label)
        return Step(bought_operator=purchase.operator, money=st.money-price if receipt.debit else None)

    def _vacate(self, cell):
        o = self.owner
        o.occupied_board_cells.discard(cell)
        o.board_unit_records.pop(cell, None)
        meta = o.board_unit_meta.pop(cell, {})
        o._mark_board_cell_operated(cell, "", op_kind="vacate", round_num=self.st.round_num)
        return meta

    def _land(self, cell, p, face):
        o = self.owner
        o.occupied_board_cells.add(cell)
        o.board_unit_records[cell] = p["name"]
        o._set_board_unit_meta(cell, p["name"], elite=p["elite"], facing=face,
                               equips=[x["name"] for x in p["items"]], equip_items=p["items"],
                               source="alphaark", uncertain=False, confidence=1.0)
        o._mark_board_cell_operated(cell, p["name"], op_kind="alphaark", round_num=self.st.round_num)

    def _field(self, p, plan):
        slot, name = p["slot"], p["name"]
        o = self.owner
        if slot in o.live_bench_summon_slots:
            raise AlphaArkError("整备格已被召唤物占用")
        meta = o.live_bench_meta.get(slot, {})
        if meta.get("source") != "buy" and meta.get("inspect_status") != "confirmed":
            self._confirm(p)
        cell = tuple(plan["cell"])
        placed, occ, spawn = self._deployment().place(slot, name, cell, plan["dir"],
                                                       remaining=self.st.remaining_deploy)
        if placed is None:
            raise AlphaArkError(f"「{name}」的落点未确认，不重复拖动")
        o._consume_deployed_operator(slot, name, spawn)
        if occ is not None:
            o._last_detected_bench_occ = list(occ)
        self._land(placed, p, plan["dir"])
        self.brain.record("field", uid=p["uid"], dest=self.brain.board_uid(placed))
        self._unreadable.clear()
        if placed != cell:
            raise AlphaArkError(f"「{name}」实际落点 {placed} 与计划 {cell} 不同，已记录实落位置")

    def _remove(self, p, *, sale):
        """Verify the exact source, send one drag, require two consistent postconditions."""
        o, a = self.owner, self.actor
        src = tuple(p["cell"]) if "cell" in p else None
        if src is not None and (src in o.summon_board_cells or not o.match_map_id and "map_id" not in self.locked):
            raise AlphaArkError("棋盘来源或地图未确认")
        if src is None and (not sale or p["slot"] in o.live_bench_summon_slots):
            raise AlphaArkError("不能从该整备格撤回或出售")
        self._confirm(p, sale=sale)
        before = self.current()
        # Removing a summoner can also remove its own reserve tokens.
        # Only directly identified tokens may disappear with their owner.
        linked = {slot for slot, meta in o.live_bench_summon_slots.items()
                  if p["name"] in (meta.get("owners") or ())}
        hand = self._hand(before)
        if src is not None:
            dep = self._deployment()
            occupied = set(dep._grid_frame(before).scores)
            if src not in occupied:
                raise AlphaArkError("棋盘原位在操作前发生变化")
            if sale:
                a.sell_board_unit(*src, shop_expanded=True, unit_name=p["name"])
            else:
                empty = sorted(set(range(10)) - hand - {s for s, _ in o.live_bench_slots})
                if not empty:
                    raise AlphaArkError("撤回前未确认有空余整备格")
                a.recall_from_board(*src, empty[-1], shop_expanded=True, unit_name=p["name"])
        else:
            if p["slot"] not in hand:
                raise AlphaArkError("出售前整备格已发生变化")
            a.sell_bench_unit(p["slot"], shop_expanded=True)
        ignore_bench = set(o.live_bench_summon_slots) - (set() if src is not None else {p["slot"]})
        allow_vanish: set[tuple[int, int]] = set()
        if src is not None:
            allow_vanish.add(src)
            if src[1] > 0:
                src_above = (src[0], src[1] - 1)
                if (src_above not in o.board_unit_records
                        and src_above not in o.occupied_board_cells
                        and src_above not in o.summon_board_cells):
                    allow_vanish.add(src_above)
        previous = None
        dest = None
        last_img = None
        last_visible: set[tuple[int, int]] = set()
        need_below_verify = False
        sale_triggered_promo = False
        self._last_current_promo = False
        for _ in range(6):
            a._sleep(180)
            img = (
                self.current(wait_expand=True, allow_promo=sale)
                if "current" not in self.__dict__
                else self.current()
            )
            if img is None:
                previous = None
                continue
            last_img = img
            if sale and getattr(self, "_last_current_promo", False):
                if previous == ("promo",):
                    sale_triggered_promo = True
                    break
                previous = ("promo",)
                continue
            after = self._hand(img)
            # 仅忽略已知召唤物的帧间闪现重现（after - hand），不放过非关联召唤物的异常消失（hand - after）
            after_eff = after - ((after - hand) & ignore_bench)
            below_overlap = False
            if src is not None:
                visible = set(dep._grid_frame(img).scores)
                last_visible = visible
                gone_cleanly = (occupied - allow_vanish <= visible <= occupied - {src})
                below_overlap = (
                    not gone_cleanly
                    and visible == occupied
                    and (src[0], src[1] + 1) in occupied
                    and o.read_manual_control().get("click_inspect_uncertain", True)
                )
                if not (gone_cleanly or below_overlap):
                    previous = None
                    continue
            added = after_eff - hand
            if not sale:
                ok = len(added) == 1 and hand - after_eff <= linked
                if ok:
                    dest = next(iter(added))
            else:
                expected = hand if src is not None else hand - {p["slot"]}
                balance = o.vision.read_money(self.context, img, k=self.k)
                ok = (after_eff <= expected and expected - after_eff <= linked
                      and balance is not None and balance > self.st.money)
                # Ethan can immediately replace himself. Verify the credit and the
                # replacement separately. Never sell twice just because the slot is full.
                if p["name"] == "伊桑" and balance is not None and balance > self.st.money:
                    ok |= expected <= after_eff and len(after_eff - expected) == 1
            if ok and below_overlap:
                rem_st = o.vision.read_state(self.context, img, read_shop=True, controls_only=True, k=self.k)
                rem_now = getattr(rem_st, "remaining_deploy", None)
                if rem_now is None or self.st.remaining_deploy is None or rem_now != self.st.remaining_deploy + 1:
                    ok = False
            obs_key = (after_eff, below_overlap)
            if ok and previous == obs_key:
                need_below_verify = below_overlap
                break
            previous = obs_key if ok else None
        else:
            raise AlphaArkError(f"「{p['name']}」离场结果无法确认，请手动核对，未重放操作")
        if need_below_verify and src is not None:
            pt_src = o.geo.board_cell_point(*src, a.w, a.h, shop_expanded=True)
            rd_src = o.inspect_point_via_detail(
                self.context, self.controller, a, pt_src,
                expected_kind="operator", before_image=last_img,
                shop_expanded=True, label=f"离场空位核对{src}",
                avoid_cells=last_visible | o.occupied_board_cells,
            )
            if not (rd_src.panel_opened is False and not rd_src.name):
                raise AlphaArkError(f"「{p['name']}」离场结果无法确认，请手动核对，未重放操作")
            _safe_print(f"  [离场复核] 「{p['name']}」已离开 {src}（下方邻格角标延伸导致原格仍亮，详情核对为空）")
        if sale_triggered_promo:
            if src is not None:
                self._vacate(src)
            else:
                o._consume_bench_slot(p["slot"])
            _safe_print(f"  [离场触发选卡] 卖出「{p['name']}」后弹出免费选卡页，已记账并交由模型选卡")
            o._rebuild_unit_equipped_items(p["name"])
            self.brain.record("sell", uid=p["uid"], dest=None)
            return
        if src is not None:
            self._vacate(src)
        else:
            o._consume_bench_slot(p["slot"])
        for slot in (hand - after) & linked:
            o.live_bench_summon_slots.pop(slot, None)
            o._consume_bench_slot(slot)
        o._last_detected_bench_occ = sorted(after)
        if dest is not None:
            o.live_bench_summon_slots.pop(dest, None)
            o.live_bench_slots = [(s, n) for s, n in o.live_bench_slots if s != dest] + [(dest, p["name"])]
            o.live_bench_meta[dest] = dict(name=p["name"], elite=p["elite"], equips=[i["name"] for i in p["items"]],
                                           equip_items=p["items"], source="alphaark", uncertain=False, confidence=1.0)
        o._rebuild_unit_equipped_items(p["name"])
        self.brain.record("sell" if sale else "bench", uid=p["uid"], dest=100 + dest if dest is not None else None)
        self._unreadable.clear()

    def _equip(self, eq, tgt):
        o, slot, name = self.owner, eq["slot"], eq["name"]
        recruit = name in TARGET_ITEMS
        consumable = recruit or o.vision.consumed_on_equip(name, eq["elite"])
        o._check_auto_input("auto_equip")
        self._confirm(eq, item=True)
        rd_tgt = self._confirm(tgt)
        if not consumable and tgt["uid"] in self._full_equip_targets:
            self._rejected_equips.add((slot, tgt["uid"]))
            max_eq = 6 if tgt["name"] == "暴躁铁皮" else 2
            eqs_now = list(getattr(rd_tgt, "equips", None) or ())
            _safe_print(
                f"  [穿装预拦] 查名确认「{tgt['name']}」已穿戴 {eqs_now or f'满{max_eq}件'}，"
                f"跳过拖动装备 #{slot}「{name}」并交由模型选下一候选"
            )
            return _EQUIP_REJECTED
        img = self.current()
        bag = self._bag(img)
        if slot not in bag:
            raise AlphaArkError("穿装前装备槽已变动")
        cell = tuple(tgt["cell"]) if "cell" in tgt else None
        if cell is None and tgt["slot"] not in self._hand(img):
            raise AlphaArkError("穿装目标的整备格已改变")
        result = o._checked_equip_drag(
            self.context, self.controller, self.actor, slot, cell, sorted(bag),
            expanded=True, scale=self.k, locked=False, recruitment=recruit,
            bench_slot=tgt.get("slot"), allow_promo_after_drag=consumable,
            allow_occluded_slot=True,
        )
        if result is None:
            raise AlphaArkError(f"未能确认「{name}」是否消耗，不转移目标或重复使用")
        shifted_rd = None
        ghost_slot = False
        occluded_after = bool(getattr(o, "_last_equip_drag_occluded_after", False))
        if slot in result[1]:
            # 装备格仍在视觉占用列表中存在三种真实情况（或拖后被前方整备干员遮挡需点查核验）：
            # 1) 目标已满 2 件/不可装备被真正拒收（该格仍是原装备）；
            # 2) 原装备已成功消耗，相邻装备顺移补位到本槽（该格已是另一件装备）；
            # 3) 原装备已成功消耗，但下方整备干员/召唤物角标造成伪占用或遮挡（该格已无装备详情）。
            rd_after = None
            if (o.read_manual_control().get("click_inspect_uncertain", True)
                    and getattr(result[0], "ndim", 0) == 3):
                rd_after = o._inspect_equip_slot_via_detail(
                    self.context, self.controller, self.actor, slot,
                    before_image=result[0], shop_expanded=True,
                    label=f"穿装后核对装备#{slot}",
                    avoid_cells=set(o.occupied_board_cells) | set(o.board_unit_records),
                    occluded=occluded_after,
                )
            if occluded_after and rd_after is not None and rd_after.kind == "operator":
                raise AlphaArkError(f"未能确认「{name}」是否消耗，不转移目标或重复使用")
            still_same = (
                rd_after is None
                or (rd_after.kind == "equipment" and rd_after.name == name and rd_after.confidence >= 0.80)
            )
            if still_same:
                self._rejected_equips.add((slot, tgt["uid"]))
                if not consumable and getattr(o, "_last_equip_replace_dismissed", False):
                    self._full_equip_targets.add(tgt["uid"])
                    _safe_print(
                        f"  [穿装拒收] 装备 #{slot}「{name}」拖向满装干员「{tgt['name']}」弹出替换确认，"
                        f"本回合屏蔽该满装目标的所有永久装备并交由模型选下一候选"
                    )
                else:
                    _safe_print(
                        f"  [穿装拒收] 装备 #{slot}「{name}」拖向「{tgt['name']}」后两帧仍在原槽"
                        f"（目标可能已满 2 件或不可装备），本回合屏蔽该配对并交由模型选下一候选"
                    )
                return _EQUIP_REJECTED
            if (rd_after.kind == "equipment" and rd_after.name
                    and rd_after.name in self.brain.gear
                    and rd_after.confidence >= 0.80 and rd_after.panel_opened is not False):
                shifted_rd = rd_after
                _safe_print(
                    f"  [穿装补位] 装备 #{slot} 原「{name}」已消耗，顺移新装备为「{rd_after.name}」"
                )
            elif rd_after.panel_opened is False or not rd_after.name:
                ghost_slot = True
                _safe_print(
                    f"  [穿装伪占确认] 装备 #{slot} 原「{name}」已消耗（格位无装备详情，疑似下方角标伪占或遮挡清空）"
                )
            else:
                raise AlphaArkError(f"未能确认「{name}」是否消耗，不转移目标或重复使用")
        self._rejected_equips = {pair for pair in self._rejected_equips if pair[0] != slot}
        if shifted_rd is not None:
            occluded_now = {
                int(r.slot)
                for r in getattr(o, "_last_equip_readings", ())
                if getattr(r, "occluded", False)
            }
            other_slots = (
                set(o._inspected_equip_cache)
                | set(getattr(o, "_confirmed_occluded_equip_slots", ()))
            ) - {slot}
            for os_i in other_slots:
                o._inspected_equip_cache.pop(os_i, None)
                o._equip_inspect_status.pop(os_i, None)
                if hasattr(o, "_confirmed_occluded_equip_slots"):
                    o._confirmed_occluded_equip_slots.discard(os_i)
                if os_i in occluded_now and hasattr(o, "_occluded_equip_probe_slots"):
                    o._occluded_equip_probe_slots.add(os_i)
            o._inspected_equip_cache[slot] = shifted_rd
            o._equip_inspect_status[slot] = "confirmed"
            if hasattr(o, "_occluded_equip_probe_slots"):
                o._occluded_equip_probe_slots.discard(slot)
            if occluded_after and hasattr(o, "_confirmed_occluded_equip_slots"):
                o._confirmed_occluded_equip_slots.add(slot)
                o._last_detected_equip_occ = [s for s in result[1] if s != slot]
            else:
                o._last_detected_equip_occ = list(result[1])
        else:
            o._consume_equipped_slot(slot)
            o._last_detected_equip_occ = [s for s in result[1] if s != slot] if (ghost_slot or occluded_after) else list(result[1])
        if consumable:
            o._invalidate_after_recruitment_use(name)
        else:
            if cell is not None:
                o._record_cell_equipped(cell, tgt["name"], name, elite=eq["elite"])
            else:
                meta = o.live_bench_meta.setdefault(tgt["slot"], {"name": tgt["name"]})
                items = [*tgt["items"], dict(name=name, elite=eq["elite"])]
                meta.update(equips=[x["name"] for x in items], equip_items=items)
        self.brain.record("equip")
        self._unreadable.clear()
        if ghost_slot:
            self._unreadable.add(("unknown_bag", slot))
        return name if recruit else None

    def _reposition(self, seat):
        """Follow the original layout. A vacant legal buffer can break a cycle or turn a unit."""
        layout = self.brain.layout(seat)
        _safe_print(f"  [AlphaArk 摆位] {layout['source']} 候选评分 {layout['scored']} 组")
        targets = {x["uid"]: (tuple(x["cell"]), x["dir"]) for x in layout["plan"]}
        pos = {uid: tuple(seat.identity(uid)["cell"]) for uid in targets}
        pending = {uid for uid, (cell, face) in targets.items()
                   if pos[uid] != cell or seat.identity(uid)["dir"] != face}
        if not pending:
            return
        # 第一手也可能因遮挡被拦截，在触控前就保存本次模型计划。
        self._snapshot("AlphaArk · 换位计划")
        dep, o = self._deployment(), self.owner
        legal = {(c, r) for c, r, _ in seat.state["tiles"]}
        destinations = {cell for cell, _ in targets.values()}
        buffered = set()
        while pending:
            self.check()
            occupied = set(pos.values()) | set(o.occupied_board_cells) | set(o.summon_board_cells)
            moves = [(u, targets[u][0]) for u in sorted(pending) if targets[u][0] not in occupied]
            if moves:
                uid, dest = moves[0]
                pending.remove(uid)
            else:
                free = legal - occupied - destinations - dep.visual_blocks()
                move = next(((u, cell) for u in sorted(pending - buffered) for cell in sorted(free)
                             if o._operator_tile_allowed(self.brain, seat.identity(u)["name"], cell)), None)
                if not move:
                    missing = "、".join(seat.identity(u)["name"] for u in sorted(pending))
                    note = f"「{missing}」缺少换位空格，保留原位和朝向"
                    self._placement_notes.append(note)
                    _safe_print(f"  [AlphaArk] {note}")
                    break
                uid, dest = move
                buffered.add(uid)
            p, source, direction = seat.identity(uid), pos[uid], targets[uid][1]
            if o.board_unit_records.get(source) != p["name"]:
                raise AlphaArkError("换位前原格与计划不一致")
            landed, _, _ = dep.place(None, p["name"], dest, direction, source=source)
            if landed is None:
                if dep.move_blocked:
                    raise AlphaArkError(f"「{p['name']}」{source} → {dest} 换位前检查未通过，未拖动。{dep.move_blocked}")
                raise AlphaArkError(f"换位后未确认「{p['name']}」{source} → {dest} 落点，未重试")
            self._vacate(source)
            self._land(landed, p, direction)
            pos[uid] = landed
            # 一次规划可能需要多次换位，包括中转格。每次实落后立刻保存，
            # 后续某一步停止时，工作台仍能呈现已核实的站位。
            self._snapshot(f"AlphaArk · 换位确认「{p['name']}」{source} → {landed} {direction}")
            if landed != dest:
                raise AlphaArkError("换位实落格与目标不同，请核对")
            self.actions.append(f"换位「{p['name']}」{source} → {dest} {direction}")
