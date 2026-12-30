"""缪尔赛思买后即卖。抓包核对新增实体，纯识图核对新增格和详情。"""
from __future__ import annotations

from .packet_receipts import operator_ids, sale_entity

MUELSYSE = "缪尔赛思"
STAND_IN = "郁金香"


def enabled(control: dict) -> bool:
    return (control.get("auto_sell_muelsyse", True) is True
            and not control.get("paused") and not control.get("pending_commands")
            and not control.get("control_unavailable"))


def matches(name: str, entry: dict, aliases: dict | None = None) -> bool:
    """补位只认本局协议身份，不从 OCR 的中文名推测。条目明确否定时地图不能覆盖。"""
    if entry.get("is_summon") or entry.get("uncertain"):
        return False
    marked = entry.get("is_stand_in")
    canonical = entry.get("canonical_name")
    if name == MUELSYSE:
        return marked is not True and canonical in (None, "", MUELSYSE)
    if name != STAND_IN or marked is False:
        return False
    mapped = (aliases or {}).get(name)
    if (canonical and canonical != MUELSYSE) or (mapped and mapped != MUELSYSE):
        return False
    return (marked is True and canonical == MUELSYSE) or mapped == MUELSYSE


def new_slot(before, after) -> int | None:
    old, current = set(before), set(after)
    added = current - old
    if len(added) != 1 or not old < current or not current <= set(range(10)):
        return None
    return next(iter(added))


def pending_merge(purchase, name: str) -> bool:
    """第三张可能先短暂出现在整备区，之后才合成精锐。"""
    copies = (*purchase.bench.values(), *purchase.board.values())
    return sum(c.get("name") == name and not c.get("elite") and not c.get("is_summon")
               for c in copies) >= 2


def packet_target(purchase, state) -> tuple[int, str, int] | None:
    """已确认买入后，检查同一回合唯一新增的普通干员。原有同名副本不参与候选。"""
    card = purchase.shop.get(purchase.slot) or {}
    name = card.get("name")
    if (purchase.kind != "buy" or purchase.rejected or card.get("kind") != "operator" or card.get("bought")
            or not matches(name, card, state.stand_in_map) or pending_merge(purchase, name)
            or (purchase.epoch, purchase.round, purchase.seat) != (state.match_epoch, state.round_num, state.my_seat)
            or not state.round_num or type(state.money) is not int
            or state.is_battle or state.is_ready or state.is_spectating
            or state.decision_active or not (state.is_rest_phase or state.in_promo_pick)):
        return None
    slot = new_slot(purchase.bench, state.bench_units)
    if slot is None:
        return None
    unit = state.bench_units[slot]
    if (unit.get("name") != name or not matches(name, unit, state.stand_in_map)
            or unit.get("elite") or unit.get("equips") or unit.get("equip_items")):
        return None
    # 新买的同名副本可能落在棋盘，旧副本退回新增格。只比卡名或空槽会卖掉旧干员。
    if (purchase.board != state.board_units or purchase.board_entity_ids != state.board_entity_ids
            or purchase.overflow_before.keys() != state.overflow_entity_ids
            or any(state.bench_units.get(i) != old
                   or state.bench_entity_ids.get(i) != purchase.bench_entity_ids.get(i)
                   for i, old in purchase.bench.items())):
        return None
    before = operator_ids(purchase.bench, purchase.bench_entity_ids, purchase.board, purchase.board_entity_ids)
    after = operator_ids(state.bench_units, state.bench_entity_ids, state.board_units, state.board_entity_ids)
    uid = sale_entity(state, slot=slot, name=name)
    if (uid is None or before is None or after is None or after - before != {uid}
            or uid in purchase.bench_entity_ids.values() or uid in purchase.overflow_before):
        return None
    return slot, name, uid


def label(slot: int, name: str) -> str:
    title = name if name == MUELSYSE else f"{name}（补位→{MUELSYSE}）"
    return f"买后即卖 · 整备 #{slot}「{title}」"


def sell_from_screen(owner, context, actor, capture, *, name, slot, before, money, turn,
                     actions, log, can_touch=None, verified_detail=None) -> int | None:
    """纯识图只查新增格，抓包复核优先复用同一次详情。售后核对空位和回款，不重发。"""
    from .drag_shop import OcrDragShop

    if (context is None or actor.dry_run or turn is None
            or slot in before or slot not in range(10) or slot in owner.live_bench_summon_slots):
        return None
    # OCR 不携带编号。原有同名副本可能刚移入新增格，点击详情也无法区分。
    board = getattr(owner, "board_unit_records", {})
    bench = getattr(owner, "live_bench_slots", ())
    if ((isinstance(board, dict) and name in board.values())
            or (isinstance(bench, (list, tuple)) and any(i in before and nm == name for i, nm in bench))):
        log(f"[买后即卖] 原阵容已有同名「{name}」，无法区分新旧，保留")
        return None
    expected = set(before) | {slot}
    vis = owner.vision

    def permitted():
        control = owner.read_manual_control()
        return (enabled(control) and control.get("click_inspect_uncertain", True)
                and (can_touch is None or can_touch()))

    def observe(frame):
        if (frame is None or not getattr(frame, "size", 0)
                or frame.shape[:2] != (actor.h, actor.w) or vis.has_detail_panel(frame)):
            return None
        with vis.same_frame_ocr(context, frame):
            state = vis.read_state(context, frame, k=actor.k, read_shop=False, controls_only=True,
                                   preserve_camera=True, read_covenants=False)
            # 只读阶段时 read_state 不解析商店开合和余额，必须从同一帧另读。
            if (not state.is_rest_phase or state.is_battle or state.is_ready
                    or owner._state_round_token(state) != turn
                    or not vis.is_shop_expanded(context, frame, k=actor.k)):
                return None
            occupied = set(vis.detect_occupied_bench_slots(frame, k=actor.k))
            return state, occupied, vis.read_money(context, frame, k=actor.k)

    if not permitted():
        return None
    detail = verified_detail
    if detail is None:
        first = capture()
        seen = observe(first)
        if seen is not None and money is None:
            # 免费领取动画可能挡住原余额。只用领取后、查名前后都一致的读数。
            money = seen[2]
        if seen is None or money is None or seen[1:] != (expected, money):
            log(f"[买后即卖] 整备 #{slot} 或余额尚未确认，未出售")
            return None
        point = owner.geo.bench_slot_point(slot, actor.w, actor.h, shop_expanded=True, k=actor.k)
        owner._check_auto_input("click_inspect_uncertain")
        if not permitted():
            return None
        detail = owner.inspect_point_via_detail(
            context, actor.ctrl, actor, point, expected_kind="operator", before_image=first,
            shop_expanded=True, label=f"买后即卖整备#{slot}", retry_blank_operator=True, retry_operator_level=True,
        )
        actor._sleep(240)
    if (not detail or detail.panel_opened is not True or detail.kind != "operator"
            or detail.name != name or detail.confidence < .85 or detail.elite != 0 or detail.equips):
        log(f"[买后即卖] 整备 #{slot} 未确认是无装备的普通「{name}」，保留")
        return None

    seen = observe(capture())
    if seen is None or money is None or seen[1:] != (expected, money) or not permitted():
        log("[买后即卖] 查名后画面或设置已变化，未出售")
        return None
    owner._check_auto_input("auto_sell_muelsyse")
    text = label(slot, name)
    log(f"[识图动作] {text}")
    # 购买可能刚好结束了免费三选一，不能沿用购买前的商店状态。
    previous = actor.drag_view
    try:
        actor.drag_view = OcrDragShop(owner, context, seen[0])
        actor.sell_bench_unit(slot, shop_expanded=True)
    finally:
        actor.drag_view = previous
    actions.append(text)
    last = None
    for _ in range(6):
        actor._sleep(180)
        seen = observe(capture())
        if seen is None or seen[1] != set(before) or seen[2] != money + 1:
            last = None
            continue
        if seen[2] == last:
            log(f"[买后即卖确认] 整备 #{slot} 已空，余额 {money} → {last}")
            return last
        last = seen[2]
    owner._pause_for_verification(f"「{name}」买后即卖结果待核对，未重发出售")
