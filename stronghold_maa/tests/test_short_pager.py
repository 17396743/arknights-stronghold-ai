"""实机 R7 / R10 寻呼模块，卡池不足三人时也走免费招募。"""
import cv2
import numpy as np
import pytest

from agent import classic_shop
from agent.geometry import PixelRect
from agent.packet_fast import PacketEvent, PacketMatchState
from test_live_guards import game  # shared offline device fixture


def _send(s, msg, cards, bag, *, kind="round_sync", **extra):
    p = dict(source_msg=msg, round_num=7, is_rest_phase=True, is_battle=False,
             shop_cards=cards, equip_bag=bag, in_promo_pick=False)
    p.update(extra)
    s.apply_event(PacketEvent(seq=s.last_seq + 1, ts=1., kind=kind, payload=p))


PAGER = dict(slot=4, name="寻呼模块", occupied=True)
CARDS = [dict(slot=i, name=n, price=0, kind="operator") for i, n in ((4, "卡达"), (5, "艾雅法拉"))]


@pytest.mark.parametrize("count", (1, 2))
def test_pager_short_supply_retransmit_then_restore(count):
    s = PacketMatchState()
    _send(s, 302, [dict(CARDS[0], price=2)], [PAGER])
    _send(s, 306, CARDS[-count:], [])
    assert s.in_promo_pick and set(s.shop_cards) == set(range(6 - count, 6))
    _send(s, 306, CARDS[-count:], [])
    assert s.in_promo_pick
    _send(s, 306, [dict(CARDS[0], price=2)], [])
    assert not s.in_promo_pick


@pytest.mark.parametrize("opts", [
    dict(bag=[PAGER]), dict(msg=302), dict(round_num=8), dict(incremental=True),
    dict(cards=[CARDS[0]]), dict(cards=[dict(CARDS[1], price=1)]),
    dict(cards=[dict(CARDS[1], kind="equipment")]),
    dict(cards=[dict(CARDS[1], locked=True)]), dict(cards=[dict(CARDS[1], uncertain=True)]),
    dict(is_ready=True), dict(is_battle=True),
])
def test_pager_does_not_convert_normal_sales(opts):
    s = PacketMatchState()
    _send(s, 302, [], [PAGER])
    _send(s, **dict(dict(msg=306, cards=CARDS, bag=[]), **opts))
    assert not s.in_promo_pick


@pytest.mark.parametrize("n", (1, 2))
def test_pager_needs_disabled_buttons_and_empty_slots(n):
    pitch = classic_shop.TAG_PITCH
    tags = np.zeros((66, 7 * pitch, 3), np.uint8)
    for i in range(7-n, 7):
        cv2.ellipse(tags, (i*pitch + pitch//2, 33), (15, 17), 0, 0, 360, (191, 247, 35), 3)
    image = np.zeros((300, 696, 3), np.uint8)
    cards = [PixelRect(i * 116, 156, 116, 144) for i in range(6)]
    ctrl = PixelRect(0, 0, 316, 156)
    for c in cards[:6-n]:
        for x in range(34, 82, 6):
            image[223:231, c.x+x:c.x+x+2] = 74
    def count():
        return classic_shop.short_free_pick(image, cards, ctrl, tags)
    assert not classic_shop.free_pick(tags)
    for val in (235, 120):
        image[78:106, :, :] = val
        for x in (20, 178):
            image[78:106, x:x+24] = 24
        assert count() == (n if val == 120 else 0)
    image[220:235, cards[5-n].x:cards[5-n].x+116] = 0
    assert count() == 0


@pytest.mark.parametrize("slot,slots", [(5, {5}), (5, {4, 5}), (4, {4, 5})])
@pytest.mark.parametrize("fault", [
    "", "other_name", "panel_missing", "inexact", "weak", "not_operator", "changed_zero_slots",
    "ordinary_shop", "money", "other_price", "other_uncertain", "other_missing", "swapped",
    "extra", "already_bought", "layout", "ready", "round", "different_page", "takeover",
])
def test_short_pager_confirm_checks_target_and_untouched_columns(game, slot, slots, fault):
    from copy import deepcopy
    from unittest.mock import Mock
    from agent.main import _AutoInputStopped, _CardChangedBeforeTouch
    from agent.vision import DetailPanelReading, ShopSlotReading
    from test_live_guards import _r3_purchase

    ctrl, _, fake = game
    purchase, normal, selected, _ = _r3_purchase(game, name="灰喉", slot=slot, promo=True, price=0)
    state = purchase.state
    rect = ctrl.geo.shop_card_rect(slot, 1280, 720, 1.0, theme="terminal")
    purchase.card.norm_rect = rect.to_norm_rect(1280, 720)
    purchase.card.tap_point = (rect.center.x, rect.center.y)
    state.short_free_slots = frozenset(slots)
    other = next(iter(slots - {slot}), None)
    if other is not None:
        state.shop_cards[other] = ShopSlotReading(other, "奥斯塔", "operator", price=0)
    view = deepcopy(state)
    del view.shop_cards[slot]  # The confirmation button covers only the selected title.
    if fault == "changed_zero_slots":
        view.short_free_slots -= {slot}
    elif fault == "ordinary_shop":
        view.in_promo_pick = False
    elif fault == "money":
        view.money -= 1
    elif fault in ("other_price", "other_uncertain", "other_missing", "swapped", "already_bought"):
        col = other if other is not None else slot
        if fault == "other_missing":
            if other is not None:
                del view.shop_cards[other]
            else:
                view.short_free_slots = frozenset({4})
        else:
            c = view.shop_cards.setdefault(col, deepcopy(state.shop_cards[col]))
            if fault == "other_price":
                c.price = 1
            elif fault == "other_uncertain":
                c.uncertain = True
            elif fault == "swapped":
                c.name = "慕斯"
            else:
                c.bought = True
    elif fault == "extra":
        view.shop_cards[3] = ShopSlotReading(3, "卡达", "operator", price=0)
    elif fault == "layout":
        view.shop_layout_conflict = "免费选牌位置与卡框不符"
    elif fault == "ready":
        view.is_ready = True
    elif fault == "round":
        view.round_num += 1
    elif fault == "different_page":
        view.free_equipment_slots = frozenset(range(6))

    def detail(*args, **kwargs):
        if fault == "takeover":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        return DetailPanelReading(
            "慕斯" if fault == "other_name" else "灰喉",
            "equipment" if fault == "not_operator" else "operator",
            0.8 if fault == "weak" else 1.0,
            panel_opened=fault != "panel_missing", exact_title=fault != "inexact",
        )

    v = ctrl.vision
    v.read_detail_panel = Mock(side_effect=detail)
    v._has_free_pick_prices = Mock(side_effect=AssertionError("不得要求三张免费卡"))
    v.read_state = Mock(return_value=state)
    purchase._verify_ocr_reward(normal, confirming=False)
    assert "confirming_short_slot" not in v.read_state.call_args.kwargs
    v.read_detail_panel.assert_not_called()
    v.read_state.return_value = view
    blocked = _AutoInputStopped if fault in ("ready", "round") else _CardChangedBeforeTouch
    with pytest.raises(blocked):
        purchase._verify_ocr_reward(selected, confirming=False)
    if fault:
        with pytest.raises(_AutoInputStopped):
            purchase._verify_ocr_reward(selected, confirming=True)
    else:
        purchase._verify_ocr_reward(selected, confirming=True)
        v.read_detail_panel.assert_called_once()
    assert v.read_state.call_args.kwargs["confirming_short_slot"] == slot
    assert not fake.clicks
