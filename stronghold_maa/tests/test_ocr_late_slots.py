"""Regression tests for stale reward banners, skipped slots and moving bench geometry."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.geometry import StrongholdGeometry
from agent.main import _AutoInputStopped, _CardChangedBeforeTouch
from agent.onnx_brain import resolve_data_dir
from agent.vision import OcrBox, ShopSlotReading, StrongholdVision
from test_live_guards import _r3_purchase, game, screen


@pytest.fixture
def vision():
    data = resolve_data_dir()
    return StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)


def _read(vision, labels, *, ready="请选择奖励", price=None, stage=14, size=(1280, 720), k=1.0,
          image=None, banner=None, theme="closure"):
    w, h = size
    geo = vision.geo
    if image is None:
        image = np.full((h, w, 3), 36, np.uint8)

    def recognize(_, rect):
        if rect == geo.roi_top_banner(w, h):
            return [OcrBox(banner or f"回合{stage}休整", round(w*.37), 12, 161, 26)]
        if rect == geo.roi_ready_button(w, h):
            return [OcrBox(ready, round(w*.89), 89, 100, 26)]
        if rect == geo.roi_shop_strip(w, h):
            cards = [OcrBox(name, x-22, round(h*.92), 44, 20) for x, name in labels]
            if price is not None:
                cards.append(OcrBox(str(price), labels[0][0]+round(w*.024), round(h*.755), 18, 22))
            return cards
        if rect.x > w*.8 and rect.y > h*.8:
            return [OcrBox("收起", round(w*.90), round(h*.90), 50, 26)]
        return []

    vision._custom_ocr_fn = recognize
    return vision.read_state(None, image, theme=theme, k=k)


_RIGHT = [(690, "耶拉"), (848, "青枳"), (1014, "车尔尼")]


@pytest.mark.parametrize("labels,price", [
    ([(194, "可靠怀表")], 2),
    ([(194, "可靠怀表")], None),
    ([(194, "可靠怀表"), *_RIGHT], None),
    ([(194, "可靠怀表"), *_RIGHT[1:]], None),
    (_RIGHT[:1], 2),
    (_RIGHT, 3),
    ([(660, "青枳"), (721, "车尔尼")], None),
])
def test_transitional_shelf_cannot_turn_a_paid_card_into_a_free_pick(vision, labels, price):
    state = _read(vision, labels, price=price)
    assert state.in_promo_pick and not state.shop_cards
    assert state.shop_layout_conflict and not state.shop_slot_visuals


@pytest.mark.parametrize("indices", [(0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2)])
@pytest.mark.parametrize("stage", [5, 11, 14])
def test_ocr_never_packs_surviving_reward_labels_to_the_left(vision, indices, stage):
    state = _read(vision, [_RIGHT[i] for i in indices], stage=stage)
    assert state.in_promo_pick
    assert {s: (card.name, card.tap_point[0], card.price) for s, card in state.shop_cards.items()} == {
        i+3: (_RIGHT[i][1], _RIGHT[i][0], 0) for i in indices
    }


def test_regular_left_equipment_keeps_its_real_slot_and_price(vision):
    state = _read(vision, [(194, "可靠怀表")], ready="准备就绪", price=2)
    assert not state.in_promo_pick
    assert state.shop_cards[0].price == 2 and state.shop_cards[0].name == "可靠怀表"


def test_explicit_centered_three_card_row_is_not_a_broken_normal_shelf(vision):
    row = [(450, "幽灵鲨"), (665, "灰喉"), (885, "霜叶")]
    state = _read(vision, row, ready="准备就绪", banner="回合 3 晋升选择", theme="terminal")
    assert state.in_promo_pick
    assert [state.shop_cards[i].tap_point[0] for i in (3, 4, 5)] == [450, 665, 885]


@pytest.mark.parametrize("indices", [(3,), (4,), (5,), (3, 5), (4, 5), (3, 4, 5)])
def test_after_purchase_inference_preserves_slot_and_tap(game, indices):
    owner, _, _ = game
    state = screen(round_num=11)
    before = {}
    for s in indices:
        r = owner.geo.shop_card_rect(s, 1280, 720)
        before[s] = ShopSlotReading(s, _RIGHT[s-3][1], "operator", price=0,
                                    tap_point=(r.center.x-18, 630), norm_rect=r.to_norm_rect(1280, 720))
    state.shop_cards = before
    assert owner._restore_ocr_promo(state, list(before.values()), 1.0)
    assert state.in_promo_pick and set(state.shop_cards) == set(indices)
    for slot, card in state.shop_cards.items():
        assert card.tap_point == before[slot].tap_point and card.price == 0
        assert state.shop_slot_visuals[slot]["norm_rect"] == before[slot].norm_rect


@pytest.mark.parametrize("slot,x,price", [(0, 194, 0), (3, 194, 0), (4, 690, 0), (3, 690, 2), (5, 1014, None)])
def test_inference_never_guesses_from_a_bad_position_or_partial_unpriced_shop(game, slot, x, price):
    owner, _, _ = game
    card = ShopSlotReading(slot, "耶拉", "operator", price=price, tap_point=(x, 630))
    state = screen(shop_cards={slot: card}, round_num=11)
    assert not owner._restore_ocr_promo(state, [card], 1.0)
    assert not state.in_promo_pick and state.shop_cards == {slot: card} and card.price == price


@pytest.mark.parametrize("on_confirm", [False, True])
@pytest.mark.parametrize("fault", ["paid", "another", "moved", "mixed", "other_round", "not_free"])
def test_no_click_against_a_stale_promotion(game, on_confirm, fault):
    owner, _, fake = game
    purchase, normal, selected, _ = _r3_purchase(game, promo=True, price=0)
    fresh = replace(purchase.state, shop_cards={3: replace(purchase.card)})
    if fault == "paid":
        fresh.shop_cards[3].price = 2
    elif fault == "another":
        fresh.shop_cards[3].name = "陨星"
    elif fault == "moved":
        fresh.shop_cards[3].tap_point = (194, 632)
    elif fault == "mixed":
        fresh.shop_layout_conflict = "免费选牌位置与卡框不符"
    elif fault == "other_round":
        fresh.round_num += 1
    elif fault == "not_free":
        fresh.in_promo_pick = False
        fresh.shop_cards[3].price = None
    owner.vision.read_state = Mock(side_effect=lambda ctx, frame, **kw:
                                  purchase.state if frame is normal and on_confirm else fresh)
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected)
    with pytest.raises((_AutoInputStopped, _CardChangedBeforeTouch)):
        purchase.run()
    assert len(fake.clicks) == int(on_confirm)
    assert not owner.live_bench_slots


def test_transient_reward_mismatch_waits_for_a_fresh_shelf(game):
    owner, _, device = game
    old = screen(round_num=14, in_promo_pick=True, shop_layout_conflict="冲突")
    stable = screen(round_num=14)
    actor, capture = Mock(), Mock(side_effect=[device.image.copy(), device.image.copy()])
    owner.vision.read_state = Mock(side_effect=[old, stable])
    current, _ = owner._recheck_ocr_shop(object(), actor, capture, old, device.image, 1.0)
    assert current is stable and capture.call_count == 2
    actor.click.assert_not_called()


@pytest.mark.parametrize("problem", ["conflict", "battle", "round", "blank", "resize", "pause"])
def test_reward_recheck_stops_on_unsafe_frames(game, problem):
    owner, _, device = game
    old = screen(round_num=14, in_promo_pick=True, shop_layout_conflict="冲突")
    next_state = replace(old)
    actor = Mock()
    image = device.image.copy()
    if problem == "battle":
        next_state.is_battle = True
    elif problem == "round":
        next_state.round_num += 1
    elif problem == "blank":
        image = None
    elif problem == "resize":
        image = image[:360]
    elif problem == "pause":
        owner._check_auto_input = Mock(side_effect=_AutoInputStopped("接管"))
    capture = Mock(return_value=image)
    owner.vision.read_state = Mock(return_value=next_state)
    with pytest.raises(_AutoInputStopped):
        owner._recheck_ocr_shop(object(), actor, capture, old, device.image, 1.0)
    assert capture.call_count == (3 if problem == "conflict" else 0 if problem == "pause" else 1)
    actor.click.assert_not_called()

@pytest.mark.parametrize("start_shifted", [False, True])
@pytest.mark.parametrize("delayed", [False, True])
def test_bench_camera_switch_cannot_assign_a_neighbour_after_buy(game, monkeypatch, start_shifted, delayed):
    owner, _, fake = game
    geo = owner.geo
    shifted = start_shifted
    monkeypatch.setattr(geo, "_hand_shifted_right", lambda image, rect: shifted)
    geo.update_viewport_from_image(fake.image)
    purchase, _, _, bought = _r3_purchase(game)
    assert geo.bench_shifted_right(1280, 720) == start_shifted

    def scan(frame, **kw):
        geo.update_viewport_from_image(frame, **kw)
        return [9] if shifted == start_shifted else [8]

    owner.vision.detect_occupied_bench_slots.side_effect = scan
    shifted = not start_shifted
    if delayed:
        with pytest.raises(_AutoInputStopped):
            purchase.late_receipt(bought, replace(purchase.state, money=3))
    else:
        receipt = purchase._observe(bought, 1)
        assert receipt.debit and not receipt.confirmed and receipt.new_slot is None
        assert not receipt.unchanged
        shifted = start_shifted
        receipt = purchase._observe(bought, 2)
        assert receipt.confirmed and receipt.new_slot == 9
    assert not fake.clicks and not owner.live_bench_slots


@pytest.mark.parametrize("input_scale,actual_scale", [(1.0, 0.9), (0.9, 1.0)])
def test_detected_classic_scale_drives_same_frame_bench_check(vision, monkeypatch, input_scale, actual_scale):
    image = np.full((720, 1280, 3), 80, np.uint8)
    geo = vision.geo
    expected = geo.roi_hand_area(1280, 720, actual_scale)
    monkeypatch.setattr("agent.vision.classic_shop.panel_scale", lambda *a, **k: actual_scale)
    monkeypatch.setattr(geo, "_hand_shifted_right", lambda img, rect: rect == expected)
    state = vision.read_state(None, image, read_shop=False, k=input_scale)
    assert state.classic_ui_scale == actual_scale and geo.bench_shifted_right(1280, 720)

@pytest.mark.parametrize("k", [0.9, 1.0])
@pytest.mark.parametrize("size", [(960, 540), (1280, 720), (1920, 1080)])
@pytest.mark.parametrize("theme", ["terminal", "closure"])
def test_two_rightmost_rewards_across_scales(vision, k, size, theme):
    w, h = size
    cols = [vision.geo.shop_card_rect(s, w, h, k, theme=theme) for s in (4, 5)]
    labels = [(c.center.x, name) for c, name in zip(cols, ["青枳", "车尔尼"])]
    state = _read(vision, labels, stage=11, size=size, k=k, theme=theme)
    assert not state.shop_layout_conflict and sorted(state.shop_cards) == [4, 5]
    for s, box in zip((4, 5), cols):
        x, y = state.shop_cards[s].tap_point
        assert box.x <= x < box.x + box.w and box.y <= y < box.y + box.h


def test_unmatched_price_tag_blocks_free_placeholder(vision):
    # A selected card's confirmation button can obscure its original label.
    state = _read(vision, [(690, "Xz82x")], price=2)
    assert state.shop_layout_conflict and not state.shop_cards


@pytest.mark.parametrize("free_tags", [False, True])
def test_covered_card_needs_independent_evidence_at_confirmation(game, free_tags):
    owner, _, fake = game
    purchase, _, selected, _ = _r3_purchase(game, promo=True, price=0)
    owner.vision.read_state = Mock(return_value=replace(purchase.state, shop_cards={}))
    owner.vision._has_free_pick_prices = Mock(return_value=free_tags)
    if free_tags:
        purchase._verify_ocr_reward(selected, confirming=True)
    else:
        with pytest.raises(_AutoInputStopped):
            purchase._verify_ocr_reward(selected, confirming=True)
    with pytest.raises(_CardChangedBeforeTouch):
        purchase._verify_ocr_reward(selected, confirming=False)
    assert not fake.clicks
