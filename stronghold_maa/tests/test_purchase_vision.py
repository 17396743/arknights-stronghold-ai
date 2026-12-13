"""商店确认、空槽和付款前阶段校验。用合成帧复现 MuMu12 的折桠选中态。"""
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from agent.geometry import PixelPoint, PixelRect, StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import OcrBox, ShopSlotReading, StrongholdVision


@pytest.fixture
def vision():
    data = resolve_data_dir()
    return StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)


def _card(slot=5):
    rect = PixelRect(702 + 122 * (slot - 5), 391, 116, 144)
    return ShopSlotReading(slot, "折桠", "operator", price=2, norm_rect=rect.to_norm_rect(960, 540),
                           tap_point=(rect.x + 40, rect.y + 86))


def _shop():
    img = np.full((540, 960, 3), 60, np.uint8)
    img[391:535, 702:818] = 192
    return img


def _selected():
    img = _shop()
    tile = img[391:535, 702:818]
    tile[65:140] = (234, 225, 3)
    tile[65:96, 20:96] = (106, 96, 6)
    for x in (31, 45, 60, 74):
        tile[105:118, x:x+12] = (80, 73, 3)
        tile[108:115, x+3:x+9] = (234, 225, 3)
    return img


@pytest.mark.parametrize("scale", [1, 4/3, 2])
def test_purchase_confirm_uses_selected_card_ocr_then_fresh_pixels(vision, scale):
    img = cv2.resize(_selected(), None, fx=scale, fy=scale)
    card = replace(_card(), tap_point=(round(742 * scale), round(477 * scale)))

    def label(frame, roi):
        assert frame is img and roi.x >= 702 * scale and roi.x + roi.w <= 818 * scale
        return [OcrBox(word, roi.x + i * roi.w // 2, roi.y, roi.w // 2, roi.h)
                for i, word in enumerate(("确认", "购买"))]

    vision._custom_ocr_fn = Mock(side_effect=label)
    point = vision.purchase_confirm_point(object(), img, card)
    assert isinstance(point, PixelPoint)
    assert abs(point.x - 760 * scale) <= 1 and abs(point.y - 503 * scale) <= 1
    assert vision.purchase_confirm_point(None, img, card) == point
    assert vision._custom_ocr_fn.call_count == 1
    assert vision.purchase_confirm_point(None, cv2.resize(_shop(), img.shape[1::-1]), card) is None


@pytest.mark.parametrize("label", [
    OcrBox("确认购买", 585, 498, 60, 14),
    OcrBox("无法购买", 729, 498, 60, 14),
    OcrBox("确认出售", 729, 498, 60, 14),
    OcrBox("确认购买", 729, 498, 60, 14, 0.5),
])
def test_purchase_confirm_rejects_other_text_and_neighbour(vision, label):
    vision._custom_ocr_fn = Mock(return_value=[label])
    assert vision.purchase_confirm_point(object(), _selected(), _card()) is None
    vision._custom_ocr_fn.assert_called_once()


def test_purchase_confirm_rejects_ambiguous_or_stale_frames_without_ocr(vision):
    vision._custom_ocr_fn = Mock(side_effect=AssertionError("不应执行 OCR"))
    frame = _selected()
    for card in (_card(4), replace(_card(), bought=True), replace(_card(), tap_point=(619, 480)),
                 replace(_card(), norm_rect=[0, 0, 1, 1])):
        assert vision.purchase_confirm_point(object(), frame, card) is None
    overlay = _shop()
    overlay[:, :350] = 10
    assert vision.purchase_confirm_point(object(), overlay, _card()) is None
    frame[456:490, 702:818] = (234, 225, 3)
    assert vision.purchase_confirm_point(None, frame, _card()) is None
    frame[490:530, 702:818] = (234, 225, 3)
    assert vision.purchase_confirm_point(object(), frame, _card()) is None


@pytest.mark.parametrize("change", ["glow", "portrait", "price", "name", "low_score", "adjacent", "unknown"])
def test_duplicate_operator_glow_needs_same_price_portrait_and_local_name(vision, change):
    card = replace(_card(), name="烈夏", uncertain=change == "unknown")
    before = _shop()
    before[408:482, 746:805] = (64, 42, 31)
    after = before.copy()
    after[498:535, 702:818] = (236, 151, 74)
    if change == "portrait":
        after[427:472, 765:790] = 184
    if change == "price":
        after[394:405, 761:768] = 0

    def ocr(frame, rect):
        name = "折桠" if change == "name" else "烈夏"
        x = rect.x - 50 if change == "adjacent" else rect.x + 20
        return [OcrBox(name, x, rect.y + 3, 26, 15, score=0.50 if change == "low_score" else 0.99)]

    vision._custom_ocr_fn = ocr
    assert vision.same_highlighted_operator(None, before, after, card) is (change == "glow")


def test_purchase_card_vacated_requires_transition_to_blue_placeholder(vision):
    before, after = _shop(), _shop()
    tile = after[391:535, 702:818]
    tile[:] = (54, 26, 20)
    tile[98:] = (16, 15, 14)
    assert not vision.purchase_card_vacated(before, after, _card())
    tile[45:59, 41:75] = (136, 58, 34)
    assert vision.purchase_card_vacated(before, after, _card())
    assert not vision.purchase_card_vacated(before, after, _card(4))
    assert not vision.purchase_card_vacated(after, after, _card())
    assert not vision.purchase_card_vacated(before, _selected(), _card())
    assert not vision.purchase_card_vacated(before, np.zeros_like(after), _card())
    assert not vision.purchase_card_vacated(before, after[:-1], _card())


def test_promo_purchase_tracks_measured_card_instead_of_left_aligned_name(vision):
    frame = np.full((540, 960, 3), 42, np.uint8)
    for x in (460, 581, 703):
        frame[391:535, x:x+116] = 195

    def ocr(image, rect):
        if rect == vision.geo.roi_top_banner(960, 540):
            return [OcrBox("回合5休整", 350, 10, 171, 22)]
        if rect == vision.geo.roi_ready_button(960, 540):
            return [OcrBox("请选择奖励", 856, 81, 84, 20)]
        if rect == vision.geo.roi_shop_strip(960, 540):
            return [OcrBox(name, x, 500, 30, 16) for x, name in labels]
        return []

    labels = [(484, "耶拉"), (606, "青枳"), (733, "车尔尼")]
    vision._custom_ocr_fn = ocr
    state = vision.read_state(None, frame, theme="closure")
    first = state.shop_cards[3]
    assert first.name == "耶拉" and first.price == 0 and first.tap_point[0] == 499
    frame[391:535, 460:576] = _selected()[391:535, 702:818]
    point = vision.purchase_confirm_point(None, frame, first)
    assert point is not None and point.x == 518
    assert vision.purchase_confirm_point(None, frame, state.shop_cards[4]) is None
    labels.pop(0)
    reread = vision.read_state(None, frame, theme="closure")
    assert {s: card.name for s, card in reread.shop_cards.items()} == {4: "青枳", 5: "车尔尼"}
    vision.has_detail_panel = Mock(return_value=True)
    vision.detect_shop_theme = Mock(return_value="closure")
    def select(slot):
        rect = vision.geo.shop_card_rect(slot, 960, 540, 1, theme="closure")
        frame[rect.y:rect.y+rect.h, rect.x:rect.x+rect.w] = cv2.resize(
            _selected()[391:535, 702:818], (rect.w, rect.h))

    select(3)
    assert vision.selected_shop_slot(frame) == 3
    select(5)
    assert vision.selected_shop_slot(frame) is None


@pytest.mark.parametrize("banner, ready, round_num, promo, allowed", [
    ("回合3休息一下", "准备就绪", 3, False, True),
    ("回合3休息一下", "准备就绪", 3, True, True),
    ("回合3休整", "请选择奖励", 3, True, True),
    ("回合3休整", "请选择奖励", 3, False, False),
    ("回合3休整", "已就绪", 3, False, False),
    ("回合3休整", "取消准备", 3, False, False),
    ("回合3休整", "资金不足准备就绪", 3, False, False),
    ("回合3休整", "", 3, False, False),
    ("回合4休整", "准备就绪", 3, False, False),
    ("回合3战斗中", "准备就绪", 3, False, False),
    ("回合？休整", "准备就绪", None, False, True),
    ("回合？休整", "准备就绪", 3, False, False),
])
def test_purchase_phase_limited_to_top_and_ready(vision, banner, ready, round_num, promo, allowed):
    expected = {vision.geo.roi_top_banner(960, 540): banner, vision.geo.roi_ready_button(960, 540): ready}

    def ocr(frame, rect):
        return [OcrBox(expected[rect], rect.x, rect.y, rect.w, rect.h)]

    vision._custom_ocr_fn = Mock(side_effect=ocr)
    assert vision.purchase_phase_active(object(), _selected(), round_num=round_num, promo=promo) is allowed
    assert vision._custom_ocr_fn.call_count <= 2


@pytest.mark.parametrize("badge, expected", [(True, 7), (False, None)])
def test_missing_round_cannot_borrow_tower_hp(vision, badge, expected):
    image = np.full((720, 1280, 3), 55, np.uint8)
    if badge:
        image[20:43, 483:516] = (240, 215, 0)
    top = vision.geo.roi_top_banner(1280, 720)
    ready = vision.geo.roi_ready_button(1280, 720)

    def ocr(frame, rect):
        if rect == top:
            return [OcrBox("回合", 445, 20, 36, 23), OcrBox("休息一下", 588, 12, 128, 37),
                    OcrBox("12", 782, 18, 36, 28)]
        if rect == ready:
            return [OcrBox("准备就绪", 1140, 90, 100, 26)]
        # 二次读数只能来自放大的青底回合牌。
        assert badge and frame.shape[:2] == (87, 117)
        return [OcrBox("7", 23, 12, 33, 45)]

    vision._custom_ocr_fn = ocr
    st = vision.read_state(object(), image, read_shop=False, controls_only=True)
    assert st.round_num == expected and not st.is_question_round
    assert vision.purchase_phase_active(object(), image, round_num=7) is badge
    assert not vision.purchase_phase_active(object(), image, round_num=12)


@pytest.mark.parametrize("tower_x, hp", [(785, 2), (805, 23)])
def test_hp_ignores_dim_line_and_tracks_shifted_boss_tower(vision, tower_x, hp):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[25:34, 748:tower_x + 10] = (80, 70, 0)
    image[24:43, tower_x:tower_x + 13] = (240, 215, 0)

    def ocr(frame, rect):
        assert rect.x == tower_x + 13
        return [OcrBox(str(hp), rect.x + 5, 25, 18, 18)]

    vision._custom_ocr_fn = ocr
    assert vision.read_hp(None, image, top_boxes=[OcrBox("1", tower_x, 18, 13, 28)]) == hp


@pytest.mark.parametrize("size", [(960, 540), (1280, 720)])
def test_boss_bench_shift_needs_two_matching_level_tags_and_resets(vision, size):
    w, h = size
    geo = vision.geo
    original = geo.roi_hand_area(w, h)
    pt = geo.bench_slot_point(8, w, h, shop_expanded=True)

    def frame(tags):
        image = np.full((540, 960, 3), 160, np.uint8)
        for x in tags:
            image[289:307, x-9:x+9] = 35
            image[293:303, x-2:x+2] = (224, 223, 15)
        return cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)

    for tags, shifted in [([457], False), ([457, 699], True), ([457, 639, 699], True),
                          ([457, 639, 669], False), ([427, 669], False), ([], False)]:
        geo.update_viewport_from_image(frame(tags))
        dx = round(original.w / 20) if shifted else 0
        assert geo.roi_hand_area(w, h).x == original.x + dx
        assert geo.bench_slot_point(8, w, h, shop_expanded=True).x == pt.x + dx
        assert geo.roi_hand_area(w, h, _ignore_override=True) == original


def _bench_frame(hand, w, h, *, shifted, occupied=()):
    """只有地砖和可选的干员纹理，不依赖等级牌或游戏素材。"""
    image = np.full((h, w, 3), 165, np.uint8)
    slot_w = hand.w / 10
    start = hand.x + (round(slot_w / 2) if shifted else 0)
    for i in range(11):
        x = start + round(i * slot_w)
        image[hand.y:hand.y + hand.h, x-2:x+2] = 55
    for i in occupied:
        x = start + round((i + 0.5) * slot_w)
        span = round(slot_w * 0.24)
        patch = image[hand.y:hand.y + hand.h, x-span:x+span]
        patch[:] = np.random.default_rng(i).integers(0, 256, patch.shape, dtype=np.uint8)
    return image


@pytest.mark.parametrize("w,h", [(960, 540), (1280, 720), (1920, 1080)])
@pytest.mark.parametrize("k", [1.0, 0.9])
def test_boss_bench_seams_align_occupancy_grip_and_purchase(vision, w, h, k):
    geo = vision.geo
    hand = geo.roi_hand_area(w, h, k)
    normal = _bench_frame(hand, w, h, shifted=False)
    empty = _bench_frame(hand, w, h, shifted=True)
    before = _bench_frame(hand, w, h, shifted=True, occupied=(9, 5))
    after = _bench_frame(hand, w, h, shifted=True, occupied=(9, 8, 5))
    base = geo.bench_slot_point(8, w, h, shop_expanded=True, k=k)
    collapsed = geo.bench_slot_rect(8, w, h, shop_expanded=False, k=k)
    shifted = PixelPoint(base.x + round(hand.w / 20), base.y)

    assert vision.bench_grip_point(empty, 8, k) == shifted
    assert vision.detect_occupied_bench_slots(empty, k=k) == []
    assert geo.bench_slot_rect(8, w, h, shop_expanded=False, k=k) == collapsed
    assert vision.bench_grip_point(normal, 8, k) == base
    assert vision.find_hand_change_slot(before, after, k=k) == (8, shifted)
    assert vision.detect_occupied_bench_slots(before, k=k) == [9, 5]
    readings = vision.scan_bench_slots(after, k=k)
    assert [r.slot for r in readings if r.occupied] == [5, 8, 9]
    x, _, width, _ = readings[8].norm_rect
    assert abs((x + width / 2) * w - shifted.x) <= 1
    assert abs(vision.bench_grip_point(after, 8, k).x - shifted.x) < hand.w / 50
    assert vision.find_hand_change_slot(after, normal, k=k) is None
    assert geo.roi_hand_area(w, h, k) == hand


def test_boss_bench_rejects_conflicting_evidence_and_respects_manual_roi(vision):
    geo = vision.geo
    hand = geo.roi_hand_area(960, 540)
    boss = _bench_frame(hand, 960, 540, shifted=True)
    regular = _bench_frame(hand, 960, 540, shifted=False)
    geo.update_viewport_from_image(np.minimum(regular, boss))
    assert geo.roi_hand_area(960, 540) == hand
    # 一个正常镜头的等级牌优先于疑似右移的地砖纹理。
    with_tag = boss.copy()
    with_tag[289:307, 418:436] = 35
    with_tag[293:303, 425:429] = 220
    geo.update_viewport_from_image(with_tag)
    assert geo.roi_hand_area(960, 540) == hand
    geo.update_viewport_from_image(boss)
    assert geo.roi_hand_area(960, 540).x == hand.x + 30
    geo.set_roi_config({"rois": {"hand_area": [0.16, 0.62, 0.62, 0.09]}})
    manual = geo.roi_hand_area(960, 540)
    geo.update_viewport_from_image(boss)
    assert geo.roi_hand_area(960, 540) == manual
    assert manual.x == round(960 * 0.16)
    geo.set_roi_config(None)
    assert geo.roi_hand_area(960, 540) == hand


def test_boss_bench_uses_active_viewport_for_letterboxed_frame(vision):
    geo = vision.geo
    hand = geo.roi_hand_area(960, 540)
    image = _bench_frame(hand, 960, 540, shifted=True, occupied=(9, 5))
    padded = cv2.copyMakeBorder(image, 0, 0, 120, 120, cv2.BORDER_CONSTANT)
    assert vision.detect_occupied_bench_slots(padded) == [9, 5]
    assert geo.roi_hand_area(1200, 540).x == 120 + hand.x + 30
    geo.update_viewport_from_image(None)
    assert geo.roi_hand_area(1200, 540).x == 120 + hand.x


def test_boss_bench_freeze_button_and_idle_motion_do_not_create_purchase(vision):
    geo = vision.geo
    hand = geo.roi_hand_area(960, 540)
    empty = _bench_frame(hand, 960, 540, shifted=True)
    with_button = empty.copy()
    # 冻结按钮侵入第 9 格右侧，模拟亮字及高彩度纹理。
    with_button[337:365, 725:755] = (180, 40, 15)
    with_button[337:365, 725:755:3] = (245, 230, 195)
    assert vision.detect_occupied_bench_slots(with_button) == []
    assert vision.find_hand_change_slot(empty, with_button) is None
    occupied = _bench_frame(hand, 960, 540, shifted=True, occupied=(9,))
    occupied[:, 725:] = with_button[:, 725:]
    assert vision.detect_occupied_bench_slots(occupied) == [9]
    center = geo.bench_slot_point(9, 960, 540, shop_expanded=True)
    assert vision.find_hand_change_slot(with_button, occupied) == (9, center)
    assert vision.bench_grip_point(occupied, 9).x <= center.x
    idle = occupied.copy()
    idle[340:365, 710:719] = 35
    assert vision.detect_occupied_bench_slots(idle) == [9]
    assert vision.find_hand_change_slot(occupied, idle) is None


@pytest.mark.parametrize("level", [1, 2, 3, 5])
def test_shop_level_counts_only_centered_vertical_bars(vision, level):
    image = np.full((540, 960, 3), (245, 119, 236), np.uint8)
    if level == 5:
        cv2.polylines(image, [np.array([(160, 432), (170, 445), (180, 432)])], False, (22, 13, 22), 4)
    else:
        for i in range(level):
            x = 168 + 7 * i - 7 * (level - 1) // 2
            image[432:444, x:x+5] = (22, 13, 22)
    assert vision._read_shop_bars(image, 170, 0.5) == (level if level <= 3 else None)
