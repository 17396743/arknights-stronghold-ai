"""Regression tests for packet shop projection and the first gesture after calibration."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.geometry import StrongholdGeometry, shop_upgrade_center
from agent.onnx_brain import resolve_data_dir
from agent.packet_fast import PacketFastController


@pytest.fixture
def shop():
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    image = np.zeros((720, 1280, 3), np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = image
    ctrl = Mock()
    ctrl.post_screencap.return_value = job
    actor = Mock(ctrl=ctrl, geo=geo, k=1.0, w=1280, h=720, win32_seize=True)
    vis = Obj(is_shop_expanded_fast=lambda img, k: True, has_detail_panel=lambda img: False)
    pf = PacketFastController(Obj(), Obj(geo=geo, vision=vis), actor=actor, mapper=Obj())
    pf.state.shop_cards = {s: dict(name=f"card{s}", kind="operator", price=2) for s in range(6)}
    pf.state.round_num = 1
    return pf, image


def draw_edges(img, k):
    # Only the three cyan edges used for calibration. No game assets.
    import cv2
    p = np.zeros((300, 300, 3), np.uint8)
    cv2.rectangle(p, (55 if k == 0.9 else 29, 79), (291, 284), (150, 195, 34), 4)
    img[-200:, -200:] = cv2.resize(p, (200, 200))


@pytest.mark.parametrize("k", [0.9, 1.0])
@pytest.mark.parametrize("capacity", [4, 5, 6])
def test_pre_input_calibration_updates_all_targets_and_confirm(shop, k, capacity):
    pf, image = shop
    geo = pf.owner.geo
    pf.state.shop_capacity = capacity
    pf.actor.k = 1.0 if k == 0.9 else 0.9
    st = pf.state.to_live_screen_state(geo, ui_scale=pf.actor.k)
    draw_edges(image, k)
    pf._ensure_live_shop_open_if_needed(st)
    assert pf.actor.k == k
    assert st.upgrade_button_center == shop_upgrade_center(geo, capacity, 1280, 720, k=k)
    for center, fn in [(st.refresh_button_center, geo.refresh_btn), (st.freeze_button_center, geo.freeze_btn)]:
        pt = fn(1280, 720, k=k)
        assert center == (pt.x, pt.y)
    for slot in range(6 - capacity, 6):
        pf._buy_shop_card_safe(slot, st, geo)
        args = pf.actor.buy_shop_card.call_args.kwargs
        rect = geo.shop_card_rect(slot, 1280, 720, k)
        assert args["tap_point"] == (rect.center.x, round(rect.y + rect.h * 0.64))
        assert args["confirm_point"] == (rect.center.x, rect.y + round(rect.h * 0.86))
        assert st.shop_cards[slot].norm_rect == geo.shop_card_norm_rect(slot, 1280, 720, k)
    if k == 0.9:
        assert st.shop_cards[4].tap_point == (894, 651)
        assert st.shop_cards[2].tap_point == (602, 651)


def test_unrecognized_panel_keeps_configured_scale(shop):
    pf, _ = shop
    pf.actor.k = 0.9
    st = pf.state.to_live_screen_state(pf.owner.geo, ui_scale=0.9)
    pf._ensure_live_shop_open_if_needed(st)
    assert pf.actor.k == 0.9
    assert st.shop_cards[4].tap_point == (894, 651)


@pytest.mark.parametrize("promo, detail, theme", [(True, False, "terminal"), (False, True, "terminal"),
                                                  (False, False, "closure")])
def test_other_panel_never_changes_scale(shop, promo, detail, theme):
    pf, image = shop
    draw_edges(image, 0.9)
    pf.state.in_promo_pick, pf.state.theme = promo, theme
    pf.owner.vision.has_detail_panel = lambda image: detail
    pf._probe_live_frame_ui()
    assert pf.actor.k == 1.0
