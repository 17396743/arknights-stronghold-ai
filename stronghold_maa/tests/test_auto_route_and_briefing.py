"""Phase 3A/3B 回归测试：1/3 简报双组识别、目标主盟约保留、智能自动路由与跨局重置。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent.model_router import (
    AUTO_ROUTE_ID,
    MatchModelRouter,
    choose_briefing_group,
    normalize_bond_key,
)
from agent.geometry import StrongholdGeometry
from agent.vision import OcrBox, StrongholdVision


def test_normalize_bond_key_accepts_id_and_chinese():
    assert normalize_bond_key("siracusaShip") == "siracusaShip"
    assert normalize_bond_key("叙拉古") == "siracusaShip"
    assert normalize_bond_key("炎") == "yanShip"
    assert normalize_bond_key("auto") == ""
    assert normalize_bond_key("未知") == ""


def test_auto_route_picks_siracusa_when_open_and_falls_back_when_banned():
    # 场景 1：右组含叙拉古且本机已安装 Siracusa V23 -> 选组 1 并切换 siracusa_v23 + band_gain
    dec_hit = choose_briefing_group(
        [{"炎", "乌萨斯", "谢拉格", "维多利亚", "萨尔贡"}, {"叙拉古", "阿戈尔", "伊比利亚", "卡西米尔", "莱塔尼亚"}],
        auto_route=True,
        siracusa_available=True,
        fallback_model="metav3_split_d2",
        fallback_strategy="band_bonus",
    )
    assert not dec_hit.blocked
    assert dec_hit.group_idx == 1
    assert dec_hit.routed_model == "siracusa_v23"
    assert dec_hit.routed_strategy == "band_gain"
    assert dec_hit.selected_bond == "siracusaShip"

    # 场景 2：两组均禁用叙拉古 -> 自动降级切至备选模型 metav3_split_d2 + band_bonus
    dec_fb = choose_briefing_group(
        [{"炎", "乌萨斯", "阿戈尔"}, {"谢拉格", "维多利亚", "莱塔尼亚"}],
        auto_route=True,
        siracusa_available=True,
        fallback_model="metav3_split_d2",
        fallback_strategy="band_bonus",
        avoid_bonds=["阿戈尔"],
    )
    assert not dec_fb.blocked
    assert dec_fb.group_idx == 1
    assert dec_fb.routed_model == "metav3_split_d2"
    assert dec_fb.routed_strategy == "band_bonus"


def test_explicit_target_bond_and_double_ban_block():
    dec_ok = choose_briefing_group(
        [{"炎", "乌萨斯"}, {"维多利亚", "莱塔尼亚"}],
        target_bond="维多利亚",
        require_target_bond=True,
    )
    assert not dec_ok.blocked and dec_ok.group_idx == 1

    dec_blk = choose_briefing_group(
        [{"炎", "乌萨斯"}, {"维多利亚", "莱塔尼亚"}],
        target_bond="叙拉古",
        require_target_bond=True,
    )
    assert dec_blk.blocked is True
    assert "叙拉古" in dec_blk.block_message


def test_match_model_router_resets_across_matches_and_falls_back_without_briefing():
    router = MatchModelRouter(
        configured_model=AUTO_ROUTE_ID,
        fallback_model="metav3_split_d2",
        fallback_strategy="band_bonus",
        siracusa_available=True,
    )
    # 跳过简报时安全回退至备选模型
    assert router.effective_model() == "metav3_split_d2"

    # 下一局重置后通过简报命中叙拉古
    router.reset_for_next_match()
    dec = router.resolve_from_briefing([{"叙拉古", "炎"}, {"乌萨斯", "谢拉格"}])
    assert dec.group_idx == 0
    assert router.effective_model() == "siracusa_v23"
    snap = router.snapshot()
    assert snap["active_route_model"] == "siracusa_v23"
    assert snap["target_bond"] == "siracusaShip"


def test_vision_read_briefing_groups_screen_splits_left_right():
    root = Path(__file__).resolve().parents[2] / "stronghold_rl_ai" / "data"
    vis = StrongholdVision(StrongholdGeometry(root), root)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)

    def fake_ocr(_image, rect):
        if rect.y == 0 and rect.h < 250:
            return [OcrBox("1/3 选择本局盟约", 100, 30, 300, 40, 0.99)]
        if rect.y >= 500:
            return [OcrBox("确认选择", 1020, 620, 160, 50, 0.99)]
        return [
            OcrBox("炎 乌萨斯 谢拉格", 180, 320, 200, 40, 0.98),
            OcrBox("叙拉古 维多利亚 莱塔尼亚", 820, 320, 220, 40, 0.98),
        ]

    vis._custom_ocr_fn = fake_ocr
    res = vis.read_briefing_groups_screen(None, img)
    assert res["is_briefing"] is True
    assert "炎" in res["groups"][0] and "乌萨斯" in res["groups"][0]
    assert "叙拉古" in res["groups"][1] and "维多利亚" in res["groups"][1]
    assert res["confirm_point"] == (1100, 645)
