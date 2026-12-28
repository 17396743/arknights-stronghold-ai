"""Phase 2 回归测试：九位无目标点击型指挥官主动指令规则、手牌保护、减费计算与热开关集成。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.commander_skills import (
    CLICK_NO_TARGET_BANDS,
    NoTargetSkillTracker,
    compute_effective_cost,
    evaluate_no_target_command,
    load_no_target_specs,
)


def _shop(level: int, ops: int, items: int) -> dict[int, SimpleNamespace]:
    out: dict[int, SimpleNamespace] = {}
    idx = 0
    for i in range(ops):
        out[idx] = SimpleNamespace(slot=idx, name=f"干员{i}", kind="operator", sold=False)
        idx += 1
    for j in range(items):
        out[idx] = SimpleNamespace(slot=idx, name=f"装备{j}", kind="equipment", sold=False)
        idx += 1
    return out


def test_load_no_target_specs_covers_all_9_commanders():
    specs = load_no_target_specs()
    assert len(CLICK_NO_TARGET_BANDS) == 9
    for bid in CLICK_NO_TARGET_BANDS:
        assert bid in specs
        assert specs[bid]["name"]


def test_band_fund_cooldown_and_attempt_circuit_breaker():
    tr = NoTargetSkillTracker()
    dec1 = evaluate_no_target_command(
        "band_fund", round_num=2, round_token=(2, False), funds=5, shop_level=2,
        shop_cards=_shop(2, 3, 1), hand_free=6, board_count=3, tracker=tr, hud_ready=True,
    )
    assert dec1.should_use is True and dec1.cost == 0

    tr.record_attempt((2, False))
    tr.record_success((2, False), 2)
    dec2 = evaluate_no_target_command(
        "band_fund", round_num=2, round_token=(2, False), funds=5, shop_level=2,
        shop_cards=_shop(2, 3, 1), hand_free=6, board_count=3, tracker=tr, hud_ready=True,
    )
    assert dec2.should_use is False and "冷却" in dec2.reason

    # 跨回合且尝试失败 2 次触发防死循环熔断
    tr.record_attempt((4, False))
    tr.record_attempt((4, False))
    dec3 = evaluate_no_target_command(
        "band_fund", round_num=4, round_token=(4, False), funds=5, shop_level=2,
        shop_cards=_shop(2, 3, 1), hand_free=6, board_count=3, tracker=tr, hud_ready=True,
    )
    assert dec3.should_use is False and "上限" in dec3.reason


def test_band_price_and_mechanist_require_shop_equipment():
    tr = NoTargetSkillTracker()
    dec_no_eq = evaluate_no_target_command(
        "band_price", round_num=3, round_token=(3, False), funds=4, shop_level=3,
        shop_cards=_shop(3, 4, 0), hand_free=5, board_count=4, tracker=tr, hud_ready=True,
    )
    assert dec_no_eq.should_use is False

    dec_with_eq = evaluate_no_target_command(
        "band_price", round_num=3, round_token=(3, False), funds=4, shop_level=3,
        shop_cards=_shop(3, 3, 1), hand_free=5, board_count=4, tracker=tr, hud_ready=True,
    )
    assert dec_with_eq.should_use is True

    tr_m = NoTargetSkillTracker()
    dec_mech = evaluate_no_target_command(
        "band_equipment", round_num=3, round_token=(3, False), funds=2, shop_level=3,
        shop_cards=_shop(3, 3, 1), hand_free=5, board_count=4, tracker=tr_m, hud_ready=True,
    )
    assert dec_mech.should_use is True and dec_mech.refreshes_shop is True


def test_band_closeout_and_rich_enforce_hand_capacity_and_full_shop():
    tr = NoTargetSkillTracker()
    # 商店槽位不全（5本应有6格，仅读到4格）禁止清仓
    dec_partial = evaluate_no_target_command(
        "band_closeout", round_num=8, round_token=(8, False), funds=6, shop_level=5,
        shop_cards=_shop(5, 3, 1), hand_free=6, board_count=5, tracker=tr, hud_ready=True,
    )
    assert dec_partial.should_use is False and "未读全" in dec_partial.reason

    # 读全 6 格（4干员+2装备），但手牌仅剩 3 空位 -> 阻止清仓防溢出
    dec_tight = evaluate_no_target_command(
        "band_closeout", round_num=8, round_token=(8, False), funds=6, shop_level=5,
        shop_cards=_shop(5, 4, 2), hand_free=3, board_count=5, tracker=tr, hud_ready=True,
    )
    assert dec_tight.should_use is False and "空位不足" in dec_tight.reason

    # 费用随回合递减：R8 基础 9 - (8-1)*1 = 2 金，手牌空位 4 格 -> 允许清仓
    dec_ok = evaluate_no_target_command(
        "band_closeout", round_num=8, round_token=(8, False), funds=3, shop_level=5,
        shop_cards=_shop(5, 4, 2), hand_free=4, board_count=5, tracker=tr, hud_ready=True,
    )
    assert dec_ok.should_use is True and dec_ok.cost == 2 and dec_ok.expected_grants == 4

    # 琳琅诗怀雅：最多拿 2 张，手牌剩 2 格即放行
    tr_r = NoTargetSkillTracker()
    dec_rich = evaluate_no_target_command(
        "band_rich", round_num=5, round_token=(5, False), funds=0, shop_level=4,
        shop_cards=_shop(4, 3, 2), hand_free=2, board_count=4, tracker=tr_r, hud_ready=True,
    )
    assert dec_rich.should_use is True and dec_rich.expected_grants == 2


def test_band_kazimier_and_ursus_discounts_and_hand_guard():
    specs = load_no_target_specs()
    tr_k = NoTargetSkillTracker()
    # 焰尾官方 bands.json 递减 delta=2：R3 -> 6-(3-1)*2=2 金，R5 -> 0 金
    assert compute_effective_cost(specs["band_kazimier"], round_num=3, tracker=tr_k) == 2
    assert compute_effective_cost(specs["band_kazimier"], round_num=5, tracker=tr_k) == 0
    dec_full = evaluate_no_target_command(
        "band_kazimier", round_num=5, round_token=(5, False), funds=4, shop_level=3,
        shop_cards=_shop(3, 3, 1), hand_free=0, board_count=4, tracker=tr_k, hud_ready=True,
    )
    assert dec_full.should_use is False and "已满" in dec_full.reason

    # 怒潮凛冬买 3 张乌萨斯后从 5 减到 2 金
    tr_u = NoTargetSkillTracker()
    tr_u.add_bond_discount(3)
    assert compute_effective_cost(specs["band_ursus"], round_num=4, tracker=tr_u) == 2
    dec_u = evaluate_no_target_command(
        "band_ursus", round_num=4, round_token=(4, False), funds=2, shop_level=3,
        shop_cards=_shop(3, 3, 1), hand_free=2, board_count=4, tracker=tr_u, hud_ready=True,
    )
    assert dec_u.should_use is True and dec_u.cost == 2


def test_band_support_and_high_refresh_timing_and_all_limit():
    tr_s = NoTargetSkillTracker()
    dec_wait = evaluate_no_target_command(
        "band_support", round_num=5, round_token=(5, False), funds=6, shop_level=4,
        shop_cards=_shop(4, 3, 2), hand_free=5, board_count=4, tracker=tr_s, hud_ready=True, want_refresh=False,
    )
    assert dec_wait.should_use is False
    dec_go = evaluate_no_target_command(
        "band_support", round_num=5, round_token=(5, False), funds=6, shop_level=4,
        shop_cards=_shop(4, 3, 2), hand_free=5, board_count=4, tracker=tr_s, hud_ready=True, want_refresh=True,
    )
    assert dec_go.should_use is True and dec_go.refreshes_shop is True

    tr_h = NoTargetSkillTracker()
    dec_h1 = evaluate_no_target_command(
        "band_high", round_num=7, round_token=(7, False), funds=8, shop_level=5,
        shop_cards=_shop(5, 4, 2), hand_free=4, board_count=5, tracker=tr_h, hud_ready=True, want_refresh=True,
    )
    assert dec_h1.should_use is True and dec_h1.cost == 3
    tr_h.record_success((7, False), 7)
    dec_h2 = evaluate_no_target_command(
        "band_high", round_num=9, round_token=(9, False), funds=10, shop_level=5,
        shop_cards=_shop(5, 4, 2), hand_free=4, board_count=6, tracker=tr_h, hud_ready=True, want_refresh=True,
    )
    assert dec_h2.should_use is False and "全局次数" in dec_h2.reason


def test_band_gain_is_never_intercepted_as_no_target_click():
    tr = NoTargetSkillTracker()
    dec = evaluate_no_target_command(
        "band_gain", round_num=3, round_token=(3, False), funds=10, shop_level=3,
        shop_cards=_shop(3, 3, 1), hand_free=5, board_count=4, tracker=tr, hud_ready=True,
    )
    assert dec.should_use is False


def test_packet_authoritative_command_overrides_hud():
    tr = NoTargetSkillTracker()
    dec_zero = evaluate_no_target_command(
        "band_fund", round_num=3, round_token=(3, False), funds=5, shop_level=3,
        shop_cards=_shop(3, 3, 1), hand_free=5, board_count=4, tracker=tr,
        hud_ready=True, packet_left=0, packet_cost=0,
    )
    assert dec_zero.should_use is False

    dec_ok = evaluate_no_target_command(
        "band_ursus", round_num=3, round_token=(3, False), funds=4, shop_level=3,
        shop_cards=_shop(3, 3, 1), hand_free=3, board_count=4, tracker=tr,
        hud_ready=False, packet_left=1, packet_cost=3,
    )
    assert dec_ok.should_use is True and dec_ok.cost == 3


def test_manual_control_has_auto_commander_skill_toggle():
    from agent.main import StrongholdAgentController
    import web_ui

    assert StrongholdAgentController.DEFAULT_MANUAL_CONTROL["auto_commander_skill"] is True
    root = Path(web_ui.__file__).resolve().parent
    html = (root / "ui" / "index.html").read_text("utf-8")
    assert 'id="chkAutoCommanderSkill"' in html


def test_live_skill_and_route_survive_step_cleanup_until_new_match(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import numpy as np
    from agent.main import StrongholdAgentController
    from agent.alphaark_live import AlphaArkTurn

    owner = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    owner.configure_model_router(configured_model="auto_route", siracusa_available=True)
    router = owner._model_router
    router.resolve_from_briefing([{"炎", "乌萨斯"}, {"叙拉古", "维多利亚"}])
    assert router.resolved_model == "siracusa_v23"
    owner.match_strategy_id = "band_fund"
    brain = SimpleNamespace(env=SimpleNamespace(strategy_id="band_gain"), plan_board_deployment=lambda: [])
    turn = AlphaArkTurn(owner, brain, None, None, 1.0, [])
    turn.actor = Mock()
    st = SimpleNamespace(round_num=2, is_question_round=False, money=5, level=2, shop_cards={})
    turn.st = st
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    seat = SimpleNamespace(state={"board": [1, 2, 3]})
    monkeypatch.setattr(owner.vision, "detect_active_strategy_ready", lambda *a, **kw: True)
    monkeypatch.setattr(turn, "_snapshot", Mock())
    for n in range(3):
        assert turn._try_click_no_target_skill(seat, st, img=img) is (n == 0)
        owner._clear_same_exc_reconcile()
        assert router.resolved_model == "siracusa_v23"
    assert turn.actor.click_active_strategy.call_count == 1
    tracker = owner._no_target_skill_tracker
    assert tracker.total_uses == 1
    # The same stale packet is not a new charge.
    owner.info_source = "packet"
    owner._packet_bridge = SimpleNamespace(state=SimpleNamespace(strategy_command_round=2, strategy_command_left=1))
    assert not turn._try_click_no_target_skill(seat, st, img=img)
    owner._packet_bridge = None
    st.round_num += 1
    assert turn._try_click_no_target_skill(seat, st, img=img)
    assert tracker.total_uses == 2
    owner.reset_match_state()
    assert tracker.total_uses == 0
    assert not router.resolved_model
