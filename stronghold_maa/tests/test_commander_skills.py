"""Phase 2 回归测试：点击型指挥官主动指令规则、手牌保护、减费计算与热开关集成。"""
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


def test_load_no_target_specs_covers_click_commanders():
    specs = load_no_target_specs()
    assert len(CLICK_NO_TARGET_BANDS) == 13  # 含联机专属献身护卫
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


def test_live_shop_bought_and_uncertain_slots_are_not_targets():
    from agent.vision import ShopSlotReading

    cards = {0: ShopSlotReading(0, "能天使", "operator"),
             1: ShopSlotReading(1, "芬", "operator", bought=True),
             2: ShopSlotReading(2, "装备", "equipment", bought=True)}
    kwargs = dict(round_num=8, round_token=(8, False), funds=10, shop_level=1,
                  shop_cards=cards, hand_free=1, board_count=3,
                  tracker=NoTargetSkillTracker(), hud_ready=True)
    assert not evaluate_no_target_command("band_equipment", **kwargs).should_use
    assert not evaluate_no_target_command("band_price", **kwargs).should_use
    decision = evaluate_no_target_command("band_closeout", **kwargs)
    assert decision.should_use and decision.expected_grants == 1
    for unresolved in (ShopSlotReading(1, "芬", "operator", uncertain=True),
                       ShopSlotReading(1, "", "operator"), ShopSlotReading(1, "?", "unknown")):
        cards[1] = unresolved
        for key in ("band_closeout", "band_rich"):
            rejected = evaluate_no_target_command(key, **kwargs)
            assert not rejected.should_use and "未读全" in rejected.reason


def test_live_click_checks_real_hand_packet_cost_and_commander(tmp_path, monkeypatch):
    from agent.alphaark_live import AlphaArkTurn
    from agent.main import StrongholdAgentController
    from agent.packet_capture import PacketEvent
    from agent.packet_fast import PacketMatchState

    owner = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    owner.match_strategy_id = "band_closeout"
    owner.info_source = "packet"
    packet = PacketMatchState()
    owner._packet_bridge = SimpleNamespace(state=packet)
    st = SimpleNamespace(round_num=8, is_question_round=False, money=1, level=1, shop_cards=_shop(1, 2, 1))
    seat = SimpleNamespace(state={"board": [], "bench": []})
    turn = AlphaArkTurn(owner, SimpleNamespace(env=SimpleNamespace(strategy_id="band_gain")), None, None, 1.0, [])
    turn.actor = Mock()
    turn.st = st
    monkeypatch.setattr(turn, "_snapshot", Mock())
    monkeypatch.setattr(owner.vision, "detect_active_strategy_ready", lambda *a, **kw: True)
    command = dict(strategy_id="band_closeout", limit=1, left=1)

    def sync(seq, **extra):
        packet.apply_event(PacketEvent(seq=seq, ts=float(seq), kind="round_sync",
                                       payload=dict(round_num=8, is_rest_phase=True, money=st.money,
                                                    command=dict(command, **extra))))

    def click():
        return turn._try_click_no_target_skill(seat, st, img=None)

    sync(1)
    assert not packet.strategy_command_cost_known
    assert not click()  # no cost in the packet, so the 2-gold rule still applies
    sync(2, strategy_id="band_gain", cost=0)
    assert not click() and not turn._is_band_gain_active()
    sync(3, cost=0)
    assert packet.strategy_command_cost_known and not turn._is_band_gain_active()
    packet.is_spectating = True
    assert not click()
    packet.is_spectating = False
    owner.live_bench_slots = [(0, "芬")]
    owner._last_detected_bench_occ = list(range(1, 9))
    assert not click()
    owner._last_detected_bench_occ = []
    seat.state["unknown_bench"] = list(range(9))
    assert not click()
    seat.state["unknown_bench"] = []
    st.hand_full = True
    assert not click()
    st.hand_full = False
    turn.locked = {"shop"}
    assert not click()
    turn.locked.clear()
    st.uncertain_shop_slots = [0]
    assert not click()
    st.uncertain_shop_slots.clear()
    turn.actor.click_active_strategy.assert_not_called()
    assert click() and not click()
    turn.actor.click_active_strategy.assert_called_once()



def test_same_packet_cannot_spend_a_second_charge_until_count_decreases():
    tracker = NoTargetSkillTracker()
    token = (3, False)
    kwargs = dict(round_num=3, round_token=token, funds=10, shop_level=2,
                  shop_cards=_shop(2, 3, 1), hand_free=4, board_count=3,
                  tracker=tracker, hud_ready=True)

    def usable(left):
        return evaluate_no_target_command("band_equipment", packet_left=left, **kwargs).should_use

    assert usable(2)
    tracker.record_attempt(token, packet_left=2)
    tracker.record_success(token, 3)
    assert not any(usable(left) for left in (None, 0, 2, 3))
    assert usable(1)
    kwargs.update(round_token=(4, False), round_num=4)
    assert usable(2)


@pytest.mark.parametrize("sid,kind", [("band_fund", "end"), ("band_gain", "strategy_skill")])
@pytest.mark.parametrize("mode", ["mode_single_1", "mode_multi_1"])
def test_native_bridge_hands_live_commander_to_same_player_ocr_only(tmp_path, monkeypatch, sid, kind, mode):
    from agent.alphaark_live import AlphaArkTurn
    from agent.main import StrongholdAgentController
    from agent.packet_fast import BackgroundPacketBridge
    from agent.packet_capture import PacketEvent
    from test_packet_fast import _ScriptedPacketSource

    source = _ScriptedPacketSource([])
    source.source_kind = "fixture_live"
    owner = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    owner.match_strategy_id = sid
    owner._perception_mode = "packet_fast"
    brain = SimpleNamespace(is_alphaark=True, env=SimpleNamespace(strategy_id=sid),
                            observe=lambda *_: SimpleNamespace(state={"board": []}),
                            decide=lambda *a, **k: SimpleNamespace(kind=kind, raw={}, label="test"))
    bridge = BackgroundPacketBridge(source, owner=owner, brain=brain, round_entry_settle_sec=0)
    owner._packet_bridge = bridge
    state = bridge.pf.state
    state.apply_event(PacketEvent(seq=1, ts=1.0, kind="round_sync",
                                  payload=dict(round_num=2, is_rest_phase=True, money=6, strategy_id=sid,
                                               mode_id=mode, my_seat=2, seat=2,
                                               command=dict(strategy_id=sid, cost=0, limit=1, left=1))))
    monkeypatch.setattr(bridge.pf, "project_to_controller", lambda **kw: state.to_live_screen_state())
    assert owner.info_source == "vision" and bridge.is_rest_turn_ready()[0]
    assert bridge.command_snapshot(2) is None
    actor = Mock(dry_run=False)
    cfg = {"mode": "auto", "model_path": "alphaark", "auto_ready": True}
    ctx = object()
    result = bridge.execute_rest_turn(None, cfg, actor=actor, ocr_context=ctx)
    assert result.get("degraded_reason") == "commander_review", result
    assert result["ocr_turn"] and result["actions"] == [] and not result["ready_clicked"]
    assert not actor.method_calls
    assert bridge.pf._receipt_context is None
    turn = AlphaArkTurn(owner, brain, ctx, None, 1.0, [])
    monkeypatch.setattr(turn, "_snapshot", Mock())
    turn.actor = actor

    def ocr(context, controller, params):
        assert context is ctx and owner._packet_recovery_guard()
        st = state.to_live_screen_state()
        turn.st = st
        assert bridge.command_snapshot(1) is None
        assert turn._packet_has_command_for_round(st)
        before = bridge.command_snapshot(2)
        assert before is not None and before.strategy_command_left == 1
        assert turn._is_band_gain_active() == (sid == "band_gain")
        assert turn._try_click_no_target_skill(brain.observe(), st, img=None) == (sid == "band_fund")
        state.strategy_command_left = 0
        assert before.strategy_command_left == 1 and bridge.command_snapshot(2).strategy_command_left == 0
        assert not turn._try_click_no_target_skill(brain.observe(), st, img=None)
        state.is_spectating = True
        assert bridge.command_snapshot(2) is None and not owner._packet_recovery_guard()
        state.is_spectating = False
        state.my_seat = 99
        assert bridge.command_snapshot(2) is None and not owner._packet_recovery_guard()
        return {"actions": ["ocr"]}

    monkeypatch.setattr(owner, "_execute_rest_turn_ocr_body", ocr)
    recovered = owner._recover_packet_turn(ctx, None, cfg, bridge, result)
    assert recovered["actions"] == ["ocr"] and owner._packet_recovery_guard is None
    assert bridge.command_snapshot(2) is None
    assert actor.click_active_strategy.call_count == (1 if sid == "band_fund" else 0)


def test_native_command_handoff_requires_a_live_context_and_personal_rest():
    from agent.packet_fast import BackgroundPacketBridge
    from test_packet_fast import _ScriptedPacketSource

    bridge = BackgroundPacketBridge(_ScriptedPacketSource([]))
    pf = bridge.pf
    p = pf.state
    p.round_num = p.strategy_command_round = 3
    p.strategy_id = p.strategy_command_strategy_id = "band_fund"
    p.is_rest_phase = True
    p.strategy_command_left = 1
    st = p.to_live_screen_state()
    assert not pf._can_review_command(st, {}, {})
    pf._receipt_context = object()
    assert pf._can_review_command(st, {}, {})
    assert not pf._can_review_command(st, {"dry_run": True}, {})
    assert not pf._can_review_command(st, {"mode": "single"}, {})
    for control in ({"paused": True}, {"pending_commands": [1]}, {"auto_commander_skill": False},
                    {"control_unavailable": True}):
        assert not pf._can_review_command(st, {}, control)
    for key, value in (("is_spectating", True), ("decision_active", True), ("is_battle", True),
                       ("is_ready", True), ("roster_known", False), ("in_promo_pick", True),
                       ("strategy_command_left", 0), ("strategy_command_round", 2),
                       ("strategy_id", "band_gain"), ("mode_id", "mode_multi_1")):
        old = getattr(p, key)
        setattr(p, key, value)
        assert not pf._can_review_command(st, {}, {}), key
        setattr(p, key, old)
    pf._held_shop_actions[0] = (p.match_epoch, p.round_num)
    assert not pf._can_review_command(st, {}, {})
