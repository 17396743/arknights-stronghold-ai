# -*- coding: utf-8 -*-
"""线上问题修复回归测试：升本兜底点、刷新免费券防污染、幽灵卡纠偏、0金误暂停、刷新乐观扣金误报。"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

_MAA_ROOT = Path(__file__).resolve().parents[1]
if str(_MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAA_ROOT))

from agent.geometry import StrongholdGeometry
from agent.main import StrongholdAgentController, _ShopPurchase
from agent.vision import LiveScreenState, ShopSlotReading


def _make_core(tmp_path):
    core = StrongholdAgentController(preview_path=tmp_path / "p.png", state_path=tmp_path / "s.json")
    core.info_source = "auto"
    core._active_brain = None
    data_dir = _MAA_ROOT.parent / "stronghold_rl_ai" / "data"
    real_geo = StrongholdGeometry(data_dir)
    core.geo = real_geo
    return core


class _Bridge:
    def __init__(self, snap):
        self._snap = snap

    @property
    def is_process_alive(self):
        return True

    def get_fresh_snapshot(self, max_age_sec=3.5):
        return self._snap


def _snapshot(**over):
    snap = {
        "phase": "prep", "round": 8, "gold": 7, "term": 3, "price": 10,
        "shopSlots": 5, "hp": 25, "prepReady": False,
        "shop": [{"slot": 4, "name": "见钱眼开玩偶", "price": 0, "kind": "equipment", "lock": False}],
        "board": [], "bench": [], "beq": [], "covenants": {},
    }
    snap.update(over)
    return snap


def test_upgrade_fallback_lands_inside_level_card():
    geo = StrongholdGeometry(_MAA_ROOT.parent / "stronghold_rl_ai" / "data")
    pt = geo.upgrade_btn_fallback(1280, 720, 1.0)
    # 历史 bug 是 (63, 616) 点在升级卡左边空白木板，实测成功点约 (231, 630)，OCR 文字中心 (223, 662)
    assert (170 <= pt.x <= 270) and (600 <= pt.y <= 680), f"unexpected fallback: {(pt.x, pt.y)}"
    assert (pt.x, pt.y) != (63, 616)


def test_packet_light_ocr_does_not_wash_free_refresh(monkeypatch, tmp_path):
    core = _make_core(tmp_path)
    core._packet_bridge = _Bridge(_snapshot())

    calls = {"n": 0}

    def fake_read_state(ctx, img, **kw):
        if kw.get("controls_only"):
            calls["n"] += 1
            if calls["n"] == 1:
                return LiveScreenState(width=1280, height=720, refresh_cost=0, free_refreshes=1)
            # 第二次没认到 FREE，且小框误读到 refresh_cost=0
            return LiveScreenState(width=1280, height=720, refresh_cost=0, free_refreshes=0)
        return LiveScreenState(width=1280, height=720, shop_cards={})

    core.vision = SimpleNamespace(
        geo=SimpleNamespace(update_viewport_from_image=lambda *a, **k: None),
        read_state=fake_read_state,
        is_shop_expanded=lambda *a, **k: True,
        _run_ocr=lambda *a, **k: [],
        _join_ocr_text=lambda boxes: "",
    )
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: _snapshot())
    monkeypatch.setattr("agent.main.sync_controller_ledger_from_packet", lambda *a, **k: None, raising=False)

    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    # 模拟上一轮 OCR 刚认到 FREEX1
    st1 = core.read_live_state(object(), img, read_shop=True, controls_only=False, k=1.0)
    assert st1.upgrade_button_center is not None
    assert st1.free_refreshes == 1
    # 第二次 OCR 漏认 FREE
    core._packet_controls_ocr_mono = 0.0
    st2 = core.read_live_state(object(), img, read_shop=False, controls_only=True, k=1.0)
    assert st2.free_refreshes == 1, "刚认到的免费券不能被一次漏读洗成 0"
    assert st2.refresh_cost == 0, "持有免费券时不应采纳误读的 refresh_cost=0/2"


def test_stale_packet_shop_crosschecked_with_screen(monkeypatch, tmp_path):
    core = _make_core(tmp_path)
    # proto slot=4 -> 几何 slot=5；这里用 proto slot=3 -> 几何 slot=2
    core._packet_bridge = _Bridge(_snapshot())
    vis_card = ShopSlotReading(slot=2, name="淬羽赫默", kind="operator", price=3, confidence=0.99, bought=False)
    core.vision = SimpleNamespace(
        geo=SimpleNamespace(update_viewport_from_image=lambda *a, **k: None),
        read_state=lambda *a, **k: LiveScreenState(width=1280, height=720, shop_cards={2: vis_card}),
        is_shop_expanded=lambda *a, **k: True,
        _run_ocr=lambda *a, **k: [],
        _join_ocr_text=lambda boxes: "",
    )
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: _snapshot())
    monkeypatch.setattr("agent.main.sync_controller_ledger_from_packet", lambda *a, **k: None, raising=False)

    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    st = core.read_live_state(object(), img, read_shop=True, controls_only=False, k=1.0)
    assert st.shop_cards[2].name == "淬羽赫默", f"过期幽灵玩偶未被屏幕实读卡替换: {st.shop_cards[2].name}"


def test_zero_price_equipment_miss_never_pauses(monkeypatch, tmp_path):
    core = _make_core(tmp_path)
    snap = _snapshot(gold=7, beq=[]) 
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: snap)
    core._pause_for_verification = Mock(side_effect=AssertionError("0金未成交不应触发安全暂停"))
    card = ShopSlotReading(slot=2, name="见钱眼开玩偶", kind="equipment", price=0)
    st = SimpleNamespace(money=7, in_promo_pick=False, shop_expanded=True, theme="terminal")
    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    actor = SimpleNamespace(k=1.0, dry_run=True)
    p = _ShopPurchase(core, None, actor, lambda: frame, st, card, frame, 0, set(), [])
    receipt = p._packet_receipt()
    assert receipt is not None and receipt.unchanged and not receipt.confirmed


def _live_refresh_state(money, cards, *, free_refreshes=0, refresh_cost=1):
    return LiveScreenState(
        width=1280, height=720, is_rest_phase=True, shop_expanded=True,
        round_num=8, money=money, level=3, free_refreshes=free_refreshes,
        refresh_cost=refresh_cost, shop_cards=dict(cards),
    )


def _turn_for_packet(owner):
    from agent.alphaark_live import AlphaArkTurn
    turn = AlphaArkTurn(owner, None, None, None, 1.0, [])
    turn.frame = lambda: object()
    return turn


def test_packet_free_refresh_optimistic_gold_drop_is_not_error():
    """抓包引擎收到刷新包会先乐观扣 1 金；免费刷新实际扣 0，货架已更新就不能报错。"""
    old_cards = {2: ShopSlotReading(2, "陨星", "operator"),
                 3: ShopSlotReading(3, "云迹", "operator")}
    new_cards = {2: ShopSlotReading(2, "渡桥", "operator"),
                 3: ShopSlotReading(3, "旅骨", "operator")}
    st_old = _live_refresh_state(3, old_cards, free_refreshes=1, refresh_cost=0)
    # 引擎乐观扣 1 金后的状态：money 3→2，但新货架已到
    st_new = _live_refresh_state(2, new_cards, free_refreshes=0, refresh_cost=1)
    owner = SimpleNamespace(info_source="packet")
    turn = _turn_for_packet(owner)
    turn._pending_refresh = (3, 1, turn._shop_sig(st_old))
    turn._verify_previous(st_new)
    assert turn._pending_refresh is None


def test_packet_refresh_retries_until_server_shop_arrives(monkeypatch):
    """首帧还是乐观扣金且货架未变时，应重读快照等服务器回执，不立即报错。"""
    old_cards = {2: ShopSlotReading(2, "陨星", "operator")}
    new_cards = {2: ShopSlotReading(2, "渡桥", "operator")}
    st_old = _live_refresh_state(3, old_cards, free_refreshes=1, refresh_cost=0)
    stale = _live_refresh_state(2, old_cards, free_refreshes=1, refresh_cost=0)
    fresh = _live_refresh_state(3, new_cards, free_refreshes=0, refresh_cost=1)
    calls = {"n": 0}

    def read_live_state(*a, **k):
        calls["n"] += 1
        return fresh

    monkeypatch.setattr("agent.alphaark_live.time.sleep", lambda _: None)
    owner = SimpleNamespace(info_source="packet", read_live_state=read_live_state)
    turn = _turn_for_packet(owner)
    turn._pending_refresh = (3, 1, turn._shop_sig(st_old))
    turn._verify_previous(stale)
    assert turn._pending_refresh is None
    assert calls["n"] == 1


def test_packet_refresh_still_errors_if_shop_never_updates(monkeypatch):
    old_cards = {2: ShopSlotReading(2, "陨星", "operator")}
    always = _live_refresh_state(2, old_cards, free_refreshes=1, refresh_cost=0)
    monkeypatch.setattr("agent.alphaark_live.time.sleep", lambda _: None)
    owner = SimpleNamespace(info_source="packet", read_live_state=lambda *a, **k: always)
    turn = _turn_for_packet(owner)
    turn._pending_refresh = (3, 1, turn._shop_sig(_live_refresh_state(3, old_cards)))
    from agent.alphaark_runtime import AlphaArkError
    with pytest.raises(AlphaArkError, match="免费刷新后检测到扣款"):
        turn._verify_previous(always)


def test_clear_free_refresh_cache_forces_fresh_ocr(tmp_path, monkeypatch):
    core = _make_core(tmp_path)
    core._last_free_refresh_cnt = 1
    core._last_free_refresh_mono = 12345.0
    core._packet_controls_ocr_mono = 12345.0
    core._invalidate_free_refresh_cache()
    assert core._last_free_refresh_cnt == 0
    assert core._last_free_refresh_mono == 0.0
    assert core._packet_controls_ocr_mono == 0.0


def _promo_snapshot(**over):
    snap = _snapshot(
        shopSlots=6,
        shop=[
            {"slot": 4, "name": "歌蕾蒂娅", "price": 0, "kind": "operator", "tier": 5, "lock": False},
            {"slot": 2, "name": "艾丽妮", "price": 0, "kind": "operator", "tier": 5, "lock": False},
            {"slot": 0, "name": "隐德来希", "price": 0, "kind": "operator", "tier": 5, "lock": False},
        ],
        note="三选一 · 3 名干员（0 金）",
        options=["歌蕾蒂娅", "艾丽妮", "隐德来希"],
        picked=None,
    )
    snap.update(over)
    return snap


def _promo_vision():
    return SimpleNamespace(
        geo=SimpleNamespace(update_viewport_from_image=lambda *a, **k: None),
        read_state=lambda *a, **k: LiveScreenState(width=1280, height=720, shop_cards={}),
        is_shop_expanded=lambda *a, **k: True,
        _run_ocr=lambda *a, **k: [],
        _join_ocr_text=lambda boxes: "",
        matcher=SimpleNamespace(op_tiers={"歌蕾蒂娅": 5, "艾丽妮": 5, "隐德来希": 5}),
        detect_occupied_bench_slots=lambda *a, **k: [],
    )


def test_packet_promo_options_keep_promo_pick_and_fix_coords(monkeypatch, tmp_path):
    """协议 options/picked 让三选一跨步骤保持为 in_promo_pick，且卡片要按 #3-#5 重算点击坐标。"""
    core = _make_core(tmp_path)
    core.vision = _promo_vision()
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: _promo_snapshot())
    monkeypatch.setattr("agent.main.sync_controller_ledger_from_packet", lambda *a, **k: None, raising=False)
    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    for _ in range(2):
        st = core.read_live_state(object(), img, read_shop=True, controls_only=False, k=1.0)
        assert st.in_promo_pick is True, "三选一状态必须跨步骤保持"
        assert st.promo_picked is False
        assert [st.shop_cards[s].name for s in (3, 4, 5)] == ["歌蕾蒂娅", "艾丽妮", "隐德来希"]
        assert st.shop_cards[3].price == 0 and st.shop_cards[5].price == 0
        for s in (3, 4, 5):
            tp = core.geo.shop_card_tap(s, 1280, 720, 1.0, "terminal")
            assert st.shop_cards[s].tap_point == (int(tp.x), int(tp.y)), f"#{s} 点击坐标未按新槽位重算"


def test_packet_promo_picked_flag_reported(monkeypatch, tmp_path):
    core = _make_core(tmp_path)
    core.vision = _promo_vision()
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: _promo_snapshot(picked=1))
    monkeypatch.setattr("agent.main.sync_controller_ledger_from_packet", lambda *a, **k: None, raising=False)
    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    st = core.read_live_state(object(), img, read_shop=True, controls_only=False, k=1.0)
    assert st.in_promo_pick is True and st.promo_picked is True


def test_packet_promo_shape_fallback_without_options(monkeypatch, tmp_path):
    """老快照没有 note/options/picked 字段时，按 3 张同阶 0 金干员的形态兜底识别三选一。"""
    core = _make_core(tmp_path)
    core.vision = _promo_vision()
    snap = _promo_snapshot()
    snap.pop("options")
    snap.pop("picked")
    snap.pop("note")
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: snap)
    monkeypatch.setattr("agent.main.sync_controller_ledger_from_packet", lambda *a, **k: None, raising=False)
    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    st = core.read_live_state(object(), img, read_shop=True, controls_only=False, k=1.0)
    assert st.in_promo_pick is True
    assert [st.shop_cards[s].name for s in (3, 4, 5)] == ["歌蕾蒂娅", "艾丽妮", "隐德来希"]


def test_promo_pre_touch_check_accepts_packet_same_card(tmp_path):
    """三选一页面像素复核误报时，只要抓包同一槽位仍是同一张候选卡就应放行选卡。"""
    core = _make_core(tmp_path)
    core.vision = SimpleNamespace(
        matcher=SimpleNamespace(op_tiers={}),
        detect_occupied_bench_slots=lambda *a, **k: [],
    )
    card = ShopSlotReading(slot=5, name="隐德来希", kind="operator", price=0)
    st = SimpleNamespace(in_promo_pick=True, money=3, shop_expanded=True, theme="terminal")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    core.read_live_state = Mock(return_value=LiveScreenState(
        width=1280, height=720, in_promo_pick=True,
        shop_cards={5: ShopSlotReading(5, "隐德来希", "operator", price=0)},
    ))
    actor = SimpleNamespace(k=1.0, dry_run=True)
    p = _ShopPurchase(core, object(), actor, lambda: frame, st, card, frame, 0, set(), [])
    assert p._promo_card_still_same(frame) is True
    core.read_live_state = Mock(return_value=LiveScreenState(
        width=1280, height=720, in_promo_pick=True,
        shop_cards={5: ShopSlotReading(5, "艾丽妮", "operator", price=0)},
    ))
    assert p._promo_card_still_same(frame) is False


"""下面的用例覆盖「操作提速」相关优化：抓包模式少跑视觉 OCR、快速回执。"""


def _basic_purchase(core, *, card, state, snapshot, price=None, frame=None, capture=None, actor=None):
    from agent.main import _ShopPurchase
    core._packet_fresh_snapshot = lambda **kw: snapshot
    core._check_auto_input = Mock()
    core.read_manual_control = Mock(return_value={"pending_commands": [], "paused": False})
    core.vision = SimpleNamespace(
        detect_occupied_bench_slots=lambda *a, **k: [],
        matcher=SimpleNamespace(op_tiers={}),
    )
    frame = frame if frame is not None else np.full((720, 1280, 3), 80, dtype=np.uint8)
    actor = actor or SimpleNamespace(k=1.0, dry_run=False, timings=SimpleNamespace(post_buy_wait_ms=0),
                                     _sleep=lambda ms: None)
    purchase = _ShopPurchase(core, object(), actor, capture or (lambda: frame), state, card, frame,
                             int(card.price if price is None else price), set(), [])
    return purchase, frame


def test_slim_controls_ocr_used_instead_of_full_read_state(monkeypatch, tmp_path):
    core = _make_core(tmp_path)
    slim = SimpleNamespace(
        frozen=False, refresh_cost=0, free_refreshes=1, upgrade_pending=True,
        refresh_button_center=(1216, 458), freeze_button_center=(1066, 458),
        upgrade_button_center=(223, 653),
    )
    core.vision = SimpleNamespace(
        geo=SimpleNamespace(update_viewport_from_image=lambda *a, **k: None),
        read_state=Mock(side_effect=AssertionError("抓包模式不应调用整屏视觉 read_state")),
        is_shop_expanded=lambda *a, **k: True,
        read_packet_slim_controls=Mock(return_value=slim),
        _run_ocr=lambda *a, **k: [],
        _join_ocr_text=lambda boxes: "",
        matcher=SimpleNamespace(op_tiers={}),
    )
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: _snapshot())
    monkeypatch.setattr("agent.main.sync_controller_ledger_from_packet", lambda *a, **k: None, raising=False)
    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    st = core.read_live_state(object(), img, read_shop=True, controls_only=False, k=1.0)
    assert st.free_refreshes == 1 and st.refresh_cost == 0
    assert st.upgrade_pending is True
    assert st.refresh_button_center == (1216, 458)
    assert st.upgrade_button_center == (223, 653)
    core.vision.read_packet_slim_controls.assert_called_once()


def test_check_phase_packet_fast_path_skips_vision(monkeypatch, tmp_path):
    from agent.main import _AutoInputStopped
    core = _make_core(tmp_path)
    card = ShopSlotReading(slot=2, name="异客", kind="operator", price=3)
    state = LiveScreenState(width=1280, height=720, is_rest_phase=True, shop_expanded=True,
                            round_num=8, money=7, theme="terminal")
    snap = _snapshot(round=8, gold=7, prepReady=False)
    purchase, frame = _basic_purchase(core, card=card, state=state, snapshot=snap, price=3)
    purchase.vision.purchase_phase_active = Mock(side_effect=AssertionError("抓包模式不应跑视觉阶段校验"))
    purchase._frame = Mock(return_value=frame)
    purchase._check_phase(frame)  # 不应抛错，也不应调用视觉
    purchase.vision.purchase_phase_active.assert_not_called()
    # 协议显示已准备就绪 → 立即中止，不进入 900ms 重试
    purchase2, frame2 = _basic_purchase(core, card=card, state=state,
                                        snapshot=_snapshot(round=8, gold=7, prepReady=True), price=3)
    purchase2._frame = Mock(return_value=frame2)
    with pytest.raises(_AutoInputStopped):
        purchase2._check_phase(frame2)


def test_packet_free_operator_pick_receipt_confirmed_by_bench(tmp_path):
    core = _make_core(tmp_path)
    card = ShopSlotReading(slot=3, name="遥", kind="operator", price=0)
    state = LiveScreenState(width=1280, height=720, is_rest_phase=True, shop_expanded=True,
                            round_num=12, money=3, in_promo_pick=True, theme="terminal")
    snap_cur = {
        "phase": "prep", "round": 12, "gold": 3, "term": 5, "price": 10, "shopSlots": 6,
        "hp": 25, "prepReady": False,
        "shop": [{"slot": 0, "name": "遥", "price": 0, "kind": "operator"}],
        "board": [], "bench": [{"slot": 0, "name": "甲"}], "beq": [], "covenants": {},
    }
    holder = {"snap": snap_cur}
    core._packet_fresh_snapshot = lambda **kw: holder["snap"]
    core._check_auto_input = Mock()
    core.read_manual_control = Mock(return_value={"pending_commands": [], "paused": False})
    core.vision = SimpleNamespace(detect_occupied_bench_slots=lambda *a, **k: [],
                                  matcher=SimpleNamespace(op_tiers={}))
    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
    actor = SimpleNamespace(k=1.0, dry_run=True)
    from agent.main import _ShopPurchase
    purchase = _ShopPurchase(core, object(), actor, lambda: frame, state, card, frame, 0, set(), [])
    assert purchase._packet_receipt() is None
    holder["snap"] = {**snap_cur, "bench": [{"slot": 0, "name": "甲"}, {"slot": 1, "name": "遥"}]}
    receipt = purchase._packet_receipt()
    assert receipt is not None and receipt.confirmed and receipt.debit is False and receipt.new_slot == 8


def test_purchase_run_packet_wait_skips_vision_capture(tmp_path):
    core = _make_core(tmp_path)
    card = ShopSlotReading(slot=2, name="异客", kind="operator", price=3)
    state = LiveScreenState(width=1280, height=720, is_rest_phase=True, shop_expanded=True,
                            round_num=8, money=8, theme="terminal")
    base = _snapshot(gold=8, shop=[{"slot": 2, "name": "异客", "price": 3, "kind": "operator"}],
                     bench=[{"slot": 0, "name": "甲"}])
    confirmed = _snapshot(gold=5, shop=[], bench=[{"slot": 0, "name": "甲"}, {"slot": 1, "name": "异客"}])
    holder = {"snap": base}
    purchase, frame = _basic_purchase(core, card=card, state=state, snapshot=base, price=3,
                                      capture=Mock(side_effect=AssertionError("不应再做视觉采样")))
    core._packet_fresh_snapshot = lambda **kw: holder["snap"]
    purchase._packet_fresh_snapshot = lambda **kw: holder["snap"]
    purchase._select_and_confirm = Mock()
    purchase.confirm_clicked = True
    holder["snap"] = confirmed
    receipt = purchase.run()
    assert receipt.confirmed and receipt.debit is True and receipt.new_slot == 8


def test_deploy_packet_facing_confirmed():
    from agent.main import _BoardDeployment
    owner = SimpleNamespace(info_source="packet", _packet_fresh_snapshot=lambda **kw: {
        "phase": "prep", "board": [{"col": 3, "row": 2, "facing": "right"}]})
    fake = SimpleNamespace(owner=owner)
    assert _BoardDeployment._packet_facing_confirmed(fake, (3, 2, "right")) is True
    assert _BoardDeployment._packet_facing_confirmed(fake, (3, 2, "left")) is False
    assert _BoardDeployment._packet_facing_confirmed(fake, (1, 1, "right")) is False


def test_refresh_cost_default_is_one(tmp_path, monkeypatch):
    core = _make_core(tmp_path)
    core.vision = SimpleNamespace(
        geo=SimpleNamespace(update_viewport_from_image=lambda *a, **k: None),
        read_state=lambda *a, **k: LiveScreenState(width=1280, height=720, refresh_cost=None, free_refreshes=0),
        is_shop_expanded=lambda *a, **k: True,
        _run_ocr=lambda *a, **k: [],
        _join_ocr_text=lambda boxes: "",
    )
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: _snapshot())
    monkeypatch.setattr("agent.main.sync_controller_ledger_from_packet", lambda *a, **k: None, raising=False)
    img = np.full((720, 1280, 3), 80, dtype=np.uint8)
    st = core.read_live_state(object(), img, read_shop=False, controls_only=True, k=1.0)
    assert st.refresh_cost == 1
