"""使用发行包的策略表、真实干员特质和地图，以及离线触控记录验证实机技能。"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from agent.actions import NativeMaaActions
from agent.alphaark_live import AlphaArkTurn
from agent.alphaark_policy import Choice, Seat
from agent.commander_skills import NoTargetSkillTracker, evaluate_no_target_command, paid_refresh_requested
from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.packet_capture import PacketEvent
from agent.packet_fast import PacketMatchState
from agent.skill_targets import REPLACES_SALE, choose_drag_target
from agent.strategy_catalog import _build_fallback_entries, load_strategy_catalog
from agent.strategy_skills import BY_COMMAND, SKILLS, perform, registered_command, selected_strategy
from agent.vision import LiveScreenState, ShopSlotReading
from env import GameCatalog
from test_band_gain_skill import _make_recording_ctrl


@pytest.fixture(scope="module")
def catalog():
    return GameCatalog(resolve_data_dir())


@pytest.fixture
def scene(catalog):
    mp = catalog.maps["m10"]
    q = dict(round=9, map="m10", board=[], bench=[], unknown_bench=[], free=0, money=10, level=5,
             tiles=[(c, r, tile.is_high) for (c, r), tile in mp.tiles.items()])
    seat = Seat(q)
    for i, name in enumerate(("折光", "车尔尼", "黑键", "折桠")):
        seat.add("board", dict(uid=201 + i, cell=[i + 1, 0], name=name, elite=False, items=[]))
    seat.add("bench", dict(uid=100, slot=0, name="角峰", elite=False, items=[]))
    seat.add("bench", dict(uid=109, slot=9, name="银灰", elite=False, items=[]))
    st = LiveScreenState(
        1280, 720, is_rest_phase=True, shop_expanded=True, round_num=9, money=10, level=5,
        refresh_cost=1, frozen=False,
        shop_cards={i: ShopSlotReading(i, n, "operator" if i else "equipment", price=2)
                    for i, n in enumerate(("维式重锤", "拜松", "折光", "折桠", "角峰", "银灰"))},
    )
    return seat, st


def test_all_strategies_and_exact_active_stages():
    for rows in (load_strategy_catalog(), _build_fallback_entries()):
        solo = [s for s in rows if not s.coop_only]
        assert len(solo) == len({s.id for s in solo}) == 60
        assert Counter(s.skill_tags["gesture"] for s in solo) == {"点击": 12, "滑动": 18, "被动": 29, "随机指令": 1}
        assert [s.id for s in rows if s.coop_only] == ["band_protect"]
        assert {s.id for s in rows if s.strategy_type != "passive"} == set(SKILLS)
        for entry in rows:
            if entry.strategy_type == "passive":
                assert not registered_command(dict(strategy_id=entry.id, strategy_command_strategy_id=entry.id))
                continue
            spec = SKILLS[entry.id]
            assert spec.commander == entry.initiator and spec.display_name == entry.name
            if entry.description:
                assert ("点击使用" in entry.description) == (spec.interaction == "click")
                assert ("拖拽使用" in entry.description) == (spec.interaction == "drag_target")
    raw = json.loads((Path(__file__).resolve().parents[1] / "data/stronghold_proto/skill-info.zh_CN.json").read_bytes())
    assert {k for k, row in raw.items() if row["t"] == "ACTIVE"} == set(BY_COMMAND)
    for command, row in raw.items():
        state = dict(strategy_id=row["bid"], strategy_command_id=command)
        spec = registered_command(state)
        if row["t"] == "ACTIVE":
            assert spec and spec.strategy_id == row["bid"] and spec.cost == row["c"]
        else:
            assert spec is None


def test_random_and_conflicting_commands():
    p = dict(strategy_id="band_random", strategy_command_id="aceffect_band_79",
             strategy_command_strategy_id="band_yan")
    assert registered_command(p) == SKILLS["band_yan"]
    assert selected_strategy("band_random", p) == "band_yan"
    for bad in (dict(strategy_command_choices=["a", "b"]), dict(strategy_command_id="aceffect_band_67"),
                dict(strategy_command_strategy_id="band_gain")):
        assert not registered_command(p | bad) and not selected_strategy("band_random", p | bad)
    assert not selected_strategy("band_yan", dict(strategy_id="band_yan", strategy_command_id="aceffect_band_97"))
    assert not selected_strategy("band_yan", dict(strategy_id="band_gain"))
    assert registered_command(dict(strategy_id="band_egir", strategy_command_id="aceffect_band_67")) is None


DRAGS = [k for k, s in SKILLS.items() if s.interaction == "drag_target"]
CLICKS = [k for k, s in SKILLS.items() if s.interaction == "click" and k != "band_protect"]


def choose(sid, scene, catalog, **opts):
    seat, st = scene
    args = dict(seat=seat, st=st, catalog=catalog, tracker=NoTargetSkillTracker(),
                kind="sell" if sid in REPLACES_SALE else "end", hand_free=8, sale_uid=100)
    return choose_drag_target(SKILLS[sid], **(args | opts))


@pytest.mark.parametrize("sid", DRAGS)
def test_all_drag_commands_reach_a_valid_target_once(sid, scene, catalog, monkeypatch):
    spec = SKILLS[sid]
    target = choose(sid, scene, catalog)
    assert target is not None
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    ctrl, events = _make_recording_ctrl()
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *a: None)
    actor = NativeMaaActions(ctrl, geo, 1280, 720, dry_run=False, ui_scale=1.0)
    assert perform(actor, spec, target, expanded=True, preview=True)
    assert not events
    assert perform(actor, spec, target, expanded=True)
    origin = geo.active_strategy_btn(1280, 720, 1.)
    if "shop_slot" in target:
        assert not any(evt[0] == "click" for evt in events)
        dest = geo.shop_card_tap(target["shop_slot"], 1280, 720, 1.)
    elif "slot" in target:
        assert sid in REPLACES_SALE or sid in ("band_copy", "band_gain", "band_jenga", "band_prepfin")
        dest = geo.bench_slot_point(target["slot"], 1280, 720, shop_expanded=False, k=1.)
    else:
        dest = geo.board_cell_point(*(target.get("cell") or target["tile"]), 1280, 720, shop_expanded=False)
    assert [x for x in events if x[0] == "down"] == [("down", origin.x, origin.y)]
    assert [x for x in events if x[0] == "move"][-1] == ("move", dest.x, dest.y)
    assert [x for x in events if x[0] == "up"] == [("up",)]
    if sid in REPLACES_SALE:
        assert target["uid"] == 100
    if sid == "band_gain":
        assert target["name"] == "车尔尼"
    if sid == "band_prepfin":
        assert target["name"] == "折光"
    if sid == "band_limit":
        assert target["name"] == "黑键"


@pytest.mark.parametrize("sid", CLICKS)
def test_all_solo_click_commands_one_tap(sid, scene, monkeypatch):
    spec = SKILLS[sid]
    _, st = scene
    dec = evaluate_no_target_command(
        sid, round_num=9, round_token=9, funds=10, shop_level=5, shop_cards=st.shop_cards, board_count=4,
        hand_free=8, tracker=NoTargetSkillTracker(), hud_ready=True, want_refresh=True, paid_refresh=True,
        command_id=spec.command_ids[0],
    )
    assert dec.should_use, dec.reason
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    ctrl, events = _make_recording_ctrl()
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *a: None)
    actor = NativeMaaActions(ctrl, geo, 1280, 720, dry_run=False, ui_scale=1.)
    assert not perform(actor, spec, {"cell": (0, 1)}, expanded=True)
    assert perform(actor, spec, None, expanded=False, preview=True) and not events
    assert perform(actor, spec, None, expanded=True)
    point = geo.active_strategy_btn(1280, 720, 1.)
    assert events == [("click", point.x, point.y)]


@pytest.mark.parametrize("sid,target", [
    ("band_gain", {"slot": -1}), ("band_gain", {"cell": (1, 4)}), ("band_copy", {"slot": True}),
    ("band_transfer", {"slot": 0}), ("band_transfer", {"shop_slot": 6, "kind": "operator"}),
    ("band_iberia", {"shop_slot": 4, "kind": "equipment"}), ("band_pudd", {"shop_slot": 0, "kind": "operator"}),
    ("band_pudd", {"shop_slot": 1, "kind": "equipment", "slot": 1}), ("band_dance", {"cell": (2, 2)}),
    ("band_treasure", {"tile": (True, 1)}), ("band_jenga", None), ("band_yan", {"shop_slot": 5}),
])
def test_ambiguous_wrong_and_off_board_targets_are_never_touched(sid, target):
    actor = Mock()
    assert not perform(actor, SKILLS[sid], target, expanded=True)
    assert not actor.method_calls


@pytest.mark.parametrize("mid", ["m01", "m02", "m03", "m04", "m05", "m06", "m09", "m10", "m11", "m12"])
def test_tiles_use_actual_routes_occupied_cells_and_upgrades(scene, catalog, mid):
    seat, st = scene
    mp = catalog.maps[mid]
    seat.state.update(map=mid, board=[], tiles=[(c, r, t.is_high) for (c, r), t in mp.tiles.items()])
    tr = NoTargetSkillTracker()
    for _ in range(4):
        target = choose("band_dance", scene, catalog, tracker=tr)
        cell = target["tile"]
        assert mp.tiles[cell].on_route and cell not in tr.acted_tiles
        tr.acted_tiles += (cell,)
    treasure = choose("band_treasure", scene, catalog)["tile"]
    assert mp.tiles[treasure].on_route and not mp.tiles[treasure].is_high and not mp.tiles[treasure].is_sealed_ground
    # 发行包的格子表采用左上原点，实机点击使用左下原点。
    from agent.model_catalog import shared_data
    table = shared_data(Path(__file__).resolve().parents[1] / "models", "stages.json") / "stages.json"
    if table.is_file():
        stage = json.loads(table.read_bytes())["act3autochess_" + mid]
        for c, r in (*tr.acted_tiles, treasure):
            tile = stage["tiles"][stage["rows"][12 - r][3 + c]]
            assert tile["passable"] == "ALL"
            if (c, r) == treasure:
                assert tile["height"] == "LOW" and tile["buildable"] in ("MELEE", "ALL")
    seat.state["board"] = [{"cell": treasure}]
    assert (choose("band_treasure", scene, catalog) or {}).get("tile") != treasure
    assert [SKILLS["band_dance"].charges(n) for n in (1, 3, 4, 7, 8, 11, 12, 15)] == [1, 1, 2, 2, 3, 3, 4, 4]


@pytest.mark.parametrize("sid", sorted(REPLACES_SALE))
def test_removal_only_with_matching_confirmed_model_sale(sid, scene, catalog):
    seat, _ = scene
    assert not choose(sid, scene, catalog, kind="end")
    assert not choose(sid, scene, catalog, sale_uid=999)
    assert not choose(sid, scene, catalog, blocked={("unverified", 100)})
    seat.pieces[100]["elite"] = True
    assert not choose(sid, scene, catalog)
    seat.pieces[100].update(elite=False, items=[{"name": "维式重锤"}])
    assert not choose(sid, scene, catalog)
    seat.pieces[100].update(items=[], name="拜松")
    assert not choose("band_yan2", scene, catalog)


def test_shop_frozen_unknown_free_slot_and_consumable_protections(scene, catalog):
    seat, st = scene
    st.frozen = True
    assert not any(choose(k, scene, catalog) for k in ("band_iberia", "band_transfer", "band_pudd"))
    st.frozen = False
    for item in ("盟约之币", "信标", "紧急调度券", "未识别"):
        st.shop_cards[0].name = item
        assert not choose("band_pudd", scene, catalog)
    st.shop_cards[0].name = "维式重锤"
    st.uncertain_shop_slots = list(range(5))
    st.shop_cards[5].bought = True
    assert not any(choose(k, scene, catalog) for k in ("band_iberia", "band_transfer", "band_pudd"))
    st.uncertain_shop_slots.clear()
    st.free_refreshes = 1
    assert not choose("band_transfer", scene, catalog, kind="refresh")
    assert not choose("band_copy", scene, catalog, hand_free=0)
    seat.state["bench"] = []
    assert not choose("band_breakaway", scene, catalog)


def test_yan_real_paid_refresh_budget_and_limits(scene):
    seat, st = scene
    t = NoTargetSkillTracker()
    params = dict(round_num=9, round_token=9, funds=3, shop_level=5, shop_cards=st.shop_cards,
                  hand_free=0, board_count=4, tracker=t, command_id="aceffect_band_79")
    def fire(left, **extra):
        return evaluate_no_target_command("band_yan", **(params | dict(packet_left=left, paid_refresh=True) | extra))
    assert not paid_refresh_requested(st, "end")
    assert not paid_refresh_requested(st, "refresh", {"free": 1})
    assert not paid_refresh_requested(st, "refresh", {}, NS(free_refreshes=1))
    st.refresh_cost = 0
    assert not paid_refresh_requested(st, "refresh")
    st.refresh_cost = 1
    assert paid_refresh_requested(st, "refresh", seat.state)
    assert not fire(2, in_promo_pick=True).should_use
    assert not fire(2, paid_refresh=False, want_refresh=True).should_use
    assert not fire(2, command_id="aceffect_band_97").should_use
    assert not fire(2, funds=0).should_use
    for left in (2, 1):
        dec = fire(left)
        assert dec.should_use and dec.cost == 1 and dec.refreshes_shop
        t.record_attempt(9, packet_left=left)
        t.record_success(9, 9)
        assert not fire(left).should_use
    assert not fire(0).should_use
    assert fire(2, round_num=10, round_token=10).should_use


def test_unlocks_and_growing_cost(scene):
    _, st = scene
    t = NoTargetSkillTracker()
    def decide(sid, **kw):
        return evaluate_no_target_command(sid, **(dict(
            round_num=9, round_token=9, funds=1, shop_level=5, shop_cards=st.shop_cards,
            hand_free=1, board_count=5, tracker=t, hud_ready=True) | kw))
    assert not decide("band_egir", shop_level=3).should_use
    assert decide("band_egir", shop_level=4).should_use
    assert not decide("band_egir", command_id="aceffect_band_67").should_use
    assert decide("band_rich", command_id="aceffect_band_54").should_use
    assert not decide("band_rich", command_id="aceffect_band_55").should_use
    assert not decide("band_protect").should_use
    assert decide("band_lethania").should_use
    t.record_attempt(9)
    t.record_success(9, 9)
    expensive = decide("band_lethania", round_num=10, round_token=10)
    assert not expensive.should_use and expensive.cost == 2
    assert decide("band_lethania", round_num=10, round_token=10, packet_cost=1).should_use


def test_uses_and_cooldown_are_not_interchangeable():
    tr = NoTargetSkillTracker()
    spec = SKILLS["band_jenga"]
    tr.sync_round(3)
    assert not tr.drag_available(spec, 3, "", 1)
    tr.sync_round(4)
    assert tr.drag_available(spec, 4, "", 1)
    tr.record_attempt(4)
    tr.record_success(4, 4)
    for n in (5, 6, 7):
        tr.sync_round(n)
        assert tr.drag_available(spec, n, "", None) == (n == 7)
    tr.reset()
    tr.sync_round(1)
    assert tr.drag_available(SKILLS["band_copy"], 1, "", 1)
    tr.record_attempt(1)
    tr.record_success(1, 1)
    tr.sync_round(2)
    assert not tr.drag_available(SKILLS["band_copy"], 2, "", 1)


def _live_turn(sid, catalog, scene):
    seat, st = scene
    spec = SKILLS[sid]
    cmd = spec.command_ids[0]
    if sid == "band_dance":
        cmd = spec.command_ids[2]
    p = PacketMatchState()
    amount = spec.charges(9, cmd)
    p.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload=dict(
        round_num=9, is_rest_phase=True, strategy_id=sid, money=10,
        command=dict(strategy_id=sid, id=cmd, cost=spec.cost, limit=amount, left=amount, used=0))))
    control = {"auto_commander_skill": True, "pending_commands": [], "paused": False}
    o = NS(match_strategy_id=sid, info_source="packet", _packet_bridge=NS(state=p), _state_round_token=lambda s: s.round_num,
           read_manual_control=lambda: control, _check_auto_input=Mock(), vision=Mock(), match_map_id="m10",
           _watching_teammate=lambda _: False, live_bench_slots=[(0, "角峰"), (9, "银灰")], live_bench_meta={},
           _invalidate_after_recruitment_use=Mock(), _invalidate_free_refresh_cache=Mock())
    b = NS(env=NS(catalog=catalog, strategy_id=sid), record=Mock())
    turn = AlphaArkTurn(o, b, None, None, 1., [])
    turn.actor = Mock(dry_run=False)
    turn.st, turn.locked = st, set()
    turn._sync_strategy_skill_round(9)
    turn._snapshot = Mock()
    turn.current = Mock(return_value=None)
    turn._confirm = Mock(return_value=NS(elite=0, equips=()))
    return turn, p


@pytest.mark.parametrize("sid", DRAGS + CLICKS)
def test_real_dispatch_for_every_solo_active_skill(sid, catalog, scene):
    seat, st = scene
    turn, p = _live_turn(sid, catalog, scene)
    actor = turn.actor
    kind = "sell" if sid in REPLACES_SALE else "refresh" if sid == "band_yan" else "end"
    def send():
        if sid in CLICKS:
            return turn._try_click_no_target_skill(seat, st, img=None, want_refresh=True, choice_kind=kind)
        return turn._try_drag_skill(seat, st, None, Choice(kind, "模拟指令", {"uid": 100}), set())
    ctl = turn.owner.read_manual_control()
    ctl["auto_commander_skill"] = False
    assert not send()
    ctl["auto_commander_skill"] = True
    for key in ("is_battle", "is_ready", "in_promo_pick", "is_spectating"):
        setattr(st, key, True)
        assert not send()
        setattr(st, key, False)
    assert not actor.method_calls
    if sid == "band_gain":
        def consume(*args, **kwargs):
            p.strategy_command_left, p.strategy_command_used = 0, 1
        actor.drag_active_strategy_to_board_cell.side_effect = consume
    assert send()
    assert not send()  # 不重放同一帧/同一份剩余次数报告
    assert len(turn.actions) == 1
    if sid in CLICKS:
        actor.click_active_strategy.assert_called_once()
    else:
        assert sum(call[0].startswith("drag_active_strategy") for call in actor.method_calls) == 1
        actor.click_active_strategy.assert_not_called()
    if sid == "band_yan":
        actor.refresh_shop.assert_not_called()
        assert turn.owner._alpha_refresh_probe["used"] and turn._pending_refresh[:2] == (10, 0)
        turn.brain.record.assert_called_once_with("refresh")


@pytest.mark.parametrize("sid", DRAGS + CLICKS)
def test_packet_review_to_normal_turn_never_replays_choice(sid, scene, catalog):
    """模型没有对应动作头时，走真实休整期分发。原决策直接作废，下一步重新决策。"""
    from agent.packet_fast import PacketFastController
    from test_packet_fast import _ScriptedPacketSource

    seat, st = scene
    turn, packet = _live_turn(sid, catalog, scene)
    o, b = turn.owner, turn.brain
    control = o.read_manual_control()
    control.update(auto_equip=True)
    o._alpha_price_recheck = None
    o._alpha_uncertain_items = set()
    o._guard_identity = None
    b.sync_live_state = Mock()
    b.observe = Mock(return_value=seat)
    kind = "sell" if sid in REPLACES_SALE else "refresh" if sid == "band_yan" else "end"
    choice = Choice(kind, kind, {"uid": 100})
    b.decide = Mock(return_value=choice)
    b.last_decision = dict(reason="offline", rank=1, logit=1.)
    pf = PacketFastController(_ScriptedPacketSource([]), owner=o, brain=b)
    pf._receipt_context = object()
    pf.state = packet
    packet.board_units = {tuple(row["cell"]): dict(row) for row in seat.state["board"]}
    packet.bench_units = {row["slot"]: dict(row) for row in seat.state["bench"]}
    assert pf._can_review_command(st, {"mode": "auto"}, control)
    assert pf._needs_command_review(st, kind, seat, choice, set())
    assert not pf._can_review_command(st, {"mode": "auto"}, control | dict(auto_commander_skill=False))
    turn._resolve_unread = Mock(return_value=False)
    turn._remove = Mock(side_effect=AssertionError("技能后不能补卖"))
    turn._finish_purchase = Mock(side_effect=AssertionError("施放后应重新观察，不能直接就绪"))
    def consume(*args, **kwargs):
        packet.strategy_command_left -= 1
        packet.strategy_command_used += 1
    for key in ("click_active_strategy", "drag_active_strategy_to_board_cell",
                "drag_active_strategy_to_bench_slot", "drag_active_strategy_to_shop_slot"):
        getattr(turn.actor, key).side_effect = consume
    turn.step(turn.actor, st, None, set(), set(), "m10", lambda _: True)
    assert packet.strategy_command_used == 1 and len(turn.actions) == 1
    assert SKILLS[sid].display_name in turn.actions[0]
    assert not turn.ended
    turn.actor.refresh_shop.assert_not_called()


def test_packet_review_blocks_free_stale_swapped_and_unselected_commands(scene, catalog):
    from agent.packet_fast import PacketFastController
    from test_packet_fast import _ScriptedPacketSource
    seat, st = scene
    turn, p = _live_turn("band_yan", catalog, scene)
    pf = PacketFastController(_ScriptedPacketSource([]), owner=turn.owner, brain=turn.brain)
    pf._receipt_context, pf.state = object(), p
    assert not pf._needs_command_review(st, "end", seat)
    assert not pf._needs_command_review(st, "buy", seat)
    p.free_refreshes = 1
    assert not pf._needs_command_review(st, "refresh", seat)
    p.free_refreshes = 0
    assert pf._needs_command_review(st, "refresh", seat)
    for k, v in (("round_num", 8), ("strategy_command_round", 8), ("strategy_command_left", 0),
                 ("strategy_command_choices", ("a", "b")), ("strategy_command_id", "aceffect_band_97"),
                 ("strategy_command_id", "aceffect_band_67"), ("strategy_id", "band_bonus")):
        original = getattr(p, k)
        setattr(p, k, v)
        assert not pf._can_review_command(st, {}, {}), k
        assert not turn._try_click_no_target_skill(seat, st, img=None, want_refresh=True, choice_kind="refresh")
        setattr(p, k, original)
    assert not turn.actor.method_calls


def test_cooldown_defaults_require_visual_confirmation(scene, catalog):
    seat, st = scene
    turn, p = _live_turn("band_jenga", catalog, scene)
    p.apply_event(PacketEvent(seq=2, ts=2., kind="round_sync", payload=dict(
        round_num=9, is_rest_phase=True, money=10,
        command=dict(strategy_id="band_jenga", id="aceffect_band_89", limit=3, used=0, left=3))))
    assert p.strategy_command_id == "aceffect_band_89" and p.strategy_command_left is None
    choice = Choice("end", "结束", {})
    for hud in (None, False, True, True):
        turn.owner.vision.detect_active_strategy_ready.return_value = hud
        expected = hud is True and not turn.actions
        assert turn._try_drag_skill(seat, st, object(), choice, set()) is expected
    turn.actor.drag_active_strategy_to_board_cell.assert_called_once()


def test_displayed_skill_is_independent_of_model_specific_gain_flag(scene, catalog):
    turn, p = _live_turn("band_yan", catalog, scene)
    screen = p.to_live_screen_state()
    assert not screen.strategy_skill_ready  # 不把点击指令交给铃兰专用的拖动动作头
    assert screen.strategy_skill_state["gesture"] == "点击"
    assert screen.strategy_skill_state["ready"] and screen.strategy_skill_state["left"] == 2
    p.is_spectating = True
    assert p.to_live_screen_state().strategy_skill_state is None


@pytest.mark.parametrize("sid,kind,method", [
    ("band_yan", "refresh", "click_active_strategy"),
    ("band_shield", "end", "drag_active_strategy_to_board_cell"),
    ("band_dance", "end", "drag_active_strategy_to_board_cell"),
    ("band_pudd", "end", "drag_active_strategy_to_shop_slot"),
])
def test_native_bridge_to_guarded_ocr_command(sid, kind, method, tmp_path, scene, catalog, monkeypatch):
    """真实的抓包入口和识图接管。仅替代图像、策略输出和设备，所有触控都记录在内存。"""
    from agent.main import StrongholdAgentController
    from agent.packet_fast import BackgroundPacketBridge
    from agent.stronghold_proto import CommandToken, StrongholdBinaryDecoder
    from test_packet_fast import _ScriptedPacketSource

    seat, st = scene
    owner = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    owner.match_strategy_id = sid
    owner.match_map_id = "m10"
    owner._perception_mode = "packet_fast"
    src = _ScriptedPacketSource([])
    src.source_kind = "fixture_live"
    brain = NS(is_alphaark=True, env=NS(strategy_id=sid, catalog=catalog), sync_live_state=Mock(),
               observe=Mock(return_value=seat), decide=Mock(return_value=Choice(kind, kind, {})),
               record=Mock(), last_decision=dict(reason="offline", rank=1, logit=1.))
    bridge = BackgroundPacketBridge(src, owner=owner, brain=brain, round_entry_settle_sec=0)
    owner._packet_bridge = bridge
    p = bridge.pf.state
    spec = SKILLS[sid]
    cid = spec.command_ids[-1 if sid == "band_shield" else 2 if sid == "band_dance" else 0]
    command = StrongholdBinaryDecoder()._build_command_info(
        [CommandToken(cid, 0, spec.cost, 0, spec.charges(st.round_num, cid))])
    assert command["strategy_id"] == sid
    p.apply_event(PacketEvent(seq=1, ts=1., kind="round_sync", payload=dict(
        round_num=9, is_rest_phase=True, strategy_id=sid, mode_id="mode_single_1", money=10,
        level=5, refresh_cost=1, free_refreshes=0, seat=1, my_seat=1, command=command)))
    monkeypatch.setattr(bridge.pf, "project_to_controller", lambda **kw: st)
    assert bridge.is_rest_turn_ready()[0]
    ctx, actor = object(), Mock(dry_run=False)
    cfg = dict(mode="auto", model_path="alphaark", auto_ready=True)
    result = bridge.execute_rest_turn(None, cfg, actor=actor, ocr_context=ctx)
    assert result.get("degraded_reason") == "commander_review", result
    assert result["ocr_turn"] and not actor.method_calls
    turn = AlphaArkTurn(owner, brain, ctx, None, 1., [])
    turn._snapshot = Mock()
    turn._resolve_unread = Mock(return_value=False)
    def consume(*args, **kwargs):
        p.strategy_command_used += 1
        p.strategy_command_left -= 1
        p.strategy_command_seq += 1
    getattr(actor, method).side_effect = consume

    def ocr(context, controller, params):
        assert context is ctx and owner._packet_recovery_guard()
        assert bridge.command_snapshot(9).strategy_command_id == cid
        turn.step(actor, st, None, set(), set(), "m10", lambda _: True)
        return {"actions": list(turn.actions)}

    monkeypatch.setattr(owner, "_execute_rest_turn_ocr_body", ocr)
    result = owner._recover_packet_turn(ctx, None, cfg, bridge, result)
    assert len(result["actions"]) == 1 and spec.display_name in result["actions"][0]
    assert owner._packet_recovery_guard is None and bridge.command_snapshot(9) is None
    getattr(actor, method).assert_called_once()
    actor.refresh_shop.assert_not_called()
    assert p.strategy_command_used == 1


@pytest.mark.parametrize("cid", ["aceffect_band_75", "aceffect_band_62", "aceffect_band_71"])
def test_wire_zero_discount_and_truncated_record(cid):
    from agent.stronghold_proto import StrongholdBinaryDecoder, parse_command_tokens
    decoder = StrongholdBinaryDecoder()
    raw = cid.encode() + bytes([1, 0, 0, 1])
    good = decoder._build_command_info(parse_command_tokens(raw))
    assert good["cost"] == 0 and good["left"] == 1
    incomplete = decoder._build_command_info(parse_command_tokens(raw[:-2]))
    assert incomplete["cost"] is None and incomplete["left"] == 0


def test_yan_two_distinct_shelves_then_normal_refresh(scene, catalog):
    seat, st = scene
    turn, p = _live_turn("band_yan", catalog, scene)
    def fire():
        return turn._try_click_no_target_skill(seat, st, img=object(), want_refresh=True, choice_kind="refresh")
    for used, name in enumerate(("小满", "年"), 1):
        p.free_refreshes = 1
        assert not fire()
        p.free_refreshes = 0
        assert fire() and not fire()
        assert turn.owner._alpha_refresh_probe["used"]
        p.strategy_command_used, p.strategy_command_left = used, 2 - used
        st.money -= 1
        p.money = st.money
        st.shop_cards[1] = ShopSlotReading(1, name, "operator", price=2)
        assert turn._verify_previous(st) is st and turn.owner._alpha_pending_shop is None
    assert not fire()
    assert turn.actor.click_active_strategy.call_count == 2
    turn.actor.refresh_shop.assert_not_called()


def test_yan_invalid_counters_and_money_do_not_bypass_checks(scene, catalog):
    seat, st = scene
    turn, p = _live_turn("band_yan", catalog, scene)
    turn.owner.vision.detect_active_strategy_ready.return_value = True
    p.strategy_command_cost_known, p.strategy_command_cost, p.money = False, 0, 0
    assert not p.to_live_screen_state().strategy_skill_state["ready"]
    p.money = 10
    for limit, left, used in ((None, None, None), (None, 1, None), (1, 2, 0), (2, 2, 1), (2, None, None)):
        p.strategy_command_limit, p.strategy_command_left, p.strategy_command_used = limit, left, used
        assert not turn._try_click_no_target_skill(seat, st, img=object(), want_refresh=True, choice_kind="refresh")
    turn.actor.click_active_strategy.assert_not_called()


def test_ursus_buys_share_discount_between_ocr_and_packet(scene, catalog):
    from agent.main import _ShopPurchase, _PurchaseReceipt
    from agent.packet_fast import PacketFastController
    from agent.packet_receipts import PendingReceipt

    _, st = scene
    turn, p = _live_turn("band_ursus", catalog, scene)
    o, brain = turn.owner, turn.brain
    o._reconcile_operator_merge_on_buy = Mock(return_value=False)
    o._realign_live_shop_roster = Mock()
    brain.apply_shadow_action = Mock()
    brain.env.shop = st.shop_cards
    # 已通过购买确认，同一份回执不能重复减价。
    buy = _ShopPurchase.__new__(_ShopPurchase)
    buy.__dict__.update(owner=o, live=True, visible=True, operator=True, card=st.shop_cards[3],
                        paid=True, committed=False, state=st, may_merge=False, roster_locked=False, label="折桠")
    receipt = _PurchaseReceipt(True, True, 3, frozenset({0, 3, 9}))
    buy.commit(receipt, brain)
    with pytest.raises(RuntimeError):
        buy.commit(receipt, brain)
    tracker = o._no_target_skill_tracker
    assert tracker.command_discount == 1
    ctrl = NS(owner=o, brain=brain)
    for name, price, promo in (("折桠", 2, False), ("角峰", 2, False), ("折桠", 0, True)):
        p.shop_cards = {1: dict(kind="operator", name=name, bought=False, price=price)}
        p.in_promo_pick = promo
        pm = PendingReceipt(p, "buy", slot=1)
        PacketFastController._record_alphaark_receipt(ctrl, NS(raw={}), pm)
    assert tracker.command_discount == 2
    decision = evaluate_no_target_command("band_ursus", round_num=9, round_token=9, funds=3, shop_level=5,
                                          shop_cards={}, hand_free=2, board_count=3, tracker=tracker, hud_ready=True)
    assert decision.should_use and decision.cost == 3
    tracker.record_success(9, 9)
    assert not tracker.command_discount


@pytest.mark.parametrize("sid", ["band_yan", "band_shield"])
def test_spectator_image_blocks_own_command_even_if_packet_has_not_caught_up(sid, scene, catalog):
    seat, st = scene
    turn, _ = _live_turn(sid, catalog, scene)
    turn.owner._watching_teammate = lambda img: True
    assert not turn._try_click_no_target_skill(seat, st, img=object(), want_refresh=True, choice_kind="refresh")
    assert not turn._try_drag_skill(seat, st, object(), Choice("end", "结束", {}), set())
    assert not turn.actor.method_calls


def test_installed_active_filters_and_charges():
    from agent.model_catalog import shared_data
    path = shared_data(Path(__file__).resolve().parents[1] / "models", "bands.json") / "bands.json"
    if not path.is_file():
        pytest.skip("需要发行包的 bands.json")
    bindings = {
        ("NO_TARGET", None): "none", ("COMMON_CHESS", "CHAR"): "any_unit",
        ("SHOP_SLOT", "CHAR"): "shop_char", ("SHOP_SLOT", "EQUIP"): "shop_equip",
        ("MAP_TILE", "PASSABLE"): "path", ("MAP_TILE", "PASSABLE_AND_BUILDABLE"): "ground",
    }
    table = json.loads(path.read_bytes())
    found = set()
    for sid, band in table.items():
        for cmd in band.get("skills") or []:
            if cmd.get("type") != "ACTIVE":
                continue
            cid = cmd["effectId"]
            spec = BY_COMMAND[cid]
            assert spec.strategy_id == sid and spec.cost == cmd["cost"]
            assert spec.target_scope == bindings[cmd["targetType"], cmd.get("targetFilterType")]
            assert spec.availability == cmd["availType"]
            expected = spec.charges(1, cid) if spec.availability == "ROUND_RESET" else spec.count
            assert expected == cmd["availCount"]
            found.add(cid)
    assert found == set(BY_COMMAND)


@pytest.mark.parametrize("sid", ["band_pudd", "band_treasure", "band_evolve"])
def test_last_coin_skill_only_uses_a_confirmed_paid_refresh(sid, scene, catalog):
    from agent.packet_fast import PacketFastController
    from test_packet_fast import _ScriptedPacketSource

    seat, st = scene
    turn, p = _live_turn(sid, catalog, scene)
    pf = PacketFastController(_ScriptedPacketSource([]), owner=turn.owner, brain=turn.brain)
    pf.state = p
    def review(kind):
        return pf._needs_command_review(st, kind, seat, Choice(kind, kind, {"uid": 100}))
    def send(kind):
        return turn._try_drag_skill(seat, st, None, Choice(kind, kind, {"uid": 100}), set())
    assert not review("refresh") and not send("refresh")  # 还有多余的资金时不替代
    seat.state["money"] = p.money = st.money = 1
    st.refresh_cost = p.refresh_cost = 1
    for kind in ("buy", "sell", "equip", "field", "level"):
        assert not review(kind) and not send(kind)
    for view, key, value in ((st, "money", 2), (p, "money", 2), (p, "free_refreshes", 1),
                             (st, "refresh_cost", 0), (p, "refresh_cost", 2), (st, "frozen", True),
                             (p, "strategy_command_cost", 2), (p, "strategy_command_left", 0)):
        orig = getattr(view, key)
        setattr(view, key, value)
        assert not review("refresh") and not send("refresh"), key
        setattr(view, key, orig)
    p.refresh_cost = st.refresh_cost = None
    assert not review("refresh") and not send("refresh")
    p.refresh_cost = st.refresh_cost = 1
    assert not turn.actor.method_calls
    assert review("refresh") and send("refresh")
    assert not review("refresh") and not send("refresh")
    assert sum(c[0].startswith("drag_active_strategy") for c in turn.actor.method_calls) == 1
    turn.actor.refresh_shop.assert_not_called()
    turn.brain.record.assert_not_called()
