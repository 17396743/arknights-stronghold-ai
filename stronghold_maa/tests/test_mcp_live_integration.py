"""Exercise the workbench → child → MCP client path without a device."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from agent.actions import AutoInputStopped
from agent.guide_rag import GameCatalogLookup
from agent.main import StrongholdAgentController
from agent.mcp_bridge import McpDecisionBridge, validate_submitted_action
from agent.onnx_brain import ACT_END_TURTLE, EquipInst
from agent.packet_fast import PacketFastController
from agent.vision_ai import _build_label_name_lookup
from mcp_server import StdioMcpServer


ROOT = Path(__file__).resolve().parents[1]


def test_child_mcp_round_trip_keeps_session_and_serializes_real_bag(tmp_path, monkeypatch):
    session = tmp_path / "session.json"
    monkeypatch.setenv("STRONGHOLD_MCP_SESSION", str(session))
    parent = McpDecisionBridge(ROOT, session_file=session)
    parent.mark_session_active()
    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    brain = core._get_brain("mcp", "mcp:agent")
    assert "MCP" in brain.active_engine_name
    item = next(iter(brain.env.catalog.equipments.values()))
    brain.env.equip_bag = [EquipInst(item, True)]
    st = NS(round_num=2, money=5, level=2, shop_cards={})
    bridge = core._get_mcp_bridge()
    client = StdioMcpServer(root_dir=ROOT, session_file=session)
    try:
        owned = json.loads(session.read_text(encoding="utf-8"))
        parent.connection_prompt()
        parent.close()
        assert json.loads(session.read_text(encoding="utf-8")) == owned
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(core._choose_action_via_mcp, brain, st, set())
            try:
                response = client._call_tool("next_decision", {"wait": 3})
                assert response["status"] == "decision", response
                assert response["brief"]["bag"] == [{"slot": 0, "name": item.name, "elite": True}]
                decision = {"decisionId": response["decisionId"]}
                bad = client._call_tool("move", {**decision, "name": "ready"})
                assert not bad["ok"] and not task.done()
                bad = client._call_tool("destroy", {**decision, "uid": 123})
                assert not bad["ok"] and not task.done()
                assert client._call_tool("ready", decision)["ok"]
                assert task.result(timeout=3) == (ACT_END_TURTLE, 0.0)
                assert not client._call_tool("ready", decision)["ok"]
            finally:
                bridge.end()
    finally:
        bridge.close()
        parent.close()
    assert not session.exists()


def test_mcp_only_accepts_offered_commands_and_unmasked_ready():
    choices = [{"id": 1, "act": 1, "endsTurn": False, "name": "buy"}]
    for action in ({"name": "ready"}, {"actionId": True}, {"name": "destroy", "uid": 1},
                   {"name": "equip", "itemUid": 1, "targetUid": 2},
                   {"name": "move", "to": {"area": "hand", "idx": 0}}):
        assert not validate_submitted_action(action, choices)[0]
    assert validate_submitted_action({"actionId": 1}, choices) == (True, choices[0])


def test_mcp_interrupted_wait_invalidates_decision(tmp_path):
    bridge = McpDecisionBridge(ROOT, session_file=tmp_path / "session.json")
    try:
        with pytest.raises(RuntimeError, match="paused"):
            bridge.request_decision({}, [], check_active=Mock(side_effect=RuntimeError("paused")))
        assert bridge._pending is None
    finally:
        bridge.close()


def test_mcp_packet_invalidates_answer_on_new_frame():
    state = NS(match_epoch=3, round_num=4, my_seat=0, last_seq=20, is_spectating=False,
               is_battle=False, is_ready=False, is_rest_phase=True, decision_active=False)
    def choose(brain, st, blocked, *, check_current):
        check_current()
        state.last_seq += 1
        check_current()

    fake = NS(state=state, owner=NS(_choose_action_via_mcp=choose), brain=NS(brain_mode="mcp"),
              source=NS(poll_events=lambda **kw: []), _retry_interrupted=lambda _: False,
              _check_source_unreadable=lambda: None)
    with pytest.raises(RuntimeError, match="取消旧 MCP"):
        PacketFastController._mcp_packet_action(fake, NS(), set(), None)


def test_mcp_preserves_pause_on_timeout_even_with_recovery(tmp_path, monkeypatch):
    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    monkeypatch.setattr(core, "_run_rest_turn", Mock(side_effect=TimeoutError("超时")))
    monkeypatch.setattr(core, "_handle_force_continue_turn_error", Mock())
    monkeypatch.setattr(core, "_is_force_continue", lambda: True)
    with pytest.raises(AutoInputStopped, match="MCP 已停止操作"):
        core._ocr_rest_actions(None, None, {"brain": "mcp", "auto_recover": True})
    assert core.read_manual_control()["paused"]
    core._handle_force_continue_turn_error.assert_not_called()


def test_bundled_metadata_works_without_native_models(tmp_path):
    shutil.copytree(ROOT / "data/stronghold_proto", tmp_path / "data/stronghold_proto")
    catalog = GameCatalogLookup(tmp_path)
    assert "叙拉古" in catalog.inspect_operator("拉普兰德")["results"][0]["bonds"]
    assert catalog.inspect_bond("莱塔尼亚")["results"][0]["isCore"]
    assert not catalog.inspect_bond("精准")["results"][0]["isCore"]
    assert catalog.inspect_item("炎国短刀")["found"]
    assert catalog.inspect_enemy("源石虫")["found"]
    lookup = _build_label_name_lookup(tmp_path)
    assert lookup["char_499_kaitou"] == ("折光", "operator")
    assert lookup["trap_1040_acarm040"] == ("炎国短刀", "equipment")


def test_mcp_rejects_foreign_session_and_ignores_ui_polling(tmp_path):
    from agent.mcp_bridge import read_session_url

    session = tmp_path / "session.json"
    parent = McpDecisionBridge(ROOT, session_file=session)
    child = McpDecisionBridge(ROOT, session_file=session)
    try:
        url = parent.mark_session_active()
        assert read_session_url(session) == url
        assert not parent._handle_rpc("/status", {})[1]["connected"]
        child.mark_session_active()
        assert parent._handle_rpc("/next_decision", {"wait": 4})[1]["handoff"]
        assert not child._handle_rpc("/status", {})[1]["connected"]
        assert read_session_url(session) != url
        child.close()
        parent.ensure_started()
        assert read_session_url(session) == url
        for invalid in (url.replace("127.0.0.1", "example.org"), url + "/extra", url + "?addr=remote"):
            session.write_text(json.dumps({"url": invalid}), encoding="utf-8")
            assert not read_session_url(session)
        session.write_text("broken", encoding="utf-8")
    finally:
        child.close()
        parent.close()


def test_mcp_projections_stop_at_current_round_and_use_the_proposed_roster(tmp_path, monkeypatch):
    from test_alphaark_live import scene
    from env import ACT_REFRESH

    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    brain = core._get_brain("mcp", "mcp:agent")
    st = scene(core, brain)
    for card in st.shop_cards.values():
        card.price = 1
    brain.sync_live_state(st, map_id="m10")
    before = (brain.env.round_num, brain.env.money, list(brain.env.board), list(brain.env.bench))
    eval_plans = core._build_mcp_lineup_evaluator(brain, st, {5})
    advisor = core._get_battle_advisor()
    original = advisor.predict_battle
    waves = []

    def predict(env, formation, **kwargs):
        waves.append((env.round_num, formation, len(env.board)))
        return original(env, formation, **kwargs)

    monkeypatch.setattr(advisor, "predict_battle", predict)
    result = eval_plans([[3], [5], [ACT_END_TURTLE, 3]])
    assert len(waves) == 2 and all(row[0] == st.round_num for row in waves)
    assert waves[0][1] and waves[1][1] is None and waves[1][2] > waves[0][2]
    assert result["plans"][0]["appliedActions"] == [brain.action_name(3)]
    assert all(result["plans"][0][field] is not None for field in ("avgHpLoss", "avgLeaks", "clearRate"))
    assert all("error" in row and "avgLeaks" not in row for row in result["plans"][1:])
    assert "error" in eval_plans([[ACT_REFRESH]])["plans"][0]
    assert (brain.env.round_num, brain.env.money, brain.env.board, brain.env.bench) == before


def test_ocr_mcp_rechecks_the_current_shop_before_automation(tmp_path, monkeypatch):
    from copy import deepcopy
    import numpy as np
    from agent.vision import LiveScreenState, ShopSlotReading

    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    before = LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=3,
                             money=5, level=2, shop_expanded=True,
                             shop_cards={0: ShopSlotReading(0, "星极", "operator", price=2)})
    frame = np.full((720, 1280, 3), 120, np.uint8)
    monkeypatch.setattr(core.vision, "is_sell_overlay_visible", lambda *args: False)
    reader = Mock(return_value=deepcopy(before))
    monkeypatch.setattr(core, "read_live_state", reader)

    def recheck():
        core._recheck_mcp_screen(None, frame, before, 1.0, 0)

    recheck()
    for key, value in (("round_num", 4), ("is_ready", True), ("is_battle", True), ("level", 3),
                       ("in_promo_pick", True), ("shop_expanded", False), ("hand_full", True),
                       ("money", 4), ("uncertain_shop_slots", [0]), ("shop_layout_conflict", "待核实")):
        reader.return_value = deepcopy(before)
        setattr(reader.return_value, key, value)
        with pytest.raises(RuntimeError, match="取消旧 MCP"):
            recheck()
    for key, value in (("name", "慕斯"), ("price", 1), ("bought", True), ("uncertain", True)):
        reader.return_value = deepcopy(before)
        setattr(reader.return_value.shop_cards[0], key, value)
        with pytest.raises(RuntimeError, match="取消旧 MCP"):
            recheck()
    monkeypatch.setattr(core, "_watching_teammate", lambda image=None: image is frame)
    with pytest.raises(RuntimeError, match="本人画面"):
        recheck()


def test_mcp_brief_uses_confirmed_offers_and_the_real_merge_rule(tmp_path):
    from agent.mcp_bridge import build_decision_brief
    from agent.vision import LiveScreenState, ShopSlotReading

    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    core.live_bench_slots = [(0, "星极")]
    core._last_detected_bench_occ = list(range(10))
    brain = core._get_brain("mcp", "mcp:agent")
    st = LiveScreenState(1280, 720, is_rest_phase=True, round_num=2, money=5, level=3,
                         shop_cards={0: ShopSlotReading(0, "星极", "operator", price=None)})

    def detail():
        state, legal = core._build_mcp_decision_payload(brain, st, set())
        return build_decision_brief(state, legal)

    brief = detail()
    assert brief["handFree"] == 0 and "价格待核实" in brief["mergeOpportunities"][0]
    st.shop_cards[0].price = 2
    assert "持有 1/2" in detail()["mergeOpportunities"][0] and "买完余 3 金" in detail()["mergeOpportunities"][0]
    st.shop_cards[0].uncertain = True
    assert not detail()["mergeOpportunities"]


@pytest.mark.parametrize("reason,count", [("observe_aborted", 3), ("ack_timeout", 1)])
def test_native_mcp_never_auto_submits_after_interrupted_decisions(tmp_path, monkeypatch, reason, count):
    from agent.packet_fast import BackgroundPacketBridge
    from test_packet_fast import _ScriptedPacketSource

    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    source = _ScriptedPacketSource([])
    source.source_kind = "fixture_live"
    bridge = BackgroundPacketBridge(source, owner=core, brain=NS(brain_mode="mcp"))
    bridge.pf.state.is_rest_phase = True
    bridge.pf.state.round_num = 3
    monkeypatch.setattr(bridge.pf, "_force_continue_enabled", lambda: True)
    result = dict(actions=[], ready_clicked=False, degraded=True, degraded_reason=reason,
                  observe_aborted=reason == "observe_aborted")
    monkeypatch.setattr(bridge.pf, "execute_rest_turn_packet_fast", Mock(return_value=result))
    actor = Mock(dry_run=False)
    for _ in range(count):
        result = bridge.execute_rest_turn(None, {"mode": "auto"}, actor=actor, ocr_context=object())
    assert result["paused"] and core.read_manual_control()["paused"]
    assert not result["ready_clicked"] and not result.get("recover_turn")
    assert bridge._recovery_turn is None and not actor.method_calls


@pytest.mark.parametrize("mode", ["ocr", "packet"])
def test_mcp_dry_run_requests_one_external_decision_without_input(tmp_path, monkeypatch, mode):
    from agent.onnx_brain import DecisionUnavailable
    from test_alphaark_live import scene
    from test_briefing_live_integration import Controller
    from test_packet_fast import _make_controller, _sample_events_jsonl, create_packet_source

    core = _make_controller(tmp_path)
    core.configure_runtime_lock(brain_mode="mcp", model_path="mcp:agent")
    brain = core._get_brain("mcp", "mcp:agent")
    with pytest.raises(DecisionUnavailable, match="外部决策"):
        brain.predict_action()
    monkeypatch.setattr(type(brain), "predict_live_action", Mock(side_effect=AssertionError("local policy")))

    def choose(state, legal, *, check_active, **kwargs):
        check_active()
        return next(row for row in legal if row["endsTurn"])

    bridge = NS(request_decision=Mock(side_effect=choose))
    monkeypatch.setattr(core, "_get_mcp_bridge", lambda: bridge)
    ctrl = Controller()
    if mode == "ocr":
        st = scene(core, brain)
        core.vision.read_state = Mock(return_value=st)
        core.vision.detect_occupied_bench_slots = Mock(return_value=[9])
        core.vision.has_detail_panel = Mock(return_value=False)
        result = core.execute_rest_turn(None, ctrl, dict(brain="mcp", model_path="mcp:agent", map_id="m10",
                                                        dry_run=True, auto_ready=False, mode="dry", play_mode="solo"))
        assert result["gestures"] == result["preview"]["input_count"] == 0
        assert result["preview"]["money"] == st.money
        decision = result["preview"]["decision"]
    else:
        source = create_packet_source(f"replay://{_sample_events_jsonl(tmp_path)}")
        result = PacketFastController(source, owner=core, brain=brain).run_check_or_dry(dry_run=True)
        assert result["ok"] and result["money"] == 12
        decision = result["preview_decision"]
    assert decision.get("engine") == "mcp", decision
    assert decision["label"] == brain.action_name(decision["action"])
    assert not ctrl.clicks
    bridge.request_decision.assert_called_once()
