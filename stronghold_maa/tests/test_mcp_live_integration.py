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
