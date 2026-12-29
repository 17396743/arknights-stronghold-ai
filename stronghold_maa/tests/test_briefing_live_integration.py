from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import threading

import numpy as np
import pytest

from agent.main import StrongholdAgentController
from agent.model_router import CORE_BOND_ID_TO_NAME
from agent.onnx_brain import route_decision_mode
from agent.packet_fast import BackgroundPacketBridge
from agent.vision import OcrBox, StrategyCandidateReading
from run_live import _build_auto_override


GROUPS = (["炎", "乌萨斯", "谢拉格", "阿戈尔", "卡西米尔"], ["叙拉古", "维多利亚", "莱塔尼亚", "萨尔贡", "伊比利亚"])


class Controller:
    def __init__(self):
        self.current = 0
        self.clicks = []
        self.failed = False

    def post_screencap(self):
        return self

    def wait(self):
        return self

    def get(self):
        frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        for box in boxes(self.current):
            x = int(box.cx)
            frame[box.y - 70:box.y - 45, x - 12:x + 12] = (215, 215, 0)
        return frame

    def post_click(self, x, y):
        self.clicks.append((x, y))
        if y < 500:
            self.current = int(x > 445)
        return NS(wait=lambda: NS(succeeded=not self.failed))


def boxes(side):
    return [OcrBox(name, 50 + 440 * side + 130 * (i % 3), 280 + 133 * (i // 3), 90, 25)
            for i, name in enumerate(GROUPS[side])]


def ocr(img, rect):
    if rect.y < 100:
        return [OcrBox("确认本局信息", 421, 12, 244, 44)]
    if rect.y > 500:
        return [OcrBox("准备就绪", 1030, 620, 160, 52)]
    return boxes(0) + boxes(1)


def setup_match(tmp_path, model="auto_route", *, installed=True, target="siracusaShip"):
    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    core.vision._custom_ocr_fn = ocr
    core.configure_runtime_lock(model_path=model)
    core.configure_model_router(configured_model=model, target_bond=target, siracusa_available=installed)
    cfg = dict(model_path=model, brain="onnx", play_mode="solo", target_bond=target, strategy_id="band_bonus",
               decision_mode=route_decision_mode("onnx", model))
    return core, Controller(), cfg


def test_briefing_reads_both_panels_and_current_selection(tmp_path):
    core, ctrl, cfg = setup_match(tmp_path)
    for side in (0, 1):
        ctrl.current = side
        reading = core.vision.read_briefing_groups_screen(None, ctrl.get())
        assert reading["groups"] == tuple(map(set, GROUPS))
        assert reading["highlighted_idx"] == side and reading["complete"]
    assert core.detect_briefing_screen(None, ctrl.get())[0]
    assert cfg["decision_mode"] == "assisted" == route_decision_mode("onnx", "solo20")
    result = core.execute_pick_briefing(None, ctrl, dict(cfg, dry_run=True))
    assert result["routed_model"] == "siracusa_v23"
    assert not ctrl.clicks and not core._model_router.briefing_resolved and not core._brains


def test_auto_route_sticks_across_steps_and_resets_for_next_match(tmp_path, monkeypatch):
    core, ctrl, cfg = setup_match(tmp_path)
    monkeypatch.setattr("agent.actions.time.sleep", lambda _: None)
    brains = {key: Mock(variant=key) for key in ("siracusa_v23", "metav3_split_d2")}
    core._brains = dict(brains)
    monkeypatch.setattr(core, "_get_brain", lambda mode, key, **kw: brains[key])
    monkeypatch.setattr(core, "_save_ai_memory_snapshot", Mock())
    bridge = object.__new__(BackgroundPacketBridge)
    bridge._lock = threading.RLock()
    bridge.pf = NS(brain=None)
    monkeypatch.setattr(BackgroundPacketBridge, "is_spectating", False)
    core._packet_bridge = bridge
    nodes = _build_auto_override(True, cfg)
    def param(name):
        return nodes["Stronghold_" + name]["custom_action_param"]
    out = core.execute_pick_briefing(None, ctrl, param("PickBriefing"))
    assert out["ok"] and ctrl.clicks == [(667, 353), (1110, 646)]
    assert core.match_banned_core == set(GROUPS[0])
    assert core._next_opening_strategy == ("solo", "band_gain")
    assert bridge.pf.brain is bridge.brain is core._active_brain is brains["siracusa_v23"]
    core._clear_same_exc_reconcile()
    for key in ("PickStrategy", "PickReward", "ExecuteRestTurn", "HandleManualControl"):
        raw = param(key)
        core._verify_locked_runtime_cfg(raw, action_name="Stronghold_" + key, dry_run=True)
        assert raw["model_path"] == "auto_route" and core._opening_strategy(raw) == "band_gain"
        assert core._effective_model_path("onnx", raw["model_path"], None) == "siracusa_v23"
    core.reset_match_state()
    assert bridge.pf.brain is bridge.brain is brains["metav3_split_d2"]
    assert not core._model_router.briefing_resolved and core._opening_strategy(cfg) == "band_bonus"
    core._model_router.siracusa_available = False
    out = core.execute_pick_briefing(None, ctrl, cfg)
    assert out["ok"] and out["routed_model"] == "metav3_split_d2"
    assert len(ctrl.clicks) == 3  # Already selected, only confirm.
    with pytest.raises(RuntimeError, match="model_path"):
        core._verify_locked_runtime_cfg(dict(cfg, model_path="alphaark"), action_name="Stronghold_PickStrategy", dry_run=True)


def test_solo20_double_ban_pauses_only_real_task(tmp_path, monkeypatch):
    core, ctrl, cfg = setup_match(tmp_path, model="solo20", target="egirShip")
    original = core.vision._custom_ocr_fn
    core.vision._custom_ocr_fn = lambda img, rect: [
        b for b in original(img, rect) if b.text not in {"阿戈尔", "卡西米尔", "萨尔贡", "伊比利亚"}
    ]
    # Only the two inactive beginner bonds can be omitted. Any other lost labels are OCR failures.
    assert core.execute_pick_briefing(None, ctrl, cfg)["reason"] == "incomplete_groups"
    groups = ({"炎", "乌萨斯", "谢拉格", "莱塔尼亚"}, {"叙拉古", "维多利亚", "萨尔贡", "伊比利亚"})
    monkeypatch.setattr(core.vision, "read_briefing_groups_screen",
                        lambda *a: dict(is_briefing=True, complete=True, groups=groups, highlighted_idx=0))
    assert core.execute_pick_briefing(None, ctrl, dict(cfg, dry_run=True))["blocked"]
    assert not core.read_manual_control()["paused"]
    assert core.execute_pick_briefing(None, ctrl, cfg)["blocked"]
    assert core.read_manual_control()["paused"] and not ctrl.clicks


@pytest.mark.parametrize("failure", ["no_button", "no_highlight", "different_groups", "failed_click", "lock", "coop"])
def test_no_blind_confirm_or_model_switch_on_failure(tmp_path, monkeypatch, failure):
    core, ctrl, cfg = setup_match(tmp_path)
    monkeypatch.setattr("agent.actions.time.sleep", lambda _: None)
    monkeypatch.setattr(core, "_get_brain", Mock())
    initial = core.vision.read_briefing_groups_screen(None, ctrl.get())
    second = dict(initial, highlighted_idx=1)
    if failure == "no_button":
        second["confirm_point"] = None
    if failure == "no_highlight":
        second["highlighted_idx"] = None
    if failure == "different_groups":
        second["groups"] = second["groups"][::-1]
    if failure == "failed_click":
        ctrl.failed = True
    if failure == "coop":
        core.set_play_mode("coop")
    if failure == "lock":
        cfg["lock_strategy"] = True
    monkeypatch.setattr(core.vision, "read_briefing_groups_screen", Mock(side_effect=[initial, second]))
    out = core.execute_pick_briefing(None, ctrl, cfg)
    assert not out["ok"] and all(y < 500 for x, y in ctrl.clicks)
    assert not core.match_banned_core and not core._model_router.briefing_resolved
    assert core._match_alphaark_handoff_model is None


def test_real_auto_route_reaches_native_strategy_and_rest(tmp_path, monkeypatch):
    from agent.alphaark_community import community_native_status
    if not community_native_status("siracusa_v23").get("available"):
        pytest.skip("Optional Siracusa V23 package not installed")
    core, ctrl, cfg = setup_match(tmp_path)
    monkeypatch.setattr("agent.actions.time.sleep", lambda _: None)
    assert core.execute_pick_briefing(None, ctrl, cfg)["ok"]
    candidate = StrategyCandidateReading("band_gain", "御守之力", "铃兰", 25, (243, 232), source="portrait")
    monkeypatch.setattr(core.vision, "read_strategy_pick_screen", lambda *a, **kw: (True, [candidate], (1100, 640)))
    strategy = core.execute_pick_strategy(None, ctrl, dict(cfg, dry_run=True))
    assert strategy.get("picked") == "band_gain", strategy
    assert core._model_router.resolved_model == "siracusa_v23"
    assert core._get_brain("onnx", "auto_route") is core._active_brain
    assert core._active_brain.variant == "siracusa_v23"
    assert set(core.match_banned_core).issubset(CORE_BOND_ID_TO_NAME.values())
    assert all(key[1] != "auto_route" for key in core._brains)

    from test_alphaark_live import scene
    st = scene(core, core._active_brain)
    core.vision.read_state = Mock(return_value=st)
    core.vision.detect_occupied_bench_slots = Mock(return_value=[9])
    core.vision.has_detail_panel = Mock(return_value=False)
    previous = list(ctrl.clicks)
    preview = core.execute_rest_turn(None, ctrl, dict(cfg, map_id="m10", dry_run=True, auto_ready=False))
    assert preview.get("gestures") == 0 and ctrl.clicks == previous
    assert preview["preview"]["decision"]["engine"] == "siracusa_v23"
    assert core._active_brain.env.strategy_id == "band_gain"


def test_ordinary_matches_leave_the_existing_ready_path_in_charge(tmp_path):
    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    core.vision.read_briefing_groups_screen = Mock(side_effect=AssertionError("no extra OCR"))
    assert not core.detect_briefing_screen(None, Controller().get())[0]


def test_shadow_preview_uses_route_or_fallback_and_keeps_live_config(tmp_path):
    from web_ui import StrongholdWebController

    web = StrongholdWebController(root_dir=tmp_path)
    ctrl = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    ctrl._get_brain = Mock(side_effect=lambda *args, **kwargs: args)
    route = dict(configured_model="auto_route", active_route_model="siracusa_v23")
    web.get_ai_memory_state = Mock(return_value={"match": {"model_route": route}})
    cfg = dict(brain="onnx", model_path="auto_route", play_mode="solo", route_fallback_model="metav3_split_d2")
    assert web._resolve_predict_brain(ctrl, cfg) == ("onnx", "metav3_split_d2")
    assert web._resolve_predict_brain(ctrl, dict(brain="mcp")) == ("mcp", "mcp:agent")
    s20 = dict(cfg, model_path="solo20", target_bond="sargonShip")
    assert web._resolve_predict_brain(ctrl, s20) == ("onnx", "solo20")
    assert ctrl._model_router.target_bond == "sargonShip"
    assert web._resolve_predict_brain(ctrl, dict(s20, play_mode="coop")) == ("onnx", "solo20")
    ctrl._get_brain.assert_called_with("onnx", "solo20", difficulty_mode="mode_multi_abyss")
    assert web._resolve_predict_brain(ctrl, dict(cfg, play_mode="coop")) == ("onnx", "metav3_split_d2")
    ctrl._get_brain.assert_called_with("onnx", "metav3_split_d2", difficulty_mode="mode_multi_abyss")
    with pytest.raises(ValueError):
        web._resolve_predict_brain(ctrl, dict(cfg, route_fallback_model="outside.onnx"))
    web._current_cfg = cfg
    web._proc = Mock()
    web._proc.poll.return_value = None
    assert web._resolve_predict_brain(ctrl, s20) == ("onnx", "siracusa_v23")
    route["active_route_model"] = "outside.onnx"
    assert web._resolve_predict_brain(ctrl, s20) == ("onnx", "metav3_split_d2")
    web._proc = None


@pytest.mark.parametrize("mode", ["solo", "coop"])
@pytest.mark.parametrize("key,bond,sid", [("siracusa_v23", "siracusaShip", "band_gain"),
                                          ("victoria_v1", "victoriaShip", "band_damaztic")])
def test_native_fixed_opening_reaches_rest_without_wrong_strategy(tmp_path, monkeypatch, mode, key, bond, sid):
    from agent.alphaark_community import community_native_status
    from agent.strategy_catalog import STRATEGY_LABELS
    from test_alphaark_live import scene

    if not community_native_status(key).get("available"):
        pytest.skip(f"Optional {key} package not installed")
    core, ctrl, cfg = setup_match(tmp_path, model=key, target="")
    core.set_play_mode(mode)
    core.configure_runtime_lock(model_path=key, play_mode=mode)
    cfg.update(play_mode=mode, strategy_id="", strategy_fallbacks=["band_bonus", sid])
    monkeypatch.setattr("agent.actions.time.sleep", lambda _: None)
    choice = core.execute_pick_briefing(None, ctrl, cfg)
    assert choice["ok"] and choice["selected_bond"] == bond
    assert choice["routed_strategy"] == sid
    previous = list(ctrl.clicks)
    cards = [StrategyCandidateReading(s, STRATEGY_LABELS[s], "", 25, (243 + i*100, 232), source="portrait")
             for i, s in enumerate(("band_bonus", sid))]
    core.vision.read_strategy_pick_screen = Mock(return_value=(True, cards, (1100, 640)))
    result = core.execute_pick_strategy(None, ctrl, dict(cfg, dry_run=True))
    assert result["picked"] == sid and core.match_strategy_id == sid
    brain = core._get_brain("onnx", key)
    assert brain.variant == key
    core.vision.read_state = Mock(return_value=scene(core, brain))
    core.vision.detect_occupied_bench_slots = Mock(return_value=[9])
    core.vision.has_detail_panel = Mock(return_value=False)
    result = core.execute_rest_turn(None, ctrl, dict(cfg, map_id="m10", dry_run=True, auto_ready=False))
    assert result["gestures"] == 0 and ctrl.clicks == previous
    assert result["preview"]["decision"]["engine"] == key
    assert brain.env.strategy_id == sid
