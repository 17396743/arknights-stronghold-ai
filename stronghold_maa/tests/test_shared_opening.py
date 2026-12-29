"""Single launch contract and match-bound strategy handoff in both modes."""
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from agent import opening_policy as opening
from agent.coop_support import default_coop_fallbacks_for_model
from agent.main import StrongholdAgentController
from agent.model_registry import UNIVERSAL_ALPHAARK_IDS
from agent.vision import StrategyCandidateReading

D2 = "metav3_split_d2"
BLOOD = "alphaark_bloodwolf"
SIR = "siracusa_v23"
VIC = "victoria_v1"
BANS = {"炎", "叙拉古", "萨尔贡", "乌萨斯", "伊比利亚"}


def test_all_strategy_ids_and_disabled_bonds():
    for model in (*UNIVERSAL_ALPHAARK_IDS, "onnx"):
        choices = default_coop_fallbacks_for_model(model)
        assert len(choices) == len(set(choices)) == 61
    assert {"band_yan", "band_siracusa", "band_protect"} <= opening.blocked_openings(BANS, coop=False)
    assert "band_protect" not in opening.blocked_openings(BANS, coop=True)


def test_pick_only_installed_compatible_alternatives():
    def choose(**kw):
        params = dict(model=SIR, available=["band_bonus", "band_damaztic", "band_amiya"],
                      unavailable=set(), banned=BANS, allowed=True, priority=[VIC, D2], check=lambda k: True)
        return opening.replacement(**dict(params, **kw))

    assert choose() == (VIC, "band_damaztic")
    assert choose(avoid={"维多利亚"}) == (D2, "band_bonus")
    assert choose(priority=[D2, VIC]) == (D2, "band_bonus")
    assert choose(check=lambda k: k == D2) == (D2, "band_bonus")
    assert choose(unavailable={"band_damaztic", "band_bonus"}) == (D2, "band_amiya")
    assert choose(check=lambda k: False) is None
    assert choose(allowed=False) is None
    assert choose(banned=set()) is None  # Nothing confirms a ban.
    assert choose(banned={"叙拉古"}) == (D2, "band_bonus")
    assert choose(unavailable={"band_bonus", "band_damaztic", "band_amiya"}) is None
    assert choose(model=D2, unavailable={"band_bonus"}) is None
    assert choose(model=D2, unavailable={"band_bonus", "band_amiya"}) == (VIC, "band_damaztic")
    with pytest.raises(ValueError):
        choose(priority=["../../other"])
    assert opening.parse_priority(f"{D2},{VIC},{D2}") == (D2, VIC)


class Device:
    def __init__(self):
        self.clicks = []

    def post_screencap(self):
        return NS(wait=lambda: NS(get=lambda: np.zeros((720, 1280, 3), dtype=np.uint8)))

    def post_click(self, x, y):
        self.clicks.append((x, y))
        return NS(wait=lambda: NS(succeeded=True))

    def post_swipe(self, *a):
        return NS(wait=lambda: NS(succeeded=True))


@pytest.mark.parametrize("mode", ["coop", "solo"])
@pytest.mark.parametrize("enabled", [True, False])
def test_committed_strategy_switch_updates_both_paths_and_resets(tmp_path, monkeypatch, mode, enabled):
    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    core.set_play_mode(mode)
    core.configure_runtime_lock(model_path="unified_metav3", play_mode=mode, allow_model_handoff=enabled)
    core._ai_state_path = tmp_path / "state.json"
    core._control_path = tmp_path / "manual.json"
    monkeypatch.setattr(opening, "installed", lambda key: key == D2)
    monkeypatch.setattr("time.sleep", lambda _: None)
    device = Device()
    cands = [StrategyCandidateReading("band_amiya", "众志合一", "阿米娅", 25, (360, 320), .96, "portrait")]
    core.vision.read_strategy_pick_screen = Mock(side_effect=[(True, cands, (1080, 620)), (False, [], None)])
    core.vision.read_strategy_detail_panel = Mock(return_value=("band_amiya", (1080, 620), True))
    core.vision.scan_strategy_grid_portraits = Mock(return_value=cands)
    core._unavailable_strategies.add("band_bonus")
    core._taken_strategies.add("band_bonus")
    first, second = [MagicMock(active_engine_name=name, is_alphaark=True, model_only=False, avoid_covenants=set())
                     for name in ("unified_metav3", D2)]
    def load(mode, model, **kw):
        brain = second if model == D2 else first
        core._brains[model] = brain
        core._active_brain = brain
        return brain
    core._get_brain = load
    bridge = NS(is_spectating=False, set_match_brain=Mock())
    core._packet_bridge = bridge
    result = core.execute_pick_strategy(None, device, dict(
        brain="onnx", model_path="unified_metav3", play_mode=mode, strategy_fallbacks=["band_bonus", "band_amiya"],
        allow_model_handoff=True, model_priority=[D2], dry_run=False,
    ))
    assert result["picked"] == "band_amiya" and result["confirmed"]
    expected = D2 if enabled else "unified_metav3"
    assert core._effective_model_path("onnx", "unified_metav3", None) == expected
    assert result["runtime_model"] == expected
    if enabled:
        bridge.set_match_brain.assert_called_once_with(second)
        second.set_strategy.assert_called_with("band_amiya")
        first.runner.close.assert_called_once()
        assert list(core._brains.values()) == [second]
        core.reset_match_state()
        bridge.set_match_brain.assert_called_with(first)
        second.runner.close.assert_called_once()
        assert list(core._brains.values()) == [first]
        assert core._effective_model_path("onnx", "unified_metav3", None) == "unified_metav3"
    else:
        bridge.set_match_brain.assert_not_called()
        first.runner.close.assert_not_called()
