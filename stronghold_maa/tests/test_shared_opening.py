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


PAIRS = [(SIR, "siracusaShip", "band_gain"), (VIC, "victoriaShip", "band_damaztic")]


@pytest.mark.parametrize("model,bond,sid", PAIRS)
def test_fixed_launch_and_direct_prediction(model, bond, sid):
    from agent.alphaark_policy import AlphaArkBrain, AlphaArkError
    from agent.model_router import MatchModelRouter, resolve_opening

    assert resolve_opening(model, "", "auto") == (bond, sid)
    assert resolve_opening(model, bond, sid) == (bond, sid)
    for bad in (("yanShip", sid), ("", "band_bonus")):
        with pytest.raises(ValueError, match="固定"):
            resolve_opening(model, *bad)
    with pytest.raises(ValueError, match="角标"):
        resolve_opening(model, "", "", farm_badges=True)
    with pytest.raises(ValueError, match="停用"):
        resolve_opening(model, "", "", enabled=["band_bonus"])
    assert resolve_opening(D2, "炎", "band_amiya") == ("yanShip", "band_amiya")
    brain = NS(variant=model)
    assert AlphaArkBrain.predict_opening_strategy(brain, ["band_bonus", sid], preferred_ids=["band_bonus"])[0] == sid
    with pytest.raises(AlphaArkError):
        AlphaArkBrain.predict_opening_strategy(brain, ["band_bonus"])
    router = MatchModelRouter(configured_model=model)
    result = router.resolve_from_briefing([["炎"], [bond]])
    assert result.group_idx == 1 and result.selected_bond == bond
    assert router.snapshot()["active_route_strategy"] == sid
    assert router.preview_briefing([["炎"], ["乌萨斯"]]).blocked
    router.reset_for_next_match()
    assert router.snapshot()["target_bond"] == bond


def test_auto_route_respects_specialist_fallback():
    from agent.model_router import MatchModelRouter

    router = MatchModelRouter(configured_model="auto_route", siracusa_available=True, fallback_model=VIC)
    dec = router.preview_briefing([["炎"], ["维多利亚"]])
    assert (dec.group_idx, dec.routed_model, dec.routed_strategy) == (1, VIC, "band_damaztic")
    assert router.preview_briefing([["炎"], ["乌萨斯"]]).blocked
    assert router.preview_briefing([["叙拉古"], ["维多利亚"]], avoid_bonds=["叙拉古"]).group_idx == 1
    unknown = router.preview_coop_route(["叙拉古"])
    assert not unknown[0] and "等待" in unknown[2]
    router.commit_coop_route(unknown)
    assert not router.briefing_resolved
    assert router.preview_coop_route(["叙拉古"], confirmed=True)[:2] == (VIC, "band_damaztic")
    route = router.preview_coop_route(BANS)
    assert route[:2] == (VIC, "band_damaztic")
    router.commit_coop_route(route)
    assert router.snapshot()["target_bond"] == "victoriaShip"


def _pick_case(tmp_path, monkeypatch, mode, model, sid, *, enable=True, dry=True):
    from agent.model_router import MatchModelRouter

    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    core.set_play_mode(mode)
    core.configure_runtime_lock(model_path=model, play_mode=mode, allow_model_handoff=enable)
    core._model_router = MatchModelRouter(configured_model=model)
    core._ai_state_path = tmp_path / "state.json"
    core._control_path = tmp_path / "manual.json"
    monkeypatch.setattr(opening, "installed", lambda key: key == D2)
    monkeypatch.setattr("time.sleep", lambda _: None)
    device = Device()
    cfg = dict(brain="onnx", model_path=model, play_mode=mode, strategy_id=sid,
               strategy_fallbacks=["band_bonus", sid, "band_amiya"], model_priority=[D2],
               allow_model_handoff=True, dry_run=dry)

    def load(mode, model, **kw):
        brain = MagicMock(active_engine_name=model, is_alphaark=True, model_only=False, avoid_covenants=set())
        core._brains[model] = brain
        core._active_brain = brain
        return brain

    core._get_brain = load

    def pick(*ids, detail=None, taken=(), source="ocr"):
        rows = [StrategyCandidateReading(key, key, key, 25, (360 + idx * 120, 320), .96, source,
                                         taken=key in taken) for idx, key in enumerate(ids)]
        core.vision.read_strategy_pick_screen = Mock(return_value=(True, rows, (1080, 620)))
        core.vision.read_strategy_detail_panel = Mock(return_value=(detail, (1080, 620), bool(detail)))
        core.vision.scan_strategy_grid_portraits = Mock(return_value=rows)
        if not dry and source == "portrait":
            core.vision.read_strategy_pick_screen.side_effect = [(True, rows, (1080, 620)), (False, [], None)]
        return core.execute_pick_strategy(None, device, cfg)

    return core, cfg, pick, device


@pytest.mark.parametrize("resolved,hit,last_round", [(False, True, 0), (True, False, 0), (True, True, 12)])
def test_unverified_or_previous_briefing_cannot_resolve_room_options(resolved, hit, last_round):
    from agent.packet_capture import PacketEvent
    from agent.packet_fast import PacketFastController

    owner = NS(_model_router=NS(briefing_resolved=resolved), _ban_hit_once=hit,
               _last_turn_round=last_round, match_banned_core={"炎"})
    controller = PacketFastController(NS(), owner=owner)
    options = [{"banned_core": ["叙拉古"]}, {"banned_core": ["炎"]}]
    controller._consume_events([PacketEvent(1, 1, "ban_sync", dict(
        source_msg=802, ban_sets=options, banned_core=["叙拉古"]))])
    assert not controller.state.banned_core_known


@pytest.mark.parametrize("model,bond,sid", PAIRS)
@pytest.mark.parametrize("selected", [0, 1])
@pytest.mark.parametrize("timing", ["before", "around", "after", "rematch"])
def test_briefing_choice_survives_prematch_options(tmp_path, monkeypatch, model, bond, sid, selected, timing):
    """Replay both room notifications. The legacy event also advertised group 0 as final."""
    from agent.model_router import CORE_BOND_ID_TO_NAME
    from agent.packet_capture import PacketEvent, PacketIngestStatus
    from agent.packet_fast import PacketFastController

    core, cfg, pick, device = _pick_case(tmp_path, monkeypatch, "solo", model, sid, dry=False)
    cfg["strategy_fallbacks"] = list(default_coop_fallbacks_for_model(model))
    wanted = {"乌萨斯", "伊比利亚", "阿戈尔", "炎", "谢拉格"}
    other = set(CORE_BOND_ID_TO_NAME.values()) - wanted
    banned = (other, wanted) if selected else (wanted, other)
    groups = (banned[1], banned[0])
    core.vision.read_briefing_groups_screen = lambda *_: {
        "complete": True, "is_briefing": True, "groups": groups,
        "highlighted_idx": int(bool(device.clicks)), "group_points": [(215, 313), (672, 313)],
        "confirm_point": (1110, 646),
    }
    core.vision.read_ban_screen = Mock(return_value=(True, wanted, {"迅捷"}))
    source = NS(status=lambda: PacketIngestStatus("active_plaintext", "replay_jsonl"))
    fast = PacketFastController(source, owner=core)
    options = [{"index": i, "banned_core": sorted(bc), "banned_add": ["迅捷"]}
               for i, bc in enumerate(banned)]

    def sync(seq):
        payload = dict(source_msg=802, source="prematch", room_state=6 if seq == 1 else 10,
                       mode_id="mode_single_20", ban_sets=options, banned_core=options[0]["banned_core"])
        fast._consume_events([PacketEvent(seq, float(seq), "ban_sync", payload)])
        fast.project_to_controller(save_snapshot=False, refresh_advisor=False)
        assert payload["banned_core"] == sorted(banned[0])

    if timing == "rematch":
        fast.state.round_num = 12
    if timing in ("before", "around"):
        sync(1)
    if timing == "before":
        sync(2)
    choice = core.execute_pick_briefing(None, device, cfg)
    assert choice["group_idx"] == selected and choice["selected_bond"] == bond
    assert core.match_banned_core == wanted
    if timing in ("after", "rematch"):
        sync(1)
    if timing != "before":
        sync(2)
    assert core.match_banned_core == wanted
    assert core.match_banned_add == {"迅捷"}
    device.clicks.clear()
    result = pick("band_bonus", sid, source="portrait", detail=sid)
    assert result["confirmed"] and result["picked"] == sid and result["runtime_model"] == model
    assert device.clicks[0] == (480, 320) and (360, 320) not in device.clicks


@pytest.mark.parametrize("model,bond,sid", PAIRS)
@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_specialist_overrides_old_order_and_repeat(tmp_path, monkeypatch, mode, model, bond, sid):
    core, cfg, pick, _ = _pick_case(tmp_path, monkeypatch, mode, model, sid)
    cfg["strategy_id"] = ""
    core._next_opening_strategy = (mode, "band_bonus")
    assert pick("band_bonus", sid)["picked"] == sid


@pytest.mark.parametrize("mode", ["solo", "coop"])
@pytest.mark.parametrize("unavailable", [False, True])
def test_missing_portrait_never_licenses_another_strategy(tmp_path, monkeypatch, mode, unavailable):
    core, cfg, pick, device = _pick_case(tmp_path, monkeypatch, mode, VIC, "band_damaztic")
    if unavailable:
        core._unavailable_strategies.add("band_damaztic")
    with pytest.raises(ValueError, match="固定"):
        pick("band_bonus", detail="band_bonus")
    assert not device.clicks and not core._match_alphaark_handoff_model


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_confirmed_ban_allows_handoff_even_with_pinned_id(tmp_path, monkeypatch, mode):
    core, cfg, pick, _ = _pick_case(tmp_path, monkeypatch, mode, VIC, "band_damaztic", dry=False)
    core.match_banned_core = {"victoriaShip"}
    result = pick("band_amiya", source="portrait", detail="band_amiya")
    assert result["confirmed"] and result["picked"] == "band_amiya"
    assert result["runtime_model"] == D2
    assert not core._model_router.snapshot()["target_bond"]
    core.reset_match_state()
    assert core._model_router.snapshot()["target_bond"] == "victoriaShip"


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_no_handoff_no_wrong_pair_if_banned(tmp_path, monkeypatch, mode):
    core, cfg, pick, device = _pick_case(tmp_path, monkeypatch, mode, SIR, "band_gain", enable=False)
    core.match_banned_core = {"叙拉古"}
    with pytest.raises(ValueError, match="固定"):
        pick("band_gain", "band_bonus", detail="band_gain")
    assert not device.clicks


def test_teammate_claim_allows_only_compatible_enabled_model(tmp_path, monkeypatch):
    core, cfg, pick, _ = _pick_case(tmp_path, monkeypatch, "coop", SIR, "band_gain", dry=False)
    result = pick("band_gain", "band_bonus", taken={"band_gain"}, detail="band_bonus", source="portrait")
    assert result["runtime_model"] == D2 and result["picked"] == "band_bonus"


@pytest.mark.parametrize("mode", ["solo", "coop"])
@pytest.mark.parametrize("handoff,ready", [(True, True), (False, True), (True, False)])
def test_double_ban_keeps_fallback_group_without_premature_switch(tmp_path, monkeypatch, mode, handoff, ready):
    core, cfg, _, device = _pick_case(tmp_path, monkeypatch, mode, SIR, "band_gain", enable=handoff)
    cfg.update(model_priority=[VIC], strategy_fallbacks=["band_gain", "band_damaztic"])
    groups = ({"炎", "乌萨斯", "谢拉格", "莱塔尼亚"}, {"阿戈尔", "维多利亚", "萨尔贡", "伊比利亚"})
    monkeypatch.setattr(opening, "installed", lambda key: ready and key == VIC)
    core.vision.read_briefing_groups_screen = Mock(return_value=dict(
        is_briefing=True, complete=True, groups=groups, highlighted_idx=0))
    result = core.execute_pick_briefing(None, device, cfg)
    if handoff and ready:
        assert result["ok"] and result["group_idx"] == 1 and result["selected_bond"] == "victoriaShip"
    else:
        assert result["blocked"]
    assert not device.clicks and not core._match_alphaark_handoff_model


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_not_even_a_lit_preselection_can_override_a_fixed_pair(tmp_path, monkeypatch, mode):
    _, _, pick, device = _pick_case(tmp_path, monkeypatch, mode, SIR, "band_gain")
    with pytest.raises(ValueError, match="固定"):
        pick("band_bonus", "band_amiya", detail="band_bonus", source="portrait")
    assert not device.clicks


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_mismatched_detail_never_clicks_confirm(tmp_path, monkeypatch, mode):
    core, _, pick, device = _pick_case(tmp_path, monkeypatch, mode, VIC, "band_damaztic", dry=False)
    result = pick("band_damaztic", detail="band_bonus", source="ocr")
    assert result["picked"] is None and "未点击确认" in result["reason"]
    assert device.clicks == [(360, 320)]
    assert not core._match_strategy_committed and not core._match_alphaark_handoff_model


@pytest.mark.parametrize("mode", ["solo", "coop"])
def test_banned_specialist_cannot_use_unrelated_fallback(tmp_path, monkeypatch, mode):
    core, cfg, pick, device = _pick_case(tmp_path, monkeypatch, mode, SIR, "band_gain")
    core.match_banned_core = {"叙拉古"}
    cfg.update(strategy_fallbacks=["band_gain", "band_ioleta"])
    with pytest.raises(ValueError, match="固定"):
        pick("band_ioleta", detail="band_ioleta")
    assert not device.clicks


def test_generic_missed_portrait_is_not_a_confirmed_exclusion(tmp_path, monkeypatch):
    core, cfg, pick, _ = _pick_case(tmp_path, monkeypatch, "coop", "unified_metav3", "band_bonus", dry=False)
    cfg["strategy_id"] = ""
    core._unavailable_strategies.add("band_bonus")
    result = pick("band_amiya", detail="band_amiya", source="portrait")
    assert result["confirmed"] and result["picked"] == "band_amiya"
    assert result["runtime_model"] == "unified_metav3"


def test_auto_route_waits_for_specialist_fallback_confirmation(tmp_path, monkeypatch):
    from agent.model_router import MatchModelRouter

    core, cfg, pick, device = _pick_case(tmp_path, monkeypatch, "coop", "auto_route", "")
    core._model_router = MatchModelRouter(configured_model="auto_route", fallback_model=VIC, siracusa_available=True)
    core.match_banned_core = {"叙拉古"}
    result = pick("band_damaztic", detail="band_damaztic")
    assert not result["picked"] and "等待" in result["reason"]
    assert not device.clicks and not core._model_router.briefing_resolved
