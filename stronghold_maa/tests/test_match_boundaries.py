"""A new frame must independently justify settlement and the next action."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from agent.actions import NativeMaaActions
from agent.geometry import PixelPoint
from agent.vision import OcrBox
from test_packet_match_flow import SETTLEMENT_BOX, _FakeController, _FakePacketBridge, _make_controller


@pytest.fixture
def game(tmp_path, monkeypatch):
    core = _make_controller(tmp_path, [""])
    core._last_turn_round = 14
    core.board_unit_records[(1, 2)] = "能天使"
    device = _FakeController(np.zeros((720, 1280, 3), np.uint8))
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *a: None)
    return core, device


@pytest.mark.parametrize("mode", ["coop", "solo"])
@pytest.mark.parametrize("repeat", [True, False])
@pytest.mark.parametrize("text,score", [("", .99), ("操作完成", .99), ("模拟中断", .51)])
def test_stale_box_cannot_finish_a_game(game, mode, repeat, text, score):
    core, device = game
    core.set_play_mode(mode)
    core.vision._custom_ocr_fn = lambda *_: [OcrBox(text, 100, 201, 180, 60, score),
                                            OcrBox("返回主页", 1100, 630, 90, 42)]
    result = core.execute_match_flow(None, device, {"step": "settlement", "auto_next": repeat}, SETTLEMENT_BOX)
    assert result["reason"] != "report_kept"
    assert not device.clicks and not core._match_results
    assert core._last_turn_round == 14 and core.board_unit_records == {(1, 2): "能天使"}


def test_record_once_then_confirm_same_frame_button(game):
    core, device = game
    cfg = {"step": "settlement"}
    title = OcrBox("模拟完成", 100, 200, 200, 60)
    home = OcrBox("返回主页", 989, 637, 102, 42)
    labels = [title]
    core.vision._custom_ocr_fn = lambda *_: labels

    def step():
        return core.execute_match_flow(None, device, cfg, SETTLEMENT_BOX)["clicked"]

    assert not step() and core._match_results == ["模拟完成"]
    labels.extend([home, home])
    assert not step()
    labels[:] = [home]
    assert not step()
    labels[:] = [title, home]
    assert step() and device.clicks == [(1040, 658)]
    labels.clear()
    assert not step() and len(device.clicks) == 1 and core._matches_finished == 1


def test_old_disk_map_and_enemy_effects_do_not_survive_reset(tmp_path):
    state = tmp_path / "debug/ai_memory_state.json"
    state.parent.mkdir()
    snapshot = {"match": {"map_id": "m02", "map_locked": True}, "ocr": {"round": 14}}
    state.write_text(json.dumps(snapshot), encoding="utf8")
    core = _make_controller(tmp_path, [""])
    assert core._initial_snapshot_map == ("m02", 14)
    core.enemy_effects = ["last"]
    core.enemy_buff_summary = {"hp_mult": 1.2}
    core.reset_match_state()
    assert not core.enemy_effects and not core.enemy_buff_summary
    assert core._read_locked_snapshot_map() is None and core._initial_snapshot_map is None
    snapshot["match"].update(snapshot_id=core._match_snapshot_id, map_id="m05")
    state.write_text(json.dumps(snapshot), encoding="utf8")
    assert core._read_locked_snapshot_map() == ("m05", 14)
    core.reset_match_state()
    assert core._read_locked_snapshot_map() is None


@pytest.mark.parametrize("packet", [True, False])
@pytest.mark.parametrize("notice", ["coop_reconnecting", "coop_restriction"])
def test_modal_takes_precedence_over_readable_shop_and_packet(game, packet, notice):
    core, device = game
    core.set_play_mode("coop")
    if packet:
        core._packet_bridge = _FakePacketBridge(core, with_pf_state=True)
        core._packet_bridge.arm_rest_turn(round_num=9)
    if notice == "coop_reconnecting":
        device.image[634:646, 565:720] = (36, 103, 235)
    else:
        device.image[450:520] = (56, 55, 153)

    def ocr(_, roi):
        if roi.x == 418 and roi.y == 600:
            return [OcrBox("等待重新连接中……", 565, 626, 159, 26)]
        if roi.x == 285 and roi.y == 275:
            return [OcrBox("检测到多次违规行为，将限制联合模拟的使用", 380, 309, 520, 26)]
        if roi == core.geo.roi_ready_button(1280, 720):
            return [OcrBox("准备就绪", roi.x + 12, roi.y + 2, 120, 32)]
        if roi == core.geo.roi_top_banner(1280, 720):
            return [OcrBox("休整 回合9", roi.x + 20, roi.y + 3, 130, 27)]
        return []

    core.vision._custom_ocr_fn = ocr
    hit, info = core.check_rest_phase(object(), device.image)
    assert not hit and info["source"] == notice
    assert not core.vision.purchase_phase_active(object(), device.image, round_num=9)
    device.image[:] = 0
    assert core.check_rest_phase(object(), device.image)[0]


@pytest.mark.parametrize("phase", ["startup", "initial_reset", "skipped", "skipped_and_reset"])
def test_initial_map_does_not_override_next_match_after_missed_settlement(game, phase):
    core, device = game
    if phase.startswith("skipped"):
        core.vision.solo_opening_point = Mock(return_value=PixelPoint(1000, 647))
        assert core.execute_match_flow(None, device, dict(step="enter_solo", auto_next=True))["clicked"]
        assert not core._last_turn_round
    if phase.endswith("reset"):
        core.reset_match_state()
    assert core._matches_finished == 0
    core.match_map_id = "m05"
    brain = Mock(avoid_covenants=set(), _override_locked_fields=set(), model_only=False)
    brain.env.catalog.maps = {"m02", "m05"}
    brain.set_custom_preset.side_effect = StopIteration
    core._get_brain = Mock(return_value=brain)
    with pytest.raises(StopIteration):
        core._run_rest_turn(None, device, dict(map_id="m02", play_mode="solo", brain="onnx",
                                               model_path="models/best.onnx"))
    brain.set_map.assert_called_once_with("m05" if phase.startswith("skipped") else "m02")


@pytest.mark.parametrize("search,allowed", [
    ([OcrBox("继续搜寻", 1055, 640, 120, 40)], True),
    ([OcrBox("继续", 1055, 640, 60, 40), OcrBox("搜寻", 1115, 640, 60, 40)], True),
    ([OcrBox("继续", 1055, 640, 60, 40), OcrBox("搜寻", 1155, 640, 60, 40)], False),
    ([OcrBox("继续", 1055, 640, 60, 40), OcrBox("搜寻", 1115, 660, 60, 40)], False),
    ([OcrBox("继续搜寻", 890, 640, 120, 40)], False),
    ([OcrBox("继续搜寻", 1055, 640, 120, 40, .8)], False),
    ([OcrBox("继续", 1055, 640, 60, 40)], False),
])
def test_confirmed_report_clicks_only_the_distinct_home_button(game, search, allowed):
    core, device = game
    core.set_play_mode("coop")
    core._match_settled = True
    core._match_results = ["模拟完成"]
    core.vision._run_ocr = lambda *_: [OcrBox("返回主页", 785, 640, 120, 40), *search]
    cfg = dict(step="settlement", auto_next=True, team_report=True, play_mode="coop")
    assert core.execute_match_flow(None, device, cfg)["clicked"] is allowed
    assert device.clicks == ([(845, 660)] if allowed else [])
