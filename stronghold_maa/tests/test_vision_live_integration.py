"""Regression coverage for the OCR-controller side of the optional vision packs."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from agent.main import StrongholdAgentController
from agent.vision import DetailPanelReading, EquipSlotReading
from agent.vision_ai import FieldPieceRecognizer


@pytest.fixture
def core(tmp_path):
    return StrongholdAgentController(preview_path=tmp_path / "preview.png")


@pytest.mark.parametrize("expanded", [True, False])
def test_field_coordinates_match_all_camera_tiles(core, expanded):
    view = "shopExpanded" if expanded else "normal"
    for row in range(9, 13):
        for col in range(3, 10):
            x, y = FieldPieceRecognizer._project(view, (row, col))
            p = core.geo.board_cell_point(col - 3, 12 - row, 1280, 720, shop_expanded=expanded)
            assert abs(p.x - x) < 26 and abs(p.y - y) < 16


def identified(name, **extra):
    return dict(operator=name, confidence=.99, p_empty=0.0, **extra)


def test_field_verification_keeps_conflicts_and_manual_state(core):
    core.vision._vision_ai = NS(
        field_ready=True,
        recognize_board=lambda *a, **kw: [
            identified("折光", row=9, col=3, gold=False, tier_confidence=.51, dir="RIGHT", dir_confidence=.55),
            identified("折光", row=12, col=3), identified("折光", row=12, col=4),
        ],
        recognize_bench=lambda *a, **kw: [
            identified("折光", slot=3), identified("折光", slot=4), identified("折光", slot=5),
        ],
    )
    core.board_unit_records = {(0, 3): "折光", (0, 0): "拉普兰德", (1, 0): "折光"}
    core.board_unit_meta[(0, 3)] = dict(elite=True, facing="left", uncertain=True)
    core._pending_board_verify = {(0, 3): {}, (0, 0): {}, (1, 0): {"high_risk": True}}
    core.live_bench_slots = [(3, "拉普兰德")]
    core._last_detected_bench_occ = [3, 4]
    result = core._try_vision_ai_board_and_bench(None, shop_expanded=True)
    assert result == dict(used=True, confirmed_board=1, confirmed_bench=1)
    assert set(core._pending_board_verify) == {(0, 0), (1, 0)}
    assert core.board_unit_meta[0, 3]["elite"] and core.board_unit_meta[0, 3]["facing"] == "left"
    assert core.live_bench_slots == [(3, "拉普兰德"), (4, "折光")]
    assert core.live_bench_meta[4]["name"] == "折光"
    core._override_locked_fields.update({"board", "bench"})
    result = core._try_vision_ai_board_and_bench(None, shop_expanded=True)
    assert not result["confirmed_bench"] and not result["confirmed_board"]


def test_equipment_only_fills_visible_unlocked_unknowns(core, monkeypatch):
    rows = [
        dict(slot=s, name="维式重锤", occupied=True, p_empty=.01, gold=True,
             confidence=.65 if s == 1 else .995, gold_confidence=.51 if s == 2 else .97)
        for s in range(5)
    ]
    recognize = Mock(return_value=rows)
    core.vision._vision_ai = NS(equipment_ready=True, recognize_equips=recognize)
    existing = DetailPanelReading("炎国短刀", "equipment", confidence=1.)
    core._inspected_equip_cache[3] = existing
    monkeypatch.setattr(core.vision, "scan_equip_slots", lambda *a, **kw: [
        EquipSlotReading(s, occupied=True, occluded=(s == 4)) for s in range(5)
    ])
    core._scan_equip_slots_safe(None, shop_expanded=False)
    core._override_locked_fields.add("equip_bag")
    core._scan_equip_slots_safe(None)
    recognize.assert_not_called()
    core._override_locked_fields.clear()
    assert core._scan_equip_slots_safe(None) == [3, 2, 1, 0]
    assert set(core._inspected_equip_cache) == {0, 3}
    assert core._inspected_equip_cache[0].elite == 1
    assert core._inspected_equip_cache[0].name == "维式重锤"
    assert core._inspected_equip_cache[3] is existing
    assert core._equip_inspect_status[0] == "confirmed"
    monkeypatch.setattr(core, "_packet_in_rest_fresh", lambda: True)
    monkeypatch.setattr(core, "_packet_fresh_snapshot", lambda **kw: {"beq": [{"slot": 4}]})
    assert core._scan_equip_slots_safe(None) == [0]
    recognize.assert_called_once()


def test_real_field_and_equipment_packs_reject_black_frame(core):
    vai = core.vision.vision_ai
    if not vai.field_ready or not vai.equipment_ready:
        pytest.skip("Optional field/equipment models not installed")
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert not vai.recognize_board(frame) and not vai.recognize_bench(frame)
    equips = vai.recognize_equips(frame)
    assert len(equips) == 5 and all(row["certain_empty"] for row in equips)


def test_reset_clears_temporal_votes_without_loading_models(core):
    from agent.vision_ai import FieldFrameFuser

    engine = core.vision.vision_ai
    assert not engine._loaded
    core.reset_match_state()
    assert not engine._loaded
    fusion = FieldFrameFuser()
    engine._field = NS(fuser=fusion)
    fusion.fuse("m01:normal", [identified("折光", row=9, col=3)])
    assert fusion._buffers
    core.reset_match_state()
    assert not fusion._buffers and engine._field.fuser is fusion
