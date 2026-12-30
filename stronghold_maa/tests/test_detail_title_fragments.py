"""Only a detail title can establish a new operator identity."""
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from agent.geometry import StrongholdGeometry
from agent.vision import OcrBox, StrongholdVision

DATA = Path(__file__).resolve().parents[2] / "stronghold_rl_ai" / "data"


def detail(parts, *, shape=(720, 1280), enlarged=None, diff=False):
    height, width = shape
    image = np.zeros((height, width, 3), np.uint8)
    geo = StrongholdGeometry(DATA)
    zone = geo.roi_detail_title(width, height)
    image[zone.y + 3, zone.x + 1] = 180
    trait = geo.roi_detail_trait(width, height)
    seen = []

    def ocr(img, rect):
        seen.append((img.shape, rect))
        if rect == zone:
            return [OcrBox(t, zone.x + x, zone.y + y, w, 20, confidence) for t, x, y, w, confidence in parts]
        if rect == trait:
            return [OcrBox("铃兰", trait.x + 5, zone.y + zone.h + 30, 41, 20)]
        if img.shape[:2] == (zone.h * 2, zone.w * 2) and enlarged:
            return [OcrBox(enlarged, 36, 24, 221, 46)]
        if diff:
            return [OcrBox("拉普兰德", zone.x + 60, zone.y + 14, 83, 20)]
        return []

    v = StrongholdVision(geo, DATA, ocr_fn=ocr)
    v.has_detail_panel = Mock(return_value=True)
    if diff:
        v._detect_detail_diff_roi = Mock(return_value=type(zone)(0, 0, 312, 490))
    v._parse_detail_level_and_elite = Mock(return_value=(0, 31))
    v._read_detail_equips = Mock(return_value=[])
    result = v.read_detail_panel(None, image, expected_kind="operator")
    return result, seen, zone


@pytest.mark.parametrize("shape", [(540, 960), (720, 1280), (1080, 1920)])
@pytest.mark.parametrize("parts", [
    [("荒芜", 18, 15, 40, .96), ("拉普兰德", 61, 14, 83, .98)],
    [("普兰德", 82, 15, 60, .98), ("荒芜拉", 20, 14, 60, .97)],
    [("荒芜", 18, 15, 40, .96), ("拉普", 61, 14, 41, .98), ("兰德", 104, 16, 42, .95)],
])
def test_split_long_title_outweighs_a_short_name_in_another_crop(shape, parts):
    result, seen, zone = detail(parts, shape=shape, diff=True)
    assert result.name == "荒芜拉普兰德" and result.exact_title
    assert len(seen) == 3 and seen[1][1] == zone


@pytest.mark.parametrize("name", ["拉普兰德", "荒芜拉普兰德", "塔露拉", "铃兰"])
def test_single_clean_name_needs_no_enlargement(name):
    result, seen, _ = detail([(name, 22, 16, 21 * len(name), .98)])
    assert result.name == name and result.exact_title and len(seen) == 2


def test_one_blank_title_retry_only_uses_the_local_crop():
    result, seen, zone = detail([], enlarged="荒芜拉普兰德")
    assert result.name == "荒芜拉普兰德" and result.exact_title and len(seen) == 3
    assert seen[1][0] == (zone.h * 2, zone.w * 2, 3)


@pytest.mark.parametrize("parts", [
    [("蘑菱拉普兰德", 18, 15, 121, .97)],
    [("蘑菱", 18, 15, 40, .96), ("拉普兰德", 61, 14, 83, .98)],
    [], [("荒芜", 18, 15, 40, .57), ("拉普兰德", 62, 15, 83, .98)],
    [("铃兰", 2, 11, 42, .99), ("塔露拉", 99, 12, 64, .95)],
])
def test_do_not_accept_an_ambiguous_title_or_suzuran_in_trait_text(parts):
    result, seen, _ = detail(parts)
    assert result.name is None and not result.exact_title and len(seen) <= 3


@pytest.mark.parametrize("second", [(61, 41), (119, 13), (30, 12)])
def test_different_rows_gaps_and_overlapping_boxes_do_not_form_a_name(second):
    result, _, _ = detail([("荒芜", 18, 15, 40, .96), ("拉普兰德", *second, 83, .98)])
    assert result.name != "荒芜拉普兰德"
