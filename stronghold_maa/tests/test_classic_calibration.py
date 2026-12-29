"""经典面板的坐标契约。使用合成画面，校准与 OCR 共享相同的投影。"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import classic_shop
from agent.geometry import BoardSampling, StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.roi_preview import RoiPreview
from agent.roi_store import RoiConfigReader
from agent.vision import OcrBox, StrongholdVision


def panel():
    img = np.full((720, 1280, 3), 33, np.uint8)
    cv2.rectangle(img, (1100, 519), (1274, 713), (153, 174, 31), 2)
    return img


@pytest.mark.parametrize("sides,top", [(160, 0), (0, 40), (32, 18), (0, 0)])
def test_classic_borders_and_preview_match_live_regions(tmp_path, sides, top):
    data = resolve_data_dir()
    img = np.pad(panel(), ((top, top), (sides, sides), (0, 0)))
    h, w = img.shape[:2]
    geo = StrongholdGeometry(data, roi_config_path=None)
    assert geo.update_viewport_from_image(img) == (sides, top, 1280, 720)
    shot = tmp_path / "preview.png"
    raw = cv2.imencode(".png", img)[1].tobytes()
    shot.write_bytes(raw)
    service = RoiPreview(data)
    snapshot = service.payload(shot, {}, ui_scale=.9)
    token = snapshot["frame"]["id"]
    assert service.png(token) == raw
    assert snapshot["classic"]["detected"] and snapshot["classic"]["scale"] == 1
    assert snapshot["effective"]["viewport"] == snapshot["defaults"]["viewport"]
    cards = snapshot["classic"]["cards"]
    for i, card in enumerate(cards):
        box = geo.shop_card_rect(i, w, h)
        assert card["card"] == box.to_roi()
        assert card["price"] == classic_shop.price_rect(box, 720 + top, 20 / 27).to_roi()
        assert card["name"] == classic_shop.name_rect(box).to_roi()
        assert card["confirm"] == classic_shop.confirm_rect(box).to_roi()
        for part in ("price", "name", "confirm"):
            x, y, width, height = card[part]
            assert box.x <= x < x + width <= box.x + box.w
            assert box.y <= y < y + height <= box.y + box.h
    shot.write_bytes(b"")
    config = {"rois": {"classic_cards": [.1, .7, .75, .27]}}
    preview = service.payload(shot, config, frame_id=token)
    assert preview["frame"] == snapshot["frame"]
    assert preview["classic"]["cards"] != cards
    assert preview["defaults"]["classic_cards"] == snapshot["defaults"]["classic_cards"]
    assert not service.payload(shot, {})["frame"]["has_screenshot"]
    with pytest.raises(ValueError, match="过期"):
        service.payload(shot, config, frame_id="stale")


@pytest.mark.parametrize("width", [960, 1024, 1152, 1280, 1366, 1600, 1920, 2560])
@pytest.mark.parametrize("k", [0.9, 1.0])
def test_one_pixel_calibration_moves_every_anchor_and_preserves_other_skins(tmp_path, width, k):
    w, h = width, width * 9 // 16
    path = tmp_path / "roi.json"
    store = RoiConfigReader(path)
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=path)
    geo.update_viewport_from_image(np.full((h, w, 3), 55, np.uint8))
    row = geo.classic_card_row(w, h, k)
    scale = geo.base_scale(w, h) * k / .9

    def regions():
        result = []
        for i in range(6):
            r = geo.shop_card_rect(i, w, h, k)
            tap = geo.shop_card_tap(i, w, h, k)
            assert r.x <= tap.x < r.x + r.w and r.y <= tap.y < r.y + r.h
            result.extend([r, classic_shop.price_rect(r, h, scale),
                           classic_shop.name_rect(r), classic_shop.confirm_rect(r)])
        return np.array([r.to_roi() for r in result])

    orig = regions()
    closure = geo.shop_card_rect(3, w, h, k, theme="closure")
    _, err = store.save({"rois": {"classic_cards": [
        (row.x + 1) / w, (row.y - 1) / h, row.w / w, row.h / h,
    ]}})
    assert not err
    assert np.array_equal(regions(), orig + [1, -1, 0, 0])
    assert geo.shop_card_rect(3, w, h, k, theme="closure") == closure


def test_trial_reads_only_frozen_bytes_and_validated_draft(tmp_path, monkeypatch):
    preview = RoiPreview(resolve_data_dir())
    snapshot = tmp_path / "debug.png"
    png = cv2.imencode(".png", panel())[1].tobytes()
    snapshot.write_bytes(png)
    token = preview.payload(snapshot, {})["frame"]["id"]
    snapshot.write_bytes(b"newer screenshot")
    cfg = {"rois": {"classic_cards": [0.1, 0.73, 0.75, 0.25]}}
    request = {"frame_id": token, "config": cfg}

    def run(args, **kwargs):
        assert args[-2:] == ["-m", "agent.roi_probe"]
        draft, frozen = kwargs["input"].split(b"\n", 1)
        assert json.loads(draft)["rois"] == cfg["rois"] and frozen == png
        with pytest.raises(RuntimeError, match="上一帧"):
            preview.read_draft(request)
        return subprocess.CompletedProcess(args, 0, stdout=b'OCR\nROI_RESULT={"ok": true, "slots":[]}\n')

    monkeypatch.setattr(subprocess, "run", run)
    assert preview.read_draft(request)["frame_id"] == token
    assert snapshot.read_bytes() == b"newer screenshot"
    with pytest.raises(ValueError, match="过期"):
        preview.read_draft({**request, "frame_id": str(snapshot)})
    with pytest.raises(ValueError, match="长宽比"):
        preview.read_draft({**request, "config": {"aspect_mode": "bad"}})

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 35)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="超时"):
        preview.read_draft(request)
    monkeypatch.setattr(subprocess, "run", run)
    assert preview.read_draft(request)["ok"]


def test_trial_worker_real_ocr_cannot_invent_cards_on_blank_panel(tmp_path):
    pytest.importorskip("maa")
    bundle = Path(__file__).resolve().parents[1] / "resource/base/model/ocr"
    if not all((bundle / filename).exists() for filename in ("det.onnx", "rec.onnx", "keys.txt")):
        pytest.skip("未安装本地 OCR 资源")
    # A false panel border cannot create a product, a selected card or a price.
    preview = RoiPreview(resolve_data_dir())
    path = tmp_path / "panel.png"
    path.write_bytes(cv2.imencode(".png", panel())[1].tobytes())
    frame_id = preview.payload(path, {})["frame"]["id"]
    with pytest.raises(ValueError, match="没有识别到展开的经典商店"):
        preview.read_draft({"frame_id": frame_id, "config": {}})


def test_promo_ignores_slot_rim_but_rejects_real_left_digit():
    pitch = classic_shop.TAG_PITCH
    tags = np.zeros((66, 7 * pitch, 3), np.uint8)
    for i in (4, 5, 6):
        cv2.ellipse(tags, (i * pitch + pitch // 2, 33), (15, 17), 0, 0, 360, (191, 247, 35), 3)
    tags[10:56, pitch + 78:pitch + 84] = 210
    tags[10:17, 3 * pitch + 40:3 * pitch + 80] = 180
    assert classic_shop.free_pick(tags)
    tags[18:45, 2 * pitch + 60:2 * pitch + 64] = (0, 170, 245)
    assert not classic_shop.free_pick(tags)


def test_promo_needs_real_cyan_ink_under_compression():
    pitch = classic_shop.TAG_PITCH
    tags = np.zeros((66, 7 * pitch, 3), np.uint8)
    for i in (4, 5, 6):
        center = (i * pitch + pitch // 2, 33)
        cv2.ellipse(tags, center, (15, 17), 0, 0, 360, (160, 175, 120), 3)
    # A tinted grey outline alone is never a free offer.
    assert not classic_shop.free_pick(tags)
    for i in (4, 5, 6):
        cv2.ellipse(tags, (i * pitch + pitch // 2, 33), (15, 17), 0, 14, 340, (191, 247, 35), 3)
    assert classic_shop.free_pick(tags)
    tags[30:36, 6 * pitch + pitch // 2 + 10:] = 0
    assert not classic_shop.free_pick(tags)


def test_blurred_deploy_zero_keeps_a_centered_hole():
    count = np.full((75, 90, 3), 50, np.uint8)
    cv2.ellipse(count, (37, 37), (17, 20), 0, 0, 360, (155,) * 3, 10)
    cv2.ellipse(count, (37, 37), (17, 20), 0, 0, 360, (240,) * 3, 4)
    count = cv2.GaussianBlur(count, (5, 5), 1.3)
    assert classic_shop.zero_deploy_count(count)
    count[36:39, 21:54] = 245  # 8
    assert not classic_shop.zero_deploy_count(count)
    count[36:39] = 0  # disconnected marks
    assert not classic_shop.zero_deploy_count(count)


def test_frozen_retry_requires_ice_tint_and_visible_text():
    label = np.full((15, 74, 3), (181, 152, 88), np.uint8)
    assert classic_shop.frozen_name_patch(label) is None
    label[3:12, 3:11] = (213, 185, 120)
    assert classic_shop.frozen_name_patch(label).shape == (74, 324, 3)
    assert classic_shop.frozen_name_patch(label[:, :, ::-1]) is None
    assert classic_shop.frozen_name_patch(label[:4]) is None


def test_one_glyph_retry_cannot_truncate_second_character():
    label = np.full((28, 115, 3), 65, np.uint8)
    assert classic_shop.single_glyph_patch(label) is None
    label[6:24, 5:12] = (180, 100, 140)
    assert classic_shop.single_glyph_patch(label).shape == (66, 75, 3)
    label[6:24, 26:33] = (180, 100, 140)
    assert classic_shop.single_glyph_patch(label) is None


def test_detail_text_cannot_be_a_bench_unit_and_right_side_survives():
    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    vision = StrongholdVision(geo, data)
    image = panel()
    geo.update_viewport_from_image(image)
    rng = np.random.default_rng(21)
    for slot in (0, 9):
        r = geo.bench_slot_rect(slot, 1280, 720)
        image[r.y:r.y + r.h, r.x:r.x + r.w] = rng.integers(0, 255, (r.h, r.w, 3), dtype=np.uint8)
    assert vision.detect_occupied_bench_slots(image) == [9, 0]
    image[335:339, :340] = (248, 170, 15)
    assert vision.has_detail_panel(image)
    assert vision.detect_occupied_bench_slots(image) == [9]
    slots = vision.scan_bench_slots(image)
    assert slots[0].occluded and slots[0].uncertain and not slots[0].occupied
    assert slots[9].occupied and not slots[9].occluded


def test_light_portrait_crossing_one_edge_does_not_occupy_next_cell(monkeypatch):
    data = resolve_data_dir()
    vision = StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)
    board = np.full((224, 448, 3), 165, np.uint8)
    rng = np.random.default_rng(32)
    detail = rng.choice(np.array([105, 210], np.uint8), (30, 36, 1))
    board[4:34, 14+12:50] = detail[:, 12:]
    board[4:34, 78:114] = detail
    monkeypatch.setattr(cv2, "warpPerspective", lambda *args: board)
    scan = vision.scan_board(panel(), [(0, 0), (1, 0)])
    assert set(scan.scores) == {(1, 0)}


def test_classic_tall_sprite_moves_between_stacked_units(monkeypatch):
    data = resolve_data_dir()
    vision = StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)
    rng = np.random.default_rng(42)
    board = np.full((224, 448, 3), 138, np.uint8)
    monkeypatch.setattr(cv2, "warpPerspective", lambda *args: board)
    upper, src, below, dst = (2, 1), (2, 2), (2, 3), (3, 1)
    cells = [below, dst, src, upper]

    def tile(cell):
        p = BoardSampling.window(*cell)
        return board[p.y:p.y + p.h, p.x:p.x + p.w]

    def texture(a):
        a[:] = rng.integers(0, 205, size=(*a.shape[:2], 1), dtype=np.uint8)

    texture(tile(below))
    texture(tile(src))
    # 头饰伸入上格下半部，上格自己没有上半身。
    texture(tile(upper)[14:])
    before = vision.scan_board(panel(), reversed(cells))
    assert before.overlaps == {upper: "upper"}
    assert set(before.scores) == {src, below}

    # 原格只剩暗色地面与下方人物的发梢。对比时仍要保留原格的完整像素。
    tile(upper)[:] = 138
    tile(src)[:] = 50
    texture(tile(src)[-7:])
    texture(tile(dst))
    after = vision.scan_board(panel(), cells)
    assert after.overlaps == {src: "core"}
    assert set(after.scores) == {below, dst}
    assert before.arrivals(after, moving_from=src, guard_vacated=True) == {dst}
    assert before.arrivals(after, guard_vacated=True) is None
    # 有另一名真实干员离场，换位判定仍必须失败。
    tile(below)[:] = 160
    missing = vision.scan_board(panel(), cells)
    assert before.arrivals(missing, moving_from=src, guard_vacated=True) is None

    # 仅在经典主题、同列相邻格有人且上格主体证据不足时消除投影。
    texture(tile(below))
    assert src in vision.scan_board(panel(), [src]).scores
    assert src in vision.scan_board(np.full_like(panel(), 33), cells).scores
    texture(tile(src))
    texture(tile(upper))
    for c in (upper, src):
        p = BoardSampling.upper_window(*c)
        texture(board[p.y:p.y + p.h, p.x:p.x + p.w])
    stacked = vision.scan_board(panel(), cells)
    assert set(stacked.scores) == set(cells) and not stacked.overlaps
    assert BoardSampling.upper_window(2, 0).y < 0


def test_floor_symbol_and_neighbor_hair_have_no_body_even_without_upper_unit(monkeypatch):
    data = resolve_data_dir()
    vision = StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)
    rng = np.random.default_rng(128)
    board = np.full((224, 448, 3), 75, np.uint8)
    monkeypatch.setattr(cv2, "warpPerspective", lambda *args: board)
    top, middle, lower = (4, 0), (4, 1), (4, 2)

    def fill(cell, section=slice(None)):
        x, y, w, h = BoardSampling.window(*cell).to_roi()
        area = board[y:y+h, x:x+w][section]
        area[:] = rng.integers(0, 195, size=(*area.shape[:2], 1), dtype=np.uint8)

    fill(lower)
    fill(middle, slice(0, 7))
    fill(middle, slice(-8, None))
    for expected in ({lower}, {top, lower}):
        if top in expected:
            fill(top)
        scan = vision.scan_board(panel(), [top, middle, lower])
        assert set(scan.scores) == expected
        assert scan.overlaps == {middle: "core"}
    fill(middle, slice(8, 21))
    stacked = vision.scan_board(panel(), [lower, middle, top])
    assert set(stacked.scores) == {top, middle, lower}
    assert not stacked.overlaps


def test_upper_row_uses_real_pixels_above_board_not_padded_black(monkeypatch):
    data = resolve_data_dir()
    v = StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)
    top, neighbor = (3, 0), (3, 1)
    rng = np.random.default_rng(15)
    margin = -BoardSampling.upper_window(*top).y
    board = np.full((224 + margin, 448, 3), 128, np.uint8)

    def stamp(window, cut=0):
        x, y, w, h = window.to_roi()
        board[y + margin + cut:y + margin + h, x:x+w] = rng.integers(0, 195, (h-cut, w, 1), dtype=np.uint8)

    stamp(BoardSampling.window(*neighbor))
    stamp(BoardSampling.window(*top), 12)
    monkeypatch.setattr(cv2, "warpPerspective", lambda img, matrix, size: board[-size[1]:])
    screened = v.scan_board(panel(), [neighbor, top])
    assert screened.overlaps == {top: "upper"}
    assert set(screened.scores) == {neighbor}
    # 实际截图没有足够上边距时，不能把投影补黑误当作空地。
    assert BoardSampling.top_margin(np.eye(3), 1280, 720) == 0
    with monkeypatch.context() as mp:
        mp.setattr(BoardSampling, "top_margin", lambda *args: 0)
        assert top in v.scan_board(panel(), [neighbor, top]).scores
    stamp(BoardSampling.upper_window(*top))
    stacked = v.scan_board(panel(), [neighbor, top])
    assert set(stacked.scores) == {neighbor, top}
    assert np.array_equal(screened.patches[top], stacked.patches[top])


def test_bounty_overlay_does_not_leak_covered_hud_into_live_state():
    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    def ocr(img, rect):
        assert rect == geo.roi_top_banner(1280, 720)
        return [OcrBox("选定悬赏目标，获取额外奖励", 220, 32, 260, 32), OcrBox("25", 790, 30, 40, 24)]
    state = StrongholdVision(geo, data, ocr_fn=ocr).read_state(None, panel())
    assert not state.is_rest_phase and not state.shop_expanded and not state.shop_cards
    assert state.hp is None and state.money is None and state.round_num is None


@pytest.mark.parametrize("expanded", [True, False])
def test_guides_follow_actual_perspective_sampling_and_slot_crops(tmp_path, expanded):
    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    img = panel()
    path = tmp_path / "frame.png"
    path.write_bytes(cv2.imencode(".png", img)[1].tobytes())
    cfg = {"rois": {"board_area": [.31, .22, .43, .36], "hand_area": [.15, .62, .6, .09]}}
    geo.set_roi_config(cfg)
    geo.update_viewport_from_image(img)
    payload = RoiPreview(data).payload(path, cfg, shop_expanded=expanded)
    results = payload["guides"]
    assert results["hand"] == [
        geo.bench_slot_rect(i, 1280, 720, shop_expanded=expanded).to_roi() for i in range(10)
    ]
    assert results["equip"] == [
        geo.equip_slot_rect(i, 1280, 720, shop_expanded=expanded).to_roi() for i in range(5)
    ]
    corners = geo.board_corners(1280, 720, shop_expanded=expanded)
    matrix = BoardSampling.matrix(corners, 1280, 720)
    assert len(results["board"]) == 28
    for i, cell in enumerate(results["board"]):
        col, row = i % 7, i // 7
        assert (cell["col"], cell["row"]) == (col, row)
        actual = cv2.perspectiveTransform(np.float32([cell["sample"]]), matrix)[0]
        # 原图上绘制的四边形必须恰好落在实扫躯干 36×30 的取样窗内。
        x, y = col * 64 + 14, row * 56 + 4
        np.testing.assert_allclose(actual, [[x, y], [x + 36, y], [x + 36, y + 30], [x, y + 30]], atol=.025)
        for field, area in (("core", BoardSampling.core_window(col, row)),
                            ("upper", BoardSampling.upper_window(col, row))):
            x, y, w, h = area.to_roi()
            review = cv2.perspectiveTransform(np.float32([cell[field]]), matrix)[0]
            np.testing.assert_allclose(review, [[x, y], [x+w, y], [x+w, y+h], [x, y+h]], atol=.025)


def test_ai_calibration_follows_the_actual_manual_boxes_without_ocr_or_writes():
    from agent.roi_ai import inspect_shop
    from agent.vision_ai import shop_face_box

    class Engine:
        def get_shop(self):
            return self

        def get_digits(self):
            return self

        def recognize_shop_slots(self, image, cards, *, calibrated):
            assert calibrated
            self.box = shop_face_box(cards[2], 1280, 720, calibrated=calibrated)
            return True, {2: {"name": "拜松", "confidence": .957}}

        def recognize_digits(self, crop, **kw):
            assert crop.shape == (36, 64, 3)
            assert kw == {"max_val": 99, "color_filter": "gold_or_light"}
            return 0, .96

    engine = Engine()
    img = panel()
    old = img.copy()
    cfg = {"rois": {"classic_cards": [.1, .70, .75, .22], "money_box": [.8, .63, .05, .05]}}
    check = inspect_shop(img, cfg, engine)
    assert check["money"] == 0 and check["money_confidence"] == .96
    assert check["slots"][2]["name"] == "拜松" and not check["slots"][0]["name"]
    x, y, r, b = engine.box
    assert check["slots"][2]["face"] == [x, y, r - x, b - y]
    cfg["rois"]["classic_cards"][1] += .05
    engine.recognize_digits = lambda *a, **kw: (82, .65)
    second = inspect_shop(img, cfg, engine)
    assert second["money"] is None and second["slots"][2]["face"][1] == y + 36
    assert np.array_equal(img, old)


def test_ai_calibration_unavailable_and_invalid_modes_are_explicit(tmp_path):
    from agent.roi_ai import inspect_shop
    from agent.vision_ai import VisionAiEngine

    snapshot = tmp_path / "panel.png"
    snapshot.write_bytes(cv2.imencode(".png", panel())[1].tobytes())
    preview = RoiPreview(resolve_data_dir())
    token = preview.payload(snapshot, {})["frame"]["id"]
    with pytest.raises(ValueError, match="未知校准模式"):
        preview.read_draft({"frame_id": token, "config": {}, "mode": "untrusted"})
    with pytest.raises(ValueError, match="视觉 AI"):
        inspect_shop(panel(), {}, VisionAiEngine(tmp_path))


def test_ai_calibration_local_model_and_frozen_frame(tmp_path):
    from agent.vision_ai import VisionAiEngine
    engine = VisionAiEngine(Path(__file__).resolve().parents[1])
    if not engine.shop_faces_ready or not engine.digits_ocr_ready:
        pytest.skip("未安装可选的 AI 数字和卡面模型")
    snapshot = tmp_path / "panel.png"
    snapshot.write_bytes(cv2.imencode(".png", panel())[1].tobytes())
    preview = RoiPreview(resolve_data_dir())
    token = preview.payload(snapshot, {})["frame"]["id"]
    snapshot.unlink()
    result = preview.read_draft({"frame_id": token, "config": {}, "mode": "ai"})
    assert result["frame_id"] == token and result["mode"] == "ai"
    assert result["faces_ready"] and result["digits_ready"] and len(result["slots"]) == 6
    assert not snapshot.exists()
