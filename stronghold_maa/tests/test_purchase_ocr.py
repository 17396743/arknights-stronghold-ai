"""#9 经典主题。按钮来自 MuMu 720p 实帧，白色光标遮挡为模拟，未采集 Win32 同帧对照。"""
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from test_classic_shop import MAA_ROOT, _shop
from test_live_guards import CFG, _r3_purchase, game
from agent.main import _AutoInputStopped
from agent.onnx_brain import ACT_BUY_START
from agent.vision import OcrBox


@pytest.fixture
def win32(game):
    _, _, device = game
    device.info = {"type": "win32", "mouse_method": 1}
    click = device.post_click

    def post_click(x, y):
        job = click(x, y)
        job.succeeded = True
        return job

    device.post_click = post_click
    device.post_touch_move = Mock()
    device.post_touch_move.return_value.wait.return_value.succeeded = True
    return device


def _frame(label, cursor_x=None):
    # 两张 123×37 按钮裁片放进同一物理槽，保留触发经典主题识别的企鹅面板边框。
    path = Path(__file__).parent / "fixtures" / "purchase" / f"{label}.png"
    frame = _shop()
    frame[665:702, 627:750] = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if cursor_x is not None:
        # 720p 下选卡落点在文字上方约 40px，模拟 44×53 的浅色指针下沿压住文字。
        for gray, vertices in [
            (170, [(0, 0), (28, 22), (32, 16), (44, 34), (42, 52), (31, 45), (11, 51), (9, 32), (18, 31)]),
            (245, [(0, 0), (23, 18), (18, 19), (35, 35), (22, 31)]),
            (225, [(9, 32), (19, 30), (13, 38), (25, 46), (11, 47)]),
            (255, [(21, 33), (40, 34), (36, 52)]),
        ]:
            cv2.fillPoly(frame, [np.array(vertices, np.int32) + (cursor_x, 644)], (gray,) * 3, cv2.LINE_AA)
    return frame


def test_native_ocr_on_clear_and_occluded_buttons(tmp_path):
    models = MAA_ROOT / "resource/base/model/ocr"
    if not all((models / name).is_file() for name in ("det.onnx", "rec.onnx")):
        pytest.skip("原生 OCR 需要本地 det.onnx 和 rec.onnx")
    frames = {
        "clear": _frame("confirm"),
        "first": _frame("confirm", 647),  # 选卡前 read_state 读出的地灵落点 (647, 644)
        "middle": _frame("confirm", 664),
        "last": _frame("confirm", 689),
        "disabled": _frame("disabled"),
        "hidden_denial": _frame("disabled", 639),
    }
    paths = []
    for name, frame in frames.items():
        path = tmp_path / f"{name}.png"
        cv2.imencode(".png", frame)[1].tofile(path)
        paths.append(path)

    # Maa 的日志和工具包配置为进程全局状态。子进程只加载本地图片和 OCR 权重。
    result = subprocess.run(
        [sys.executable, "-X", "utf8", MAA_ROOT / "scripts/replay_purchase_ocr.py", "--slot", "3", *paths],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert [r["file"] for r in rows] == [p.name for p in paths]
    text = {}
    for name, row in zip(frames, rows):
        # 只取居中按钮四个字，避开两侧被遮罩压暗的卡名。
        assert row["roi"] == [643, 665, 92, 37]
        text[name] = "".join(b["text"] for b in row["boxes"])
        assert row["point"] == ({"x": 689, "y": 684} if name == "clear" else None), row
        if name in ("first", "hidden_denial"):
            assert row["boxes"] and all(b["score"] >= 0.75 for b in row["boxes"]), row
    assert text["clear"] == "确认购买" and text["disabled"] == "无法购买"
    # 当前权重的实测基线。正、负例都可能只剩「购买」，不能用相似度或高置信度放行。
    assert text["first"] == text["hidden_denial"] == "购买"


@pytest.mark.parametrize("labels,pay", [
    (["矿购买", "确买", "购买"], False),
    (["确认购买", "购买"], False),
    (["确认购", "确认购买", "确认购买"], True),
])
def test_payment_requires_two_clear_reads_after_selection(game, win32, labels, pay):
    """回放 OCR 结果，覆盖持续遮挡、付款前才遮挡及遮挡移开三种时序。"""
    ctrl, _, device = game
    purchase, normal, _, _ = _r3_purchase(game)
    del ctrl.vision.purchase_confirm_point
    frames = [_frame("confirm", None if word == "确认购买" else 639) for word in labels]
    reads = []

    def read(frame, roi):
        assert frame is frames[len(reads)]
        reads.append(labels[len(reads)])
        return [OcrBox(reads[-1], roi.x, roi.y, roi.w, roi.h)]

    ctrl.vision._custom_ocr_fn = read
    purchase.capture = iter([normal, normal, *frames]).__next__
    purchase._select_and_confirm()
    device.post_touch_move.assert_called_once()
    assert reads == labels
    assert device.clicks == [(666, 636)] + ([(689, 684)] if pay else [])


@pytest.mark.parametrize("hotkeys", [False, True])
def test_win32_moves_after_selection_before_reading_the_button(game, win32, hotkeys):
    ctrl, _, device = game
    purchase, _, _, _ = _r3_purchase(game)
    purchase.actor.prefer_hotkeys = hotkeys
    purchase.card.tap_point = (647, 644)
    del ctrl.vision.purchase_confirm_point
    covered, clear = _frame("confirm", 647), _frame("confirm")
    events = []

    def click(sim, xy):
        events.append(("click", xy))
        sim.image = covered

    def move(x, y):
        assert device.image is covered
        events.append(("move", (x, y)))
        job = Mock(succeeded=True)

        def wait():
            device.image = clear
            return job

        job.wait = wait
        return job

    def read(frame, roi):
        events.append(("ocr", frame is clear))
        return [OcrBox("确认购买" if frame is clear else "购买", roi.x, roi.y, roi.w, roi.h)]

    device.on_click = click
    device.post_touch_move = move
    ctrl.vision._custom_ocr_fn = read
    purchase._select_and_confirm()
    assert events == [
        ("click", (647, 644)), ("move", (827, 160)),
        ("ocr", True), ("ocr", True), ("click", (689, 684)),
    ]
    assert not device.swipes


@pytest.mark.parametrize("info", [
    {"type": "adb", "mouse_method": 1}, {"type": "custom"}, {"type": "win32", "mouse_method": 2}, None,
])
def test_non_seize_keeps_original_purchase_gestures(game, info):
    _, _, device = game
    purchase, _, selected, _ = _r3_purchase(game)
    device.info = info
    device.post_touch_move = Mock()
    device.on_click = lambda sim, xy: setattr(sim, "image", selected)
    purchase._select_and_confirm()
    device.post_touch_move.assert_not_called()
    assert device.clicks == [(666, 636), (668, 666)] and not device.swipes


@pytest.mark.parametrize("stop", [{"paused": True}, {"pending_commands": [{"cmd": "skip_shop_round"}]}])
def test_win32_handoff_after_select_prevents_mouse_move(game, win32, stop):
    ctrl, _, device = game
    purchase, *_ = _r3_purchase(game)
    device.on_click = lambda *_: ctrl._write_manual_control({**ctrl.read_manual_control(), **stop})
    with pytest.raises(_AutoInputStopped):
        purchase._select_and_confirm()
    device.post_touch_move.assert_not_called()
    assert device.clicks == [(666, 636)] and not device.swipes


@pytest.mark.parametrize("failure", [None, RuntimeError("move failed")])
def test_win32_move_failure_never_retries_or_clicks_through_occlusion(game, win32, failure):
    ctrl, _, device = game
    purchase, *_ = _r3_purchase(game)
    del ctrl.vision.purchase_confirm_point
    device.post_touch_move.side_effect = failure
    device.post_touch_move.return_value.wait.return_value.succeeded = False
    device.on_click = lambda sim, xy: setattr(sim, "image", _frame("confirm", 647))
    ctrl.vision._custom_ocr_fn = Mock(return_value=[OcrBox("购买", 645, 670, 84, 25)])
    purchase._select_and_confirm()
    device.post_touch_move.assert_called_once()
    assert ctrl.vision._custom_ocr_fn.call_count == 3
    assert device.clicks == [(666, 636)] and not device.swipes


def test_win32_failed_select_does_not_move_or_pay(game, win32):
    purchase, _, selected, _ = _r3_purchase(game)
    win32.post_click = Mock()

    def failed_select():
        win32.image = selected
        return Mock(succeeded=False)

    win32.post_click.return_value.wait.side_effect = failed_select
    purchase._select_and_confirm()
    win32.post_click.assert_called_once_with(666, 636)
    win32.post_touch_move.assert_not_called()


def test_win32_already_selected_does_not_move_or_reselect(game, win32):
    purchase, _, selected, _ = _r3_purchase(game)
    win32.image = selected
    purchase._select_and_confirm()
    win32.post_touch_move.assert_not_called()
    assert win32.clicks == [(668, 666)]


def test_win32_dry_run_never_moves_the_cursor(game, win32):
    purchase, *_ = _r3_purchase(game)
    purchase.actor.dry_run = True
    assert not purchase.actor.move_cursor_off_shop()
    win32.post_touch_move.assert_not_called()


def test_win32_still_covered_after_move_pauses_before_empty_ready(game, win32):
    ctrl, brain, _ = game
    purchase, *_ = _r3_purchase(game)
    del ctrl.vision.purchase_confirm_point
    ctrl.vision._custom_ocr_fn = Mock(return_value=[OcrBox("购买", 645, 670, 84, 25)])
    win32.on_click = lambda sim, xy: setattr(sim, "image", _frame("confirm", 647))
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    brain.apply_shadow_action = Mock()
    result = ctrl.execute_rest_turn(purchase.context, win32, {**CFG, "auto_recover": True})
    assert "阻止自动就绪" in result["reason"] and ctrl.read_manual_control()["paused"]
    win32.post_touch_move.assert_called_once()
    assert win32.clicks == [(666, 636)] and not win32.swipes
    ctrl.vision.read_ready_confirm_dialog.assert_not_called()
    brain.apply_shadow_action.assert_not_called()
