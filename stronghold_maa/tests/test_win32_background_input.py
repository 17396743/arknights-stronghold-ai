"""Phase 1 回归测试：Win32 PC 后台触控通道配对、安全降级、偏好持久化与 Web 接口透传。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import run_live
from agent.actions import NativeMaaActions
from agent.geometry import StrongholdGeometry
from agent.launch_preferences import launch_choices, load_launch_choices, save_launch_choices
from maa.controller import MaaWin32InputMethodEnum as Input, MaaWin32ScreencapMethodEnum as Shot


@pytest.mark.parametrize(
    ("mode", "expected_shot", "expected_mouse", "expected_kb"),
    [
        ("seize", Shot.FramePool, Input.Seize, Input.Seize),
        ("anchored_touch", Shot.PrintWindow, Input.AnchoredTouch, Input.Null),
        ("window_pos", Shot.PrintWindow, Input.PostMessageWithWindowPos, Input.Null),
        ("unknown-mode", Shot.FramePool, Input.Seize, Input.Seize),
    ],
)
def test_win32_methods_pairing(mode, expected_shot, expected_mouse, expected_kb):
    shot, mouse, kb = run_live._win32_methods_for_input(mode)
    assert (shot, mouse, kb) == (expected_shot, expected_mouse, expected_kb)


def test_build_controller_passes_win32_background_methods(monkeypatch):
    created = []

    class FakeWin32Controller:
        def __init__(self, hwnd, *, screencap_method, mouse_method, keyboard_method):
            created.append((hwnd, screencap_method, mouse_method, keyboard_method))

    monkeypatch.setattr("maa.controller.Win32Controller", FakeWin32Controller)
    target = SimpleNamespace(hwnd=0x1234)

    run_live._build_controller("win32", target, win32_input="anchored_touch")
    run_live._build_controller("win32", target, win32_input="window_pos")

    assert created == [
        (0x1234, Shot.PrintWindow, Input.AnchoredTouch, Input.Null),
        (0x1234, Shot.PrintWindow, Input.PostMessageWithWindowPos, Input.Null),
    ]


def test_check_win32_frame_valid_rejects_black_background_frame():
    black_job = SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True, get=lambda: np.zeros((720, 1280, 3), dtype=np.uint8)))
    ok_job = SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True, get=lambda: np.full((720, 1280, 3), 120, dtype=np.uint8)))

    ok_black, err_black = run_live._check_win32_frame_valid(SimpleNamespace(post_screencap=lambda: black_job), "anchored_touch")
    ok_good, err_good = run_live._check_win32_frame_valid(SimpleNamespace(post_screencap=lambda: ok_job), "anchored_touch")
    ok_seize, _ = run_live._check_win32_frame_valid(SimpleNamespace(post_screencap=lambda: black_job), "seize")

    assert not ok_black and "黑屏" in err_black
    assert ok_good and err_good == ""
    assert ok_seize


def test_actions_disables_hotkeys_and_cursor_parking_for_background_win32():
    data_dir = Path(run_live.__file__).resolve().parents[1] / "stronghold_rl_ai" / "data"
    for method, expected_mode in (
        (Input.AnchoredTouch, "anchored_touch"),
        (Input.PostMessageWithWindowPos, "window_pos"),
    ):
        ctrl = SimpleNamespace(
            info={"type": "win32", "mouse_method": method},
            post_key_down=Mock(),
            post_key_up=Mock(),
            post_touch_move=Mock(),
        )
        actor = NativeMaaActions(ctrl, StrongholdGeometry(data_dir), 1280, 720, dry_run=False, prefer_hotkeys=True)
        assert actor.win32_input_mode == expected_mode
        assert actor.is_win32_background is True
        assert actor.win32_seize is False
        assert actor.press_key(0x44, "D", "刷店") is False
        assert actor.move_cursor_off_shop() is False
        ctrl.post_key_down.assert_not_called()
        ctrl.post_touch_move.assert_not_called()


def test_launch_preferences_roundtrip_win32_input(tmp_path: Path):
    prefs_file = tmp_path / "workbench_preferences.json"
    save_launch_choices(prefs_file, {"device": "win32", "win32Input": "anchored_touch"})
    loaded = load_launch_choices(prefs_file)
    assert loaded["device"] == "win32"
    assert loaded["win32Input"] == "anchored_touch"
    assert "win32Input" not in launch_choices({"win32Input": "invalid_input"})


def test_web_ui_start_task_forwards_win32_input_and_rejects_invalid(tmp_path: Path, monkeypatch):
    import web_ui

    ctrl = web_ui.StrongholdWebController(root_dir=Path(web_ui.__file__).resolve().parent)
    monkeypatch.setattr(ctrl, "reset_session_memory", Mock())
    monkeypatch.setattr(web_ui, "live_task_running", lambda *_: False)
    monkeypatch.setattr(ctrl, "_get_debug_cache_mb", lambda **_: 0.0)
    captured_cmd = []

    class FakeProc:
        def poll(self):
            return 0

        def wait(self):
            return 0

        stdout = None

    def fake_popen(cmd, **kwargs):
        captured_cmd.append(list(cmd))
        return FakeProc()

    monkeypatch.setattr(web_ui.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(ctrl._job_guard, "bind", Mock())
    monkeypatch.setattr(web_ui.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: None, is_alive=lambda: False))

    ok_bad, msg_bad = ctrl.start_task({"mode": "check", "device": "win32", "win32_input": "bad_mode"})
    assert not ok_bad and "无效" in msg_bad

    ok, msg = ctrl.start_task({"mode": "check", "device": "win32", "win32_input": "anchored_touch"})
    assert ok, msg
    assert captured_cmd and "--win32-input" in captured_cmd[0]
    idx = captured_cmd[0].index("--win32-input")
    assert captured_cmd[0][idx + 1] == "anchored_touch"
    assert ctrl._current_cfg["win32_input"] == "anchored_touch"


def test_ui_html_contains_win32_input_controls():
    root = Path(run_live.__file__).resolve().parent
    html = (root / "ui" / "index.html").read_text("utf-8")
    js = (root / "ui" / "console.js").read_text("utf-8")
    assert 'id="win32InputField"' in html
    assert 'data-win32-input="anchored_touch"' in html
    assert 'data-win32-input="window_pos"' in html
    assert "selectWin32Input" in js


@pytest.mark.parametrize("method", [Input.AnchoredTouch, Input.PostMessageWithWindowPos])
@pytest.mark.parametrize("succeeded", [True, False, None])
def test_background_purchase_never_confirms_an_unverified_selection(method, succeeded):
    data_dir = Path(run_live.__file__).resolve().parents[1] / "stronghold_rl_ai" / "data"
    ctrl = SimpleNamespace(info={"type": "win32", "mouse_method": method},
                           post_click=Mock(), post_touch_move=Mock())
    ctrl.post_click.return_value.wait.return_value = SimpleNamespace(succeeded=succeeded)
    actor = NativeMaaActions(ctrl, StrongholdGeometry(data_dir), 1280, 720, dry_run=False)
    actor._sleep = Mock()
    actor.buy_shop_card(1, shop_expanded=True, tap_point=(300, 200), confirm_point=(330, 450))
    assert ctrl.post_click.call_count == (2 if succeeded is True else 1)
    ctrl.post_touch_move.assert_not_called()
