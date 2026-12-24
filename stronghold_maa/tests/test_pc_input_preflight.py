"""PC 官服截图成功但普通窗口交互被拒绝时的启动保护。"""
import ctypes
from types import SimpleNamespace

import pytest
import run_live


@pytest.mark.parametrize("mode", ["auto", "single"])
def test_denied_pc_operations_stop_with_actionable_message(monkeypatch, capsys, mode):
    monkeypatch.setattr(run_live, "_pc_window_denies_input", lambda hwnd: hwnd == 121)
    assert run_live._pc_input_blocked(mode, "win32", [SimpleNamespace(hwnd=121)])
    msg = capsys.readouterr().out
    assert "错误 5" in msg and "权限一致" in msg and "已在操作前停止" in msg


@pytest.mark.parametrize("mode,kind", [
    ("check", "win32"), ("dry", "win32"), ("advisor", "win32"),
    ("auto", "adb"), ("single", "adb-generic"), ("auto", "ldplayer9"),
])
def test_no_probe_for_observation_or_emulator(monkeypatch, mode, kind):
    monkeypatch.setattr(run_live, "_pc_window_denies_input", lambda hwnd: pytest.fail("unexpected probe"))
    assert not run_live._pc_input_blocked(mode, kind, [SimpleNamespace(hwnd=121)])


@pytest.mark.parametrize("replies,blocked", [
    ([(0, 5), (0, 5)], True),
    ([(0, 5), (1, 0)], False),
    ([(0, 1460)], False),
    ([(0, 0)], False),
    ([(1, 5)], False),
])
def test_only_double_access_denied_fails_and_probe_never_clicks(monkeypatch, replies, blocked):
    calls = []
    err = [5]
    def send(hwnd, msg, wp, lp, flags, timeout, result):
        assert hwnd == 121 and msg in (0x0129, 0x0084)
        assert err[0] == 0 and flags == 2 and 0 < timeout <= 200
        rc, err[0] = replies[len(calls)]
        calls.append(msg)
        return rc
    # 不修改全局 sys.platform，否则非 Windows 平台的 pytest 插件也会改变行为。
    monkeypatch.setattr(run_live, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: SimpleNamespace(SendMessageTimeoutW=send), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: err[0], raising=False)
    monkeypatch.setattr(ctypes, "set_last_error", lambda v: err.__setitem__(0, v), raising=False)
    assert run_live._pc_window_denies_input(121) is blocked
    assert len(calls) == len(replies)
