
"""开局等待只作用于真实匹配动作，不阻塞抓包线程、结算或局中接管。"""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from agent.packet_capture import PacketIngestStatus
from agent.packet_fast import BackgroundPacketBridge
from agent.vision import OcrBox
from test_live_guards import game


@pytest.fixture
def gate(monkeypatch):
    src = SimpleNamespace(open=Mock(), close=Mock(), is_eof=lambda: False,
                          poll_events=Mock(return_value=[]), status=Mock(),
                          capturer_runtime_info=Mock(return_value={"status": "starting"}))
    src.status.return_value = PacketIngestStatus(state="listening", source_kind="live")
    logs = []
    bridge = BackgroundPacketBridge(src, on_status=logs.append)
    bridge._projection_suspended = True
    now = [100.]
    monkeypatch.setattr("agent.packet_fast.time.monotonic", lambda: now[0])
    with patch("agent.packet_fast.threading.Thread"):
        bridge.start()
    yield SimpleNamespace(bridge=bridge, src=src, logs=logs, now=now)
    bridge.close()


@pytest.mark.parametrize("mode", ["single", "repeat", "coop"])
def test_opening_waits_for_real_capturer_and_rechecks_page(gate, game, mode):
    ctrl, _, fake = game
    ctrl._packet_bridge = gate.bridge
    ctrl.single_opening = mode == "single"
    cfg = {"step": "start_sim", "auto_next": mode != "single"}
    if mode == "coop":
        ctrl.set_play_mode(mode)
        cfg.update(step="search_coop", play_mode="coop")
        fake.image[640:695, 1080:1250] = (175, 200, 5)
        boxes = [OcrBox("个人模拟", 950, 548, 89, 30), OcrBox("联合模拟", 1129, 550, 77, 25),
                 OcrBox("搜寻队友", 1091, 643, 145, 45)]
    else:
        boxes = [OcrBox("开始模拟", 1120, 648, 64, 20), OcrBox("规程等级14", 39, 679, 64, 20)]
    ctrl.vision._custom_ocr_fn = lambda *_: boxes
    def attempt():
        return ctrl.execute_match_flow(None, fake, cfg)
    for status in ("", "starting", "listening"):
        gate.src.capturer_runtime_info.return_value = {"status": status}
        gate.bridge._poll_once_locked()
        assert attempt()["reason"] == "capturer_starting"
        assert not fake.clicks
    assert sum("[开局等待]" in text for text in gate.logs) == 1
    gate.src.capturer_runtime_info.return_value = {"status": "running"}
    gate.bridge._poll_once_locked()
    ctrl.vision._custom_ocr_fn = lambda *_: []
    assert not attempt()["clicked"]
    ctrl.vision._custom_ocr_fn = lambda *_: boxes
    assert attempt()["clicked"] and len(fake.clicks) == 1
    assert sum("[抓包就绪]" in text for text in gate.logs) == 1


@pytest.mark.parametrize("state", ["active_plaintext", "error", "npcap_unavailable",
                                   "permission_denied_admin_required", "stopped"])
def test_capture_success_or_known_error_ends_opening_wait(gate, state):
    gate.src.status.return_value = PacketIngestStatus(state=state, source_kind="live")
    gate.bridge._poll_once_locked()
    assert not gate.bridge.defer_opening()


def test_capture_wait_once_per_start_and_no_wait_on_replay(gate):
    bridge = gate.bridge
    assert bridge.defer_opening()
    gate.now[0] += 19.9
    assert bridge.defer_opening()
    gate.now[0] += .2
    assert not bridge.defer_opening()
    assert not bridge.defer_opening()
    assert sum("等待超时" in text for text in gate.logs) == 1
    bridge.close()
    assert bridge.defer_opening()
    del gate.src.capturer_runtime_info
    with patch("agent.packet_fast.threading.Thread"):
        bridge.start()
    assert not bridge.defer_opening()


def test_wait_does_not_override_manual_control_or_other_pages(gate, game):
    ctrl, _, fake = game
    ctrl._packet_bridge = gate.bridge
    ctrl.vision._custom_ocr_fn = lambda *_: [OcrBox("独立模拟", 1140, 658, 64, 20)]
    assert ctrl.execute_match_flow(None, fake, {"step": "enter_solo"})["clicked"]
    assert not gate.logs
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "paused": True})
    assert ctrl.execute_match_flow(None, fake, {"step": "start_sim"})["reason"] == "paused"
    assert len(fake.clicks) == 1 and not gate.logs
