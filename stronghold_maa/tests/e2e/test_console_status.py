"""本地页面回归，设备发现和任务执行均与实机隔离。"""
import json
import shutil
from types import SimpleNamespace

from .harness import MAA_ROOT


def test_packet_alert_only_for_current_running_task(tmp_path, live_server_factory, qt_browser, monkeypatch):
    """复现上次手动停止留下受限快照，覆盖重启、连打保留、实时报错和恢复。"""
    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    ctrl = server["controller"]
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    monkeypatch.setattr(ctrl, "probe_packet_capture", lambda **_: {"ok": True, "etw_ready": True})
    snap = {
        "ts": 1, "phase": "抓包受限兜底", "perception_mode": "packet_fast",
        "board": {}, "shop": [], "ocr": {"round": 15}, "exusiai_mood": "alert",
        "match": {"strategy_name": "保留的上局策略"},
        "packet_status": {"state": "error", "last_error": "原生抓包进程提前退出", "fallback_recommended": True},
    }
    ctrl.ai_state_file.write_text(json.dumps(snap), encoding="utf-8")
    assert ctrl.get_status()["ai_memory"] == snap
    assert ctrl.get_status()["live_packet_status"] is None
    assert ctrl.get_overlay_state()["packet_status"] is None
    assert ctrl.get_overlay_state()["exusiai_mood"] == "idle"
    assert qt_browser.open(server["base_url"] + "/")
    assert qt_browser.click("#btnPerceptPacket")
    wait = qt_browser.wait_for
    wait("byId('exusiaiSpeech').textContent.includes('上次对局')")
    wait("!byId('packetStatusBar').hidden && byId('packetStatusText').textContent.includes('待命中')")
    assert qt_browser.eval_js("byId('btnFallbackOcr').hidden && !byId('topPerceptionBadge').classList.contains('is-warn')")
    assert qt_browser.click("#btnPerceptOcr")
    assert qt_browser.eval_js("byId('packetStatusBar').hidden")
    assert qt_browser.click("#btnPerceptPacket")
    with ctrl._lock:
        monkeypatch.setattr(ctrl, "_proc", SimpleNamespace(poll=lambda: None))
        ctrl._current_cfg = {"mode": "auto", "perception_mode": "packet_fast", "reset_memory": False}
        ctrl._task_started_at = 2.0
        ctrl._status = "running"
    wait("byId('packetStatusText').textContent.includes('等待本次任务')")
    assert ctrl.get_overlay_state()["packet_status"] is None
    assert ctrl.get_status()["ai_memory"]["match"] == snap["match"]
    snap["ts"] = 3
    ctrl.ai_state_file.write_text(json.dumps(snap), encoding="utf-8")
    wait("byId('packetStatusText').textContent.includes('原生抓包进程提前退出')")
    assert qt_browser.eval_js("byId('packetStatusText').scrollWidth <= byId('packetStatusText').clientWidth")
    assert ctrl.get_overlay_state()["packet_status"] == snap["packet_status"]
    assert ctrl.get_overlay_state()["exusiai_mood"] == "alert"
    assert qt_browser.eval_js("!byId('btnFallbackOcr').hidden && byId('topPerceptionBadge').classList.contains('is-warn')")
    wait("byId('exusiaiSpeech').textContent.includes('抓包暂不可用')")
    assert qt_browser.eval_js("byId('btnFallbackOcr').textContent === '下次用 OCR'")
    snap.update(ts=4, phase="战斗中", exusiai_mood="battle",
                packet_status={"state": "active_plaintext", "plaintext_events": 12})
    ctrl.ai_state_file.write_text(json.dumps(snap), encoding="utf-8")
    wait("byId('packetStatusText').textContent.includes('已处理 12 帧')")
    assert qt_browser.eval_js("byId('btnFallbackOcr').hidden && !byId('topPerceptionBadge').classList.contains('is-warn')")
    ctrl._status = "stopping"
    wait("byId('packetStatusText').textContent.includes('正在停止')")
    assert ctrl.get_overlay_state()["packet_status"] is None
    with ctrl._lock:
        ctrl._status = "idle"
        ctrl._proc = None
    wait("byId('statusText').textContent.includes('待命中')")
    wait("byId('packetStatusText').textContent.includes('待命中')")
    assert ctrl.get_status()["ai_memory"] == snap
    assert not qt_browser.console_errors


def test_console_badge_and_self_check_readings(tmp_path, live_server_factory, qt_browser, monkeypatch):
    ui = tmp_path / "ui"
    shutil.copytree(MAA_ROOT / "ui", ui)
    server = live_server_factory(tmp_path)
    ctrl = server["controller"]
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    ctrl._live_metrics.update(round="9", money="30", level="4")
    snapshot = {
        "ts": 1, "phase": "画面自检", "board": {}, "shop": [],
        "ocr": {"unrecognized_check": True, "round": None, "money": None, "level": None},
        "shadow": {"round": 1, "money": 4, "level": 1, "hp": 18},
    }
    ctrl.ai_state_file.write_text(json.dumps(snapshot), encoding="utf-8")
    assert qt_browser.open(server["base_url"] + "/")
    assert qt_browser.click("#btnDetails")
    qt_browser.wait_for("document.getElementById('memSummaryBar').textContent.includes('未识别到局内数据')")
    qt_browser.pump_events(750)
    read = "id => document.getElementById(id).textContent"
    assert qt_browser.eval_js(f"['manualBadge','kpiRound','kpiMoney'].map({read})") == [
        "待命中", "-", "- 金 / - 本",
    ]
    assert "已买" not in qt_browser.eval_js("document.getElementById('memShopGrid').textContent")
    for status, mode, paused, expected in (
        ("idle", "auto", False, "待命中"),
        ("stopping", "auto", True, "停止中…"),
        ("running", "check", False, "画面自检中"),
        ("running", "dry", False, "演练预览中"),
        ("running", "single", False, "单回合辅助中"),
        ("running", "auto", True, "人工接管暂停中"),
        ("running", "auto", False, "自动托管中"),
    ):
        args = json.dumps([status, mode, {"paused": paused}])
        assert qt_browser.eval_js(f"manualBadgeState(...{args})[0]") == expected
    snapshot.update(ts=2, ocr={"round": 3, "money": 0, "level": 2})
    ctrl.ai_state_file.write_text(json.dumps(snapshot), encoding="utf-8")
    qt_browser.wait_for("document.getElementById('kpiMoney').textContent === '0 金 / 2 本'")
    assert not qt_browser.console_errors
