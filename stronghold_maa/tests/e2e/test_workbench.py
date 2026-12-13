"""离屏交互回归，使用独立预设与假任务，禁止实际连接设备。"""
import json
import shutil
import threading

import pytest

from .harness import MAA_ROOT


@pytest.fixture
def workbench(tmp_path, live_server_factory, qt_browser, monkeypatch):
    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    controller = server["controller"]
    monkeypatch.setattr(controller, "discover_devices", lambda: {"adb": [], "win32": []})
    assert qt_browser.open(server["base_url"] + "/")
    qt_browser.wait_for("connected && metadataReady && !byId('btnStart').disabled")
    yield qt_browser, controller
    assert not qt_browser.console_errors


def test_layout_mode_switch_and_keyboard(workbench):
    page, _ = workbench
    assert page.eval_js("new Set([...document.querySelectorAll('[id]')].map(x=>x.id)).size === document.querySelectorAll('[id]').length")
    for w, h in ((1380, 900), (1024, 720), (390, 844)):
        page.view.resize(w, h)
        page.pump_events(100)
        assert page.eval_js("document.documentElement.scrollWidth <= innerWidth")
        assert page.eval_js("byId('btnStart').getBoundingClientRect().bottom <= innerHeight")
    page.view.resize(1380, 900)
    page.click("[data-for=selBrain] .cselect-trigger")
    page.eval_js("document.querySelector('[data-for=selBrain] .cselect-trigger').dispatchEvent(new KeyboardEvent('keydown',{key:'End',bubbles:true}))")
    page.eval_js("document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}))")
    assert page.eval_js("byId('selBrain').value") == "rule"
    page.set_value("#selRuleFocus", "炎")
    page.click("#btnZoneCoop")
    page.click("#btnZoneSolo")
    assert page.eval_js("[byId('selBrain').value,byId('selRuleFocus').value]") == ["rule", "炎"]


def test_start_once_and_reconnect(workbench, monkeypatch):
    page, ctrl = workbench
    received = []
    gate = threading.Event()

    def fake_start(payload):
        received.append(payload)
        gate.wait(4)
        return False, "测试拒绝启动"

    monkeypatch.setattr(ctrl, "start_task", fake_start)
    page.click("[data-mode=dry]")
    page.eval_js("(() => {byId('btnStart').click(); byId('btnStart').click(); startTask();})()")
    try:
        page.wait_for("byId('btnStart').disabled && pendingTask === 'start'")
    finally:
        gate.set()
    page.wait_for("!byId('btnStart').disabled")
    assert [p["mode"] for p in received] == ["dry"]
    page.wait_for("!pollingInFlight")
    page.eval_js("(() => {window.savedFetch=window.fetch; window.fetch=async()=>{throw Error('offline')}; pollStatus()})()")
    page.wait_for("byId('statusText').textContent === '服务断开' && byId('btnStart').disabled")
    page.eval_js("(() => {window.fetch=window.savedFetch; pollStatus()})()")
    page.wait_for("connected && !byId('btnStart').disabled")


def test_generic_adb_instance_capture_manual_port_and_channel_switch(workbench, monkeypatch):
    page, ctrl = workbench
    received = []

    def fake_discover(*, generic=False):
        devices = [
            {"name": "模拟器一", "detail": "127.0.0.1:5555"},
            {"name": "模拟器二", "detail": "emulator-5556"},
        ]
        return {"ok": True, "adb": devices if generic else [], "win32": []}

    def fake_start(payload):
        received.append(payload)
        return False, "离线测试，不启动任务"

    # 抓帧和启动均走真实 HTTP 路由，只在启动子进程之前截获请求。
    monkeypatch.setattr(ctrl, "discover_devices", fake_discover)
    monkeypatch.setattr(ctrl, "start_task", fake_start)
    assert page.click("[data-mode=dry]")
    assert page.click("#openSettings")
    assert page.set_value("#selDevice", "adb-generic")
    page.wait_for("document.querySelectorAll('#deviceList .adb-instance').length === 2")
    assert page.eval_js("!byId('genericAdbField').hidden")
    assert page.click("#deviceList .adb-instance:nth-child(2)")
    assert page.eval_js("byId('adbAddress').value") == "emulator-5556"
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnCapture")
    page.wait_for("!byId('btnCapture').disabled")
    assert received == [
        {"mode": "check", "device": "adb-generic", "adb_address": "emulator-5556", "reset_memory": False}
    ]

    assert page.click("#openSettings")
    assert page.set_value("#adbAddress", " 62001 ")
    assert page.eval_js("!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnStart")
    page.wait_for("!pendingTask && !byId('btnStart').disabled")
    assert (received[1]["mode"], received[1]["device"]) == ("dry", "adb-generic")
    assert received[1]["adb_address"] == "62001"

    for channel in ("auto", "adb", "win32"):
        received.clear()
        assert page.click("#openSettings")
        assert page.set_value("#selDevice", channel)
        page.wait_for("byId('genericAdbField').hidden && !document.querySelector('.adb-instance')")
        assert page.click("#settingsDialog [aria-label='关闭设置']")
        assert page.click("#btnCapture")
        page.wait_for("!byId('btnCapture').disabled")
        assert page.click("#btnStart")
        page.wait_for("!pendingTask && !byId('btnStart').disabled")
        assert [(p["mode"], p["device"]) for p in received] == [("check", channel), ("dry", channel)]
        assert all(not p.get("adb_address") for p in received)


def test_preview_sparse_and_empty_frames(workbench):
    page, ctrl = workbench
    state = {
        "ts": 10, "board": {}, "ocr": {"hp": 18, "money": 19, "round": 5},
        "preview": {"money": 19, "money_after_refresh": 17, "actions": ["刷新商店"],
                    "reason": "等待新画面", "decision": {"round": 5, "label": "刷新商店", "reason": "继续搜牌"}},
        "shop": [{"slot": 5, "name": "镜匠"}],
        "bench_slots": [{"slot": 8, "name": "伊桑"}],
        "equip_slots": [{"slot": 4, "name": "坚守盾牌"}],
    }
    ctrl.ai_state_file.write_text(json.dumps(state), encoding="utf-8")
    page.wait_for("byId('memShopGrid').children[5].textContent.includes('镜匠')")
    assert page.eval_js("byId('previewInfo').textContent.includes('17 金') && byId('kpiMoney').textContent.includes('19 金')")
    assert page.eval_js("byId('memBenchGrid').children[8].textContent.includes('伊桑')")
    assert page.eval_js("byId('memEquipGrid').children[4].textContent.includes('坚守盾牌')")
    ctrl.ai_state_file.write_text(json.dumps({"ts": 11, "board": {}}), encoding="utf-8")
    page.wait_for("byId('previewInfo').hidden && document.querySelectorAll('.stock .empty').length === 21")
    assert page.eval_js("byId('mapHealth').textContent") == ""


def test_quick_reserve_placement_and_save(workbench):
    page, ctrl = workbench
    page.click("#tabPreset")
    page.set_value("#quickOperator", "截云")
    page.click("#quickMatches button")
    assert page.eval_js("presetDraft.reserve_ops") == ["截云"]
    page.eval_js("onPresetCellClick(0,0)")
    assert page.eval_js("presetDraft.units.map(u=>u.name)") == ["截云"]
    page.set_value("#inpPresetName", "离线测试")
    page.click("#btnSaveAndGo")
    page.wait_for("activeMainTab === 'main' && activePresetLive?.name === '离线测试'")
    assert ctrl.get_status()["active_preset"]["units"][0]["name"] == "截云"
    assert ctrl.get_status()["status"] == "idle"


def test_unconfirmed_legacy_map_does_not_leak_into_board_or_editor(workbench):
    page, ctrl = workbench
    # 旧版影子账本会把沙漠图编号写进未锁定的快照。
    state = {"ts": 30, "match": {"map_id": "m02", "map_locked": False}, "ocr": {"round": 1},
             "board": {"cells": [{"col": 2, "row": 2, "terrain_kind": "route", "planned_unit": "卡达"}]}}
    ctrl.ai_state_file.write_text(json.dumps(state), encoding="utf-8")
    page.wait_for("byId('mapState').textContent === '未锁定'")
    assert page.eval_js("byId('stageMapLabel').textContent === '等待识别地图' && !byId('edMapId').value")
    assert page.eval_js("document.querySelectorAll('#memBoardGrid .t-unknown').length === 28")
    assert page.eval_js("!document.querySelector('#twinRouteSvg path,#memBoardGrid .has-plan')")
    state.update(ts=31, match={"map_id": "m11", "map_locked": True}, board={"cells": []})
    ctrl.ai_state_file.write_text(json.dumps(state), encoding="utf-8")
    page.wait_for("byId('stageMapLabel').textContent.includes('雪原（冰面）')")
    assert page.eval_js("byId('mapState').textContent === '已锁定' && !!document.querySelector('#twinRouteSvg path')")
    assert page.eval_js("""document.querySelector('#memBoardGrid [data-xy="1,2"]').classList.contains('t-high')
                       && document.querySelector('#memBoardGrid [data-xy="2,2"]').classList.contains('t-obstacle')""")
