"""离屏交互回归，使用独立预设与假任务，禁止实际连接设备。"""
import json
import shutil
import threading
import time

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
    page.eval_js("document.querySelector('[data-for=selBrain] .cselect-trigger').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowDown',bubbles:true}))")
    page.eval_js("document.activeElement.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}))")
    assert page.eval_js("byId('selBrain').value") == "astra"
    page.set_value("#selRuleFocus", "炎")
    page.click("#btnZoneCoop")
    page.click("#btnZoneSolo")
    assert page.eval_js("[byId('selBrain').value,byId('selRuleFocus').value]") == ["astra", "炎"]


@pytest.mark.parametrize("engine,label", [("astra", "gpt6.3Astra规则脚本"), ("nana", "奈奈纯规则脚本")])
def test_rule_engine_selection_recalculation_and_start_without_models(workbench, monkeypatch, engine, label):
    page, ctrl = workbench
    payloads = []

    def capture(payload):
        payloads.append(payload)
        return False, "离线测试，不启动任务"

    monkeypatch.setattr(ctrl, "start_task", capture)
    assert page.eval_js("byId('selBrain').value") == "onnx"
    assert page.click("[data-for=selBrain] .cselect-trigger")
    assert page.click(f"[data-for=selBrain] [data-value={engine}]")
    assert page.eval_js("byId('selBrain').value") == engine
    assert page.eval_js("document.querySelector('[data-for=selBrain] .cselect-trigger').title") == label
    assert page.eval_js("!byId('fieldModel').offsetHeight && byId('fieldRuleFocus').offsetHeight > 0")
    assert label in page.eval_js("byId('modelInfo').textContent")
    assert page.set_value("#selRuleFocus", "炎")
    assert page.click("#btnZoneCoop")
    assert page.eval_js("byId('selBrain').value === 'onnx' && !byId('fieldRuleFocus').offsetHeight")
    assert page.click("#btnZoneSolo")
    assert page.eval_js("selectedBrainConfig()") == {"brain": engine, "model_path": f"{engine}:炎", "focus_faction": "炎"}

    assert page.click("#dtabEditor")
    assert page.set_value("#edRound", "5")
    assert page.set_value("#edMoney", "12")
    assert page.click("#btnApplyAiMemory")
    page.wait_for(f"byId('memPredictResult').textContent.includes('{label}')")
    active = ctrl._get_or_create_shadow_controller()._active_brain
    assert (active.brain_mode, active.focus_faction) == (engine, "炎")

    assert page.click("[data-mode=dry]")
    assert page.click("#btnStart")
    page.wait_for("!pendingTask && !byId('btnStart').disabled")
    assert len(payloads) == 1
    assert (payloads[0]["mode"], payloads[0]["brain"], payloads[0]["model_path"], payloads[0]["focus_faction"]) == (
        "dry", engine, f"{engine}:炎", "炎",
    )
    assert page.set_value("#selRuleFocus", "")
    assert page.eval_js("selectedBrainConfig().model_path") == f"{engine}:auto"
    assert page.set_value("#selBrain", "onnx")
    assert page.eval_js("byId('fieldModel').offsetHeight > 0 && !byId('fieldRuleFocus').offsetHeight")
    assert page.eval_js("selectedBrainConfig().brain === 'onnx' && !selectedBrainConfig().focus_faction")


def test_logs_fill_space_after_collapsing_board_without_growing_page(workbench):
    page, _ = workbench
    size = """[byId('terminal').clientHeight, byId('terminal').scrollHeight,
               document.documentElement.scrollHeight, byId('utilityDock').getBoundingClientRect().bottom]"""
    for width, height in ((1440, 960), (1100, 760)):
        page.view.resize(width, height)
        page.pump_events(100)
        opened = page.eval_js(size)
        assert page.click("#btnToggleMem")
        collapsed = page.eval_js(size)
        assert collapsed[0] > opened[0] + 100
        assert collapsed[3] >= height - 25
        page.eval_js("byId('terminal').innerHTML='<div class=log-line>长日志</div>'.repeat(1500)")
        filled = page.eval_js(size)
        assert filled[1] > filled[0] and filled[0] == collapsed[0] and filled[2] == collapsed[2]
        assert page.click("#dtabModel")
        assert page.eval_js("byId('dpaneLogs').hidden && byId('dpaneModel').offsetHeight > 0")
        assert page.click("#dtabLogs")
        assert page.eval_js(size)[0] == collapsed[0]
        assert page.click("#btnToggleMem")
    page.view.resize(390, 844)
    page.pump_events(100)
    assert 370 <= page.eval_js(size)[0] <= 390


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


def test_ldplayer9_select_instance_and_touch_for_capture_calibration_and_start(workbench, monkeypatch):
    page, ctrl = workbench
    received = []
    devices = [
        {"name": "雷电 9 #0", "detail": "emulator-5554"},
        {"name": "雷电 9 #1", "detail": "emulator-5556"},
    ]

    def fake_discover(*, ldplayer9=False, generic=False):
        return {"ok": True, "adb": devices if ldplayer9 else [], "win32": []}

    def fake_start(payload):
        received.append(payload)
        return False, "离线测试，不启动任务"

    monkeypatch.setattr(ctrl, "discover_devices", fake_discover)
    monkeypatch.setattr(ctrl, "start_task", fake_start)
    assert page.click("[data-mode=dry]")
    assert page.click("#openSettings")
    assert page.click("[data-for=selDevice] .cselect-trigger")
    assert page.click("[data-for=selDevice] [data-value=ldplayer9]")
    page.wait_for("document.querySelectorAll('#deviceList .adb-instance').length === 2")
    assert page.eval_js("byId('genericAdbField').hidden && !byId('ldTouchField').hidden")
    assert page.eval_js("!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnStart")
    assert "选择雷电" in page.eval_js("byId('toast').textContent")
    assert page.eval_js("!pendingTask && !byId('btnStart').disabled")
    assert page.click("#btnRoiEditor")
    assert page.click("#btnRoiGrab")
    page.wait_for("!byId('btnRoiGrab').disabled && byId('toast').textContent.includes('抓帧失败')")
    page.eval_js("closeRoiEditor()")
    assert not received

    assert page.click("#openSettings")
    assert page.click("#deviceList .adb-instance:nth-child(2)")
    assert page.click("[data-for=selLdTouch] .cselect-trigger")
    assert page.click("[data-for=selLdTouch] [data-value=maatouch]")
    assert page.click("#settingsDialog [aria-label='关闭设置']")
    assert page.click("#btnCapture")
    page.wait_for("!byId('btnCapture').disabled")
    assert page.click("#btnRoiEditor")
    assert page.click("#btnRoiGrab")
    page.wait_for("!byId('btnRoiGrab').disabled")
    page.eval_js("closeRoiEditor()")
    assert page.click("#btnStart")
    page.wait_for("!pendingTask && !byId('btnStart').disabled")
    assert "离线测试" in page.eval_js("byId('toast').textContent")
    assert [p["mode"] for p in received] == ["check", "check", "dry"]
    assert all((p["device"], p["adb_address"], p["ld_touch"]) == ("ldplayer9", "emulator-5556", "maatouch")
               for p in received)

    # 已选实例下线，即使只剩一台也不替用户切换。重新进入雷电通道时才自动选唯一实例。
    devices.pop()
    assert page.click("#openSettings")
    page.eval_js("scanDevices()")
    page.wait_for("document.querySelectorAll('#deviceList .adb-instance').length === 1")
    assert page.eval_js("!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert "重选" in page.eval_js("byId('deviceDetails').textContent")
    page.eval_js("captureFrame()")
    page.wait_for("!byId('btnCapture').disabled && byId('toast').textContent.includes('选择雷电')")
    assert len(received) == 3
    assert page.set_value("#selDevice", "adb-generic")
    assert page.eval_js("byId('ldTouchField').hidden && !byId('genericAdbField').hidden")
    assert page.eval_js("selectedDevice()") == {"device": "adb-generic", "adb_address": ""}
    assert page.set_value("#selDevice", "ldplayer9")
    page.wait_for("!!document.querySelector('.adb-instance[aria-pressed=true]')")
    assert page.eval_js("selectedDevice()") == {
        "device": "ldplayer9", "adb_address": "emulator-5554", "ld_touch": "auto",
    }
    assert page.set_value("#selLdTouch", "minitouch")
    assert page.eval_js("selectedDevice().ld_touch") == "minitouch"
    assert page.set_value("#selDevice", "auto")
    assert page.eval_js("selectedDevice()") == {"device": "auto"}


def test_ldplayer9_late_scan_cannot_replace_new_device_selection(workbench, monkeypatch):
    page, ctrl = workbench
    started, release = threading.Event(), threading.Event()

    def fake_discover(*, ldplayer9=False, generic=False):
        if ldplayer9:
            started.set()
            release.wait(5)
            devices = [{"name": "雷电 9", "detail": "emulator-5554"}]
        else:
            devices = [{"name": "其他模拟器", "detail": "127.0.0.1:62001"}]
        return {"ok": True, "adb": devices, "win32": []}

    monkeypatch.setattr(ctrl, "discover_devices", fake_discover)
    assert page.click("#openSettings")
    try:
        page.eval_js("""(() => {
            byId('selDevice').value = 'ldplayer9';
            scanDevices().then(() => {window.ldScanDone = true});
        })()""")
        # 用例与 WebEngine 共用 Qt 线程，等待请求送达时仍需派发事件。
        deadline = time.monotonic() + 2
        while not started.is_set() and time.monotonic() < deadline:
            page.pump_events(20)
        assert started.is_set()
        assert page.set_value("#selDevice", "adb-generic")
        page.wait_for("byId('deviceList').textContent.includes('62001')")
        assert page.click("#deviceList .adb-instance")
    finally:
        release.set()
    page.wait_for("window.ldScanDone")
    assert page.eval_js("selectedDevice()") == {"device": "adb-generic", "adb_address": "127.0.0.1:62001"}
    assert page.eval_js("byId('deviceList').textContent.includes('62001') && byId('ldTouchField').hidden")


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


def test_switch_model_modes_and_independent_engines(workbench, monkeypatch):
    page, ctrl = workbench
    starts = []

    def capture(config):
        starts.append(config)
        return False, "离线校验"

    monkeypatch.setattr(ctrl, "start_task", capture)
    page.eval_js("""(() => {
        availableModels = [
          {id:"models/test.onnx", name:"test.onnx", display_name:"测试模型", exists:true, obs_dim:2119},
          {id:ALPHAARK_MODEL_ID, display_name:"AlphaArk", exists:true}
        ];
        setBrainZone("solo", "models/test.onnx");
    })()""")
    get_config = lambda: page.eval_js("selectedBrainConfig()")
    assert get_config()["decision_mode"] == "model"
    assert page.eval_js("document.body.classList.contains('decision-model-raw')")
    assert page.eval_js("document.querySelector('[data-mode=auto] small').textContent") == "异常时暂停"
    assert page.set_value("#selModel", "pivot_solo")
    assert page.eval_js("byId('selDecisionMode').disabled")
    assert get_config()["decision_mode"] == "assisted"
    assert page.set_value("#selModel", "models/test.onnx")
    assert get_config()["decision_mode"] == "model"
    assert page.set_value("#selDecisionMode", "assisted")
    assert page.click("#btnStart")
    page.wait_for("!byId('btnStart').disabled")
    assert starts[-1]["decision_mode"] == "assisted"
    assert page.set_value("#selBrain", "astra")
    assert "decision_mode" not in get_config()
    assert page.set_value("#selBrain", "onnx")
    assert get_config()["decision_mode"] == "assisted"
    assert page.set_value("#selDecisionMode", "model")
    assert page.click("#btnStart")
    page.wait_for("!byId('btnStart').disabled")
    assert starts[-1]["decision_mode"] == "model"
    page.eval_js("""(() => {
        document.body.classList.add("alphaark-only");
        setBrainZone("coop","pivot_coop");
    })()""")
    config = get_config()
    assert config["zone"] == "solo" and config["model_path"] == "alphaark"
    assert "decision_mode" not in config
    assert page.eval_js("!byId('fieldDecisionMode').offsetWidth && !byId('brainZoneSwitch').offsetWidth")


def test_classic_calibration_frozen_frame_pixel_preview_and_cancel(workbench, monkeypatch):
    import cv2
    import numpy as np

    page, ctrl = workbench
    img = np.full((720, 1280, 3), 33, np.uint8)
    cv2.rectangle(img, (1100, 519), (1274, 713), (153, 174, 31), 2)
    img = np.pad(img, ((40, 40), (0, 0), (0, 0)))
    ctrl.debug_img.parent.mkdir(exist_ok=True, parents=True)
    ctrl.debug_img.write_bytes(cv2.imencode(".png", img)[1].tobytes())
    assert page.click("#btnRoiEditor")
    page.wait_for("document.querySelectorAll('#roiCrops canvas').length === 12")
    assert page.eval_js("[roiState.frameW, roiState.frameH, roiState.activeKey]") == [1280, 800, "classic_cards"]
    assert page.eval_js("roiState.autoViewport") == [0, 0.05, 1, 0.9]
    original_token = page.eval_js("roiState.frameId")
    original_x = page.eval_js("roiState.classic.cards[0].name[0]")
    def read_draft(raw):
        assert raw["frame_id"] == original_token and not raw["config"]["rois"]
        return {"ok": True, "frame_id": original_token, "money": 0, "round_num": 7, "hp": 25,
                "map_id": "m03", "board": [[0, 2], [2, 3]],
                "hand": ["occluded"] * 5 + ["none"] * 4 + ["occupied"], "equip": ["none"] * 5,
                "slots": [{"name": "截云" if n == 5 else "", "price": 0 if n == 5 else None,
                           "uncertain": n == 3, "selected": n == 4} for n in range(6)]}

    monkeypatch.setattr(ctrl._roi_preview, "read_draft", read_draft)
    assert page.click("#roiRead")
    page.wait_for("byId('roiCrops').querySelectorAll('.roi-read-value').length === 6")
    assert page.eval_js("byId('roiReadSummary').textContent.includes('资金 0')")
    assert page.eval_js("Array.from(document.querySelectorAll('.roi-read-value'), el => el.textContent)") == [
        "—", "—", "—", "待核对", "已选中", "截云 · 0 金",
    ]
    assert page.click("[data-guide=hand]")
    assert page.eval_js("byId('roiReadSummary').textContent") == "检出占用 1 格 · 遮挡 5 格"
    assert page.click("[data-guide=board]")
    assert page.eval_js("document.querySelectorAll('.roi-cell-sample.is-occupied').length") == 2
    assert page.click("[data-guide=labels]")
    page.click("#roiUnitPixel")
    assert page.click("#roiZoom")
    assert page.eval_js("byId('roiStageInner').offsetWidth") == 1280
    ctrl.debug_img.write_bytes(cv2.imencode(".png", img[40:760])[1].tobytes())
    page.eval_js("""byId('roiStageInner').dispatchEvent(
        new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}))""")
    page.wait_for(f"roiState.classic.cards[0].name[0] === {original_x + 1}")
    assert page.eval_js("byId('roiCrops').querySelectorAll('.roi-read-value').length === 0")
    assert page.eval_js("byId('roiReadSummary').textContent.includes('重新试读')")
    assert page.eval_js("roiState.frameId") == original_token
    assert page.eval_js("byId('roiStageImg').naturalHeight") == 800
    assert not ctrl.roi_file.exists()
    assert page.click('[data-guide=confirm]')
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 6
    assert page.click('[data-guide=controls]')
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 2
    assert page.click("[data-guide=hand]")
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 10
    assert page.click("[data-guide=equip]")
    assert page.eval_js("document.querySelectorAll('#roiCrops canvas').length") == 5
    assert page.click("[data-guide=board]")
    assert page.eval_js("document.querySelectorAll('.roi-cell-sample').length") == 28
    assert page.eval_js("document.querySelectorAll('.roi-cell-boundary').length") == 28
    assert page.eval_js("document.querySelectorAll('.roi-cell-sample.is-occupied').length") == 0
    assert page.click("#btnRoiCamCol")
    page.wait_for("byId('roiInX').disabled && byId('btnRoiResetNode').disabled")
    assert page.eval_js("document.querySelectorAll('.roi-handle').length") == 0
    assert page.click("#btnRoiCamExp")
    page.wait_for("!byId('roiInX').disabled")
    assert page.click("#btnRoiSave")
    page.wait_for("!byId('roiEditorDialog').open")
    saved = ctrl.roi_file.read_bytes()
    assert "classic_cards" in json.loads(saved)["rois"]
    assert page.click("#btnRoiEditor")
    page.wait_for("roiState.frameH === 720 && byId('roiStageImg').naturalHeight === 720")
    assert page.eval_js("roiState.frameId") != original_token
    page.eval_js("resetAllRoiNodes()")
    assert page.eval_js("roiState.dirty && !Object.keys(roiDraftConfig().rois).length")
    page.eval_js("closeRoiEditor()")
    page.wait_for("!byId('roiEditorDialog').open")
    assert ctrl.roi_file.read_bytes() == saved
