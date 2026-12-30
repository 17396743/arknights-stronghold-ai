"""离屏回归。只用临时偏好、假设备和任务替身，不启动模拟器或模型。"""

import shutil
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from .harness import MAA_ROOT, write_png_file


@pytest.fixture
def desk(tmp_path, live_server_factory, qt_browser, monkeypatch):
    from agent.launch_preferences import load_launch_choices

    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    ctrl = server["controller"]
    devices, requests, task = [], [], {}
    page = qt_browser
    status = ctrl.get_status

    def opened():
        assert page.open(server["base_url"] + "/")
        page.wait_for("typeof metadataReady !== 'undefined' && metadataReady && connected && !pollingInFlight")

    def start(payload):
        requests.append(payload)
        return False, "测试任务未启动"

    monkeypatch.setattr(ctrl, "get_status", lambda *a, **kw: {**status(*a, **kw), **task})
    monkeypatch.setattr(ctrl, "start_task", start)
    monkeypatch.setattr(ctrl, "discover_devices", lambda **kw: {"adb": devices, "win32": []})
    monkeypatch.setattr(ctrl, "get_alphaark_bloodwolf_status", lambda: {"available": True})
    monkeypatch.setattr(ctrl, "get_unified_metav3_status", lambda *, carry=False: {"available": not carry})
    yield SimpleNamespace(ctrl=ctrl, page=page, open=opened, devices=devices, requests=requests, task=task,
                          saved=lambda: load_launch_choices(ctrl.launch_file))
    assert not page.console_errors


def test_offline_ldplayer_stays_selected_across_reload_without_start_or_capture(desk):
    page = desk.page
    desk.devices.extend({"name": "雷电", "detail": f"emulator-{port}"} for port in (5554, 5556))
    desk.open()
    assert page.set_value("#selDevice", "ldplayer9")
    page.wait_for("document.querySelectorAll('#deviceList button').length === 2")
    assert page.click(".adb-instance[value='emulator-5556']")
    page.wait_for("!launchSaving && !launchPending")
    assert desk.saved()["ldAddress"] == "emulator-5556"
    desk.devices.pop()
    desk.open()
    page.wait_for("byId('deviceDetails').textContent.includes('5556') && byId('btnStart').disabled")
    assert page.eval_js("!document.querySelector('.adb-instance[aria-pressed=true]')")
    page.eval_js("startTask()")
    page.eval_js("captureFrame()")
    page.wait_for("!byId('btnCapture').disabled")
    assert not desk.requests
    assert page.click(".adb-instance[value='emulator-5554']")
    page.wait_for("!launchSaving && !byId('btnStart').disabled")
    assert desk.saved()["ldAddress"] == "emulator-5554"
    assert page.click("#btnStart")
    page.wait_for("!pendingTask")
    assert [req["adb_address"] for req in desk.requests] == ["emulator-5554"]


def test_live_model_and_device_do_not_overwrite_next_launch(desk):
    page = desk.page
    desk.task.update(status="running", config=dict(mode="auto", brain="onnx", model_path="alphaark_bloodwolf",
                     play_mode="coop", device="ldplayer9", adb_address="emulator-5556", ld_touch="maatouch"))
    desk.open()
    assert page.set_value("#selModel", "unified_metav3")
    page.wait_for("!launchSaving && !launchPending")
    assert desk.saved()["lastModelId"] == "unified_metav3"
    desk.open()
    assert page.eval_js("byId('activeTaskSummary').textContent.includes('血狼') && !byId('activeTaskSummary').hidden")
    assert page.eval_js("byId('selModel').value") == "unified_metav3"
    assert page.eval_js("brainZone") == "solo"
    page.eval_js("captureFrame()")
    page.wait_for("!byId('btnCapture').disabled")
    shot = desk.requests.pop()
    assert (shot["adb_address"], shot["ld_touch"], shot["play_mode"]) == ("emulator-5556", "maatouch", "coop")
    desk.task["status"] = "idle"  # 结束后仍保留上一局 config。
    desk.open()
    assert page.eval_js("byId('activeTaskSummary').hidden")
    assert page.click("[data-mode=auto]")
    assert page.click("#btnStart")
    page.wait_for("!pendingTask")
    assert [req["model_path"] for req in desk.requests] == ["unified_metav3"]


def test_missing_saved_model_requires_an_explicit_replacement(desk, monkeypatch):
    from agent.launch_preferences import save_launch_choices

    save_launch_choices(desk.ctrl.launch_file, dict(mode="auto", lastModelId="unified_metav3"))
    monkeypatch.setattr(desk.ctrl, "get_unified_metav3_status", lambda **kw: {"available": False})
    page = desk.page
    desk.open()
    assert page.eval_js("byId('selModel').value") == ""
    assert page.eval_js("byId('btnStart').disabled && byId('modelSelectionIssue').textContent.includes('unified_metav3')")
    page.eval_js("startTask()")
    assert not desk.requests
    assert desk.saved()["lastModelId"] == "unified_metav3"
    assert page.set_value("#selModel", "alphaark_bloodwolf")
    page.wait_for("!byId('btnStart').disabled && !launchSaving && byId('modelSelectionIssue').hidden")
    assert desk.saved()["lastModelId"] == "alphaark_bloodwolf"


def test_auto_start_is_blocked_until_pause_before_ready_is_saved(desk, monkeypatch):
    ctrl, page = desk.ctrl, desk.page
    original = ctrl.update_manual_control
    release = threading.Event()

    def held(patch):
        assert release.wait(5)
        return original(patch)

    desk.open()
    assert page.click("[data-mode=auto]")
    monkeypatch.setattr(ctrl, "update_manual_control", held)
    try:
        assert page.click("#chkPauseBeforeReady")
        assert page.eval_js("byId('btnStart').disabled")
        assert page.click("#btnStart")
        assert not desk.requests
    finally:
        release.set()
    page.wait_for("!byId('btnStart').disabled && byId('modeHint').textContent.includes('摆完暂停')")
    assert ctrl.get_manual_control()["pause_before_ready"]
    desk.open()
    assert page.eval_js("byId('chkPauseBeforeReady').checked")


def test_queued_preference_ack_does_not_revert_a_later_checkbox(desk, monkeypatch):
    ctrl, page = desk.ctrl, desk.page
    save = ctrl.update_manual_control
    first, second = threading.Event(), threading.Event()

    def hold_reply(patch):
        result = save(patch)
        assert (first if "auto_equip" in patch else second).wait(6)
        return result

    desk.open()
    monkeypatch.setattr(ctrl, "update_manual_control", hold_reply)
    try:
        assert page.click("#chkAutoEquip")
        assert page.click("#chkPauseBeforeReady")
        assert page.eval_js("manualWritesPending === 2")
        first.set()
        page.wait_for("manualWritesPending === 1", timeout_sec=3)
        assert page.eval_js("byId('chkPauseBeforeReady').checked && !byId('chkAutoEquip').checked")
    finally:
        first.set()
        second.set()
    page.wait_for("!manualWritesPending")
    settings = ctrl.get_manual_control()
    assert settings["pause_before_ready"] and not settings["auto_equip"]


@pytest.mark.parametrize("pause_first", [False, True])
def test_pause_and_preferences_accept_only_their_own_reply(desk, monkeypatch, pause_first):
    ctrl, page = desk.ctrl, desk.page
    desk.task.update(status="running", config=dict(mode="auto", brain="onnx", model_path="alphaark_bloodwolf"))
    save = ctrl.update_manual_control
    held, release = threading.Event(), threading.Event()

    def hold_first_reply(patch):
        result = save(patch)
        if ("paused" in patch) == pause_first:
            held.set()
            assert release.wait(6)
        return result

    desk.open()
    # 不让下一轮查询掩盖过期回执造成的倒退。轮询另有独立覆盖。
    page.eval_js("window.pollStatus = async () => {}")
    monkeypatch.setattr(ctrl, "update_manual_control", hold_first_reply)
    pause, setting = "#btnQuickPause", "#chkPauseBeforeReady"
    try:
        assert page.click(pause if pause_first else setting)
        assert held.wait(2)
        assert page.click(setting if pause_first else pause)
        page.wait_for("!manualWritesPending" if pause_first else "manualPaused && !pauseSaving", timeout_sec=3)
        assert page.eval_js("!byId('btnStop').disabled && byId('chkPauseBeforeReady').checked")
        assert ctrl.get_manual_control()["paused"]
    finally:
        release.set()
    page.wait_for("!manualWritesPending && !pauseSaving")
    assert page.eval_js("manualPaused && byId('chkPauseBeforeReady').checked")
    assert page.click("#btnPauseToggle")
    page.wait_for("!manualPaused && !pauseSaving")
    assert ctrl.get_manual_control()["pause_before_ready"]


@pytest.mark.parametrize("event", ["pause", "emotes"])
def test_successful_manual_write_rejects_an_older_status_response(desk, monkeypatch, event):
    ctrl, page = desk.ctrl, desk.page
    desk.task.update(status="running", config=dict(mode="auto", brain="onnx", model_path="alphaark_bloodwolf"))
    ctrl.update_manual_control({"coop_emotes": {"opening": 1, "win": 4, "loss": 6}})
    desk.open()
    if event == "emotes":
        assert page.click("#openEmotes")
        assert page.click("#clearEmotes")

    read = ctrl.get_status
    captured, release_old, release_new = (threading.Event() for _ in range(3))

    def delay(*args, **kwargs):
        snapshot = read(*args, **kwargs)
        gate = release_new if captured.is_set() else release_old
        captured.set()
        assert gate.wait(6)
        return snapshot

    # 两次查询分别放行，避免后续正确的响应掩盖旧响应造成的短暂回退。
    page.wait_for("!pollingInFlight")
    monkeypatch.setattr(ctrl, "get_status", delay)
    try:
        page.eval_js("(() => { window.finished = false; pollStatus().finally(() => window.finished = true); })()")
        for _ in range(100):
            if captured.is_set():
                break
            page.pump_events(20)
        assert captured.is_set()
        if event == "pause":
            assert page.click("#btnQuickPause")
            page.wait_for("manualPaused")
            acknowledged = page.eval_js("byId('btnQuickPause').textContent")
            assert acknowledged in ("取消暂停", "交还 AI")
        else:
            assert page.click("#saveEmotes")
            page.wait_for("!byId('emoteDialog').open")
        release_old.set()
        page.wait_for("window.finished")
        if event == "pause":
            assert page.eval_js("byId('btnQuickPause').textContent") == acknowledged
            assert ctrl.get_manual_control()["paused"]
        else:
            assert page.eval_js("byId('openEmotes').textContent") == "自动表情"
            assert page.click("#openEmotes")
            assert page.eval_js("[...byId('emoteForm').querySelectorAll(':checked')].every(o => o.value==='0')")
            assert page.click("#cancelEmotes")
    finally:
        release_old.set()
        release_new.set()
    page.wait_for("!pollingInFlight")
    ctrl.update_manual_control({"paused": False, "coop_emotes": {"opening": 3, "win": 0, "loss": 0}})
    page.eval_js("pollStatus()")
    page.wait_for("!manualPaused && byId('openEmotes').textContent.includes('1 项')")


@pytest.mark.parametrize("confirmed", [False, True])
def test_pause_request_can_be_cancelled_before_or_after_confirmation(desk, confirmed):
    page, ctrl = desk.page, desk.ctrl
    ctrl.update_manual_control({"paused": True})
    manual = dict(ctrl.get_manual_control(), pause_confirmed=False)
    desk.task.update(status="running", config={"mode": "auto", "brain": "onnx"}, manual=manual)
    desk.open()
    assert page.eval_js("byId('manualBadge').textContent") == "已请求暂停"
    assert page.eval_js("byId('modeHint').textContent") == "已请求暂停"
    if confirmed:
        manual["pause_confirmed"] = True
        page.eval_js("pollStatus()")
        page.wait_for("byId('manualBadge').textContent === '人工接管暂停中'")
    label = "交还 AI" if confirmed else "取消暂停"
    for button in ("btnQuickPause", "btnPauseToggle"):
        assert page.eval_js(f"!byId('{button}').disabled && byId('{button}').textContent") == label
    desk.task.pop("manual")
    assert page.click("#btnQuickPause")
    page.wait_for("!manualPaused && !byId('btnQuickPause').disabled")
    assert not ctrl.get_manual_control()["paused"]


@pytest.mark.parametrize("decode_ok", [True, False])
def test_calibration_waits_for_new_readable_frame(desk, monkeypatch, decode_ok):
    page, ctrl = desk.page, desk.ctrl
    ctrl.debug_img.parent.mkdir(exist_ok=True, parents=True)
    write_png_file(ctrl.debug_img, np.full((720, 1280, 3), 10, np.uint8))
    monkeypatch.setattr(ctrl, "start_task", lambda payload: (True, "请求已受理"))
    desk.open()
    assert page.click("#btnRoiEditor")
    page.wait_for("byId('roiStageImg').dataset.frame && roiState.hasScreenshot")
    old = page.eval_js("roiState.frameId")
    assert page.click("#btnRoiGrab")
    page.wait_for("byId('toast').textContent.includes('等待新画面')")
    page.eval_js("pollStatus()")
    page.wait_for("!pollingInFlight")
    assert page.eval_js("byId('btnRoiGrab').disabled && roiState.frameId") == old
    if not decode_ok:
        monkeypatch.setattr(ctrl._roi_preview, "png", lambda frame: b"invalid PNG")
    write_png_file(ctrl.debug_img, np.full((720, 1280, 3), 120, np.uint8))
    page.eval_js("pollStatus()")
    page.wait_for("!byId('btnRoiGrab').disabled")
    if decode_ok:
        assert page.eval_js("byId('roiStageImg').dataset.frame") != old
        assert page.eval_js("byId('toast').textContent.includes('已抓取新静帧')")
    else:
        assert page.eval_js("!roiState.hasScreenshot && byId('toast').textContent.includes('抓帧失败')")


def test_ready_review_distinguishes_global_preset_from_the_active_engine(desk):
    ctrl, page = desk.ctrl, desk.page
    ctrl.update_manual_control(dict(ready_review_enabled=True, ready_review_pct=62, ready_review_actions=["buy"]))
    desk.open()
    assert page.click("[data-mode=auto]")
    assert page.set_value("#selModel", "alphaark_bloodwolf")
    summary = "byId('rrPreference').textContent"
    assert page.eval_js(summary) == "62% · 放行 1 项"
    assert page.set_value("#selBrain", "astra")
    assert page.eval_js(summary) == "当前方案不使用"
    assert page.eval_js("byId('rrHelp').textContent.includes('预先保存') && byId('chkReadyReview').checked")
    assert page.eval_js("!byId('chkReadyReview').disabled && !byId('rrShortcut').textContent.includes('%')")

    desk.task.update(status="running", config=dict(mode="auto", brain="onnx", model_path="alphaark_bloodwolf"))
    page.eval_js("pollStatus()")
    page.wait_for(f"{summary} === '62% · 放行 1 项'")
    assert page.eval_js("byId('selBrain').value") == "astra"
    assert page.set_value("#selBrain", "onnx")
    desk.task["config"] = dict(mode="single", brain="astra")
    page.eval_js("pollStatus()")
    page.wait_for(f"{summary} === '当前方案不使用'")
    desk.task.update(status="idle")
    page.eval_js("pollStatus()")
    page.wait_for(f"{summary} === '62% · 放行 1 项'")
    assert page.click("[data-mode=dry]")
    assert page.eval_js(summary) == "当前方案不使用"
    assert ctrl.get_manual_control()["ready_review_enabled"]


def test_build_details_reachable_from_narrow_settings(desk):
    page = desk.page
    page.view.resize(390, 844)
    desk.open()
    assert page.eval_js("!byId('btnBuildInfo').offsetWidth")
    assert page.click("#openSettings")
    page.wait_for("byId('settingsBuildInfo').offsetWidth > 0")
    assert page.eval_js("byId('settingsBuildInfo').textContent === byId('btnBuildInfo').textContent")
    assert page.click("#settingsBuildInfo")
    page.wait_for("byId('buildInfoDialog').open && !byId('settingsDialog').open")
    assert page.eval_js("byId('buildInfoDialog').scrollWidth <= byId('buildInfoDialog').clientWidth + 1")
    notes = page.eval_js("byId('buildInfoDialog').textContent")
    assert "程序更新" in notes and "GitHub 镜像" in notes and "联机首领战" in notes


def test_uabq_preferences_explain_economy_and_placement_limits(desk, monkeypatch):
    import web_ui

    ctrl, page = desk.ctrl, desk.page
    prefs = dict(pref_bonds=[], safety_profile="greedy", emergency_lp_floor=8, place_candidates=1)
    policy = SimpleNamespace(preferences=lambda root, patch: dict(ok=True, prefs=prefs, bonds=[]))
    desk.open()
    monkeypatch.setattr(web_ui, "BUNDLED_POLICIES", {"uabq_gf_split": policy})
    page.eval_js("availableModels.push({id:'uabq_gf_split', display_name:'UABQ-GF', bundled:true,"
                 "exists:true, preference_kind:'bonds', alphaark:{}})")
    page.eval_js("setBrainZone('solo','uabq_gf_split')")
    assert page.eval_js("!byId('btnBondPrefs').hidden")
    assert page.click("#btnBondPrefs")
    page.wait_for("byId('bondDialog').open")
    hint = page.eval_js("byId('prefSafetyHint').innerText")
    assert all(term in hint for term in ("保命血线", "14", "经济转为保守", "普通波摆位", "首领波摆位"))
    assert page.eval_js("byId('prefSafety').value === 'greedy' && byId('prefFloor').value === '8'")
    assert page.eval_js("byId('prefCandidates').value === '1' && byId('prefCandidateHint').offsetWidth > 0")


def test_bundled_versions_and_incomplete_library_entry(desk, monkeypatch):
    ctrl, page = desk.ctrl, desk.page
    read = ctrl.get_meta

    def meta():
        data = read()
        data["models"].append(dict(id="test_bundle", display_name="临时双网", bundled=True, exists=True,
                                   alphaark=dict(economy_version="MT90", placement_version="IT3515")))
        return data

    model = dict(id="local_example", adapter="onnx", name="本机模型", version="v2", description="演示",
                 present=False, installed=None, incomplete=True, active_version="v1", published=True,
                 versions=["v1", "v0"], profiles=[dict(id="test_bundle", label="选用")], download_bytes=0)
    monkeypatch.setattr(ctrl, "get_meta", meta)
    monkeypatch.setattr(ctrl.library, "list", lambda: {"models": [model]})
    desk.open()
    assert page.set_value("#selModel", "test_bundle")
    details = page.eval_js("byId('modelInfo').textContent")
    assert "MT90" in details and "IT3515" in details
    assert not any(v in details for v in ("v0.3.2", "v0.2.0", "v0.1.0"))
    assert page.eval_js("modelVersionSummary({alphaark:{placement_version:'IT3515'}})") == "摆位（IT3515）"
    assert page.eval_js(
        "modelVersionSummary({alphaark:{economy_version:'v0.3.2',placement_version:'v0.2.0',scorer_version:'v0.1.0'}})"
    ) == "经济决策（v0.3.2）、摆位（v0.2.0）、评分（v0.1.0）"
    assert page.eval_js("modelVersionSummary({})") == "模型版本未上报"
    assert page.click(".library-open")
    row = "document.querySelector('#libraryRows [data-model-id=local_example]')"
    page.wait_for(f"!!{row}")
    assert page.click("#libraryFilters [data-filter=local]")
    assert "文件不完整" in page.eval_js(f"{row}.textContent")
    assert page.eval_js(f"[...{row}.querySelectorAll('button')].map(b => b.textContent)") == [
        "从缓存恢复 v1", "重新校验",
    ]


@pytest.mark.parametrize("width,height", [(390, 844), (960, 540), (1366, 850)])
@pytest.mark.parametrize("dialog,opener", [("utilityDock", "btnViewShot"), ("settingsDialog", "openSettings")])
def test_active_dialog_keeps_the_same_pause_and_stop_buttons(desk, monkeypatch, width, height, dialog, opener):
    page = desk.page
    desk.task.update(status="running", config=dict(mode="auto", brain="onnx", model_path="alphaark_bloodwolf"))
    stop = threading.Event()

    def stop_task():
        desk.task["status"] = "idle"
        stop.set()
        return True, "测试停止"

    monkeypatch.setattr(desk.ctrl, "stop_task", stop_task)
    page.view.resize(width, height)
    desk.open()
    page.eval_js("!!(window.qaControls = byId('taskControls'))")
    assert page.click("#" + opener)
    page.wait_for(f"byId('{dialog}').open && byId('{dialog}').contains(window.qaControls)")
    page.eval_js(f"byId('{dialog}').scrollTop = 10000")
    page.pump_events(180)
    accessible = """['btnQuickPause','topStop'].every(id => {
        const el = byId(id), r = el.getBoundingClientRect();
        return !el.disabled && r.width && r.height &&
            el.contains(document.elementFromPoint(r.x+r.width/2, r.y+r.height/2))
    })"""
    page.wait_for(accessible)
    assert page.eval_js(f"byId('{dialog}').scrollWidth <= byId('{dialog}').clientWidth + 1")
    assert page.click("#btnQuickPause")
    page.wait_for("!pauseSaving && manualPaused && byId('taskControlState').textContent === '已请求暂停'")
    assert desk.ctrl.get_manual_control()["paused"]
    page.eval_js(f"byId('{dialog}').close()")
    page.wait_for("document.querySelector('.top-right').contains(window.qaControls)")
    assert page.eval_js("byId('btnQuickPause').textContent === '取消暂停'")
    assert page.click("#" + opener)
    page.wait_for(f"byId('{dialog}').contains(window.qaControls)")
    assert page.click("#topStop")
    page.wait_for("lastTaskStatus === 'idle' && !pendingTask")
    assert stop.is_set()
    assert page.eval_js("document.querySelector('.top-right').contains(window.qaControls) && byId('topStop').hidden")


def test_battle_preferences_search_keep_hidden_checks_clear_and_cancel(desk, monkeypatch):
    import web_ui

    page = desk.page
    page.view.resize(1366, 860)
    desk.open()
    assert page.eval_js("byId('btnBondPrefs').hidden")
    assert page.eval_js("byId('openEmotes').closest('.rail-bottom') && byId('openEmotes').offsetHeight >= 40")
    prefs = dict(pref_bonds=["yan"], safety_profile="balanced", emergency_lp_floor=8, place_candidates=4)
    options = [dict(id="yan", name="炎"), dict(id="siracusa", name="叙拉古"),
               dict(id="victoria", name="维多利亚")]
    saved = []

    def update(_root, patch):
        if patch is not None:
            saved.append(patch)
            prefs.update(patch)
        return dict(ok=True, prefs=dict(prefs), bonds=options)

    monkeypatch.setattr(web_ui, "BUNDLED_POLICIES", {"test_bonds": SimpleNamespace(preferences=update)})
    page.eval_js("availableModels.push({id:'test_bonds', display_name:'双网', bundled:true,"
                 "exists:true, preference_kind:'bonds', alphaark:{}})")
    page.eval_js("setBrainZone('solo','test_bonds')")
    page.wait_for("byId('bondSummary').textContent === '炎'")
    assert page.click("#btnBondPrefs")
    page.wait_for("byId('bondDialog').open")
    assert page.eval_js("byId('btnBondPrefs').getAttribute('aria-expanded') === 'true'")
    assert page.set_value("#bondQuery", "叙拉")
    page.wait_for("document.querySelectorAll('#prefBonds label:not([hidden])').length === 1")
    assert page.click("#prefBonds label:not([hidden])")
    assert page.eval_js("byId('bondSelectionCount').textContent === '已选 2 个'")
    assert page.click("#saveBondPrefs")
    page.wait_for("!byId('bondDialog').open && byId('bondSummary').textContent === '已选 2 个'")
    assert saved == [dict(pref_bonds=["yan", "siracusa"], safety_profile="balanced",
                          emergency_lp_floor=8, place_candidates=4)]
    assert page.click("#btnBondPrefs")
    page.wait_for("byId('bondDialog').open")
    assert page.click("#clearBondPrefs")
    assert page.click("#cancelBondPrefs")
    assert len(saved) == 1
    assert page.click("#btnBondPrefs")
    page.wait_for("byId('bondDialog').open")
    assert page.eval_js("document.querySelectorAll('#prefBonds :checked').length === 2")
    assert page.click("#clearBondPrefs")
    assert page.click("#saveBondPrefs")
    page.wait_for("!byId('bondDialog').open && byId('bondSummary').textContent === '模型决定'")
    assert len(saved) == 2 and saved[-1]["pref_bonds"] == []
    page.eval_js("setBrainZone('solo', 'alphaark_bloodwolf')")
    assert page.eval_js("byId('btnBondPrefs').hidden")
    assert not desk.requests


@pytest.mark.parametrize("width,height", [(1366, 768), (960, 646), (390, 844)])
def test_emote_choices_are_readable_in_the_left_battle_preferences(desk, width, height):
    page = desk.page
    page.view.resize(width, height)
    desk.open()
    assert page.click("#openEmotes")
    page.wait_for("byId('emoteDialog').open")
    assert page.eval_js("byId('emoteDialog').scrollWidth <= byId('emoteDialog').clientWidth + 1")
    assert page.eval_js("""[...document.querySelectorAll('#emoteChoices input:not([value="0"]) + span')]
        .every(x => parseFloat(getComputedStyle(x).fontSize) >= 18 && x.offsetHeight >= 42 && x.offsetWidth >= 40)""")
    assert page.click("#cancelEmotes")
    assert not desk.requests
