"""工作台开关来自实时人工设置，运行中也能切换，不依赖重新开局。"""
import time

import pytest

from .test_workbench import workbench


def test_muelsyse_toggle_is_visible_live_and_remembered(workbench, monkeypatch):
    page, ctrl = workbench
    get_status = ctrl.get_status
    key = "auto_sell_muelsyse"
    element = "byId('chkAutoSellMuelsyse')"
    assert ctrl.get_manual_control()[key] is True
    assert page.eval_js(f"{element}.checked && {element}.offsetWidth > 0")
    assert page.eval_js(f"{element}.labels[0].textContent.includes('含免费领取')")
    monkeypatch.setattr(ctrl, "get_status", lambda *a, **kw: dict(get_status(*a, **kw), status="running"))
    page.wait_for("lastTaskStatus === 'running' && byId('chkAutoNext').disabled")

    def toggle(enabled):
        page.wait_for(f"!{element}.disabled")
        assert page.click("#chkAutoSellMuelsyse")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            page.pump_events(50)
            if ctrl.get_manual_control()[key] is enabled:
                return
        pytest.fail("运行中无法保存缪尔赛思开关")

    toggle(False)
    assert page.open(page.eval_js("location.href"))
    page.wait_for(f"connected && metadataReady && lastTaskStatus === 'running' && !{element}.checked")
    toggle(True)
    assert not ctrl.get_manual_control()["paused"]
