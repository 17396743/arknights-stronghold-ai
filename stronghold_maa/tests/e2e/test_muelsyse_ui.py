"""工作台开关来自实时人工设置，运行中也能切换，不依赖重新开局。"""
import time

import pytest

from .test_workbench import workbench


@pytest.mark.parametrize("key,element_id,label", [
    ("auto_sell_muelsyse", "chkAutoSellMuelsyse", "含免费领取"),
    ("block_risky_fallbacks", "chkBlockRiskyFallbacks", "高危动作额外屏蔽"),
])
def test_muelsyse_toggle_is_visible_live_and_remembered(workbench, monkeypatch, key, element_id, label):
    page, ctrl = workbench
    get_status = ctrl.get_status
    element = f"byId('{element_id}')"
    assert ctrl.get_manual_control()[key] is True
    assert page.eval_js(f"{element}.checked && {element}.offsetWidth > 0")
    assert page.eval_js(f"{element}.labels[0].textContent.includes('{label}')")
    monkeypatch.setattr(ctrl, "get_status", lambda *a, **kw: dict(get_status(*a, **kw), status="running"))
    page.wait_for("lastTaskStatus === 'running' && byId('chkAutoNext').disabled")

    def toggle(enabled):
        page.wait_for(f"!{element}.disabled")
        assert page.click("#" + element_id)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            page.pump_events(50)
            if ctrl.get_manual_control()[key] is enabled:
                return
        pytest.fail(f"运行中无法保存 {key} 开关")

    toggle(False)
    assert page.open(page.eval_js("location.href"))
    page.wait_for(f"connected && metadataReady && lastTaskStatus === 'running' && !{element}.checked")
    toggle(True)
    assert not ctrl.get_manual_control()["paused"]
