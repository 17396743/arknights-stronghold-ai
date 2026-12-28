"""使用离屏作战台和独立的假任务验证局中开关。"""

from unittest.mock import Mock

import pytest

from agent.launch_preferences import load_launch_choices
from .test_workbench import workbench


def _set_running(ctrl, *, repeat=True, farm=True, locked=False, mode="auto"):
    proc = Mock()
    proc.poll.return_value = None
    flags = {"auto_next": repeat, "farm_badges": farm}
    with ctrl._lock:
        mc = ctrl.get_manual_control()
        mc["match_loop"] = {"id": "current", **flags}
        ctrl._write_manual_control(mc)
        ctrl._proc = proc
        ctrl._status = "running"
        ctrl._current_cfg = {
            "mode": mode, "play_mode": "solo", "lock_strategy": locked,
            "loop_id": "current", **flags,
        }
    return proc


def test_active_switches_round_trip_and_keep_job(workbench):
    page, ctrl = workbench
    proc = _set_running(ctrl)
    page.wait_for("lastTaskStatus === 'running' && !byId('chkFarmBadges').disabled && byId('chkFarmBadges').checked")
    assert page.eval_js("byId('chkAutoNext').checked && !byId('chkAutoNext').disabled && byId('btnStart').disabled")

    def toggle(selector, repeat, farm):
        assert page.click(selector)
        page.wait_for("!savingLoop && !byId('chkAutoNext').disabled")
        assert page.eval_js("byId('chkAutoNext').checked") is repeat
        assert page.eval_js("byId('chkFarmBadges').checked") is farm
        prefs = load_launch_choices(ctrl.launch_file)
        assert (prefs["autoNext"], prefs["farmBadges"]) == (repeat, farm)
        state = ctrl.get_status()
        assert state["config"]["auto_next"] is repeat
        assert state["config"]["farm_badges"] is farm
        assert state["manual"]["match_loop"] == {"id": "current", "auto_next": repeat, "farm_badges": farm}
        assert state["status"] == "running" and not state["manual"]["paused"]
        assert ctrl._proc is proc and not proc.terminate.called and not proc.kill.called

    toggle("#chkFarmBadges", True, False)
    assert page.eval_js("!byId('repeatHint').textContent.includes('彩标')")
    toggle("#chkFarmBadges", True, True)
    toggle("#chkAutoNext", False, False)
    assert page.eval_js("byId('repeatHint').textContent.includes('结算后停止')")
    assert page.open(page.eval_js("location.href"))
    page.wait_for("connected && metadataReady && lastTaskStatus === 'running' && !byId('chkAutoNext').disabled")
    assert page.eval_js("!byId('chkAutoNext').checked && !byId('chkFarmBadges').checked")
    toggle("#chkAutoNext", True, False)
    toggle("#chkAutoNext", False, False)
    toggle("#chkFarmBadges", True, True)
    with ctrl._lock:
        ctrl._status, ctrl._proc = "idle", None
    page.wait_for("lastTaskStatus === 'idle' && !byId('chkAutoNext').disabled")
    assert page.click("#chkAutoNext")
    assert page.eval_js("!byId('chkFarmBadges').checked")


@pytest.mark.parametrize("mode, locked", [("single", False), ("check", False), ("auto", True)])
def test_other_modes_and_locked_strategy(workbench, mode, locked):
    page, ctrl = workbench
    _set_running(ctrl, mode=mode, farm=False, locked=locked)
    page.wait_for("lastTaskStatus === 'running' && byId('chkFarmBadges').disabled")
    assert page.eval_js("byId('chkAutoNext').disabled") == (mode != "auto")
    with ctrl._lock:
        ctrl._status, ctrl._proc = "idle", None


def test_failure_reverts_display_and_does_not_save(workbench, monkeypatch):
    page, ctrl = workbench
    _set_running(ctrl)
    page.wait_for("lastTaskStatus === 'running' && !byId('chkAutoNext').disabled && byId('chkFarmBadges').checked")
    saved = load_launch_choices(ctrl.launch_file)
    failure = Mock(return_value=(False, "不能写入", {}))
    monkeypatch.setattr(ctrl, "update_match_loop", failure)
    assert page.click("#chkAutoNext")
    page.wait_for("!savingLoop && byId('chkAutoNext').checked && byId('chkFarmBadges').checked")
    failure.assert_called_once_with({"loop_id": "current", "auto_next": False})
    assert load_launch_choices(ctrl.launch_file) == saved
    assert ctrl.get_manual_control()["match_loop"]["auto_next"]
    with ctrl._lock:
        ctrl._status, ctrl._proc = "idle", None


def test_active_loop_wins_when_saved_preferences_arrive_late(workbench):
    """A status poll may finish before the preferences request after a page reload."""
    page, ctrl = workbench
    proc = _set_running(ctrl)
    page.wait_for("lastTaskStatus === 'running' && !byId('chkFarmBadges').disabled && byId('chkFarmBadges').checked")
    # Run the two callbacks together so another status poll cannot mask the bad state.
    assert page.eval_js("""(() => {
        const loaded = launchLoaded;
        try {
            launchLoaded = false;
            launchRestore({autoNext: false, farmBadges: false});
            syncControls();
            return byId('chkAutoNext').checked && byId('chkFarmBadges').checked;
        } finally {
            launchLoaded = loaded;
        }
    })()""")
    assert page.click("#chkFarmBadges")
    page.wait_for("!savingLoop && !byId('chkFarmBadges').checked")
    assert ctrl.get_manual_control()["match_loop"] == {
        "id": "current", "auto_next": True, "farm_badges": False,
    }
    assert ctrl._proc is proc and not proc.terminate.called
