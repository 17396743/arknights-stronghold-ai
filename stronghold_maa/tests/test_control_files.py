"""Offline regression for account-owned controls and cold portable startup."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

import run_live
import web_ui
from agent import runtime
from agent.manual_control import read_control
from agent.portable_assets import MARKER


def test_unreadable_preferences_are_never_replaced_or_replayed(tmp_path):
    ctrl = web_ui.StrongholdWebController(root_dir=tmp_path)
    file = ctrl.control_file
    slots = {"opening": 3, "win": 6, "loss": 1}
    assert ctrl.update_manual_control({"coop_emotes": slots})[0]
    raw = file.read_bytes()
    for error, hint in ((PermissionError("private"), "权限"), (ValueError("broken"), "格式"),
                        (OSError("retry"), "稍后")):
        with patch.object(Path, "read_text", side_effect=error):
            state = read_control(file, {"pending_commands": [{"cmd": "click_ready"}],
                                        "paused": True, "pause_confirmed": True}, board_default="full")
            assert state["paused"] and not state["pause_confirmed"] and not state["pending_commands"]
            assert state["control_unavailable"] and hint in state["control_error"]
            assert str(error) not in state["control_error"]
            assert not {"control_error", "control_unavailable"} & runtime.control_preferences(state).keys()
            ok, msg, st = ctrl.update_manual_control({"coop_emotes": {"win": 5}})
            assert not ok and hint in msg and st["coop_emotes"] == slots
        assert file.read_bytes() == raw
    assert ctrl.get_manual_control()["coop_emotes"] == slots
    runtime.write_control(file, state)
    assert not {"control_unavailable", "control_error"} & json.loads(file.read_bytes()).keys()


def test_inaccessible_lock_at_start_can_recover_on_status(tmp_path):
    file = tmp_path / "debug/manual_control.json"
    runtime.write_control(file, {"coop_emotes": {"opening": 2, "win": 0, "loss": 0}})
    raw = file.read_bytes()
    with patch.object(web_ui, "control_lock", side_effect=PermissionError):
        ctrl = web_ui.StrongholdWebController(root_dir=tmp_path)
        state = ctrl.get_status()["manual"]
        assert state["control_unavailable"] and "权限" in state["control_error"]
    state = ctrl.get_status()["manual"]
    assert state["coop_emotes"]["opening"] == 2 and "control_error" not in state
    assert file.read_bytes() == raw


def test_control_write_failure_preserves_last_success(tmp_path):
    file = tmp_path / "manual_control.json"
    runtime.write_control(file, {"paused": True})
    raw = file.read_bytes()
    with patch.object(runtime, "_exclusive", side_effect=PermissionError), pytest.raises(PermissionError):
        runtime.write_control(file, {})
    with pytest.raises(TypeError):
        runtime.write_control(file, {"bad": set()})
    with patch.object(os, "replace", side_effect=PermissionError), pytest.raises(PermissionError):
        runtime.write_control(file, {})
    assert file.read_bytes() == raw
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.skipif(os.name != "nt", reason="Windows security descriptors")
def test_explicit_account_owner_on_real_new_files(tmp_path, monkeypatch):
    from agent import windows_owner as owner

    # Use the actual process SID even when running non-elevated on CI.
    user, _ = owner._account()
    monkeypatch.setattr(owner, "_account", lambda: (user, False))
    file = tmp_path / "manual_control.json"
    for n in (1, 4, 6):
        with runtime.control_lock(file):
            runtime.write_control(file, {"coop_emotes": {"win": n}})
            with pytest.raises(runtime.LockBusy), runtime.file_lock(file.with_suffix(".lock"), 0):
                pytest.fail("lost the manual control lock")
            with pytest.raises(FileExistsError):
                open(file, "x", opener=owner.open_exclusive)
            assert json.loads(file.read_bytes())["coop_emotes"]["win"] == n
    with pytest.raises(ValueError):
        owner.open_exclusive(str(file), os.O_RDWR)


@pytest.mark.parametrize("marker", [MARKER, "activation", None])
def test_prepare_first_cli_before_policy_and_fail_closed(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(run_live, "_ROOT", tmp_path)
    if marker:
        library = tmp_path / "model_library"
        library.mkdir()
        (library / marker).touch()
    order = []

    @run_live._single_instance
    def start():
        order.append("policy")
        return 0

    with patch("agent.model_store.ModelStore") as store:
        store.return_value.recover_before_start.side_effect = lambda: order.append("ready")
        assert start() == 0
        assert order == (["ready", "policy"] if marker else ["policy"])
        if marker:
            store.assert_called_once_with(tmp_path)
            store.side_effect = OSError("bad portable")
            assert start() == 5
            assert order.count("policy") == 1
        else:
            store.assert_not_called()
