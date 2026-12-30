"""A retained report is visible again when a solo workbench task restarts."""
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.actions import NativeMaaActions
from agent.solo_report import repeat_report
from test_packet_match_flow import SETTLEMENT_BOX, _FakeController, _make_controller


def frame(seed=9):
    # Static result tiles and text with enough features for a positive identity.
    g = np.random.default_rng(seed)
    return cv2.resize(g.integers(10, 255, (27, 48, 3), dtype=np.uint8),
                      (1280, 720), interpolation=cv2.INTER_NEAREST)


@pytest.mark.parametrize("case", ["same", "round0", "other_round", "other_result", "other_image",
                                   "blank", "missing", "stale", "future", "same_task", "played",
                                   "bad_json", "unknown", "no_job", "no_hold", "write_error"])
def test_only_recent_identifiable_kept_report_in_another_task(tmp_path, monkeypatch, case):
    screen = frame()
    marker = tmp_path / "last_solo_report.json"
    if case == "write_error":
        monkeypatch.setattr("agent.solo_report.atomic_write_json", Mock(side_effect=OSError("read only")))
    assert not repeat_report(tmp_path, screen, "模拟完成", "job-A", 15, retain=case!="no_hold", startup=False)
    if case == "missing": marker.unlink()
    if case == "bad_json": marker.write_bytes(b"bad data")
    if case in ("stale", "future", "unknown"):
        data=json.loads(marker.read_bytes())
        if case == "unknown": del data["turn"]
        else: data["at"] += -300 if case == "stale" else 20
        marker.write_text(json.dumps(data))
    if case == "other_image": screen=frame(21)
    if case == "blank": screen[:]=0
    # A small change in the lower-right animation is harmless.
    if case == "same": screen[685:700, 1200:1220]=220
    assert repeat_report(tmp_path, screen, "模拟中断" if case=="other_result" else "模拟完成",
                         {"same_task":"job-A","no_job":""}.get(case,"job-B"),
                         {"round0":0,"other_round":5}.get(case,15), retain=False,
                         startup=case!="played") == (case in ("same","round0"))


def session(root, token, repeat, title, rnd):
    core=_make_controller(root, [title])
    core.set_play_mode("solo")
    core.match_loop_id=token
    mc=core.read_manual_control()
    mc["match_loop"]={"id":token,"auto_next":repeat,"farm_badges":False}
    core._write_manual_control(mc)
    core._last_turn_round=rnd
    core.match_strategy_id="band_bonus"
    return core


@pytest.mark.parametrize("rnd", (0, 15))
@pytest.mark.parametrize("title", ("模拟完成", "模拟中断"))
def test_return_home_still_works_and_next_real_solo_game_counts_once(tmp_path, monkeypatch, rnd, title):
    monkeypatch.setattr(NativeMaaActions,"_sleep",lambda *a:None)
    dev=_FakeController(frame())
    first=session(tmp_path,"job-A",False,title,15)
    p={"step":"settlement"}
    assert first.execute_match_flow(None,dev,p,box=SETTLEMENT_BOX)["reason"]=="report_kept"
    assert first._match_results==[title] and dev.clicks==[]
    new=session(tmp_path,"job-B",True,title,rnd)
    assert new.execute_match_flow(None,dev,p,box=SETTLEMENT_BOX)["clicked"]
    assert len(dev.clicks)==1 and new._match_settled
    assert new._matches_finished==0 and new._match_results==[]
    assert new._next_opening_strategy is None
    assert not new.single_opening
    new._reset_match_flow_guards()
    new._last_turn_round=15
    assert new.execute_match_flow(None,dev,p,box=SETTLEMENT_BOX)["clicked"]
    assert new._matches_finished==1 and new._match_results==[title]


@pytest.mark.parametrize("mode", ["paused", "coop", "restarted_late"])
def test_do_not_change_controls_coop_or_later_settlements(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(NativeMaaActions,"_sleep",lambda *a:None)
    dev=_FakeController(frame())
    first=session(tmp_path,"job-A",False,"模拟中断",5)
    p={"step":"settlement"}
    first.execute_match_flow(None,dev,p,box=SETTLEMENT_BOX)
    new=session(tmp_path,"job-B",True,"模拟中断",5)
    if mode=="paused":
        mc=new.read_manual_control()
        mc['paused']=True
        new._write_manual_control(mc)
    elif mode=="coop": new.set_play_mode("coop")
    else: new._initial_report_until=0.
    new.execute_match_flow(None,dev,p,box=SETTLEMENT_BOX)
    if mode=="paused":
        assert not dev.clicks and not new._match_settled
        assert new._match_results==[]
    else:
        assert new._matches_finished==1 and new._match_results==["模拟中断"]


@pytest.mark.parametrize("turn", [0, 15])
@pytest.mark.parametrize("retained_button", [False, True])
def test_same_solo_result_with_return_button_entering_or_leaving(tmp_path, turn, retained_button):
    from agent.solo_report import _edges

    bright = frame(42) // 3
    bright[620:705, 982:1260] = frame(44)[620:705, 982:1260]
    plain = bright.copy()
    # The 1280x720 button appears after the rest of the report can be read.
    plain[620:705, 982:1260] = 0
    old, new = (bright, plain) if retained_button else (plain, bright)
    a, b = _edges(old), _edges(new)
    assert (a & b).bit_count() < .98 * max(a.bit_count(), b.bit_count())
    assert not repeat_report(tmp_path, old, "模拟完成", "first", 15, retain=True, startup=False)
    assert repeat_report(tmp_path, new, "模拟完成", "second", turn, retain=False, startup=True)


@pytest.mark.parametrize("area", ["roster", "result", "covenants", "left_footer"])
def test_same_return_button_cannot_override_different_results(tmp_path, area):
    a = frame(3)
    b = a.copy()
    region = {
        "roster": (slice(40, 220), slice(733, 1240)),
        "result": (slice(180, 380), slice(30, 380)),
        "covenants": (slice(445, 567), slice(740, 1250)),
        "left_footer": (slice(610, 720), slice(0, 644)),
    }[area]
    b[region] = frame(42)[region]
    assert not repeat_report(tmp_path, a, "模拟完成", "first", 15, retain=True, startup=False)
    assert not repeat_report(tmp_path, b, "模拟完成", "second", 0, retain=False, startup=True)


def test_report_edge_masks_do_not_accept_a_button_alone_or_oversized_cache():
    from agent.solo_report import _same_report, _RETURN_BUTTON

    assert _RETURN_BUTTON.bit_count() == 26 * 9 * 2
    assert not _same_report(_RETURN_BUTTON, _RETURN_BUTTON)
    body = ((1 << 400) - 1) << 2000
    assert _same_report(body, body | _RETURN_BUTTON)
    assert not _same_report(body, body | (1 << (2 * 54 * 96)))
    assert not _same_report(body, -1)
    assert not _same_report(body, 0)
    assert not _same_report(body, body ^ (511 << 2000))
