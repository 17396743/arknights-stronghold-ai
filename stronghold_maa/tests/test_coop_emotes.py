"""Offline only. All gestures go to a recording stub and synthetic HUDs."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import run_live
from agent.coop_emotes import BattlePanel, Emote, emote_settings
from agent.coop_support import is_coop_spectator_view
from test_alphaark_web import _prepare_temp_root
from test_packet_match_flow import _FakeController, _make_controller
from web_ui import StrongholdWebController

SLOTS = {"opening": 1, "win": 5, "loss": 6}


@pytest.fixture
def controls(tmp_path):
    root = _prepare_temp_root(str(tmp_path), with_onnx=False)
    web = StrongholdWebController(root_dir=root)
    core = _make_controller(root, [""])
    core._play_mode = "coop"
    core._last_live_state = SimpleNamespace(round_num=1)
    return web, core


def enable(web, core, slots=SLOTS):
    assert web.update_manual_control({"coop_emotes": slots})[0]
    assert core.read_manual_control()["coop_emotes"] == slots


def test_disabled_by_default_and_survives_hot_controls(controls):
    web, core = controls
    web.control_file.write_text('{"auto_equip": false}', encoding="utf8")
    assert core.read_manual_control()["coop_emotes"] == web.get_manual_control()["coop_emotes"] == emote_settings()
    assert not any(emote_settings().values())
    enable(web, core)
    web.update_manual_control({"paused": True})
    web.enqueue_manual_command({"cmd": "sync_board"})
    assert core.pop_manual_commands()
    mc = web.get_manual_control()
    assert mc["paused"] and not mc["auto_equip"] and mc["coop_emotes"] == SLOTS
    core.reset_match_state()
    assert core.read_manual_control()["coop_emotes"] == SLOTS


@pytest.mark.parametrize("bad", [None, "2", [], {}, {"win": 3}, {**SLOTS, "extra": 0},
                                  *({**SLOTS, "win": x} for x in (True, -1, 7, "3", 2.5))])
def test_reject_entire_invalid_patch_and_fail_closed_on_disk(controls, bad):
    web, core = controls
    enable(web, core)
    assert not web.update_manual_control({"coop_emotes": bad, "paused": True})[0]
    assert core.read_manual_control()["coop_emotes"] == SLOTS and not web.get_manual_control()["paused"]
    web.control_file.write_text(json.dumps({"coop_emotes": bad}), encoding="utf8")
    assert web.get_manual_control()["coop_emotes"] == core.read_manual_control()["coop_emotes"] == emote_settings()


def frame(event="win", *, panel=False):
    """Simple lines for the personal-defence counter, button and six empty frames."""
    a = np.zeros((540, 960, 3), np.uint8)
    gold = (31, 177, 222)
    a[34:37, 424:537] = gold
    a[14:31, 443:453] = gold
    a[17:32, 582:590] = (116, 160, 5)
    a[487:502, 27:34] = a[497:501, 41:47] = 245
    a[490:493, 40:48] = a[492:505, 61:65] = a[495:508, 92:99] = 245
    for x, color in [(479, gold), (498, (210, 210, 210))]:
        a[17:28, x:x+10] = color
        a[19:26, x+2:x+8] = 0
        if x == 498 or event != "opening":
            a[21:24, x:x+10] = color
        if x == 479 and event == "active":
            a[17:28, x:x+4] = 0
    for i in range(11):
        x = 495 - i // 2
        a[17+i, x:x+2] = 210
    if event == "loss":
        a[34:40, 476:484] = (27, 67, 226)
    if panel:
        for y in (365, 432):
            for x in (57, 125, 193):
                cv2.rectangle(a, (x-27, y-27), (x+27, y+27), (229, 225, 220), 2)
        a[468:471, 122:129] = 220
    return a


@pytest.mark.parametrize("resolution", [(960, 540), (1280, 720), (1920, 1080)])
@pytest.mark.parametrize("two_digits", [False, True])
def test_incomplete_fraction_cannot_consume_the_result(controls, resolution, two_digits):
    web, core = controls
    enable(web, core)
    original = frame()
    if two_digits:
        original[17:28, 475:477] = (31, 177, 222)
        original[17:28, 498:512] = np.roll(original[17:28, 498:512], 4, axis=1)
        original[17:28, 498:500] = 210
    complete = cv2.resize(original, resolution)
    assert BattlePanel.read(complete, core.vision).event() == "win"
    # Remove just one stroke. 6/8, 16/18 and 9/8 must not look like 8/8.
    for x, y in [(487, 19), (479, 24)]:
        incomplete = original.copy()
        incomplete[y:y+2, x:x+2] = 0
        device = Recorder(cv2.resize(incomplete, resolution), complete)
        assert core.check_coop_emote(device.image) is None
        assert not core.execute_coop_emote(context(device))
        assert not device.clicks
    original[34:40, 476:484] = (27, 67, 226)
    assert core.check_coop_emote(cv2.resize(original, resolution)) == Emote(1, "loss", 6)


def test_teammate_green_eye_needs_both_label_and_background(controls):
    web, core = controls
    enable(web, core)
    a = frame()
    a[447:477, 361:599] = (137, 162, 32)
    a[456:467, 377:393] = (193, 254, 0)
    assert not is_coop_spectator_view(a)
    a[457:467, 458:522:2] = 250
    assert is_coop_spectator_view(a) and core.check_coop_emote(a) is None


@pytest.mark.parametrize("event", ["opening", "active", "win", "loss"])
def test_read_personal_counter_and_only_verified_panel(controls, event):
    _, core = controls
    for opened in (True, False):
        a = frame(event, panel=opened)
        p = BattlePanel.read(a, core.vision)
        assert p and p.event() == (None if event == "active" else event)
        assert p.is_open() == opened
        a[400:461, 165:224] = 0
        assert not BattlePanel.read(a, core.vision).is_open()
        a[481:520] = 0
        assert BattlePanel.read(a, core.vision) is None


def test_closure_90_requires_personal_hud_and_six_dark_panel_icons(controls):
    _, core = controls
    image = np.zeros((540, 960, 3), np.uint8)
    image[342:522, :216] = cv2.resize(frame()[320:520, :240], (216, 180))
    image[14:30, 446:457] = (31, 177, 222)
    assert BattlePanel.read(image, core.vision) is None
    image[15:30, 375:396] = image[15:30, 574:586] = (200, 180, 20)
    image[475:478, 108:120] = 220
    for y in (383, 443):
        for x in (51, 112, 174):
            cv2.circle(image, (x, y), 17, (230, 230, 230), 3)
    panel = BattlePanel.read(image, core.vision)
    assert panel and panel.is_open()
    assert (panel.point(1).x, panel.point(1).y) == (51, 382)
    image[420:465, 150:198] = 0
    assert not BattlePanel.read(image, core.vision).is_open()


def test_reward_and_joint_defence_not_personal_battles(controls):
    web, core = controls
    enable(web, core)
    a = frame()
    a[12:33, 439:455] = (32, 97, 230)
    assert core.check_coop_emote(a) is None
    a[:70] = 0
    assert core.check_coop_emote(a) is None


def test_opening_and_result_have_independent_dedup_and_reset(controls):
    web, core = controls
    enable(web, core)
    assert core.check_coop_emote(frame("opening")) == Emote(1, "opening", 1)
    assert core.check_coop_emote(frame("opening")) is None
    assert core.check_coop_emote(frame("active")) is None
    assert core.check_coop_emote(frame()) == Emote(1, "win", 5)
    assert core.check_coop_emote(frame()) is None and core.check_coop_emote(frame("loss")) is None
    core._last_live_state.round_num = 2
    assert core.check_coop_emote(frame("opening")) is None
    assert core.check_coop_emote(frame("loss")) == Emote(2, "loss", 6)
    core.reset_match_state()
    core._last_live_state = SimpleNamespace(round_num=1)
    assert core.check_coop_emote(frame("opening")) == Emote(1, "opening", 1)


def test_join_mid_match_does_not_greet_or_touch_manual_panel(controls):
    web, core = controls
    enable(web, core)
    core._last_live_state.round_num = 6
    assert core.check_coop_emote(frame("opening")) is None
    assert core.check_coop_emote(frame(panel=True)) is None
    assert core.check_coop_emote(frame()) is None


def test_no_visual_work_when_disabled_and_no_override_for_solo(controls, monkeypatch):
    web, core = controls
    read = Mock(side_effect=AssertionError("unexpected HUD work"))
    monkeypatch.setattr(BattlePanel, "read", read)
    core.read_manual_control()
    assert core.check_coop_emote(frame()) is None
    enable(web, core)
    core._play_mode = "solo"
    assert core.check_coop_emote(frame()) is None
    assert "Stronghold_CoopEmote" not in run_live._build_auto_override(True, {}, play_mode="solo")
    assert run_live._build_auto_override(False, {}, play_mode="coop")["Stronghold_CoopEmote"]["enabled"]
    assert not read.called


class Recorder(_FakeController):
    def __init__(self, before, after, during=None):
        super().__init__(before)
        self.after = after
        self.during = during

    def post_click(self, x, y):
        result = super().post_click(x, y)
        if len(self.clicks) == 1:
            self.image = self.after
            if self.during:
                self.during()
        return result


def context(device):
    return SimpleNamespace(tasker=SimpleNamespace(controller=device, stopping=False))


@pytest.mark.parametrize("slot", range(1, 7))
def test_gestures_follow_current_page_and_viewport(controls, slot):
    web, core = controls
    enable(web, core, {**SLOTS, "loss": slot})
    before, after = [cv2.resize(frame("loss", panel=p), (1280, 720)) for p in (False, True)]
    device = Recorder(before, after)
    assert core.check_coop_emote(before) == Emote(1, "loss", slot)
    assert core.execute_coop_emote(context(device))
    assert not core.execute_coop_emote(context(device))
    row, col = divmod(slot - 1, 3)
    assert device.clicks == [(77, 667), ([76, 167, 257][col], [487, 576][row])]


@pytest.mark.parametrize("case", ["pause", "disable", "command", "corrupt", "spectator", "switch",
                                  "round", "stop", "no_panel", "changed_view", "missing", "stale_loop"])
def test_no_slot_click_after_interruption(controls, case):
    web, core = controls
    enable(web, core)
    before, after = frame(), frame(panel=True)

    def during():
        if case == "pause":
            web.update_manual_control({"paused": True})
        elif case == "disable":
            web.update_manual_control({"coop_emotes": emote_settings()})
        elif case == "command":
            web.enqueue_manual_command({"cmd": "click_ready"})
        elif case == "corrupt":
            web.control_file.write_text("{", encoding="utf8")
        elif case == "spectator":
            core._packet_bridge = SimpleNamespace(is_spectating=True)
        elif case == "switch":
            device.image = frame("loss", panel=True)
        elif case == "round":
            core._last_live_state.round_num = 2
        elif case == "stop":
            ctx.tasker.stopping = True
        elif case == "no_panel":
            device.image = before
        elif case == "changed_view":
            device.image = cv2.resize(after, (1280, 720))
        elif case == "missing":
            device.image = None
        elif case == "stale_loop":
            core.match_loop_id = "other"

    device = Recorder(before, after, during)
    ctx = context(device)
    assert core.check_coop_emote(before)
    assert not core.execute_coop_emote(ctx)
    assert device.clicks == [(58, 500)]
    assert core.check_coop_emote(before) is None


def test_packet_and_visual_paths_use_the_same_guarded_action(controls, monkeypatch):
    web, core = controls
    enable(web, core)
    core._last_live_state = None
    core._packet_bridge = SimpleNamespace(
        is_decision_active=lambda: False, is_spectating=False, is_in_battle=lambda: True,
        pf=SimpleNamespace(state=SimpleNamespace(round_num=3)))
    registry = Mock()
    actions, checks = {}, {}
    registry.custom_action.side_effect = lambda name: lambda cls: actions.setdefault(name, cls)
    registry.custom_recognition.side_effect = lambda name: lambda cls: checks.setdefault(name, cls)
    monkeypatch.setattr("maa.resource.Resource", lambda: registry)
    run_live._register_local_resource(core)
    device = Recorder(frame(), frame(panel=True))
    ctx = context(device)
    assert checks["Stronghold_CheckCoopEmote"]().analyze(ctx, SimpleNamespace(image=device.image))
    actions["Stronghold_SendCoopEmote"]().run(ctx, None)
    assert device.clicks == [(58, 500), (125, 432)]


def test_stale_packet_round_defers_to_ocr_and_waits_for_a_new_battle(controls):
    web, core = controls
    enable(web, core)
    core._packet_bridge = SimpleNamespace(
        is_decision_active=lambda: False, is_spectating=False, is_in_battle=lambda: False,
        pf=SimpleNamespace(state=SimpleNamespace(round_num=1)))
    core._last_live_state.round_num = 4
    assert core.check_coop_emote(frame("opening")) is None
    assert core.check_coop_emote(frame("win")) == Emote(4, "win", 5)
    core._last_live_state.round_num = 5
    assert core.check_coop_emote(frame("win")) is None
    assert core.check_coop_emote(frame("active")) is None
    assert core.check_coop_emote(frame("loss")) == Emote(5, "loss", 6)
