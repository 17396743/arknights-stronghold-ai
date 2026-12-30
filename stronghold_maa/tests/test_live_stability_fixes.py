"""Regression tests for MuMu IPC export detection, strict receipt combines, and recovery fixes."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import struct
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest
from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot

import run_live
from agent.alphaark_policy import ACT_FREEZE, AlphaArkBrain, Choice
from agent.geometry import PixelPoint
from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import PacketFastController, PacketMatchState
from agent.packet_receipts import PendingReceipt
from test_ethan_promotion_receipt import _unit
from test_packet_ocr_review import sync


def _build_synthetic_pe(exports: list[str], *, pe64: bool = True) -> bytes:
    """Build a minimal valid PE32/PE32+ image containing only an export directory."""
    buf = bytearray(0x600)
    buf[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    num_sec = 1
    opt_sz = 0xF0 if pe64 else 0xE0
    struct.pack_into("<H", buf, pe_off + 6, num_sec)
    struct.pack_into("<H", buf, pe_off + 20, opt_sz)
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B if pe64 else 0x10B)
    exp_dir_off = pe_off + (136 if pe64 else 120)
    exp_rva = 0x1000
    struct.pack_into("<II", buf, exp_dir_off, exp_rva, 0x200)
    sec_off = opt_off + opt_sz
    # virtual_size=0x400, virtual_address=0x1000, raw_size=0x400, raw_offset=0x200
    struct.pack_into("<IIII", buf, sec_off + 8, 0x400, 0x1000, 0x400, 0x200)
    raw_base = 0x200
    names_table_off = raw_base + 0x40
    names_rva = exp_rva + 0x40
    struct.pack_into("<I", buf, raw_base + 24, len(exports))
    struct.pack_into("<I", buf, raw_base + 32, names_rva)
    str_off = names_table_off + 4 * len(exports) + 8
    for idx, name in enumerate(exports):
        struct.pack_into("<I", buf, names_table_off + 4 * idx, exp_rva + (str_off - raw_base))
        enc = name.encode("ascii") + b"\x00"
        buf[str_off : str_off + len(enc)] = enc
        str_off += len(enc)
    return bytes(buf)


@pytest.mark.parametrize("pe64", [True, False])
def test_mumu_pe_export_detection_enables_paired_extras(tmp_path: Path, pe64: bool) -> None:
    dll = tmp_path / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(_build_synthetic_pe(sorted(run_live._MUMU_REQUIRED_IPC_EXPORTS), pe64=pe64))
    target = Obj(
        name="MuMu12",
        adb_path="",
        input_methods=Input.Default,
        screencap_methods=Shot.EmulatorExtras,
        config={"extras": {"mumu": {"enable": True, "path": str(tmp_path)}}},
    )
    assert run_live._resolve_adb_input_methods(target) == Input.EmulatorExtras


def test_mumu_pe_export_detection_rejects_incomplete_corrupt_or_unpaired_shot(tmp_path: Path) -> None:
    dll = tmp_path / "shell" / "sdk" / "external_renderer_ipc.dll"
    dll.parent.mkdir(parents=True)
    target = Obj(
        name="MuMu12",
        adb_path="",
        input_methods=Input.Default,
        screencap_methods=Shot.EmulatorExtras,
        config={"extras": {"mumu": {"enable": True, "path": str(tmp_path)}}},
    )
    for missing in ("nemu_input_event_touch_up", "nemu_input_event_touch_move"):
        incomplete = sorted(run_live._MUMU_REQUIRED_IPC_EXPORTS - {missing})
        dll.write_bytes(_build_synthetic_pe(incomplete))
        assert run_live._resolve_adb_input_methods(target) == Input.AdbShell
    dll.write_bytes(b"NOT_A_PE")
    assert run_live._resolve_adb_input_methods(target) == Input.AdbShell
    dll.write_bytes(_build_synthetic_pe(sorted(run_live._MUMU_REQUIRED_IPC_EXPORTS)))
    target.screencap_methods = 0
    assert run_live._resolve_adb_input_methods(target) == Input.AdbShell


def _ethan_unit_combine_events(*, recruit_name="凯瑟琳", board_eq="维式重锤", gift_name="终极维式重锤",
                               gift_elite=True, mode="mode_multi_abyss"):
    common = dict(
        mode_id=mode, my_seat=4, seat=4, source_msg=306, round_num=11, level=4,
        inventory_observed=True, roster_known=True, is_rest_phase=True, frozen=False,
        is_decision_phase=False, is_battle=False, is_ready=False, in_promo_pick=False,
        shop_cards=[dict(slot=3, name="拜松", price=2, kind="operator")],
    )
    board_before = [dict(col=1, row=2, entity_id=300, name="云迹", elite=False,
                         equips=[board_eq], equip_items=[{"name": board_eq, "elite": False}])]
    bench_before = [_unit(2, "阿米娅", 301), _unit(5, "伊桑", 302)]
    bag_before = [dict(slot=1, entity_id=401, name="盟约之币", elite=False)]
    before = sync(100, **common, money=3, units=board_before, bench=bench_before, equip_bag=bag_before)

    board_after = [dict(col=1, row=2, entity_id=300, name="云迹", elite=False,
                        equips=[], equip_items=[])]
    bench_after = [_unit(2, "阿米娅", 301), _unit(5, recruit_name, 303)]
    bag_after = [dict(slot=1, entity_id=401, name="盟约之币", elite=False),
                 dict(slot=2, entity_id=402, name=gift_name, elite=gift_elite)]
    after = sync(101, **deepcopy(common), money=4, units=board_after, bench=bench_after, equip_bag=bag_after)
    return before, after


@pytest.mark.parametrize("recruit_name,board_eq,gift_name,ok", [
    ("凯瑟琳", "维式重锤", "终极维式重锤", True),
    ("凯瑟琳", "灼燃维式重锤", "灼燃维式重锤", True),
    ("耶拉", "谢拉格不融冰", "谢拉格不融冰", True),
    ("凯瑟琳", "精准狙击镜", "终极维式重锤", False),
    ("耶拉", "维式重锤", "谢拉格不融冰", False),
    ("凯瑟琳", "维式重锤", "灵巧涡轮手套", False),
])
def test_ethan_gift_combining_with_board_unit_equip(recruit_name, board_eq, gift_name, ok):
    before, after = _ethan_unit_combine_events(
        recruit_name=recruit_name, board_eq=board_eq, gift_name=gift_name,
    )
    st = PacketMatchState()
    st.apply_event(before)
    receipt = PendingReceipt(st, "sell", slot=5)
    st.apply_event(after)
    assert receipt.matches(after, st) is ok


@pytest.mark.parametrize("fault", [
    "two_units_changed", "gift_not_elite", "reused_gift_id", "reused_unit_id",
    "missing_gift_id", "wrong_money", "other_bench_changed", "board_id_changed",
])
def test_ethan_unit_equip_combine_rejects_ambiguous_updates(fault):
    before, after = _ethan_unit_combine_events()
    p0, p = before.payload, after.payload
    if fault == "two_units_changed":
        p0["bench"][0]["equips"] = ["维式重锤"]
        p0["bench"][0]["equip_items"] = [{"name": "维式重锤", "elite": False}]
    elif fault == "gift_not_elite":
        p["equip_bag"][1]["elite"] = False
    elif fault == "reused_gift_id":
        p["equip_bag"][1]["entity_id"] = 401
    elif fault == "reused_unit_id":
        p["bench"][1]["entity_id"] = 300
    elif fault == "missing_gift_id":
        del p["equip_bag"][1]["entity_id"]
    elif fault == "wrong_money":
        p["money"] = 3
    elif fault == "other_bench_changed":
        p["bench"][0]["entity_id"] = 999
    elif fault == "board_id_changed":
        p["units"][0]["entity_id"] = 999
    st = PacketMatchState()
    st.apply_event(before)
    receipt = PendingReceipt(st, "sell", slot=5)
    st.apply_event(after)
    assert not receipt.matches(after, st)


def _comm_promo_events():
    base = dict(
        mode_id="mode_multi_abyss", my_seat=4, seat=4, source_msg=306, round_num=14, level=5,
        inventory_observed=True, roster_known=True, is_rest_phase=True, frozen=False,
        is_decision_phase=False, is_battle=False, is_ready=False, is_question_round=False,
    )
    before = sync(
        200, **base, money=2, in_promo_pick=False,
        units=[dict(col=2, row=2, entity_id=10, name="艾雅法拉", elite=False,
                    equips=["灼燃维式重锤"], equip_items=[{"name": "灼燃维式重锤", "elite": False}])],
        bench=[_unit(1, "艾雅法拉", 11), _unit(2, "拜松", 12)],
        shop_cards=[dict(slot=3, name="慕斯", price=2, kind="operator")],
        equip_bag=[dict(slot=1, entity_id=50, name="简易通讯机", elite=False),
                   dict(slot=2, entity_id=51, name="盟约之币", elite=False)],
    )
    after = sync(
        201, **deepcopy(base), money=2, in_promo_pick=True,
        units=[dict(col=2, row=2, entity_id=13, name="艾雅法拉", elite=True, equips=[], equip_items=[])],
        bench=[_unit(2, "拜松", 12)],
        shop_cards=[dict(slot=i, name=nm, price=0, kind="operator", bought=False, uncertain=False)
                    for i, nm in enumerate(("棘刺", "铃兰", "阿米娅"), 3)],
        equip_bag=[dict(slot=1, entity_id=52, name="灼燃维式重锤", elite=False),
                   dict(slot=2, entity_id=51, name="盟约之币", elite=False)],
    )
    return before, after


@pytest.mark.parametrize("fault", [
    "none", "wrong_money", "wrong_round", "solo", "comm_not_consumed",
    "two_ops_changed", "bad_offer", "reused_eq_id", "other_bag_changed",
    "wrong_return", "duplicate_item", "extra_item", "same_name_swap", "unknown_source",
    "collision", "invalid_target", "changed_elite_id",
])
def test_communicator_promotion_receipt(fault):
    before, after = _comm_promo_events()
    p = after.payload
    if fault == "wrong_money":
        p["money"] = 3
    elif fault == "wrong_round":
        p["round_num"] = 15
    elif fault == "solo":
        before.payload["mode_id"] = p["mode_id"] = "mode_single_20"
    elif fault == "comm_not_consumed":
        p["equip_bag"][0]["name"] = "简易通讯机"
    elif fault == "two_ops_changed":
        p["bench"][0]["elite"] = True
    elif fault == "bad_offer":
        p["shop_cards"][0]["price"] = 1
    elif fault == "reused_eq_id":
        p["equip_bag"][0]["entity_id"] = 50
    elif fault == "other_bag_changed":
        p["equip_bag"][1]["name"] = "盾牌"
    elif fault == "wrong_return":
        p["equip_bag"][0]["name"] = "盾牌"
    elif fault == "duplicate_item":
        p["units"][0].update(equips=["灼燃维式重锤"], equip_items=[dict(name="灼燃维式重锤", elite=False)])
    elif fault == "extra_item":
        p["equip_bag"].append(dict(slot=3, entity_id=53, name="盾牌", elite=False))
    elif fault == "same_name_swap":
        p["bench"][0]["entity_id"] = 25
    elif fault == "unknown_source":
        before.payload["equip_bag"][0].pop("entity_id")
    elif fault == "collision":
        p["equip_bag"][0]["entity_id"] = 10
    elif fault == "changed_elite_id":
        p["units"][0]["entity_id"] = 50
    st = PacketMatchState()
    st.apply_event(before)
    dest = (4, 4) if fault == "invalid_target" else (2, 2)
    receipt = PendingReceipt(st, "equip", slot=1, recipient=dest)
    st.apply_event(after)
    assert receipt.matches(after, st) is (fault == "none")


@pytest.mark.parametrize("bond", [None, "其他", "术师"])
def test_communicator_promoting_another_pair_needs_matching_first_bond(bond):
    before, after = _comm_promo_events()
    brain = Obj(env=Obj(catalog=Obj(operators={
        "拜松": Obj(tier=2, all_covenants=("术师", "其他")),
        "艾雅法拉": Obj(tier=3, all_covenants=(bond,)),
    }))) if bond else None
    st = PacketMatchState()
    st.apply_event(before)
    receipt = PendingReceipt.for_equip(st, 1, 2, brain)
    st.apply_event(after)
    assert receipt.matches(after, st) is (bond == "术师")


def test_solo_boss_equip_waits_but_solo_boss_refresh_does_not(monkeypatch):
    source = Obj(poll_events=lambda timeout=0.0: [], is_eof=lambda: False,
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    actor = Obj(ctrl=Mock(), w=1280, h=720, k=1.0, dry_run=False)
    pf = PacketFastController(source, owner=Obj(geo=Mock()), actor=actor)
    pf.state.mode_id = "mode_single_20"
    pf.state.round_num = 14
    pf.state.is_rest_phase = True
    pf.state.shop_expanded = False
    pf._requires_live_camera = lambda: True
    pf._ensure_live_shop_open_if_needed = Mock(return_value=object())
    pf._ensure_live_shop_closed_if_needed = Mock(return_value=True)
    pf._dismiss_live_detail_if_open = Mock()
    pf._wait_boss_refresh_visual_settle = Mock(return_value=True)
    now = [100.0]
    monkeypatch.setattr("agent.packet_fast.time.monotonic", lambda: now[0])
    pf._record_boss_animation(PendingReceipt(pf.state, "equip"))
    assert pf._boss_animation is not None
    stop = Obj(is_set=lambda: False, wait=Mock(return_value=False))
    st = pf.state.to_live_screen_state()
    assert pf._prepare_live_action_view(st, shop=False, stop_event=stop)
    stop.wait.assert_called_once_with(pytest.approx(0.55))

    stop.wait.reset_mock()
    pf._record_boss_animation(PendingReceipt(pf.state, "refresh"))
    assert pf._boss_animation is None
    assert pf._prepare_live_action_view(st, shop=True, stop_event=stop)
    stop.wait.assert_not_called()


def test_dismiss_non_modal_equip_detail_respects_modal_and_pause(monkeypatch):
    source = Obj(poll_events=lambda timeout=0.0: [], is_eof=lambda: False,
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    control = dict(force_continue=True, paused=False, pending_commands=[],
                   auto_equip=True, click_inspect_uncertain=True)
    owner = Mock()
    owner.read_manual_control.return_value = control
    vis = owner.vision
    vis.same_frame_ocr.side_effect = lambda *a: nullcontext()
    vis.read_equip_replace_cancel.return_value = None
    vis.has_facing_prompt.return_value = False
    vis.read_state.return_value = Obj(round_num=14, is_rest_phase=True, is_battle=False,
                                      is_ready=False, in_promo_pick=False)
    actor = Mock(w=1280, h=720, k=1.0, dry_run=False)
    pf = PacketFastController(source, owner=owner, actor=actor)
    pf._receipt_context = object()
    pf.state.apply_event(sync(1, source_msg=306, my_seat=1, seat=1, round_num=14,
                              mode_id="mode_single_20", is_rest_phase=True, roster_known=True,
                              equip_bag=[dict(slot=1, name="维式重锤", elite=False)]))
    receipt = PendingReceipt(pf.state, "equip", slot=1, recipient=(1, 1))
    monkeypatch.setattr("agent.packet_fast.time.sleep", lambda _s: None)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)

    assert pf._dismiss_non_modal_equip_detail(img, receipt, still_current=lambda: True, on_status=None)
    actor.dismiss_detail_safe.assert_called_once()

    actor.dismiss_detail_safe.reset_mock()
    vis.read_equip_replace_cancel.return_value = PixelPoint(100, 100)
    assert not pf._dismiss_non_modal_equip_detail(img, receipt, still_current=lambda: True, on_status=None)
    actor.dismiss_detail_safe.assert_not_called()

    vis.read_equip_replace_cancel.return_value = None
    control["paused"] = True
    assert not pf._dismiss_non_modal_equip_detail(img, receipt, still_current=lambda: True, on_status=None)
    actor.dismiss_detail_safe.assert_not_called()


def test_alphaark_layout_seen_not_recorded_on_failed_reposition():
    source = Obj(poll_events=lambda timeout=0.0: [], is_eof=lambda: False,
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    owner = Mock()
    owner.read_manual_control.return_value = dict(paused=False, pending_commands=[])
    actor = Mock(w=1280, h=720, k=1.0, dry_run=False)
    seat = Obj(
        state=dict(round=10, tiles=[(1, 1, "melee"), (2, 1, "melee")]),
        pieces={1: dict(name="拜松", cell=(1, 1), dir="right", items=[])},
        layout_control=Obj(turn_started=None, stopped=None),
    )
    brain = Obj(
        is_alphaark=True,
        observe=Mock(return_value=seat),
        layout=Mock(return_value={"plan": [{"uid": 1, "cell": [2, 1], "dir": "right"}], "source": "test"}),
    )
    pf = PacketFastController(source, owner=owner, brain=brain, actor=actor)
    pf.state.apply_event(sync(1, source_msg=306, my_seat=1, seat=1, round_num=10,
                              mode_id="mode_single_20", is_rest_phase=True, roster_known=True,
                              map_id="m01", units=[dict(col=1, row=1, name="拜松", facing="right")]))
    pf._prepare_live_action_view = Mock(return_value=True)
    pf._execute_packet_board_reposition_gesture = Mock()
    pf._wait_ack_with_retry = Mock(return_value=(False, False))
    pf._operator_tile_allowed_safe = Mock(return_value=True)
    _, ok, paused = pf._reposition_alphaark_board_packet_fast(
        pf.state.to_live_screen_state(), [], dry_run=False, ack_retries=0,
        pause_on_timeout=False, stop_event=None, on_status=None,
    )
    assert ok is False and paused is False
    assert not pf._alphaark_layout_seen


def test_try_recover_missing_map_from_owner_and_vision():
    dec = Obj(map_id="")
    source = Obj(_decoder=dec, poll_events=lambda timeout=0.0: [], is_eof=lambda: False,
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    owner = Obj(match_map_id="m10")
    pf = PacketFastController(source, owner=owner, actor=Mock(dry_run=False))
    pf.state.map_id = ""
    assert pf._try_recover_missing_map() == "m10"
    assert pf.state.map_id == "m10" and dec.map_id == "m10"

    # When owner has no map_id, falls back to _observe_board_map
    dec2 = Obj(map_id="")
    owner2 = Obj(match_map_id="", vision=Obj(is_shop_expanded=lambda *a: True))
    owner2._observe_board_map = lambda frame, shop_exp, brain: setattr(owner2, "match_map_id", "m07") or True
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    job = Mock()
    job.wait.return_value = job
    job.get.return_value = img
    ctrl = Mock()
    ctrl.post_screencap.return_value = job
    pf2 = PacketFastController(Obj(_decoder=dec2), owner=owner2, actor=Obj(ctrl=ctrl, dry_run=False))
    pf2._receipt_context = object()
    pf2.state.map_id = ""
    assert pf2._try_recover_missing_map() == "m07"
    assert pf2.state.map_id == "m07" and dec2.map_id == "m07"
    owner2.match_map_id = "m10"
    assert pf2._try_recover_missing_map() is None
    pf2.state.map_id = ""
    assert pf2._try_recover_missing_map() is None
    assert not pf2.state.map_id and dec2.map_id == "m07"
    owner2.match_map_id = dec2.map_id = ""

    def late_vote(*args):
        owner2.match_map_id = "m07"
        pf2.state.match_epoch += 1
        return True

    owner2._observe_board_map = late_vote
    assert pf2._try_recover_missing_map() is None
    assert not pf2.state.map_id and not dec2.map_id


def test_alphaark_policy_blocks_freeze_on_r15_only():
    brain = object.__new__(AlphaArkBrain)
    brain.upgrade_blocked_round = None
    seat = Obj(state=dict(round=15, promo=False, money=10, level=5, upgrade=6, free=0, board=[], bench=[], bag=[]))
    st = Obj(frozen=False, refresh_cost=1, upgrade_cost=6)
    res_r15 = brain._candidate({"kind": "freeze"}, seat, st, set(), set(), True)
    assert isinstance(res_r15, str) and "R15" in res_r15

    seat.state["round"] = 14
    res_r14 = brain._candidate({"kind": "freeze"}, seat, st, set(), set(), True)
    assert isinstance(res_r14, Choice) and res_r14.kind == "freeze"


def test_coop_force_continue_backoff_and_log_throttle(monkeypatch):
    import agent.main as main_mod
    from agent.coop_support import PLAY_MODE_COOP

    ctrl = object.__new__(main_mod.StrongholdAgentController)
    ctrl._finish_only_round = 12
    ctrl._can_force_recover = lambda cfg: True
    ctrl._resolve_play_mode = lambda cfg: PLAY_MODE_COOP
    ctrl._clear_screen_overlays_for_force_continue = lambda *a, **kw: False
    ctrl._check_recovery_input = lambda *a, **kw: None
    ctrl.geo = Mock()
    ctrl._coop_fc_state = None
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    job = Mock()
    job.wait.return_value = job
    job.get.return_value = img
    device = Mock()
    device.post_screencap.return_value = job

    sleeps: list[int] = []
    logs: list[str] = []
    monkeypatch.setattr(main_mod, "_safe_print", logs.append)
    monkeypatch.setattr(main_mod.NativeMaaActions, "_sleep", lambda self, ms: sleeps.append(ms))
    monkeypatch.setattr(main_mod.time, "monotonic", lambda: 100.0)

    for _ in range(6):
        res = ctrl._force_submit_ready_continue(None, device, {}, reason="ack_timeout", expected_round=12)
        assert res["ready_clicked"] is False

    assert sleeps == [1200, 1800, 2400, 3000, 3500, 3500]
    assert len(logs) == 3
    assert "第 1 次" in logs[0] and "第 2 次" in logs[1] and "第 5 次" in logs[2]


def test_solo_decision_second_click_refreshes_tap_point_from_all_matches():
    from agent.packet_capture import PacketEvent

    clicks: list[tuple[int, int]] = []
    source = Obj(poll_events=lambda timeout=0.0: [], is_eof=lambda: False,
                 status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    img = np.full((720, 1280, 3), 64, dtype=np.uint8)
    job = Mock(succeeded=True)
    job.wait.return_value = job
    job.get.return_value = img
    ctrl = Mock()
    ctrl.post_screencap.return_value = job
    ctrl.post_click.side_effect = lambda x, y: (clicks.append((int(x), int(y))) or job)
    owner = Mock()
    owner.read_manual_control.return_value = dict(paused=False, pending_commands=[], force_continue=True)
    owner._check_auto_input = Mock()
    owner._resolve_play_mode.return_value = "solo"
    owner._active_brain = None
    owner._get_brain.return_value = None
    owner.match_strategy_id = ""
    owner.match_banned_core = set()
    owner.match_banned_add = set()
    vis = owner.vision
    loc_calls = {"n": 0}

    def locate(ctx, frame, cards, coop_mode=False):
        loc_calls["n"] += 1
        if loc_calls["n"] == 1:
            return {"matched": None, "all_matches": [], "confirm_point": None, "ocr_box_count": 3}
        return {"matched": None, "all_matches": [{"opt_idx": 0, "tap_point": (555, 333), "match_mode": "exact"}],
                "confirm_point": None, "ocr_box_count": 3}

    vis.locate_decision_card_by_meta.side_effect = locate
    pf = PacketFastController(source, owner=owner, actor=None, poll_interval_sec=0.01)
    pf._receipt_context = object()
    pf.state.apply_event(PacketEvent(
        seq=1, ts=1.0, kind="round_sync",
        payload=dict(source_msg=306, my_seat=1, seat=1, round_num=3, level=3, money=5, mode_id="mode_single_normal",
                     is_rest_phase=False, is_decision_phase=True, roster_known=True,
                     decision_event_id="ev_solo_test",
                     decision_options=["enemyeffect_1", "enemyeffect_2", "enemyeffect_3_2"],
                     decision_picked={}, decision_order=[1], decision_turn_seq=0,
                     decision_current_seat=1),
    ))
    pf.execute_reward_decision_packet_fast(
        None, ctrl,
        {"dry_run": False, "decision_click_wait_sec": 0.0, "decision_ack_timeout_sec": 0.06},
    )
    # First click uses solo geometry fallback; second click refreshes to exact match (555, 333).
    assert len(clicks) >= 2
    assert clicks[0] != (555, 333)
    assert clicks[1] == (555, 333)
