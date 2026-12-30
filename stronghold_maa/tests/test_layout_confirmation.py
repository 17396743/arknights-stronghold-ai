"""An acknowledged reposition is only valid for the current roster."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from agent.alphaark_sim_rerank import format_layout_rerank_note
from agent.packet_capture import PacketIngestStatus
from agent.packet_fast import PacketFastController
from agent.packet_receipts import PendingReceipt
from agent.packet_wait import ReceiptWait
from test_recruit_refill import event


def board(seq, *, mode="mode_multi_abyss", ack=False, old=False, **diff):
    units = [dict(name="拜松", col=1 if old else 2, row=1, facing="right" if old else "left",
                  entity_id=23, elite=False, equip_items=[]),
             dict(name="霜叶", col=4, row=1, facing="left", entity_id=24, elite=False, equip_items=[])]
    units[0].update(diff)
    p = dict(source_msg=328 if ack else 306, round_num=10, seat=2, my_seat=2, mode_id=mode,
             units=units, roster_known=True, is_rest_phase=True, bench=[], money=5, level=3,
             frozen=False, equip_bag=[], shop_cards=[], incremental=False, map_id="m01",
             inventory_observed=not ack)
    if ack:
        p.update(action="layout", layout_observed=True)
    return event(p, seq, "action_ack" if ack else "round_sync")


def run(mode="mode_multi_abyss"):
    source = Mock()
    source.status.return_value = PacketIngestStatus(state="active_plaintext", source_kind="live")
    source.is_eof.return_value = False
    owner = Obj(read_manual_control=lambda: {})
    pf = PacketFastController(source, owner=owner)
    pf._receipt_context = object()
    pf._consume_events([board(1, old=True, mode=mode)])
    r = PendingReceipt(pf.state, "layout", origin=(1, 1), target=(2, 1), name="拜松", facing="left")
    return pf, r


FAULTS = [dict(old=True), dict(facing="up"), dict(entity_id=25), dict(name="真理"),
          dict(elite=True), dict(col=3), dict(equip_items=[dict(name="维式重锤", elite=False)])]


@pytest.mark.parametrize("change", [{}, *FAULTS])
def test_newer_personal_inventory_overrules_an_earlier_match_in_one_batch(change):
    pf, r = run()
    pf.source.poll_events.return_value = [board(2, ack=True), board(3, **change)]
    assert pf._wait_for_ack_or_delta(1, r, stop_event=None, timeout=0.) is (not change)
    assert bool(pf._last_confirmed_step) is (not change)


@pytest.mark.parametrize("change", [{}, *FAULTS])
def test_late_receipt_also_expires_if_superseded(change):
    pf, r = run()
    wait = pf._receipt_wait = ReceiptWait.begin(pf.state, r)
    pf._consume_events([board(2, ack=True)])
    assert wait.confirmed
    pf._consume_events([board(3, **change)])
    assert wait.confirmed is (not change)


@pytest.mark.parametrize("mode", ["mode_single_20", "mode_multi_abyss"])
@pytest.mark.parametrize("change", [{}, *FAULTS])
def test_incoming_change_before_ready_invalidates_the_plan(mode, change):
    pf, _ = run(mode)
    pf._consume_events([board(2, ack=True, mode=mode)])
    pf.source.poll_events.return_value = [board(3, mode=mode, **change)]
    assert pf._ready_input_still_current(pf.state.to_live_screen_state(), None) is (not change)


def test_unrelated_unit_change_is_not_an_unchanged_layout():
    pf, r = run()
    other = board(3)
    other.payload["units"][1]["facing"] = "up"
    pf.source.poll_events.return_value = [board(2, ack=True), other]
    assert not pf._wait_for_ack_or_delta(1, r, stop_event=None, timeout=0.)


def test_actual_current_board_winner_is_not_a_numbered_engine_candidate():
    note = format_layout_rerank_note({"sim_rerank": {
        "used": True, "current_included": True, "picked_source": "current_board",
        "baseline_source": "engine_picked", "changed": True, "picked_candidate": 0,
        "current": {"expected_leaks": 0.}, "picked": {"expected_leaks": 0.},
    }})
    assert "保留当前阵" in note and "换用候选" not in note


@pytest.mark.parametrize("bad", ["-", [], float("nan"), float("inf")])
def test_invalid_optional_display_metrics_cannot_cancel_the_plan(bad):
    note = format_layout_rerank_note({"sim_rerank": {
        "used": True, "current_included": True, "picked_source": "current_board",
        "changed": False, "picked": {"stack_score": bad, "win_prob": .75},
        "validation": {"seed_count": bad}, "search": {"evals": bad},
    }})
    assert "75%" in note and "保留当前阵" in note and "nan" not in note and "inf" not in note


@pytest.mark.parametrize("change", [{}, {"facing": "up"}, {"old": True}, {"entity_id": 81}])
def test_command_ack_without_units_must_yield_to_following_board(change):
    pf, r = run()
    ack = event(dict(action="layout", my_seat=2, seat=2), 2, "action_ack")
    pf.source.poll_events.return_value = [ack, board(3, **change)]
    assert pf._wait_for_ack_or_delta(1, r, timeout=0.) is (not change)
