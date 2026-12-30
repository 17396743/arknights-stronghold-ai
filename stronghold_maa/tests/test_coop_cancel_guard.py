"""Offline checks for the player's own Ready/Cancel transition."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_coop_prep_budget import bridge_for_round, clock, event, recovering


def signal(b, seq, ready=False, **changes):
    ev = event(seq, **{"source_msg": 307, "seat": 2, "is_ready": ready, **changes})
    b.pf._consume_events([ev])
    b._handle_round_or_match_transition([ev])


def bridge():
    b = bridge_for_round()
    b.pf.state.roster_known = True
    b.pf._check_source_unreadable = lambda: None
    b.pf._requires_live_camera = lambda: True
    b.pf._read_manual_control_safe = lambda: {}
    b.source.poll_events.return_value = []
    b.owner = SimpleNamespace()
    return b


def test_cancel_yields_for_three_seconds_without_resetting_budget(clock):
    b = bridge()
    old = b.coop_prep_budget()
    signal(b, 2, True)
    signal(b, 3)
    for offset in (0., 2.99):
        clock.now = 1000. + offset
        assert not b.is_rest_turn_ready()[0]
        assert b.waiting_for_manual_ready()
        assert not b.pf._ready_input_still_current(b.pf.state, None)
    clock.now = 1003.
    assert b.is_rest_turn_ready()[0] and not b.waiting_for_manual_ready()
    assert b.coop_prep_budget() is old


def test_duplicate_cancel_cannot_release_recovery_or_rearm_yield(clock):
    b = bridge()
    signal(b, 2, True)
    signal(b, 3)
    clock.now += 2.
    turn = recovering(b)
    b.owner._finish_only_round = 10
    signal(b, 4)
    assert b._recovery_turn == turn and b.owner._finish_only_round == 10
    assert not b.recovery_current(turn)
    clock.now += 1.
    assert not b.waiting_for_manual_ready()
    assert b.recovery_current(turn)


def test_new_ready_cancel_gets_its_own_window_and_does_not_leak_to_next_turn(clock):
    b = bridge()
    signal(b, 2, True)
    signal(b, 3)
    clock.now += 5.
    signal(b, 4, True)
    signal(b, 5)
    assert b.waiting_for_manual_ready()
    b.pf.state.apply_event(event(6, round_num=11))
    assert not b.waiting_for_manual_ready()


def test_cancel_arriving_during_final_poll_blocks_ready(clock):
    b = bridge()
    b.source.poll_events.return_value = [event(4, source_msg=307, seat=2)]
    assert not b.pf._ready_input_still_current(b.pf.state, None)


@pytest.mark.parametrize("updates", [
    {"source_msg": 310}, {"seat": 4}, {"my_seat": 4, "seat": 4},
    {"source_msg": 306}, {"round_num": 9}, {"source_msg": 328},
])
def test_other_messages_cannot_start_yield(clock, updates):
    b = bridge()
    signal(b, 4, **updates)
    assert not b.waiting_for_manual_ready()


def test_replayed_cancel_cannot_reverse_newer_ready(clock):
    b = bridge()
    signal(b, 5, True)
    signal(b, 4)
    assert b.pf.state.is_ready and not b.waiting_for_manual_ready()


def test_direct_execute_cannot_bypass_yield(clock):
    b = bridge()
    signal(b, 2)
    b.pf.execute_rest_turn_packet_fast = Mock(return_value={})
    result = b.execute_rest_turn(None, {"auto_ready": True}, actor=Mock())
    assert not result["ready_clicked"] and not result["actions"]
    b.pf.execute_rest_turn_packet_fast.assert_not_called()


def test_final_action_poll_can_consume_cancel_without_another_message(clock):
    b = bridge()
    b._last_ready_round = b.pf.state.round_num
    b.pf._consume_events([event(4, source_msg=307, seat=2)])
    assert not b.is_in_battle()
    assert not b.is_rest_turn_ready()[0]
    clock.now += 3.01
    assert b.is_rest_turn_ready()[0]
