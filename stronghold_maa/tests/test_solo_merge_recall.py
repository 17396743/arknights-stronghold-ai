"""A recalled unit consumed in a merge must not bench a future, unrelated pick."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.packet_capture import PacketEvent, PacketIngestStatus
from agent.packet_fast import PacketFastController
from agent.packet_receipts import PendingReceipt
from agent.solo_trade_guard import release_merged_recalls


def unit(uid, name, *, cell=None, slot=None, elite=False):
    pos = dict(col=cell[0], row=cell[1], facing="right") if cell else dict(slot=slot, occupied=True)
    return dict(entity_id=uid, name=name, elite=elite, equips=[], equip_items=[], **pos)


def position():
    src = Mock()
    src.status.return_value = PacketIngestStatus(state="active_plaintext", source_kind="passive_sniffer")
    src.is_eof.return_value = True
    brain = SimpleNamespace(variant="uabq_gf_split", benched={107, 108, 109},
                            fielded={204, 211}, links={204: 211})
    pf = PacketFastController(src, brain=brain, on_status=Mock())
    p = dict(seat=1, my_seat=1, mode_id="mode_single_20", round_num=4, source_msg=306,
             money=2, level=1, is_rest_phase=True, roster_known=True, inventory_observed=True,
             units=[unit(60, "摆渡人", cell=(4, 1))],
             bench=[unit(47, "灰喉", slot=7), unit(38, "摆渡人", slot=8), unit(31, "褐果", slot=9)],
             equip_bag=[], shop_cards=[dict(name="摆渡人", slot=4, kind="operator", price=2)])
    pf._consume_events([PacketEvent(seq=147, ts=1., kind="round_sync", payload=p)])
    r = PendingReceipt(pf.state, "buy", slot=4, name="摆渡人")
    q = deepcopy(p)
    q.update(source_msg=354, money=0, incremental=False, in_promo_pick=True, replace_shop=True,
             action="buy", ack_seq=12, units=[unit(63, "摆渡人", cell=(4, 1), elite=True)],
             shop_cards=[dict(name="云迹", slot=3, kind="operator", price=0)])
    q["bench"].pop(1)
    ev = PacketEvent(seq=148, ts=2., kind="action_ack", payload=q)
    return pf, r, ev


def test_recruited_slot_is_available_before_next_decision():
    pf, r, ev = position()
    pf.source.poll_events.return_value = [ev]
    assert pf._wait_for_ack_or_delta(147, r, timeout=0)
    assert pf.trace.solo_merge_unlocks == 1
    assert pf.trace.ack_timeouts == 0
    assert pf.brain.benched == {107, 109}
    assert pf.brain.fielded == {204, 211}
    assert pf.brain.links == {204: 211}
    assert release_merged_recalls(pf.brain, r, ev, pf.state) == 0
    after = deepcopy(ev.payload)
    after.update(ack_seq=13, in_promo_pick=False, shop_cards=[])
    after["bench"].append(unit(64, "云迹", slot=8))
    pf._consume_events([PacketEvent(seq=149, ts=3., kind="action_ack", payload=after)])
    assert pf.state.bench_entity_ids[8] == 64
    assert 108 not in pf.brain.benched


def test_two_recalled_ingredients_leave_two_empty_slots():
    pf, r, ev = position()
    r.bench[6] = r.board.pop((4, 1))
    r.bench_entity_ids[6] = r.board_entity_ids.pop((4, 1))
    pf.brain.benched.add(106)
    ev.payload["units"] = []
    ev.payload["bench"].append(unit(63, "摆渡人", slot=5, elite=True))
    pf._consume_events([ev])
    assert release_merged_recalls(pf.brain, r, ev, pf.state) == 2
    assert pf.brain.benched == {107, 109}


@pytest.mark.parametrize("case", [
    "wrong_player", "wrong_mode", "coop", "other_round", "battle", "stale", "incremental",
    "error", "unknown", "missing", "occupied", "no_before_id", "duplicate_id", "same_id",
    "not_elite", "other_name", "old_elite", "partial", "unconfirmed", "different_model",
    "overflow", "reject", "replay", "empty", "unrelated", "lost_second", "summon",
    "wrong_slot", "late", "bad_integer", "other_action", "stand_in"
])
def test_keep_existing_locks_without_unambiguous_positive_evidence(case):
    pf, r, ev = position()
    p = ev.payload
    if case == "occupied":
        p["units"] = []
        p["bench"].append(unit(63, "摆渡人", slot=8, elite=True))
    if case == "same_id":
        p["units"][0]["entity_id"] = 38
    if case == "not_elite":
        p["units"][0]["elite"] = False
    if case == "other_name":
        p["units"][0]["name"] = "云迹"
    if case == "duplicate_id":
        p["units"][0]["entity_id"] = 47
    if case == "summon":
        r.bench[8]["is_summon"] = True
    if case == "lost_second":
        p["bench"].append(unit(60, "摆渡人", slot=6))
    pf._consume_events([ev])
    if case == "wrong_player": p["seat"] = 2
    if case == "wrong_mode": p["mode_id"] = "mode_single_21"
    if case == "coop": pf.state.mode_id = p["mode_id"] = "mode_multi_20"
    if case == "other_round": pf.state.round_num += 1
    if case == "battle": pf.state.is_battle = True
    if case == "stale": r.gear_seq = ev.seq
    if case == "incremental": p["incremental"] = True
    if case == "error": p["error"] = "bad"
    if case == "unknown": p["unknown_ids"] = [42]
    if case == "missing": p.pop("units")
    if case == "no_before_id": r.bench_entity_ids.pop(8)
    if case == "old_elite": r.bench[8]["elite"] = True
    if case == "partial": p["bench"].pop()
    if case == "unconfirmed": p["inventory_observed"] = False
    if case == "different_model": pf.brain.variant = "other"
    if case == "overflow": r.gear_overflow = True
    if case == "reject": r.rejected = True
    if case == "replay": pf.state.match_epoch += 1
    if case == "empty": p["bench"] = None
    if case == "unrelated": pf.brain.benched = {107, 109}
    if case == "wrong_slot": p["bench"][0]["slot"] = 9
    if case == "late": pf.state.last_seq += 1
    if case == "bad_integer": r.bench_entity_ids[8] = True
    if case == "other_action": p["action"] = "refresh"
    if case == "stand_in": r.bench[8]["is_stand_in"] = True
    before = set(pf.brain.benched)
    assert release_merged_recalls(pf.brain, r, ev, pf.state) == 0
    assert pf.brain.benched == before
