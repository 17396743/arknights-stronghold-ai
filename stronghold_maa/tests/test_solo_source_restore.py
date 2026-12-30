"""A healthy stream alone must neither resume on old cards nor leave a stale input block."""
import json
from unittest.mock import Mock

import pytest

from agent.packet_capture import LocalPlaintextBridgeSource, PacketEvent, PacketIngestStatus
from agent.packet_fast import ACT_REFRESH, BackgroundPacketBridge


def event(msg=306, seq=22, **change):
    body = dict(source_msg=msg, my_seat=1, mode_id="mode_single_20", round_num=4,
                level=2, money=7, shop_capacity=4, frozen=False, is_rest_phase=True,
                is_battle=False, is_ready=False, is_decision_phase=False, roster_known=True,
                in_promo_pick=False, overflow_bench=[],
                shop_cards=[dict(name=f"测试{i}", slot=i, price=3, kind="operator") for i in range(2, 6)],
                units=[dict(col=2, row=2, entity_id=101, name="异客", facing="right")],
                bench=[dict(slot=9, name="真理", entity_id=114, occupied=True)],
                equip_bag=[dict(slot=4, name="蜂鸣器", entity_id=127)])
    if msg == 302:
        body.update(phase="prep", code=3)
    else:
        body.update(seat=1, inventory_observed=True)
    if msg == 354:
        body.update(action="buy", ack_seq=3, replace_shop=True, incremental=False)
        body["shop_cards"].pop()
    body.update(change)
    return PacketEvent(seq=seq, ts=100., kind="action_ack" if msg==354 else "round_sync", payload=body)


def health(src, state="active_plaintext", *, kind="passive_sniffer", fallback=False):
    src.status.return_value = PacketIngestStatus(state=state, source_kind=kind,
                                                fallback_recommended=fallback)


def stalled(reason="error", prior="", kind="passive_sniffer"):
    src, log = Mock(), []
    health(src, reason, kind=kind, fallback=True)
    b = BackgroundPacketBridge(src, on_status=log.append)
    pf = b.pf
    pf._read_manual_control_safe = Mock(return_value=dict(paused=False, pending_commands=[], force_continue=True))
    pf.project_to_controller = Mock()
    pf.state.apply_event(event(seq=21))
    b._seen_match_epoch = pf.state.match_epoch
    pf.trace.degraded_reason = prior
    assert not b.is_rest_turn_ready()[0]
    health(src, kind=kind)
    return b, pf, src, log


@pytest.mark.parametrize("reason", ["error", "npcap_unavailable", "permission_denied_admin_required",
                                    "unsupported_binary_protocol", "encrypted_tls_unreadable"])
@pytest.mark.parametrize("msg", [302, 306, 354])
def test_source_becomes_readable_during_ocr_without_replaying_actions(reason, msg):
    b, pf, src, log = stalled(reason)
    assert pf.trace.degraded_reason == reason and pf._retry_interrupted(None)
    assert not b.is_rest_turn_ready()[0]  # restored status alone is insufficient
    turn = (pf.state.match_epoch, 4)
    pf._held_shop_actions[ACT_REFRESH] = turn
    pf._held_equip_slots[4] = turn
    src.poll_events.return_value = [event(msg)]
    with b.suspend_projection_for_ocr():
        b._poll_once_locked()
        pf.project_to_controller.assert_not_called()
    assert b.is_rest_turn_ready() == (True, "")
    assert not pf.trace.degraded_reason and not pf._retry_interrupted(None)
    assert pf._held_for_turn() == ({ACT_REFRESH}, {4})
    assert pf.trace.actions_executed == 0 and pf.trace.solo_source_resumes == 1
    assert len([m for m in log if "解除旧通道错误" in m]) == 1
    b._poll_once_locked()
    assert pf.trace.solo_source_resumes == 1


@pytest.mark.parametrize("case", [
    "next", "next_match", "trailing_status", "partial", "duplicate", "stale", "new_session_delta",
    "unreadable", "fallback", "replay", "not_active", "empty", "foreign", "seat", "mode", "round",
    "bad_ack", "unobserved", "preview", "partial_prep", "bad_prep", "no_roster", "no_frozen",
    "missing", "unknown", "unidentified", "empty_name", "bad_slot", "bad_entity", "unknown_id",
    "uncertain", "duplicate_slot", "incremental", "no_money", "battle", "ready", "promo", "spectator",
    "question", "error", "failed", "trailing_money", "trailing_round", "other_seat", "missing_bag",
    "bad_bench", "missing_board", "no_level", "closed", "outdated", "promo_ack", "not_buy",
])
def test_only_a_complete_and_later_local_frame_releases_source(case):
    b, pf, src, log = stalled()
    msg = 302 if case in ("next", "next_match", "partial_prep", "bad_prep") else (
        354 if case in ("bad_ack", "not_buy", "promo_ack") else 306)
    e = event(msg, seq=21 if case=="duplicate" else 20 if case=="stale" else 22)
    p, events = e.payload, [e]
    if case == "next": p["round_num"] = 5
    if case in ("next_match", "new_session_delta"): pf.state.reset_for_new_match()
    if case == "unreadable": health(src, "error")
    if case == "fallback": health(src, fallback=True)
    if case == "replay": health(src, kind="replay_pcap")
    if case == "not_active": health(src, "listening")
    if case in ("partial", "trailing_status", "trailing_money", "trailing_round", "other_seat"):
        tail = dict(source_msg=310, round_num=4, mode_id=p["mode_id"], my_seat=1, level=2)
        if case == "trailing_money": tail["money"] = 3
        if case == "trailing_round": tail["round_num"] = 5
        if case == "other_seat": tail["seat"] = 2
        events.append(PacketEvent(seq=23, ts=100., kind="round_sync", payload=tail))
        if case == "partial": events.pop(0)
    if case == "empty": events.clear()
    if case == "foreign": p["seat"] = 2
    if case == "seat": p["seat"] = p["my_seat"] = 2
    if case == "mode": p["mode_id"] = "mode_single_1"
    if case == "round": p["round_num"] = 3
    if case == "bad_ack": p["ack_seq"] = 0
    if case == "not_buy": p["action"] = "sell"
    if case == "promo_ack": p["in_promo_pick"] = True
    if case == "unobserved": del p["inventory_observed"]
    if case == "preview": p["source_msg"] = 327
    if case == "partial_prep": p["shop_cards"].pop()
    if case == "bad_prep": p["code"] = 1
    if case == "no_roster": p["roster_known"] = False
    if case == "no_frozen": del p["frozen"]
    if case == "missing": del p["shop_cards"]
    if case == "unknown": p["unknown_ids"] = ["other"]
    if case == "unidentified": del p["my_seat"]
    if case == "empty_name": p["shop_cards"][0]["name"] = ""
    if case == "bad_slot": p["shop_cards"][0]["slot"] = 1
    if case == "bad_entity": p["units"][0]["entity_id"] = 0
    if case == "unknown_id": del p["equip_bag"][0]["entity_id"]
    if case == "uncertain": p["shop_cards"][0]["uncertain"] = True
    if case == "duplicate_slot": p["shop_cards"][1]["slot"] = 2
    if case == "incremental": p["incremental"] = True
    if case == "no_money": del p["money"]
    if case == "no_level": del p["level"]
    if case == "missing_bag": del p["equip_bag"]
    if case == "missing_board": del p["units"]
    if case == "bad_bench": p["bench"].append(dict(p["bench"][0]))
    if case == "battle": p["is_battle"] = True
    if case == "ready": p["is_ready"] = True
    if case == "promo": p["in_promo_pick"] = True
    if case == "spectator": p["is_spectating"] = True
    if case == "question": p["is_question_round"] = True
    if case == "error": p["error"] = "rejected"
    if case == "failed": p["success"] = False
    if case == "closed": p["shop_expanded"] = False
    if case == "outdated": p["view_seat"] = 3
    src.poll_events.return_value = events
    b._poll_once_locked()
    ok = case in ("next", "next_match", "trailing_status")
    assert pf.trace.solo_source_resumes == int(ok)
    assert not pf.trace.actions_executed
    assert b.is_rest_turn_ready()[0] is ok
    if not ok:
        assert pf._waiting_solo_source()
        assert not b.is_in_battle()


@pytest.mark.parametrize("prior", ["manual_paused", "observe_aborted_paused",
                                   "unsupported_version_entry", "ack_timeout_paused"])
def test_transport_recovery_never_discards_other_blocks(prior):
    b, pf, src, _ = stalled(prior=prior)
    assert pf.trace.degraded_reason == prior
    src.poll_events.return_value = [event()]
    b._poll_once_locked()
    assert pf.trace.solo_source_resumes == 1
    assert pf.trace.degraded_reason == prior and pf._retry_interrupted(None)


def test_local_bridge_status_and_controller_recover_together_without_network():
    # No socket, permission changes or real touch. Feed an ordinary JSON event
    # to a previously degraded local source using the same public envelope.
    src = LocalPlaintextBridgeSource("udp://127.0.0.1:0")
    src._state, src._last_error, src._fallback_recommended = "unsupported_binary_protocol", "stale", True
    b = BackgroundPacketBridge(src)
    b.pf.state.apply_event(event(seq=0))
    assert not b.is_rest_turn_ready()[0]
    raw = json.dumps(dict(kind="round_sync", payload=event().payload), ensure_ascii=False).encode() + b"\n"
    rows = src._consume_payload_bytes(bytearray(raw), len(raw))
    status = src.status()
    assert len(rows) == 1 and status.state == "active_plaintext"
    assert not status.last_error and not status.fallback_recommended
    assert not b.is_rest_turn_ready()[0]
    b.pf._consume_events(rows)
    assert b.is_rest_turn_ready()[0]
    assert b.pf.trace.solo_source_resumes == 1 and not b.pf.trace.degraded_reason
