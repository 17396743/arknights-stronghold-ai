"""Offline regressions for co-op client-only streams and damaged opening packets."""

from types import SimpleNamespace

import pytest

from agent.packet_capture import PassiveSocketSnifferSource
from agent.packet_fast import PacketFastController
from agent.stronghold_proto import StrongholdBinaryDecoder, TcpSegment
from test_stronghold_proto import _build_302_payload, _build_306_payload, _build_354_payload, _wrap_frame


def segment(payload, *, tx=False, ts=1, seq=1, client=50100, flags=0x18):
    host, peer = ("192.0.2.1", client), ("192.0.2.2", 6101)
    (src, sport), (dst, dport) = (host, peer) if tx else (peer, host)
    return TcpSegment(ts=ts, src=src, dst=dst, sport=sport, dport=dport,
                      seq=seq, flags=flags, payload=payload)


def roster(dec, msg=302, *, seat=3, round_num=2, ack=1, teammate_only=False):
    chess = next(iter(dec.catalog.char_ids))
    info = dict(seat=seat, hp=18, gold=4, level=2, price=3, offers=[(0, 2, chess, 0)],
                chars=[(101, chess, [])], items=[], units=[(101, 2, 3, 1, 0)])
    ids = dec.catalog.bond_identifiers
    if msg == 302:
        teammate = dict(info, seat=1, gold=10, chars=[(102, chess, [])], units=[])
        raw = _build_302_payload(receiver_seat=seat, code=3, round_num=round_num,
                                 team_segs=[teammate] if teammate_only else [teammate, info], bond_ids=ids)
    elif msg == 354:
        raw = _build_354_payload(**info, round_num=round_num, ack_seq=ack, bond_ids=ids)
    else:
        raw = _build_306_payload(**info, round_num=round_num, bond_ids=ids)
    return _wrap_frame(msg, raw)


def start_gap(dec):
    # First chunk of the opening packet, one lost chunk, then a non-header continuation.
    first = _wrap_frame(300, bytes(1500))[:40]
    assert not dec.feed_tcp_segment(segment(first))
    assert not dec.feed_tcp_segment(segment(b"\x00" * 20, seq=1489, ts=1.1))


def test_client_results_are_not_a_roster_then_a_real_server_update_recovers():
    source = PassiveSocketSnifferSource("live://etw")
    dec = source._proto_decoder = StrongholdBinaryDecoder()
    queued = []
    source._tail_reader = SimpleNamespace(poll_tcp_segments=lambda: list(queued))
    controller = PacketFastController(source)
    notices, announced = [], set()

    def consume(*segments):
        queued[:] = segments
        events = source._drain_pcap_once()
        controller._consume_events(events)
        controller._emit_first_packet_if_needed(notices.append, announced, events)

    raw = _wrap_frame(311, bytes([2]) + bytes(7))
    consume(segment(b"", flags=0x10), *(segment(raw, tx=True, seq=1 + j * len(raw)) for j in range(4)))
    assert controller.state.round_num == 2 and not controller.state.roster_known
    assert source.roster_diagnostics()["tx"] == 4 and source.roster_diagnostics()["rx"] == 0
    assert not any("已同步" in line for line in notices)
    consume(segment(raw, tx=True, seq=1 + 4 * len(raw)))
    assert sum("抓包单向" in line for line in notices) == 1
    consume(segment(roster(dec), ts=6))
    assert source.roster_diagnostics()["rx"] == 1
    assert controller.state.roster_known and controller.state.my_seat == 3 and controller.state.money == 4
    assert any("[名册同步]" in line for line in notices)
    assert controller.state.is_rest_phase
    assert not controller.state.is_spectating
    consume(segment(b"", flags=0x02, client=50200, tx=True))
    assert source.roster_diagnostics()["tx"] == source.roster_diagnostics()["rx"] == 0


def test_inventory_frame_errors_get_counted_without_payload_logging():
    source = PassiveSocketSnifferSource("live://etw")
    dec = source._proto_decoder = StrongholdBinaryDecoder()
    source._tail_reader = SimpleNamespace(poll_tcp_segments=lambda: [segment(b"sample")])
    dec.feed_tcp_segment = lambda _: 1 / 0
    assert source._drain_pcap_once() == []
    assert source.roster_diagnostics() == {"tx": 0, "rx": 1, "resyncs": 0, "decode_errors": 1}


@pytest.mark.parametrize("msg", [302, 306, 354])
def test_damaged_opening_recovers_without_96_packet_delay(msg):
    dec = StrongholdBinaryDecoder()
    if msg != 302:
        dec.my_seat, dec._seat_confirmed = 3, True
    start_gap(dec)
    full = roster(dec, msg)
    events = dec.feed_tcp_segment(segment(full, ts=4.0, seq=1509))
    assert dec.flow_tracker.roster_resyncs == 1 and dec.flow_tracker.gaps == 1
    assert dec.my_seat == 3 and dec.last_gold == 4 and dec.roster.chars[0].entity_id == 101
    assert any(p.get("roster_known") and p.get("my_seat") == 3 for _, p, _ in events)
    assert not dec.feed_tcp_segment(segment(full, ts=5, seq=1509))
    dec.reset()
    assert dec.flow_tracker.roster_resyncs == 0


@pytest.mark.parametrize("case", ["short", "truncated", "no_local", "other_view", "viewing", "no_seat",
                                  "battle", "old_ack", "no_content", "old_round", "spectator", "syn"])
def test_gap_does_not_admit_unconfirmed_or_out_of_order_frames(case):
    dec = StrongholdBinaryDecoder()
    dec.my_seat, dec._seat_confirmed = 3, True
    start_gap(dec)
    raw = roster(dec)
    if case == "truncated":
        raw = raw[:-1]
    elif case == "no_content":
        raw = _wrap_frame(302, b"\x03\x03\x02" + bytes(12))
    elif case == "no_local":
        raw = roster(dec, teammate_only=True)
    elif case == "other_view":
        raw = roster(dec, seat=2)
    elif case == "viewing":
        dec.view_seat = 2
        raw = roster(dec, 306)
    elif case == "no_seat":
        dec.my_seat, dec._seat_confirmed = None, False
        raw = roster(dec, 354)
    elif case == "old_ack":
        dec._last_local_shop_ack = 2
        raw = roster(dec, 354)
    elif case == "old_round":
        dec.round_num = 4
    elif case == "battle":
        raw = raw[:9] + b"\x04" + raw[10:]
    elif case == "spectator":
        dec.phase = "spectator"
    elif case == "syn":
        dec.feed_tcp_segment(segment(b"", ts=2, seq=85, flags=2))
    assert not dec.feed_tcp_segment(segment(raw, ts=1.4 if case == "short" else 4, seq=1509))
    assert dec.roster is None and dec.flow_tracker.roster_resyncs == 0


def test_real_out_of_order_start_is_reassembled_without_a_skip():
    dec = StrongholdBinaryDecoder()
    raw = roster(dec)
    assert not dec.feed_tcp_segment(segment(raw[:25]))
    assert not dec.feed_tcp_segment(segment(raw[30:], seq=31, ts=1.1))
    events = dec.feed_tcp_segment(segment(raw[25:30], seq=26, ts=1.4))
    assert events[0][1]["roster_known"] and dec.my_seat == 3
    assert not dec.flow_tracker.roster_resyncs


@pytest.mark.parametrize("ledger", ["bench", "equipment"])
def test_partial_results_cannot_clear_ocr_inventory_while_board_is_empty(tmp_path, ledger):
    from agent.packet_fast import BackgroundPacketBridge
    from test_packet_fast import _make_controller

    source = PassiveSocketSnifferSource("live://etw")
    dec = source._proto_decoder = StrongholdBinaryDecoder()
    pending = [segment(_wrap_frame(311, bytes([2]) + bytes(7)), tx=True)]
    source._tail_reader = SimpleNamespace(poll_tcp_segments=lambda: list(pending))
    source.poll_events = lambda timeout: source._drain_pcap_once()
    owner = _make_controller(tmp_path)
    if ledger == "bench":
        owner.live_bench_slots = [(2, "霜叶")]
    else:
        owner._last_detected_equip_occ = [4]
    bridge = BackgroundPacketBridge(source, owner=owner, brain=None)
    bridge._poll_once_locked()
    assert not bridge.is_rest_turn_ready()[0]
    if ledger == "bench":
        assert owner.live_bench_slots == [(2, "霜叶")]
    else:
        assert owner._last_detected_equip_occ == [4]
    with bridge.suspend_projection_for_ocr():
        pending[:] = [segment(roster(dec, round_num=3))]
        bridge._poll_once_locked()
        assert bridge.is_rest_turn_ready()[0]
        assert bridge.pf.state.round_num == 3
        assert not owner.board_unit_records
    assert bridge.pf.state.my_seat == 3


def buy_request(seq=5, *, slot=1, flag=0):
    return _wrap_frame(317, seq.to_bytes(4, "big") + bytes([slot, flag]))


def purchase_receipt(dec, seq=5, seat=3):
    raw = roster(dec, 354, seat=seat, ack=seq)
    return raw[:12] + b"\x00\x00\x01" + raw[15:]


def test_first_verified_buy_recovers_after_missing_initial_seat_without_claiming_confirmation():
    dec = StrongholdBinaryDecoder()
    start_gap(dec)
    assert not dec.feed_tcp_segment(segment(buy_request(), tx=True, ts=3.9))
    assert dec.my_seat is None and dec.roster is None
    receipt = purchase_receipt(dec)
    events = dec.feed_tcp_segment(segment(receipt, seq=1509, ts=4))
    assert dec.flow_tracker.roster_resyncs == 1
    assert not dec._seat_confirmed and dec.my_seat == 3
    assert dec.last_gold == 4 and dec.roster.chars[0].entity_id == 101
    assert dec._roster_buy is None
    assert any(p.get("roster_known") and p.get("action") == "buy" for _, p, _ in events)
    dec.feed_tcp_segment(segment(roster(dec, round_num=3), seq=1509 + len(receipt), ts=9))
    assert dec._seat_confirmed and dec.my_seat == 3


@pytest.mark.parametrize("case", [
    "no_request", "wrong_seq", "negative_time", "too_late", "watching", "watch_after",
    "wrong_seat", "failed_ack", "new_flow", "truncated", "old_round", "other_action",
    "invalid_slot", "invalid_flag", "zero_seq", "syn", "fin", "foreign_306", "duplicate",
])
def test_missing_seat_cannot_use_unverified_purchase(case):
    dec = StrongholdBinaryDecoder()
    start_gap(dec)
    if case == "watching":
        dec.view_seat = 2
    if case == "old_round":
        dec.round_num = 4
    if case == "wrong_seat":
        dec.my_seat = 2
    if case == "duplicate":
        dec._last_local_shop_ack = 5
    raw = purchase_receipt(dec)
    if case == "wrong_seq":
        raw = purchase_receipt(dec, 6)
    elif case == "foreign_306":
        raw = roster(dec, 306, seat=2)
    elif case == "failed_ack":
        raw = roster(dec, 354, ack=5)
    elif case == "truncated":
        raw = raw[:-1]
    elif case == "zero_seq":
        raw = purchase_receipt(dec, 0)
    request = buy_request(seq=0 if case == "zero_seq" else 5,
                          slot=6 if case == "invalid_slot" else 1, flag=2 if case == "invalid_flag" else 0)
    if case != "no_request":
        dec.feed_tcp_segment(segment(request, tx=True, client=50200 if case == "new_flow" else 50100,
                                     ts=1.9 if case == "too_late" else 4.2 if case == "negative_time" else 3.9))
    if case == "other_action":
        dec.feed_tcp_segment(segment(_wrap_frame(315, b"\x00" * 5), tx=True, seq=1 + len(request), ts=3.92))
    elif case in ("syn", "fin"):
        dec.feed_tcp_segment(segment(b"", tx=True, ts=3.92, flags=2 if case == "syn" else 1))
    elif case == "watch_after":
        dec.view_seat = 2
    assert not dec.feed_tcp_segment(segment(raw, seq=1509, ts=4))
    assert dec.flow_tracker.roster_resyncs == 0 and dec.roster is None


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (0, 2, 1)])
def test_recovery_handles_split_coop_snapshot_at_a_segment_boundary(order):
    dec = StrongholdBinaryDecoder()
    start_gap(dec)
    raw = roster(dec)
    parts = [(1509, raw[:20]), (1529, raw[20:50]), (1559, raw[50:])]
    for j, index in enumerate(order):
        seq, payload = parts[index]
        events = dec.feed_tcp_segment(segment(payload, seq=seq, ts=4 + 0.01 * j))
        if j < 2:
            assert not events and dec.roster is None and not dec.flow_tracker.roster_resyncs
    assert dec.flow_tracker.roster_resyncs == 1 and dec.my_seat == 3
    assert dec.roster.chars[0].entity_id == 101 and dec.last_gold == 4
    assert any(p.get("roster_known") for _, p, _ in events)


@pytest.mark.parametrize("case", ["hole", "other_view", "other_connection", "no_local", "inside_payload"])
def test_split_roster_recovery_rejects_incomplete_or_foreign_frames(case):
    dec = StrongholdBinaryDecoder()
    start_gap(dec)
    if case == "other_view":
        dec.my_seat, dec._seat_confirmed = 2, True
    raw = roster(dec, teammate_only=case == "no_local")
    if case == "inside_payload":
        raw = b"\x01\x00" + raw
    dec.feed_tcp_segment(segment(raw[:20], seq=1509, ts=4))
    dec.feed_tcp_segment(segment(raw[20:], seq=1530 if case == "hole" else 1529, ts=4.01,
                                 client=50200 if case == "other_connection" else 50100))
    assert dec.roster is None and not dec.flow_tracker.roster_resyncs
