"""Feed synthetic NDIS indications into the Windows writer without opening a capture session."""

import os
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from agent.stronghold_proto import StrongholdBinaryDecoder, read_pcap_tcp_segments
from test_stronghold_proto import _build_306_payload, _build_ipv4_tcp, _wrap_frame


HARNESS = r"""
#define main capture_main_not_called
#include "ak-cap.c"
#undef main

int main(void) {
    FILE *fp = fopen("test.pcapng", "wb");
    if (!fp || !write_pcapng_header_ex(fp, 101, false, 0, AK_SNAPLEN)) return 1;
    ak_pcap_writer_t writer;
    pcap_writer_init(&writer, fp, 48, 0);
    etw_cap_ctx_t ctx = {0};
    ctx.writer = &writer;
    port_filter_add_range(&ctx.ports, 6000, 6009);
    port_filter_add_range(&ctx.ports, 6100, 6109);
    uint8_t bytes[65536];
    uint32_t header[2];
    uint64_t ts = 1700000000000000ULL;
    _setmode(_fileno(stdin), _O_BINARY);
    while (fread(header, sizeof(header), 1, stdin) == 1) {
        if (header[1] > sizeof(bytes) || fread(bytes, 1, header[1], stdin) != header[1]) return 2;
        etw_handle_full_packet(&ctx, ts++, header[0], bytes, header[1]);
    }
    pcap_writer_close(&writer, true);
    printf("%llu %llu\n", ctx.stats.written, ctx.stats.unsupported_wifi);
#ifdef TEST_PAYLOAD_STATS
    printf("%llu %llu\n", ctx.stats.tx_payload, ctx.stats.rx_payload);
#endif
    return 0;
}
"""

SNAP = b"\xaa\xaa\x03\x00\x00\x00\x08\x00"
WIFI = 0x10000
MACS = bytes.fromhex("021020304050 024030201000")


def wifi(data, *, fc=0x02, qos=0, frag=0, pad=0):
    header = bytes([0x88, fc]) + bytes(20) + bytes([frag, 0])
    return header + (bytes(6) if fc & 3 == 3 else b"") + bytes([qos, 0]) + bytes(pad) + data


def subframe(data):
    return MACS + struct.pack("!H", len(data)) + data


def records(*frames):
    return b"".join(struct.pack("<II", link, len(data)) + data for link, data in frames)


def ip(payload, *, seq=10, src=6100, dst=50000):
    return _build_ipv4_tcp("192.0.2.10", "192.0.2.11", src, dst, seq, payload)


@pytest.fixture(scope="module")
def writer(tmp_path_factory):
    if os.name != "nt" or not shutil.which("gcc"):
        pytest.skip("Windows MinGW is required for the offline native writer")
    folder = tmp_path_factory.mktemp("native_wifi")
    src = Path(__file__).resolve().parents[1] / "native" / "stronghold_cap"
    (folder / "simulate.c").write_text(HARNESS, encoding="utf-8")
    exe = folder / "simulate.exe"
    subprocess.run([
        "gcc", "-std=c11", "-DTEST_PAYLOAD_STATS", "-static", "-I", str(src), "simulate.c", "-o", str(exe),
        "-liphlpapi", "-lws2_32", "-lshell32", "-luser32", "-ladvapi32",
    ], cwd=folder, check=True)

    def emit(*frames):
        result = subprocess.run([str(exe)], input=records(*frames), cwd=folder, check=True, capture_output=True)
        segments = read_pcap_tcp_segments(folder / "test.pcapng")
        assert int(result.stdout.split()[0]) == len(segments)
        emit.stats = tuple(map(int, result.stdout.split()[2:]))
        return segments

    return emit


@pytest.mark.parametrize("mode", ["ordinary", "padded", "received", "ht", "ethernet", "aggregate"])
def test_offline_wifi_restores_player_inventory(writer, mode):
    decoder = StrongholdBinaryDecoder()
    chess = next(iter(decoder.catalog.char_ids))
    payload = _wrap_frame(306, _build_306_payload(
        seat=3, hp=18, round_num=8, level=3, gold=9, price=3,
        offers=[(0, 2, chess, 0)], chars=[(101, chess, [])],
        items=[], units=[], bond_ids=decoder.catalog.bond_identifiers,
    ))
    data = SNAP + ip(payload)
    if mode == "aggregate":
        first = subframe(SNAP + ip(b"other", src=8080))
        frame = wifi(first + bytes(-len(first) % 4) + subframe(data), qos=0x80)
    elif mode == "ethernet":
        frame = MACS + data[6:]
    elif mode == "ht":
        frame = wifi(bytes(4) + data, fc=0x82)
    else:
        frame = wifi(data, pad=2 if mode == "padded" else 0, fc=0x42 if mode == "received" else 2)
    segments = writer((WIFI, frame))
    assert len(segments) == 1 and writer.stats == (0, 1)
    events = decoder.feed_tcp_segment(segments[0])
    assert decoder.my_seat == 3 and decoder.roster.chars[0].entity_id == 101
    assert events[0][1]["roster_known"] and events[0][1]["round_num"] == 8


def test_wifi_handles_two_subframes_and_cross_media_duplicates(writer):
    first = subframe(SNAP + ip(b"first"))
    second = subframe(SNAP + ip(b"second", seq=15))
    frame = wifi(first + bytes(-len(first) % 4) + second, qos=0x80)
    eth = MACS + SNAP[6:] + ip(b"first")
    segments = writer((WIFI, frame), (1, eth), (1, eth))
    assert [s.payload for s in segments] == [b"first", b"second", b"first"]


def test_wifi_rejects_partial_layouts_and_unrelated_traffic(writer):
    payload = SNAP + ip(b"test")
    false_ip = bytearray(payload)
    false_ip[8 + 2:8 + 4] = b"\x00\xff"
    false_tcp = bytearray(payload)
    false_tcp[8 + 20 + 12] = 0
    bads = [
        wifi(bytes(8) + payload, fc=0x42), wifi(bytes(range(128)), fc=0x42),
        wifi(payload, fc=0x41), wifi(payload, fc=0x06), wifi(payload, frag=1),
        wifi(false_ip, fc=0x42), wifi(false_tcp, fc=0x42),
        wifi(subframe(payload) + bytes(16), qos=0x80),
        wifi(subframe(payload)[:-1], qos=0x80), wifi(payload, qos=0x80),
        wifi(SNAP + ip(b"wrong port", src=8080)), bytes(8), bytes(21),
    ]
    assert writer(*[(WIFI, frame) for frame in bads]) == []


def test_ack_only_frames_do_not_count_as_game_payload(writer):
    segments = writer((WIFI, wifi(SNAP + ip(b""))), (WIFI, wifi(SNAP + ip(b"sell", src=50000, dst=6100))))
    assert [s.payload for s in segments] == [b"", b"sell"]
    assert writer.stats == (1, 0)
