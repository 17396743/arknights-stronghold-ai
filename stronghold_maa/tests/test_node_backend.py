"""No game, sockets or capture device. Simulate time, settings and provider ownership."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import packet_bridge
from agent.main import StrongholdAgentController


def test_heartbeat_does_not_renew_a_complete_snapshot(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(packet_bridge, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time_ns=lambda: int(clock.now * 1_000_000_000),
    ))
    bridge = packet_bridge.PacketBridge(sidecar_dir=tmp_path, elevated=False)
    bridge._proc = SimpleNamespace(poll=lambda: None)
    bridge._running = True
    core = StrongholdAgentController.__new__(StrongholdAgentController)
    core.info_source = "packet"
    core._node_packet_bridge = bridge
    core._packet_last_fallback_log = 0
    core.vision = Mock()
    snap = dict(type="snapshot", lifecyclePhase="playing", round=3, gold=6, term=2, phase="prep",
                lastFrameAtEpochMs=100_000, lastFrameAgeMs=0)
    bridge._accept_snapshot(snap)
    assert core._packet_in_rest_fresh(3)
    for i in range(1, 6):
        clock.now = 100.0 + i
        bridge._accept_snapshot(dict(snap, seq=i, lastFrameAgeMs=i * 1000))
        assert core._packet_in_rest_fresh(3) == (i <= 3)
    assert core.read_live_state("ctx", None) is core.vision.read_state.return_value
    core.vision.read_state.assert_called_once()
    assert core._node_channel_status()["state"] == "node_waiting"
    # A fresh state is accepted again without relaunching the process.
    snap.update(lastFrameAtEpochMs=105_000, gold=0)
    bridge._accept_snapshot(snap)
    assert core._packet_fresh_snapshot()["gold"] == 0
    bridge._accept_snapshot(dict(snap, lifecyclePhase="waiting"))
    assert core._packet_fresh_snapshot() is None
    for bad in ({"lastFrameAtEpochMs": None}, {"lastFrameAgeMs": -2},
                {"lastFrameAtEpochMs": 100_000}, {"lifecyclePhase": "ended"},
                {"lifecyclePhase": "ending"}, {"lastFrameAtEpochMs": 999_000},
                {"phase": "result"}, {"term": None}, {"round": False}):
        bridge._accept_snapshot({**snap, **bad})
        assert core._packet_fresh_snapshot() is None
    bridge._accept_snapshot(snap)
    bridge._running = False
    assert core._packet_fresh_snapshot() is None
    core._node_packet_bridge = None


def test_native_and_vision_never_spawn_or_stop_a_node_helper(tmp_path, monkeypatch):
    monkeypatch.setattr(packet_bridge, "PacketBridge", Mock(side_effect=AssertionError("Node started")))
    core = StrongholdAgentController(preview_path=tmp_path / "view.png", state_path=tmp_path / "state.json")
    native = SimpleNamespace(close=Mock())
    core._packet_bridge = native
    for cfg in ({}, {"info_source": "vision"}, {"info_source": "packet"}):
        assert core.configure_info_source(cfg) == "vision"
    core.close_packet_bridge()
    assert core._packet_bridge is native
    native.close.assert_not_called()


def test_node_probe_only_reads_local_files(monkeypatch, tmp_path):
    monkeypatch.delenv("STRONGHOLD_REF_ROOT", raising=False)
    monkeypatch.setattr(packet_bridge, "find_node_executable", lambda _: None)
    monkeypatch.setattr(packet_bridge.subprocess, "Popen", Mock(side_effect=AssertionError("unexpected spawn")))
    probe = packet_bridge.probe_node_sidecar(sidecar_dir=tmp_path)
    assert not probe["available"] and len(probe["missing"]) == 4
    for name in ("dist/sidecar.cjs", "bin/ak-cap.exe", "data/chess-id-map.zh_CN.json"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.touch()
    monkeypatch.setattr(packet_bridge, "find_node_executable", lambda _: sys.executable)
    assert packet_bridge.probe_node_sidecar(sidecar_dir=tmp_path)["available"]


@pytest.mark.parametrize("mode", ["check", "dry", "single", "auto", "advisor"])
def test_node_route_owns_one_helper_and_releases_it(mode, monkeypatch):
    import run_live
    import maa.tasker

    helper = Mock(is_running=True)
    factory = Mock(return_value=helper)
    monkeypatch.setattr(packet_bridge, "PacketBridge", factory)
    monkeypatch.setattr(packet_bridge, "probe_node_sidecar", lambda **kw: {"available": True})
    monkeypatch.setattr(run_live, "_discover_targets", lambda: ([], []))
    monkeypatch.setattr(run_live, "_connect_target", lambda *a: ("win32", Mock(), None))
    monkeypatch.setattr(run_live, "_register_local_resource", lambda core: Mock())
    monkeypatch.setattr(run_live, "_run_packet_fast_task", Mock(side_effect=AssertionError("native called")))
    monkeypatch.setattr(run_live, "cleanup_debug_cache", lambda: {"freed_mb": 0})
    monkeypatch.setattr(run_live, "_CLEANUP_EXIT_REGISTERED", True)
    core = StrongholdAgentController()
    monkeypatch.setattr(run_live, "StrongholdAgentController", lambda: core)
    monkeypatch.setattr(core, "_get_brain", Mock(return_value=Mock(avoid_covenants=set())))
    tasker = Mock(inited=True)
    monkeypatch.setattr(maa.tasker, "Tasker", lambda: tasker)
    def post(entry, override):
        assert core._packet_bridge is None
        assert core._node_packet_bridge is helper
        assert core.info_source == "packet"
        if mode == "advisor":
            raise KeyboardInterrupt
        if mode in ("dry", "single", "auto"):
            key = "Stronghold_ExecuteRestTurn" if mode == "auto" else "Stronghold_ExecuteSingleTurn"
            cfg = override[key]["custom_action_param"]
            assert cfg["info_source"] == "packet"
            core.configure_info_source(cfg)
        return Mock(succeeded=True)
    tasker.post_task.side_effect = post
    assert run_live.run_task.__wrapped__(mode, perception_mode="packet_fast", packet_engine="node",
                                        packet_source="live://etw", brain_mode="rule") == 0
    factory.assert_called_once()
    assert factory.call_args.kwargs["backend"] == "etw"
    helper.start.assert_called_once()
    helper.stop.assert_called_once()
    assert core._node_packet_bridge is None


def test_node_rejects_custom_and_offline_sources():
    assert [packet_bridge.node_backend(s) for s in ("", "live://auto", "live://etw", "live://npcap")] == [
        "auto", "auto", "etw", "npcap"]
    for src in ("pcap://x", "udp://127.0.0.1:9999", "replay://x", "live://if:WLAN"):
        with pytest.raises(ValueError):
            packet_bridge.node_backend(src)
