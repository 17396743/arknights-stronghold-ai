"""Desktop channel selection and the two independent diagnostics from the Win32 report."""

from unittest.mock import Mock

import pytest

from web_ui import StrongholdWebController


@pytest.fixture
def web(tmp_path, monkeypatch):
    ctrl = StrongholdWebController(root_dir=tmp_path)
    # The invalid device below also makes the baseline safe to test without a game.
    monkeypatch.setattr("web_ui.live_task_running", lambda _: False)
    return ctrl


@pytest.mark.parametrize("source,missing,other,expected", [
    ("live://npcap", "npcap_ready", True, "ETW"),
    ("LIVE://NPCAP", "npcap_ready", False, "OCR"),
    ("live://etw", "etw_ready", True, "Npcap"),
    ("live://etw", "etw_ready", False, "OCR"),
])
def test_missing_forced_native_channel_rejected_before_any_startup(web, source, missing, other, expected):
    info = dict(ok=True, capturer_ready=True, etw_ready=other, npcap_ready=other)
    info[missing] = False
    web.probe_packet_capture = Mock(return_value=info)
    marker = web.debug_dir / "ai_memory_state.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text('{"round":14}', encoding="utf8")
    config = dict(mode="auto", perception_mode="packet_fast", packet_source=source, device="invalid",
                  reset_memory=True)
    ok, reason = web.start_task(config)
    assert not ok and expected in reason and source[7:].lower() in reason.lower()
    assert "未启动" in reason and marker.read_text("utf8") == '{"round":14}'
    assert web._proc is None and web._status == "idle"
    assert config["packet_source"] == source
    assert web.probe_packet_capture.call_count == 1


@pytest.mark.parametrize("probe", [
    {"ok": True, "capturer_ready": True, "npcap_ready": True, "is_admin": False},
    {"ok": False, "capturer_ready": False, "npcap_ready": False, "error": "自检失败"},
    {"ok": True, "capturer_ready": True},
])
def test_probe_failure_or_missing_fields_are_not_a_confirmed_missing_driver(web, probe):
    web.probe_packet_capture = Mock(return_value=probe)
    ok, msg = web.start_task(dict(mode="auto", perception_mode="packet_fast",
                                  packet_source="live://npcap", device="invalid"))
    assert not ok and "设备通道" in msg


@pytest.mark.parametrize("perception,source", [
    ("ocr", "live://npcap"), ("packet_fast", ""), ("packet_fast", "live://auto"),
    ("packet_fast", "replay://offline.jsonl"), ("packet_fast", "pcap://offline.pcap"),
    ("packet_fast", "udp://127.0.0.1:19850"),
])
def test_ocr_auto_and_custom_inputs_do_not_use_the_forced_driver_guard(web, perception, source):
    web.probe_packet_capture = Mock(side_effect=AssertionError("unexpected probe"))
    ok, msg = web.start_task(dict(mode="auto", perception_mode=perception,
                                  packet_source=source, device="invalid"))
    assert not ok and "设备通道" in msg
    web.probe_packet_capture.assert_not_called()


_GPU = ("[2026-12-24 19:14:23.122][ERR][Px38236][Tx6409][GpuOptionWin32.cpp][L209]"
        "[MaaNS::perfer_gpu] adapter_instance_path failed")


def test_maa_skips_one_gpu_and_remains_distinct_from_a_capture_error(web, monkeypatch):
    proc = Mock(stdout=[("\x1b[31m"+_GPU+" \x1b[0m\n").encode(),
                        b"\x1b[31m[ERR] device failed\x1b[0m\n", b"listening\n"])
    proc.wait.return_value = 0
    monkeypatch.setattr("agent.packet_capture.signal_active_live_capture_stop", lambda **kw: None)
    web._pump_process_output(proc)
    logs = list(web._logs)
    gpu = next(l for l in logs if "adapter_instance_path" in l["text"])
    assert gpu["level"] == "warn" and "显卡" in gpu["text"] and "跳过" in gpu["text"]
    assert any(l["text"] == "[ERR] device failed" and l["level"] == "error" for l in logs)
    assert all("\x1b" not in l["text"] for l in logs)
    assert any(l["text"] == "listening" for l in logs)
    assert "adapter_instance_path failed" in (web.debug_dir/"agent_live.log").read_text("utf8")


@pytest.mark.parametrize("line", [
    _GPU.replace("[ERR]", "[FTL]"), _GPU.replace("GpuOptionWin32.cpp", "Other.cpp"),
    _GPU.replace("perfer_gpu", "load_model"), _GPU + " Traceback: abort", "[ERR] adapter_instance_path failed",
    "[ERR] Npcap driver failed", "[ERR][GpuOptionWin32.cpp] device failed",
])
def test_only_the_known_skipped_adapter_is_downgraded(line):
    assert StrongholdWebController._process_log_level(line) == "error"
