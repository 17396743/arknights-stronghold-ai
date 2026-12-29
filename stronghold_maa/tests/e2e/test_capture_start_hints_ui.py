"""Start with a persisted Npcap selection on an ETW-only PC, without touching devices."""

import shutil
from .harness import MAA_ROOT


def test_missing_npcap_guidance_recheck_and_running_state(tmp_path, live_server_factory, qt_browser, monkeypatch):
    shutil.copytree(MAA_ROOT / "ui", tmp_path / "ui")
    server = live_server_factory(tmp_path)
    ctrl = server["controller"]
    probe = dict(ok=True, capturer_ready=True, etw_ready=True, npcap_ready=False,
                 recommended_backend="etw", is_admin=False)
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    monkeypatch.setattr(ctrl, "probe_packet_capture", lambda **kwargs: dict(probe))
    monkeypatch.setattr(ctrl, "start_task", lambda *_: (False, "offline"))
    page = qt_browser
    wait = page.wait_for
    url = server["base_url"] + "/"
    assert page.open(url)
    ready = "typeof currentPerceptionMode==='string' && !document.body.classList.contains('booting') && !byId('btnStart').disabled"
    wait(ready)
    assert page.click("#btnPerceptPacket")
    assert page.click("#btnPktNpc")
    wait("latestPacketProbe?.npcap_ready === false && !packetProbeInFlight")
    assert page.eval_js("byId('btnStart').disabled && byId('modeHint').textContent.includes('Npcap')")
    assert page.eval_js("!byId('btnNpcapHelp').hidden && byId('btnNpcapHelp').title.includes('https://npcap.com/')")
    assert page.eval_js("byId('packetProbeSummary').textContent.includes('自动') && byId('packetProbeSummary').textContent.includes('ETW')")
    assert page.eval_js("!byId('packetProbeBadge').textContent.includes('自动监听')")
    assert page.open(url)
    wait("typeof latestPacketProbe!=='undefined' && latestPacketProbe?.npcap_ready === false && !packetProbeInFlight")
    assert page.eval_js("resolveEffectivePacketSource() === 'live://npcap' && byId('btnStart').disabled")
    assert page.click("#btnPktAuto")
    wait("!byId('btnStart').disabled && byId('btnNpcapHelp').hidden")
    assert page.click("#btnPktEtw")
    assert page.eval_js("!byId('btnStart').disabled && resolveEffectivePacketSource() === 'live://etw'")
    assert page.click("#btnPktNpc")
    assert page.set_value("#inpPacketSource", "replay://offline.jsonl")
    assert page.eval_js("!byId('btnStart').disabled && byId('btnNpcapHelp').hidden")
    assert page.click("#btnPktNpc")
    assert page.eval_js("byId('btnStart').disabled")
    probe.update(ok=False, error="离线测试")
    assert page.click("#btnProbeRefresh")
    wait("byId('packetProbeSummary').textContent.includes('驱动状态未知') && !byId('btnStart').disabled")
    assert page.eval_js("byId('btnNpcapHelp').hidden")
    probe.update(ok=True, error="", npcap_ready=True)
    assert page.click("#btnProbeRefresh")
    wait("latestPacketProbe?.npcap_ready === true && !byId('btnStart').disabled && byId('btnNpcapHelp').hidden")
    probe.update(etw_ready=False)
    assert page.click("#btnPktEtw")
    assert page.click("#btnProbeRefresh")
    wait("latestPacketProbe?.etw_ready === false && byId('btnStart').disabled && byId('modeHint').textContent.includes('ETW')")
    assert page.click("#btnPerceptOcr")
    wait("!byId('btnStart').disabled && byId('packetSourceRow').hidden")
    assert page.eval_js("""(() => {
      setPerceptionMode("packet_fast", {silent:true});
      const state = {status:"running", config:{perception_mode:"packet_fast", packet_source:"live://npcap"},
        live_packet_status:{state:"npcap_unavailable",last_error:"未检测到 Npcap 驱动",fallback_recommended:true}};
      syncPacketTask(state);
      const badge = byId("topPerceptionBadge"), line = byId("packetStatusText");
      if (!badge.textContent.includes("抓包受限") || !line.textContent.includes("未检测到 Npcap")) return false;
      selectPacketLivePreset("live://auto", {silent:true});
      if (!badge.textContent.includes("抓包受限")) return false;
      setPerceptionMode("ocr", {silent:true});
      if (!badge.textContent.includes("抓包受限")) return false;
      syncPacketTask({status:"idle"});
      if (!badge.textContent.includes("AI 识图")) return false;
      setPerceptionMode("packet_fast", {silent:true});
      syncPacketTask({status:"running",config:{perception_mode:"ocr"}});
      if (!badge.textContent.includes("AI 识图")) return false;
      syncPacketTask({...state,live_packet_status:{state:"active_plaintext",plaintext_events:2}});
      return badge.textContent.includes("抓包快速") && !badge.classList.contains("is-warn");
    })()""")
    assert not page.console_errors
