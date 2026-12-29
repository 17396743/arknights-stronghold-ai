"""Real local HTTP + child stdin pipe. Never touch a provider or device."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace as NS
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest

from agent.external_llm import ApiDecisions, ConnectionProblem, Profile, check_stdio, client_instructions
from agent.main import StrongholdAgentController
import web_ui

ROOT = Path(__file__).resolve().parents[1]
SECRET = "local_test_credential_never_persist"


@pytest.fixture
def provider():
    state = NS(calls=[], content=None, status=200)

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.reply({"data": [{"id": "tiny-local"}, {"id": "tiny-local"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.loads(body["messages"][-1]["content"])
            state.calls.append((self.path, self.headers.get("Authorization"), data))
            content = state.content or json.dumps({"actionId": data["legalActions"][0]["id"]})
            self.reply({"choices": [{"message": {"content": content}}]})

        def reply(self, body):
            self.send_response(state.status)
            if state.status == 302:
                self.send_header("Location", state.base + "/redirect")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    state.base = "http://127.0.0.1:" + str(server.server_port) + "/v1"
    state.settings = dict(base=state.base, model="tiny-local", key=SECRET, timeout=5)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_commands_and_stdio(tmp_path):
    setup = client_instructions(tmp_path / "含 空格 ' test")
    assert "'' test" in setup["codex"] and "stronghold-ai -- " in setup["claude"]
    config = json.loads(setup["antigravity"])["mcpServers"]["stronghold-ai"]
    assert config["args"][-1].endswith("mcp_server.py")
    assert check_stdio(ROOT) >= 3


@pytest.mark.parametrize("bad", [
    "http://192.168.1.43/v1", "https://user:key@service/v1", "http://localhost.example/v1",
    "https://example.com/v1?q=x", "https://example.com/v1#x", "file:///c:/temp", "https://example.com:bad",
])
def test_reject_ambiguous_or_insecure_endpoints(bad):
    with pytest.raises(ConnectionProblem):
        Profile.from_input({"base": bad, "model": "tiny"})


def test_api_actions_match_real_mcp_mask_and_cancel(tmp_path, provider, monkeypatch):
    core = StrongholdAgentController(preview_path=tmp_path / "preview.png")
    brain = core._get_brain("mcp", "mcp:agent")
    st = NS(round_num=2, money=5, level=2, shop_cards={})
    profile = Profile.from_input(dict(provider.settings, base=provider.base + "/chat/completions"))
    assert profile.models() == ["tiny-local"]
    adapter = ApiDecisions.receive(BytesIO(profile.pipe_data()))
    core._mcp_bridge = adapter
    _, actions = core._build_mcp_decision_payload(brain, st, set())
    act, _ = core._choose_action_via_mcp(brain, st, set())
    url, auth, data = provider.calls[-1]
    assert url == "/v1/chat/completions" and auth == "Bearer " + SECRET
    assert act == actions[0]["act"] and brain.last_decision["engine"] == "api"
    assert set(data) == {"legalActions", "brief"} and data["brief"]["round"] == 2
    assert SECRET not in json.dumps(data)
    for bad in ['{"actionId":true}', '{"actionId":900001}', '{"name":"ready"}',
                '{"actionId":1,"actionId":2}', 'free text ' + SECRET]:
        provider.content = bad
        with pytest.raises(ConnectionProblem) as caught:
            core._choose_action_via_mcp(brain, st, set())
        assert SECRET not in str(caught.value)
    provider.status = 302
    start = len(provider.calls)
    with pytest.raises(ConnectionProblem, match="HTTP 302"):
        core._choose_action_via_mcp(brain, st, set())
    assert len(provider.calls) == start + 1
    pause = threading.Event()
    monkeypatch.setattr(Profile, "choose", lambda *args: pause.wait(1))
    try:
        with pytest.raises(ConnectionProblem, match="超时"):
            adapter.request_decision({}, actions, timeout_sec=.04)
        checks = []
        def cancel():
            checks.append(True)
            if len(checks) == 3:
                raise RuntimeError("paused")
        with pytest.raises(RuntimeError, match="paused"):
            adapter.request_decision({}, actions, check_active=cancel)
    finally:
        pause.set()
        adapter.close()
    with pytest.raises(ConnectionProblem):
        adapter.request_decision({}, actions)


def test_workbench_and_real_child_pipe(tmp_path, provider):
    ctrl = web_ui.StrongholdWebController(tmp_path)
    server = web_ui.create_server("127.0.0.1", 0, controller=ctrl)
    origin = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post(action, *, local=True, path="/api/external", **data):
        headers = {"Content-Type": "application/json"}
        if local:
            headers["Origin"] = origin
        request = Request(origin + path, data=json.dumps({"action": action, **data}).encode(), headers=headers)
        with urlopen(request, timeout=8) as response:
            result = response.read()
            assert SECRET.encode() not in result
            return json.loads(result)
    try:
        payload = dict(mode="auto", brain="mcp", external_provider="api", model_path="mcp:agent", play_mode="coop")
        assert not ctrl.start_task(payload)[0]
        for path, body in [("/api/external", provider.settings), ("/api/start", payload)]:
            with pytest.raises(HTTPError) as err:
                post("test_api", path=path, local=False, **body)
            assert err.value.code == 403
        assert not provider.calls
        assert post("models", **provider.settings)["models"] == ["tiny-local"]
        assert post("test_api", **provider.settings)["api"]["model"] == "tiny-local"
        assert post("describe")["api"]["timeout"] == 5
        child = tmp_path / "run_live.py"
        child.write_text(
            "import os, sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from agent.external_llm import ApiDecisions, ENABLE_API\n"
            "assert os.environ[ENABLE_API] == '1'\n"
            "client = ApiDecisions.receive(sys.stdin.buffer)\n"
            "assert client.profile.key not in str(os.environ) + str(sys.argv)\n"
            "client.profile.test()\nclient.close()\nPath('done').touch()\n", encoding="utf-8")
        result = post("start", path="/api/start", **payload)
        assert result["ok"], result
        process = ctrl._proc
        if process:
            assert process.wait(timeout=15) == 0
        assert (tmp_path / "done").is_file() and len(provider.calls) == 2
        assert SECRET not in repr(ctrl.get_status())
        assert not post("disconnect")["api"]
        assert ctrl.external.current() is None
        assert all(SECRET.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
