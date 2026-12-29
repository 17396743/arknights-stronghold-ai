"""默认控制器和桌面端子进程均使用每个用例独立的状态目录。"""
import pytest


@pytest.fixture(autouse=True)
def isolate_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("STRONGHOLD_TEST_RUNTIME", str(tmp_path / "runtime"))
    # 独立桌面进程可以重定向自己的运行目录，但不能从离屏 Qt 测试启动真实模拟器工具。
    monkeypatch.setenv("STRONGHOLD_TEST_NO_DEVICES", "1")
    # Only the dedicated fake-feed tests opt into the automatic background check.
    monkeypatch.setenv("STRONGHOLD_OFFLINE", "1")


@pytest.fixture
def local_api_provider():
    """Exercise UI, HTTP and child-pipe logic with one loopback provider."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    from types import SimpleNamespace as NS
    import threading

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
    state.settings = dict(base=state.base, model="tiny-local", key="local_test_credential_never_persist", timeout=5)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
