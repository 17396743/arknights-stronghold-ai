from io import BytesIO
from types import SimpleNamespace

import pytest

from agent import gpu_settings as gpu
from agent import gpu_native as native


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, 'FILE', tmp_path / 'settings.json')
    monkeypatch.setattr(gpu, '_active', None)
    monkeypatch.setenv('SH_GPU_PROBE', '1')
    monkeypatch.setattr(gpu, 'devices', lambda: [dict(id=0, mib=4), dict(id=2, mib=8)])


def test_settings():
    assert not gpu.enabled('native')
    cfg = dict(gpu.DEFAULT, enabled=True, device=0)
    gpu.action(dict(action='save', settings=cfg))
    assert gpu.read() == cfg
    assert gpu.device() == 2  # Existing session keeps automatic selection.
    for idx in (True, 3, -2, 32):
        with pytest.raises(ValueError):
            gpu.action(dict(action='save', settings=dict(cfg, device=idx)))
    assert gpu.read() == cfg


def test_retry_once():
    calls = []

    def fail():
        calls.append(1)
        raise RuntimeError()

    guarded = gpu.Guarded('policy', SimpleNamespace(run=fail), lambda: SimpleNamespace(run=lambda: 42))
    assert guarded.run() == guarded.run() == 42
    assert calls == [1]


def test_digest(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, '_active', dict(gpu.DEFAULT, enabled=True, native=True))
    monkeypatch.setattr(gpu, 'GPU', tmp_path)
    (tmp_path / 'stronghold_engine_gpu.exe').write_bytes(b'wrong')
    assert native.select(tmp_path, 'unknown') is None


def test_frames(monkeypatch, tmp_path):
    np = pytest.importorskip('numpy')
    graph = tmp_path / 'test.onnx'
    graph.write_bytes(b'fixture')
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(shape=(1, 128, 128))],
                              run=lambda _, inputs: [inputs['x']])
    monkeypatch.setattr(gpu, 'dml_session', lambda data: session)
    bridge = native.Bridge(graph.read_bytes())
    raw = np.ones(128, dtype='<f4').tobytes()
    reply = BytesIO()
    bridge.handle(b'ENC1 1 128\n', BytesIO(raw), reply)
    assert reply.getvalue() == b'\x01' + raw and not bridge.ready
    bridge.handle(b'ENC1 ready\n', None, None)
    assert bridge.ready
    bridge.handle(b'ENC1 mismatch\n', None, None)
    assert not bridge.ready
    for line in (b'ENC1 129 128\n', b'ENC1 1 192\n', b'ENC1 2 128\n'):
        with pytest.raises(ValueError):
            bridge.handle(line, BytesIO(raw), reply)
    session.run = lambda *_: [np.full((1, 128, 128), np.nan)]
    reply = BytesIO()
    bridge.handle(b'ENC1 1 128\n', BytesIO(raw), reply)
    assert reply.getvalue() == b'\x00'


def test_pick_encoder_from_both_weight_header_and_engine_profile():
    from agent.gpu_assets import _architecture
    assert _architecture(dict(d=128, heads=4, layers=6), "gelu") == "128-4-6-gelu"
    cfg = dict(d=192, heads=6, layers=4, act="relu")
    assert _architecture(cfg, "relu") == "192-6-4-relu"
    with pytest.raises(ValueError):
        _architecture(cfg, "gelu")
    with pytest.raises(ValueError):
        _architecture(dict(cfg, layers=3), "relu")


def test_bad_templates_and_runtime_do_not_load(tmp_path, monkeypatch):
    from agent import gpu_assets
    monkeypatch.setattr(gpu, "GPU", tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "manifest.json").write_text("{}")
    with pytest.raises(ValueError):
        gpu_assets.validate(tmp_path)
    with pytest.raises(ValueError):
        gpu_assets._json(tmp_path / "runtime" / "manifest.json", gpu_assets.TEMPLATES["128-4-3-gelu"])
    monkeypatch.setattr(gpu, "_active", dict(gpu.DEFAULT, enabled=True))
    # A graph path or foreign executable from the model folder must never be run.
    assert native.select(tmp_path, "alphaark_v040") is None


def test_missing_output_stream_is_safe_in_windowed_mode(monkeypatch):
    monkeypatch.setattr(gpu.sys, "stdout", None)
    monkeypatch.setattr(gpu.sys, "stderr", None)
    gpu.report("native", "CPU")


@pytest.mark.parametrize("configured", [True, False])
def test_dml_init_failure_preserves_cpu_arguments(monkeypatch, configured):
    opts = object() if configured else None
    seen = []
    def session(*args, **kwargs):
        seen.append((args, kwargs))
        return "cpu"
    def unavailable(*args):
        raise RuntimeError("No device")
    monkeypatch.setattr(gpu, "_active", dict(gpu.DEFAULT, enabled=True))
    monkeypatch.setattr(gpu, "runtime", lambda: SimpleNamespace(InferenceSession=session))
    monkeypatch.setattr(gpu, "dml_session", unavailable)
    assert gpu.session("policy", "weights", opts) == "cpu"
    assert seen == [(("weights", opts) if configured else ("weights",), {"providers": ["CPUExecutionProvider"]})]
