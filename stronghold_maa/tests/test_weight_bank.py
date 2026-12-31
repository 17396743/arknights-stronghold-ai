"""Offline tests for launching and importing split weights without modifying catalog files."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from agent import engine_profiles as profiles, weight_bank as bank
from agent.alphaark_runtime import AlphaArkRuntime
from agent.model_registry import LAYOUT_PROFILES

ROOT = Path(__file__).resolve().parents[1]
D2 = "metav3_split_d2"
V2 = "alphaark_carry_v2"
RAIN = "alphaark_rain_hs5"


def test_selection_rejects_unregistered_or_incompatible_ids(tmp_path):
    for key in ("unknown", "../models", "alphaark", "alphaark_carry_v23"):
        with pytest.raises(ValueError):
            bank.selection(tmp_path, key)
    for key, file in (("siracusa_v23", V2), (V2, "victoria_v1"), (V2, "../other"), (V2, 42)):
        with pytest.raises(ValueError):
            bank.selection(tmp_path, key, placement=file)
    with pytest.raises(ValueError):
        bank.selection(tmp_path, V2, economy="../other")
    with pytest.raises(ValueError):
        bank.selection(tmp_path, "solo20", economy=V2)
    assert bank.selection(tmp_path, "siracusa_v23")["placement"] == bank.ORIGINAL
    assert bank.paths("siracusa_v23") == ("siracusa-v23.bin", "placement/gen3.genrs")


def test_bad_binary_rejected_without_an_engine(tmp_path):
    target = tmp_path / "float"
    target.write_bytes(b"\0"*16)
    for bad in (b"\0"*16, b"\x00\x00\xc0\x7f"*4, b"bad"):
        with pytest.raises(ValueError):
            bank._validate(bad, "economy", target)
    with pytest.raises(ValueError):
        bank._validate(b"SHGENRS4" + b"\xff"*80, "placement", target)


def test_import_not_published_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(bank, "check_base", lambda *a, **kw: None)
    path = tmp_path / "models" / D2 / bank.paths(D2)[0]
    path.parent.mkdir(parents=True)
    raw = b"\x00\x00\x80\x3f" * 5
    path.write_bytes(raw)
    def probe(*args):
        raise ValueError("probe")
    monkeypatch.setattr(bank, "_probe", probe)
    with pytest.raises(ValueError, match="probe"):
        bank.import_weight(tmp_path, D2, "economy", "自定义", raw)
    assert list((tmp_path / "weights/economy").iterdir()) == []
    assert path.read_bytes() == raw


@pytest.fixture
def installed(tmp_path):
    if not profiles.ENGINE.is_file() or not all((ROOT / "models" / key / "manifest.json").is_file()
                                                for key in LAYOUT_PROFILES):
        pytest.skip("需本地统一引擎与 GenRS4 数据包")
    for key in LAYOUT_PROFILES:
        shutil.copytree(ROOT / "models" / key, tmp_path / "models" / key)
    return tmp_path


def test_real_installed_defaults_and_split_import(installed, monkeypatch):
    index = bank.list_weights(installed, LAYOUT_PROFILES)
    assert len(index["bases"]) == 5
    assert len(index["placement"]) == 4  # Conditional and Rain share a digest.
    assert bank.selection(installed, V2)["placement"] == D2
    assert bank.selection(installed, "solo20")["base"] == D2
    assert bank.selection(installed, "solo20", placement=V2)["base"] == V2
    base = installed / "models" / RAIN
    before = {p.name: bank.digest(p) for p in base.iterdir() if p.is_file()}
    other = installed / "models" / V2
    raw = (other / bank.paths(V2)[0]).read_bytes()
    local = bank.import_weight(installed, RAIN, "economy", "测试经济", raw)
    layout = installed / "models" / D2 / bank.paths(D2)[1]
    place = bank.import_weight(installed, RAIN, "placement", "测试摆位", layout.read_bytes())
    combo = bank.selection(installed, RAIN, local["id"], place["id"])
    monkeypatch.setenv(bank.ENV, json.dumps(combo))
    with bank.mount(base, combo) as mounted:
        assert mounted != base and not list(mounted.rglob("*.exe"))
        assert (mounted / bank.paths(RAIN)[0]).read_bytes() == raw
        assert (mounted / bank.paths(RAIN)[1]).read_bytes() == layout.read_bytes()
    assert not mounted.exists()
    runner = AlphaArkRuntime(root=base, checker=lambda force: bank.check_base(RAIN, base, force=force))
    try:
        assert runner.request("status")["profile_id"] == RAIN
    finally:
        runner.close()
    assert before == {p.name: bank.digest(p) for p in base.iterdir() if p.is_file()}
    assert bank.requested(V2) is None
    (installed / "weights/economy" / local["id"] / "data.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="摘要"):
        bank.selection(installed, RAIN, local["id"])


def test_mount_shutdown_cleans_locked_view_without_traceback(tmp_path):
    """TemporaryDirectory exit cleanup must tolerate an engine child still holding cwd.

    alphaark_v040 registers runtime.close() before mount() creates its TemporaryDirectory.
    During interpreter shutdown the TemporaryDirectory weakref finalizer therefore runs while
    the engine child still has the temp view as cwd; on Windows rmtree raises WinError 32.
    runtime.close() then stops the child and retries cleanup, which must stay silent and leave
    no stronghold-weight-* directory behind.
    """
    script = tmp_path / "shutdown_probe.py"
    script.write_text(r'''import atexit
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, os.environ["SH_PR_WEIGHT_BANK_ROOT"])
from agent import weight_bank as bank

scratch = Path(os.environ["SH_PR_PROBE_SCRATCH"])
model = scratch / "models" / "metav3_split_d2"
model.mkdir(parents=True)
econ, placement = bank.paths("metav3_split_d2")
files = {econ: b"econ", placement: b"placement", "config.json": b"{}"}
for name, raw in files.items():
    (model / name).write_bytes(raw)
(model / "manifest.json").write_text(
    json.dumps({"sha256": {name: "x" for name in files}}), encoding="utf-8")
candidate = scratch / "candidate.bin"
candidate.write_bytes(b"candidate")


def main():
    stack = ExitStack()
    holder = {}

    def close():
        child = holder.get("child")
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        stack.close()

    # Same ordering as alphaark_v040: runtime.close() is registered before the view exists.
    atexit.register(close)
    view = stack.enter_context(
        bank.mount(model, None, candidate=("economy", candidate)))
    holder["child"] = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], cwd=str(view))


if __name__ == "__main__":
    main()
''', encoding="utf-8")
    probe_temp = tmp_path / "temp"
    probe_temp.mkdir()
    env = {
        **os.environ,
        "SH_PR_WEIGHT_BANK_ROOT": str(ROOT),
        "SH_PR_PROBE_SCRATCH": str(tmp_path / "probe"),
        "TEMP": str(probe_temp),
        "TMP": str(probe_temp),
        "TMPDIR": str(probe_temp),
        "PYTHONPATH": "",
    }
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(script)],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "PermissionError" not in result.stderr, result.stderr
    assert "Traceback" not in result.stderr, result.stderr
    assert not list(probe_temp.glob("stronghold-weight-*")), result.stderr


@pytest.mark.parametrize("version", range(1, 6))
def test_layout_version_checks_route_count_offsets_and_exact_size(version):
    def bundle(routes, pos=0):
        header = json.dumps(dict(cfg=dict(routes=routes), tab={},
                                 tensors=[["tensor", [1], pos]])).encode()
        return f"SHGENRS{version}".encode() + len(header).to_bytes(8, "little") + header + bytes(4)
    n = 2 if version == 5 else 1
    valid = bundle(n)
    assert bank._layout_header(valid)[1] == len(valid) - 4
    for bad in [bundle(3 - n), bundle(n, 1), bundle(True), valid[:-1], valid + bytes(4), b"SHGENRS6" + valid[8:]]:
        with pytest.raises(ValueError):
            bank._layout_header(bad)


def test_new_layout_does_not_change_specialized_or_solo20_paths(tmp_path, monkeypatch):
    from agent.model_registry import ALPHAARK_V040_ID as NEW, ALPHAARK_COND_V031_ID as COND
    monkeypatch.setattr(bank, "check_base", lambda *a, **kw: None)
    assert bank.selection(tmp_path, RAIN)["placement"] == NEW
    assert bank.selection(tmp_path, NEW)["placement"] == bank.ORIGINAL
    assert bank.selection(tmp_path, RAIN, placement=bank.ORIGINAL)["placement"] == bank.ORIGINAL
    assert bank.selection(tmp_path, COND)["placement"] == D2
    assert bank.selection(tmp_path, "solo20")["base"] == D2
    for econ, place in [(COND, NEW), ("solo20", NEW), (NEW, D2), ("victoria_v1", NEW)]:
        with pytest.raises(ValueError):
            bank.selection(tmp_path, econ, placement=place)


def test_official_genrs5_with_legacy_economy_and_reimport(installed):
    from agent.model_registry import ALPHAARK_V040_ID as NEW
    if not (ROOT / "models" / NEW / "manifest.json").is_file():
        pytest.skip("需本地 GenRS5 数据包")
    base = installed / "models" / NEW
    shutil.copytree(ROOT / "models" / NEW, base)
    index = bank.list_weights(installed, [RAIN, NEW])
    assert index["bases"][NEW]["format"] == "GenRS5"
    assert index["placement"][0]["id"] == NEW
    spec = bank.selection(installed, RAIN)
    assert spec["placement"] == NEW
    gen5 = (base / bank.paths(NEW)[1]).read_bytes()
    with bank.mount(installed / "models" / RAIN, spec) as view:
        assert (view / bank.paths(RAIN)[1]).read_bytes() == gen5
    imported = bank.import_weight(installed, RAIN, "placement", "路网摆位", gen5)
    assert bank.selection(installed, RAIN, placement=imported["id"])["placement"] == imported["id"]
    with pytest.raises(ValueError):
        bank.selection(installed, "solo20", placement=imported["id"])
    bank._probe(NEW, base, "placement", base / bank.paths(NEW)[1])
    h, offset = bank._layout_header(gen5)
    h["tab"]["T"] += 1
    raw = json.dumps(h).encode()
    with pytest.raises(ValueError):
        bank._validate(gen5[:8] + len(raw).to_bytes(8, "little") + raw + gen5[offset:],
                       "placement", base / bank.paths(NEW)[1], key=NEW)
