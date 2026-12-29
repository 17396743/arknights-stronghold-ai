"""Offline tests for launching and importing split weights without modifying catalog files."""
import json
from pathlib import Path
import shutil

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
