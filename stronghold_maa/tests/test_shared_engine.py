"""统一启动、模型开关、旧清单投影与完整性。所有输入均为离线样本。"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from agent import engine_profiles as profiles, model_catalog
from agent.model_registry import NATIVE_PROFILES
from agent import alphaark_runtime as runtime


def old_item(key):
    files = {key + "/manifest.json": "a" * 64}
    for name in profiles.bindings(key):
        files[name.removesuffix(profiles.PROFILE) + profiles.OLD_RUNNER] = model_catalog.RUNNERS[key]
    return dict(adapter="alphaark", name=key, description=key, version="test", files=files)


@pytest.mark.parametrize("key", model_catalog.RUNNERS)
def test_legacy_and_data_only_catalog(key):
    raw = old_item(key)
    model_catalog.check_model(key, raw)
    local = profiles.local_item(key, raw)
    model_catalog.check_model(key, local)
    assert profiles.local_item(key, local) == local
    assert all(not name.endswith(".exe") for name in local["files"])
    assert not any("/carry_v61/" in f for f in local["files"])
    for name, profile in profiles.retained_files(key, profiles.bindings(key)).items():
        assert local["files"][name] == hashlib.sha256(profiles.descriptor(profile)).hexdigest()
        assert json.loads(profiles.descriptor(profile))["id"] == profile
        for files in (raw["files"] | local["files"],
                      local["files"] | {name: "1" * 64},
                      local["files"] | {name.replace("engine_profile.json", "evil.exe"): "0" * 64},
                      local["files"] | {key + "/other/ENGINE_PROFILE.json": "0" * 64}):
            with pytest.raises(model_catalog.ModelError):
                model_catalog.check_model(key, dict(local, files=files))


def test_registry_and_frozen_features():
    assert all(profiles.switches(key)["rule_version"] == "v3_1_1" for key in NATIVE_PROFILES)
    assert profiles.switches("alphaark")["feature_layer_cap"] == 300
    assert profiles.switches("unified_metav3")["activation"] == "relu"
    assert profiles.switches("unified_metav3_carry")["activation"] == "relu"
    assert profiles.switches("alphaark_carry_v4_bonus")["activation"] == "gelu"
    assert profiles.switches("alphaark_bloodwolf")["strategy_embedding"]
    assert profiles.switches("alphaark_bloodwolf")["legacy_rules"]["feature_layer_cap"] == 300
    assert profiles.runtime_key(Path("unified_metav3/carry_v61"), {}) == "unified_metav3_carry"
    assert profiles.runtime_key(Path("alphaark"), {"econ": "0.3.1"}) == "original_031"
    with pytest.raises(ValueError):
        profiles.switches("../unknown")


def test_engine_integrity_and_no_fallback(tmp_path, monkeypatch):
    engine = tmp_path / profiles.ENGINE.name
    engine.write_bytes(b"not a trusted program")
    monkeypatch.setattr(profiles, "ENGINE", engine)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("禁止回退到模型包里的程序"))
    old = tmp_path / "alphaark"
    old.mkdir()
    (old / profiles.OLD_RUNNER).write_bytes(b"legacy")
    for state in ("bad-hash", "missing"):
        if state == "missing":
            engine.unlink()
        runner = runtime.AlphaArkRuntime(root=old, checker=lambda force: runtime.VERSION)
        with pytest.raises(runtime.AlphaArkError, match="统一引擎组件"):
            runner.request("status")


def test_descriptor_binding_and_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "validate_engine", lambda **kw: None)
    key = "alphaark"
    old = tmp_path / profiles.OLD_RUNNER
    profile = tmp_path / profiles.PROFILE
    check = lambda: profiles.check_reference(tmp_path, key, profiles.reference(key), force=True)
    assert not check()
    profile.write_bytes(profiles.descriptor(key))
    assert check()
    with pytest.raises(ValueError):
        profiles.check_reference(tmp_path, key, "a" * 64, force=True)
    old.write_bytes(b"legacy")
    with pytest.raises(ValueError):
        check()
    old.unlink()
    profile.write_bytes(profiles.descriptor("alphaark_stable"))
    with pytest.raises(ValueError):
        check()
    profile.write_bytes(profiles.descriptor(key).replace(b'"gelu"', b'"relu"'))
    with pytest.raises(ValueError):
        check()


@pytest.mark.skipif(not (profiles.ENGINE.is_file() and runtime.BLOODWOLF_ROOT.is_dir()), reason="需本地统一引擎和血狼数据")
@pytest.mark.parametrize("old", [True, False])
def test_switch_launches_only_shared_engine(monkeypatch, old):
    monkeypatch.setenv("STRONGHOLD_LEGACY_RULES", "1" if old else "0")
    monkeypatch.setenv("SH_LAYERS_CAP999", "0" if not old else "1")
    p = runtime.AlphaArkRuntime(root=runtime.BLOODWOLF_ROOT, checker=runtime._check_bloodwolf_install,
                                expected_version=runtime.LEGACY_VERSION)
    try:
        info = p.request("status")
        assert info["profile_id"] == "alphaark_bloodwolf"
        assert info["legacy"] is old
        assert info["layer_cap"] == (300 if old else 999)
        assert Path(p._proc.args[0]) == profiles.ENGINE
        assert ("--legacy" in p._proc.args) is old
        assert "拉普兰德" in p.request("catalog")["operators"]
    finally:
        p.close()


@pytest.mark.skipif(not (profiles.ENGINE.is_file() and runtime.ROOT.is_dir()), reason="需本地原版数据")
def test_data_only_folder_runs_and_tampering_is_rejected(tmp_path, monkeypatch):
    folder = tmp_path / "alphaark"
    shutil.copytree(runtime.ROOT, folder, ignore=shutil.ignore_patterns("*.exe"))
    (folder / profiles.PROFILE).write_bytes(profiles.descriptor("alphaark"))
    runner = runtime.AlphaArkRuntime(root=folder, checker=lambda force: runtime._check_install(root=folder, force=force))
    try:
        assert runner.request("status")["unified"] == 1
        assert runner.request("rank", dict(band="band_bonus", map="m01", money=10))["ranked"]
    finally:
        runner.close()
    (folder / "econ-v0.3.2").write_bytes(b"broken")
    with pytest.raises(runtime.AlphaArkError, match="校验失败"):
        runner.request("catalog")
    assert not (folder / profiles.OLD_RUNNER).exists()


def test_offline_build_removes_training_connections_and_rejects_network_imports(tmp_path):
    from scripts.build_stronghold_engine import offline_only, validate_offline_binary
    example = (
        "fn post(port: u16, body: &str) -> Result<Value, String> {\n"
        "    std::net::TcpStream::connect(addr)?;\n}\n"
        "fn next() {}"
    )
    out = offline_only("stake.rs", example)
    assert "std::net" not in out and "fn next" in out and "Err(" in out
    assert "std::net" not in offline_only("econ/remote.rs", "use std::net::TcpStream;")
    with pytest.raises(ValueError):
        offline_only("unknown.rs", "use std::net::TcpStream;")
    test_file = tmp_path / "sample"
    for blocked in (b"WS2_32.dll", b"wSock32.DLL", b"winhttp.dll", b"nvcuda.dll", b"cudart64_12.dll"):
        test_file.write_bytes(blocked)
        with pytest.raises(ValueError):
            validate_offline_binary(test_file)
    if profiles.ENGINE.is_file():
        validate_offline_binary(profiles.validate_engine(force=True))
