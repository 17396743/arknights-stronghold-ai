"""Offline checks for both original releases and the legacy specialists."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import alphaark_runtime as runtime


@pytest.mark.parametrize("legacy", [False, True])
def test_original_manifest_is_an_indivisible_release(legacy):
    version = runtime.LEGACY_VERSION if legacy else runtime.VERSION
    commit = runtime.LEGACY_COMMIT if legacy else runtime.COMMIT
    weights = runtime.LEGACY_WEIGHTS if legacy else runtime.WEIGHTS
    other = runtime.WEIGHTS if legacy else runtime.LEGACY_WEIGHTS
    shared = dict.fromkeys(runtime._COMMON_REQUIRED, "fixture")
    manifest = dict(api=1, commit=commit, sha256={**shared, **weights})
    assert runtime._original_version(manifest) == version
    for mixed in [
        {**manifest, "sha256": {**shared, **other}},
        {**manifest, "sha256": {**manifest["sha256"], next(iter(weights)): "bad"}},
        {**manifest, "sha256": dict(weights)},
        {**manifest, "variant": "stable"},
        {**manifest, "commit": "unknown"},
    ]:
        with pytest.raises(runtime.AlphaArkError):
            runtime._original_version(mixed)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only CPU runner")
@pytest.mark.parametrize("variant", ["stable", "bloodwolf", "damaztic"])
def test_legacy_specialist_clean_missing_and_tampered(tmp_path, monkeypatch, variant):
    # Use tiny independent fixtures instead of distributing weights.
    keys = runtime._COMMON_REQUIRED | {
        "econ-v0.3.0", "econ-v0.3.0.json", "placement-v0.1.0.genrs", "placement-scorer-v0.1.0.bin",
    }
    hashes = {}
    for name in keys:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for pinned in [runtime.LEGACY_WEIGHTS, runtime.BLOODWOLF_FROZEN_WEIGHTS]:
        for key in pinned:
            monkeypatch.setitem(pinned, key, hashes[key])
    monkeypatch.setattr(runtime, variant.upper() + "_ROOT", tmp_path)
    status = getattr(runtime, variant + "_status")
    doc = dict(api=1, commit=runtime.LEGACY_COMMIT, variant=variant, sha256=hashes)
    def write_manifest():
        (tmp_path / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    write_manifest()
    assert status()["available"]
    assert status()["econ"] == "0.3.0"
    assert status()["placement"] == "0.1.0"
    old = hashes.pop("econ-v0.3.0.json")
    write_manifest()
    assert not status()["available"]
    hashes["econ-v0.3.0.json"] = old
    write_manifest()
    assert status()["available"]
    placement = tmp_path / "placement-v0.1.0.genrs"
    placement.write_bytes(b"changed")
    assert not status()["available"]
    hashes[placement.name] = hashlib.sha256(placement.read_bytes()).hexdigest()
    write_manifest()
    assert not status()["available"], "a rewritten manifest cannot override frozen placement"


@pytest.mark.parametrize("stable", [False, True])
def test_install_preserves_both_upstream_notices_and_their_hashes(tmp_path, monkeypatch, stable):
    import runpy
    import zipfile

    root = Path(__file__).resolve().parents[1]
    script = "build_alphaark_stable.py" if stable else "build_alphaark.py"
    module = runpy.run_path(str(root / "scripts" / script), run_name="_check_notice")
    fn = module["_install" if stable else "install"]
    source, work, dest = (tmp_path / sub for sub in ("src", "work", "dst"))

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    binary = work / "target/release/alphaark_cpu.exe"
    write(binary, b"synthetic fixture, never executed")
    for path in ("ark/engine/tables_v3_1_1.json", "ark/engine/diy_v3_1_1.json",
                 "ark/LICENSE", "ark/NOTICE.md", "up/LICENSE", "up/NOTICE.md", "models/SHA256SUMS"):
        write(source / path, path.encode())
    for i in range(16):
        write(source / "native/formal_data/data/versions" / module["SLUG"] / f"{i}.json", b"{}")
    monkeypatch.setitem(fn.__globals__, "ASSETS", {})
    tables = ("training/econ/full/enemy_buffs_multi_abyss.json",
              "training/econ/full/enemy_buffs_multi_abyss_1212.json")
    if stable:
        fn(source, work, binary, dest)
    else:
        for name in tables:
            write(source / "ark" / name, json.dumps({"table": name}).encode())
        fn(source, work, dest)

    digests = json.loads((dest / "manifest.json").read_bytes())["sha256"]
    if not stable:
        for name in tables:
            assert name in digests
            assert (dest / name).read_bytes() == (source / "ark" / name).read_bytes()
    for name, digest in digests.items():
        assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == digest, name
    with zipfile.ZipFile(next(dest.glob("*source.zip"))) as archive:
        for name, expected in {
            "NOTICE.md": b"ark/NOTICE.md", "upstream-NOTICE.md": b"up/NOTICE.md",
            "workbench-NOTICE.md": (root / "alphaark/NOTICE.md").read_bytes(),
        }.items():
            assert (dest / name).read_bytes() == archive.read(name) == expected
