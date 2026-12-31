"""The offline model package must never import an installation or an unpinned file."""
import hashlib
import io
from pathlib import Path
import zipfile

import pytest

from scripts import build_featured_portable as featured


def sha(data):
    return hashlib.sha256(data).hexdigest()


def models(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for name, data in entries:
            z.writestr(name, data)
    return zipfile.ZipFile(stream)


def test_only_pinned_files_are_staged(tmp_path):
    entries = [("full/stronghold_maa/models/test.bin", b"model"), ("full/runtime/verify.py", b"pass"),
               ("full/debug/log", b"log"), ("full/settings.json", b"settings"),
               ("full/stronghold_maa/model_library/models.sqlite3", b"private"),
               ("../test.bin", b"unknown")]
    pins = {name.split("/", 1)[1]: sha(data) for name, data in entries[:2]}
    with models(entries) as archive:
        featured.stage_models(archive, tmp_path, pins)
    assert {p.relative_to(tmp_path).as_posix(): sha(p.read_bytes())
            for p in tmp_path.rglob("*") if p.is_file()} == pins


@pytest.mark.parametrize("name", ["runtime/check_apupai.py", "模型许可/附加模型说明.md"])
def test_model_version_labels_require_exact_input_and_output(tmp_path, monkeypatch, name):
    legacy, before, after = featured._OLD_LABELS[name]
    assert legacy != featured.read_pins()[name]
    source, updated = before.encode(), after.encode()
    monkeypatch.setitem(featured._OLD_LABELS, name, (sha(source), before, after))
    pins = {name: sha(updated)}
    for case, raw in (("prior", source), ("current", updated)):
        with models([("input/" + name, raw)]) as archive:
            featured.stage_models(archive, tmp_path / case, pins)
        assert (tmp_path / case / name).read_bytes() == updated
    with models([("input/" + name, source + b" ")]) as archive, pytest.raises(ValueError):
        featured.stage_models(archive, tmp_path / "unknown", pins)
    with models([("input/" + name, source)]) as archive, pytest.raises(ValueError):
        featured.stage_models(archive, tmp_path / "wrong-pin", {name: legacy})


@pytest.mark.parametrize("case", ["renamed", "changed", "missing", "collision", "duplicate", "mixed"])
def test_incomplete_or_ambiguous_input_is_rejected(tmp_path, case):
    pins = {"a": sha(b"one"), "b": sha(b"two")}
    entries = [("full/a", b"one"), ("full/b", b"two")]
    if case == "renamed":
        entries[0] = ("full/A", b"one")
    elif case == "changed":
        entries[0] = ("full/a", b"new")
    elif case == "missing":
        entries.pop()
    elif case == "collision":
        (tmp_path / "b").write_bytes(b"program")
    elif case == "duplicate":
        entries.append(("full/A", b"one"))
    elif case == "mixed":
        entries[0] = ("other/a", b"one")
    with models(entries) as archive, pytest.raises(ValueError):
        featured.stage_models(archive, tmp_path, pins)
    if case == "collision":
        assert (tmp_path / "b").read_bytes() == b"program"


@pytest.mark.parametrize("package", [featured.portable.FULL_EXPERIENCE_DIR, featured.portable.ON_DEMAND_DIR])
@pytest.mark.parametrize("leaf", ["models.sqlite3", "packed-v1", "new.sqlite3", "private.shmodel"])
def test_unapproved_model_database_fails_audit(tmp_path, package, leaf):
    archive = tmp_path / "pack.zip"
    info = zipfile.ZipInfo(f"{package}/stronghold_maa/model_library/{leaf}", featured.portable.NEUTRAL_ZIP_TIME)
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(info, b"altered")
    with pytest.raises(SystemExit):
        featured.portable.audit_release_zip(archive, package, allow_desktop=True)


def test_six_model_manifests_and_advice_are_pinned():
    pins = featured.read_pins()
    assert {Path(n).parent.name for n in pins if n.startswith("stronghold_maa/models/")
            and n.endswith("/manifest.json")} == {
                "alphaark_v040", "alphaark_rain_hs5", "metav3_split_d2",
                "uabq_gf_split", "siracusa_v23", "victoria_v1",
            }
    assert {"stronghold_maa/agent/uabq_gf_runtime.py", "模型自检.cmd", featured.INVENTORY} <= pins.keys()
    guide = featured.guide(featured.portable.FULL_EXPERIENCE_VERSION)
    for item in ("啊噗噜派 0.6", "模型自检.cmd", "联机自动托管", "偏好不可用", "只看本次补测"):
        assert item in guide


@pytest.mark.parametrize("fault", ["none", "modified", "renamed"])
def test_upstream_path_replacement_is_allowed_only_in_the_verified_rebuild_script(tmp_path, fault):
    source = featured.full.MAA / "scripts/build_stronghold_engine.py"
    package = featured.portable.ON_DEMAND_DIR
    archive = tmp_path / "engine.zip"
    leaf = "other.py" if fault == "renamed" else source.name
    name = f"{package}/stronghold_maa/engine_build/{leaf}"
    data = source.read_bytes() + (b"\n# other build\n" if fault == "modified" else b"")
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(zipfile.ZipInfo(name, featured.portable.NEUTRAL_ZIP_TIME), data)
    if fault == "none":
        featured.portable.audit_release_zip(archive, package, allow_desktop=True)
    else:
        with pytest.raises(SystemExit):
            featured.portable.audit_release_zip(archive, package, allow_desktop=True)
