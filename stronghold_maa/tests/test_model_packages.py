"""The local exchange format must not depend on a GitHub catalog or game."""
import io
import json
from pathlib import Path
import stat
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import model_adapters, model_catalog, model_upload
from agent.model_catalog import ModelError, digest
from agent.model_library import ModelLibrary
from agent.model_packages import check_package, pack_onnx, read_package
from policy_fixture import policy_bytes


@pytest.fixture
def package(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(model_catalog, "download", lambda *a: pytest.fail("network not expected"))
    policy = tmp_path / "训练.onnx"
    policy.write_bytes(policy_bytes())
    (tmp_path / "训练.pt").write_bytes(b"private")
    (tmp_path / "run.py").write_text("private")
    output = tmp_path / "v1.shmodel"
    sha = pack_onnx(policy, output, "demo", "v1", "演示", "作者的说明", "作者")
    assert sha == digest(output)
    return output


def test_package_is_reproducible_and_never_overwrites(package, tmp_path):
    policy = tmp_path / "训练.onnx"
    other = tmp_path / "v1-copy.shmodel"
    pack_onnx(policy, other, "demo", "v1", "演示", "作者的说明", "作者")
    assert package.read_bytes() == other.read_bytes()
    with zipfile.ZipFile(package) as zf:
        assert set(zf.namelist()) == {"model.json", "model.onnx"}
        assert str(tmp_path).encode() not in zf.read("model.json")
    with pytest.raises(ModelError, match="尚不存在"):
        pack_onnx(policy, package, "new", "v2")
    assert digest(package) == digest(other)


def test_check_then_import_and_revert_across_interfaces(package, tmp_path):
    lib = ModelLibrary(tmp_path / "program")
    report = check_package(package, digest(package))
    assert not lib.db.exists()
    assert report["interface"]["encoder"] == "V8"
    assert report["id"] == "local_demo" and report["author"] == "作者"
    with pytest.raises(ModelError, match="摘要"):
        lib.import_package(package, "0" * 64)
    lib.import_package(package, report["sha256"])
    policy = tmp_path / "训练.onnx"
    policy.write_bytes(policy_bytes(879, 28, 9))
    second = tmp_path / "v2.shmodel"
    pack_onnx(policy, second, "demo", "v2", "改版")
    lib.import_package(second)
    row = lib.list()["models"][0]
    assert row["versions"] == ["v2", "v1"] and not row["published"]
    assert row["interface"]["encoder"] == "V6"
    lib.use(report["id"], "v1")
    lib.verify(report["id"])
    restored = lib.list()["models"][0]
    assert restored["author"] == "作者" and restored["name"] == "演示"
    assert restored["interface"] == report["interface"]
    assert (lib.models / "local_demo.onnx").read_bytes() == policy_bytes()


def test_preview_inspects_only_metadata_and_binds_the_file(package, monkeypatch, tmp_path):
    monkeypatch.setattr(model_adapters, "validate", lambda *a: pytest.fail("inference during preview"))
    summary = model_upload.preview_package(package)
    assert summary["files"] == ["local_demo.onnx"] and summary["id"] == "local_demo"
    package.write_bytes(package.read_bytes() + b"changed")
    with pytest.raises(ModelError, match="摘要"):
        read_package(package, tmp_path, summary["sha256"])
    assert not (tmp_path / "local_demo.onnx").exists()


@pytest.mark.parametrize("issue", [
    "extra", "traversal", "link", "damaged", "forged", "game", "engine", "duplicate", "flag",
    "bad-id", "invalid-hash", "oversize", "missing", "nested", "control", "json-duplicate",
])
def test_invalid_packages_fail_before_inference(package, tmp_path, issue, monkeypatch):
    monkeypatch.setattr(model_adapters, "validate", lambda *a: pytest.fail("unsafe model reached ORT"))
    with zipfile.ZipFile(package) as z:
        model = z.read("model.onnx")
        manifest = json.loads(z.read("model.json"))
    if issue == "game":
        manifest["game"] = "other"
    elif issue == "engine":
        manifest["adapter"] = "alphaark"
    elif issue == "flag":
        manifest["launch"] = "run.py"
    elif issue == "bad-id":
        manifest["id"] = "../escape"
    elif issue == "forged":
        manifest["files"]["model.onnx"] = "0" * 64
    elif issue == "invalid-hash":
        manifest["files"]["model.onnx"] = {}
    elif issue == "nested":
        manifest["files"]["../payload"] = "0" * 64
    elif issue == "control":
        manifest["name"] = "隐藏\u202e文件"
    raw = json.dumps(manifest).encode()
    if issue == "json-duplicate":
        raw = b'{"schema":1,' + raw[1:]
    if issue == "oversize":
        raw += b" " * 8192
    with zipfile.ZipFile(package, "w") as z:
        z.writestr("model.json", raw)
        if issue != "missing":
            info = zipfile.ZipInfo("model.onnx")
            if issue == "link":
                info.external_attr = stat.S_IFLNK << 16
            z.writestr(info, model if issue != "damaged" else b"bad")
        if issue == "extra":
            z.writestr("launch.exe", b"no")
        if issue == "traversal":
            z.writestr("../escape", b"no")
        if issue == "duplicate":
            with pytest.warns(UserWarning):
                z.writestr("model.onnx", model)
    lib = ModelLibrary(tmp_path / "program")
    with pytest.raises(ModelError):
        lib.import_package(package)
    assert not lib.models.exists()
    assert not lib.onnx_entries()
    assert not (tmp_path / "escape").exists()


def test_upload_accepts_only_declared_fixed_file_slots():
    header = dict(kind="onnx", id="mine", name="自用", version="1", sizes=[1, 2, 3])
    body = json.dumps(header).encode() + b"\nabbccc"
    with model_upload.receive(io.BytesIO(body), len(body), preview=False) as (path, meta):
        assert meta == header
        assert path.read_bytes() == b"a"
        assert path.with_suffix(".facing.npz").read_bytes() == b"bb"
        assert path.with_suffix(".item.npz").read_bytes() == b"ccc"
    assert not path.exists()
    for change in ({"path": "x"}, {"sizes": [1, 0, 5]}, {"sizes": [True, 2, 3]},
                   {"sizes": [2, 4, 1]}, {"sizes": [6]}, {"sizes": [6, -1, 1]}):
        raw = json.dumps(header | change).encode() + b"\nabbccc"
        with pytest.raises(ModelError):
            with model_upload.receive(io.BytesIO(raw), len(raw), preview=False):
                pytest.fail("bad upload accepted")
    with pytest.raises(ModelError, match="中断"):
        with model_upload.receive(io.BytesIO(body[:-1]), len(body), preview=False):
            pytest.fail("truncated upload accepted")
