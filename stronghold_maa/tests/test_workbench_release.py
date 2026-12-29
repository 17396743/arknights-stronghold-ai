"""工作台版本、首次解包、校准与桌面依赖的离线回归。"""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import build_identity as identity
from agent import portable_assets as assets
from scripts import build_portable_release as release


def test_build_matches_code_regardless_of_weights_and_install_location(tmp_path):
    app = tmp_path / "当前版" / "stronghold_maa"
    (app / "ui").mkdir(parents=True)
    (app / "VERSION").write_text("0.8.38")
    (app / "ui/index.html").write_text("test")
    identity.stamp_build(app, tmp_path)
    (app / "user.json").write_text("test")
    (app / "model.bin").write_bytes(b"user")
    info = identity.build_info.__wrapped__(app)
    assert info["state"] == "matched" and info["folder"] == "当前版"
    assert info["version"] == "0.8.38"
    assert info["code_id"] == json.loads((app / "BUILD.json").read_bytes())["code_id"][:10]
    (app / "ui/index.html").write_text("changed")
    assert identity.build_info.__wrapped__(app)["state"] == "changed"
    (app / "BUILD.json").write_text("invalid")
    assert identity.build_info.__wrapped__(app)["state"] == "changed"


def packed(tmp_path):
    home = tmp_path / "model_library"
    (home / "objects").mkdir(parents=True)
    db = home / "installed"
    db.touch()
    sha = hashlib.sha256(b"weights").hexdigest()
    data = {key: {"files": {key + "/sample.bin": sha}} for key in ("foo", "bar")}
    store = SimpleNamespace(root=tmp_path, home=home, db=db, connect=nullcontext, active=lambda _: data)
    src = home / "objects" / sha
    src.write_bytes(b"weights")
    files = assets.package_files(tmp_path, data)
    assert len(files) == 2
    first = tmp_path / "models/bar/sample.bin"
    first.parent.mkdir(parents=True)
    src.rename(first)
    return store, first, tmp_path / "models/foo/sample.bin", src


@pytest.mark.parametrize("copy_only", (True, False))
def test_resume_one_copy_install(tmp_path, monkeypatch, copy_only):
    store, first, second, obj = packed(tmp_path)
    marker = store.home / assets.MARKER
    second.parent.mkdir(parents=True)
    second.write_bytes(b"local edits")
    with pytest.raises(ValueError, match="保留"):
        assets.prepare(store)
    assert marker.exists() and second.read_bytes() == b"local edits"
    second.unlink()
    if copy_only:
        def unsupported(*args):
            raise OSError("unsupported")
        monkeypatch.setattr(assets.os, "link", unsupported)
    assets.prepare(store)
    assert not marker.exists() and obj.read_bytes() == second.read_bytes() == b"weights"
    assert first.samefile(second) != copy_only
    second.unlink()
    assets.prepare(store)
    assert not second.exists(), "没有打包标记时不得重装已移除的对象"


def test_reject_damaged_archive_and_unsafe_object(tmp_path):
    store, first, second, _ = packed(tmp_path)
    first.write_bytes(b"broken")
    with pytest.raises(ValueError, match="损坏"):
        assets.prepare(store)
    assert not second.exists()
    (store.home / assets.MARKER).write_bytes(b"obsolete")
    with pytest.raises(ValueError, match="不一致"):
        assets.prepare(store)
    with pytest.raises(ValueError, match="摘要"):
        assets.layout({"demo": {"files": {"demo/data": "../escape"}}})


def test_portable_has_calibration_and_map_selection_without_editor(tmp_path):
    from web_ui import _map_selection_only

    index = release._stage_workbench(Path(__file__).resolve().parents[1] / "ui", tmp_path)
    assert not (tmp_path / "editor.js").exists()
    assert not any(item in index for item in ("panelEditor", "editor.js", "纠错"))
    for tag in ("btnBuildInfo", "btnExternalEntry", "panelCalibration"):
        assert ('id="' + tag + '"') in index
    assert _map_selection_only({"match": {"map_id": "demo"}})
    assert _map_selection_only({"unlock": ["map_id"]})
    for patch in (None, {"match": {"money": 200}}, {"match": {"map_id": 1}},
                  {"match": {"map_id": "demo"}, "unlock": ["hp"]}, {"unlock": ["map_id", "hp"]}):
        assert not _map_selection_only(patch)


def test_qt_pruning_keeps_desktop_overlay_webengine_and_chinese():
    root = Path("PySide6")
    for rel in ("Qt6Core.dll", "Qt6WebEngineCore.dll", "QtWebEngineWidgets.pyd",
                "plugins/platforms/qwindows.dll", "translations/qtwebengine_locales/zh-CN.pak",
                "translations/qtbase_zh_CN.qm", "QtWebEngineProcess.exe", "Qt6Quick.dll"):
        assert not release._skip_desktop_asset(root / rel, root), rel
    for rel in ("qml", "Qt6SerialPort.dll", "translations/qtwebengine_locales/nl.pak",
                "plugins/sqldrivers", "resources/qtwebengine_devtools_resources.debug.pak"):
        assert release._skip_desktop_asset(root / rel, root), rel


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le"])
def test_standalone_engine_rebuild_rejects_embedded_local_path(tmp_path, encoding):
    from scripts.build_stronghold_engine import validate_offline_binary

    exe = tmp_path / "fixture.exe"
    exe.write_bytes(b"offline engine")
    validate_offline_binary(exe, (tmp_path,))
    exe.write_bytes(str(tmp_path).encode(encoding))
    with pytest.raises(ValueError, match="本机构建路径"):
        validate_offline_binary(exe, (tmp_path,))


def test_device_list_does_not_boot_the_match_process(tmp_path):
    import subprocess
    import sys

    subprocess.run([sys.executable, "-B", "-c", """
import os
import sys
from pathlib import Path
os.environ["STRONGHOLD_TEST_NO_DEVICES"] = "1"
from web_ui import StrongholdWebController
controller = StrongholdWebController(Path(sys.argv[1]))
assert controller.discover_devices()["ok"]
_ = controller.get_meta()
_ = controller.get_overlay_status()
heavy = {"run_live", "agent.main", "agent.vision", "agent.onnx_brain", "onnxruntime", "cv2", "torch"}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
""", str(tmp_path)], cwd=Path(__file__).resolve().parents[1], check=True, timeout=45)
