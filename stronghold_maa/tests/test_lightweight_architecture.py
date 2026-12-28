"""阶段 6 集成测试：轻量级 Edge 外壳（零 PySide6）与工作台体积体检/硬链接安全瘦身。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.slim_workbench import (  # noqa: E402
    analyze_footprint,
    clean_qt_debug_resources,
    deduplicate_models_hardlink,
    restore_independent_model_copies,
)
import desktop_app  # noqa: E402
import web_ui  # noqa: E402


def test_desktop_app_light_shell_headless_without_pyside6(monkeypatch: pytest.MonkeyPatch) -> None:
    """--light --headless 必须完全不导入 PySide6 也能通过健康自检并干净停服。"""
    import builtins

    real_import = builtins.__import__

    def _forbid_pyside(name: str, *args, **kwargs):
        if name.startswith("PySide6"):
            raise AssertionError("轻量极速模式禁止导入 PySide6")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_pyside)
    rc = desktop_app.main(["--light", "--headless", "--port", "0"])
    assert rc == 0


def test_desktop_app_shell_cli_args() -> None:
    parser = desktop_app._build_arg_parser()
    args_light = parser.parse_args(["--light"])
    assert args_light.light is True
    args_shell = parser.parse_args(["--shell", "edge"])
    assert args_shell.shell == "edge"


def test_slim_workbench_dedup_restore_and_qt_debug_clean(tmp_path: Path) -> None:
    """验证真实物理体积统计、SHA-256 硬链接去重、还原独立副本与 Qt 调试包清理。"""
    workspace = tmp_path / "workbench"
    maa = workspace / "stronghold_maa"
    (maa / "models" / "pack_a").mkdir(parents=True)
    (maa / "models" / "pack_b").mkdir(parents=True)
    (maa / "model_library" / "objects").mkdir(parents=True)
    qt_res = workspace / "runtime" / "python" / "Lib" / "site-packages" / "PySide6" / "resources"
    qt_res.mkdir(parents=True)

    blob = b"STRONGHOLD_TEST_BINARY_PAYLOAD_" * (32 * 1024)  # 约 1 MB
    sha = hashlib.sha256(blob).hexdigest()
    f_obj = maa / "model_library" / "objects" / sha
    f_a = maa / "models" / "pack_a" / "alphaark_cpu.exe"
    f_b = maa / "models" / "pack_b" / "alphaark_cpu.exe"
    f_obj.write_bytes(blob)
    f_a.write_bytes(blob)
    f_b.write_bytes(blob)

    debug_pak = qt_res / "qtwebengine_devtools_resources.debug.pak"
    debug_pak.write_bytes(b"D" * (2 * 1024 * 1024))  # 2 MB

    before = analyze_footprint(maa)
    assert before["ok"] is True
    assert before["duplicate_groups"] == 1
    assert before["duplicate_waste_mb"] >= 1.8
    assert before["qt_debug_pak_mb"] >= 1.9

    # 先 dry-run，绝不改动 inode
    dry = deduplicate_models_hardlink(maa, dry_run=True)
    assert dry["dry_run"] is True and dry["linked_files"] == 2
    assert f_a.lstat().st_ino != f_obj.lstat().st_ino

    # 真正执行硬链接去重
    real = deduplicate_models_hardlink(maa, dry_run=False)
    assert real["linked_files"] == 2
    assert f_a.lstat().st_ino == f_obj.lstat().st_ino
    assert f_b.lstat().st_ino == f_obj.lstat().st_ino
    assert hashlib.sha256(f_a.read_bytes()).hexdigest() == sha

    # 去重后再次体检：重复浪费归零
    after = analyze_footprint(maa)
    assert after["duplicate_groups"] == 0
    assert after["duplicate_waste_mb"] == 0.0
    assert after["total_mb"] < before["total_mb"]

    # 一键还原独立副本
    restored = restore_independent_model_copies(maa)
    assert restored["restored_files"] == 2
    assert f_a.lstat().st_ino != f_obj.lstat().st_ino
    assert hashlib.sha256(f_a.read_bytes()).hexdigest() == sha

    # 清理 Qt 调试包
    c_dry = clean_qt_debug_resources(maa, dry_run=True)
    assert c_dry["removed"] and debug_pak.is_file()
    c_real = clean_qt_debug_resources(maa, dry_run=False)
    assert c_real["removed"] and not debug_pak.is_file()


def test_slim_web_api_and_ui() -> None:
    ctrl = web_ui.StrongholdWebController(ROOT)
    ok, code, res = ctrl.run_workbench_dedup({"dry_run": True})
    assert ok is True and code == 200 and res["dry_run"] is True

    html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "ui" / "console.js").read_text(encoding="utf-8")
    assert 'id="secSlimWorkbench"' in html
    assert 'id="btnAnalyzeSlim"' in html
    assert 'id="btnDedupModels"' in html
    assert 'id="btnCleanQtDebug"' in html
    assert 'id="slimActionStatus"' in html and 'role="status"' in html
    assert "async function analyzeWorkbenchSlim()" in js
    assert "async function runModelHardlinkDedup()" in js
