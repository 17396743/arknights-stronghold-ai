"""The group package is built from published files, never an existing installation."""
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import build_full_portable as bundle


VERSION = bundle.MAA.joinpath("VERSION").read_text("ascii").strip()


def fixture_zip(extra=""):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        top = f"StrongholdAI-V{VERSION}-OnDemand-Portable/"
        for name in ("runtime/python/python.exe", "stronghold_maa/models.on-demand", "离线自检.bat",
                     "启动桌面端控制台.bat", "使用说明.md", "stronghold_maa/VERSION"):
            archive.writestr(top + name, VERSION if name.endswith("VERSION") else b"")
        if extra:
            archive.writestr(top + extra, b"unexpected")
    return buffer.getvalue()


@pytest.mark.parametrize("extra", [
    "stronghold_maa/models/secret.onnx", "stronghold_maa/Model_Library/models.sqlite3",
    "stronghold_maa/debug/log.txt", "../escape.txt", "C:/escape", "x\\..\\escape",
    "stronghold_maa/version",
])
def test_reject_local_or_unsafe_archive(extra):
    with zipfile.ZipFile(io.BytesIO(fixture_zip(extra))) as archive, pytest.raises(ValueError):
        bundle.check_program(archive, VERSION)


def test_version_and_instructions():
    with zipfile.ZipFile(io.BytesIO(fixture_zip())) as archive:
        assert len(bundle.check_program(archive, VERSION)) == 6
        with pytest.raises(ValueError):
            bundle.check_program(archive, "0.0.0")
    doc = {"models": {"metav3_split_d2": {"name": "MetaV3-Split D2", "adapter": "alphaark"}}}
    text = bundle.guide(VERSION, doc)
    assert "1 个模型包、1 个可选配置" in text and "无需联网" in text and "离线自检.bat" in text
    for term in ("雷电 9 / 14", "缪尔赛思买后即卖", "准备前复核", "决策顺序", "关闭自动连打"):
        assert term in text


def test_refuse_untrusted_inputs_before_model_loading(tmp_path):
    program = tmp_path / "portable.zip"
    program.write_bytes(fixture_zip())
    sums = program.with_suffix(".zip.sha256")
    out = tmp_path / "out"
    sums.write_text("0" * 64 + "  portable.zip", encoding="utf8")
    with pytest.raises(ValueError, match="便携包校验失败"):
        bundle.build(program, tmp_path, tmp_path, out)
    sums.write_text(hashlib.sha256(program.read_bytes()).hexdigest() + "  portable.zip", encoding="utf8")
    (tmp_path / "catalog.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="公开目录"):
        bundle.build(program, tmp_path, tmp_path, out)
    assert not out.exists()


def test_preinstalled_community_profiles_are_described_separately():
    from agent.model_registry import COMMUNITY_NATIVE_IDS, UNIVERSAL_ALPHAARK_IDS, NATIVE_PROFILES
    assert set(COMMUNITY_NATIVE_IDS) == set(bundle.COMMUNITY_NATIVE_PACK_MAP.values())
    doc = {"models": {v.package_id: {"name": v.display_name, "adapter": "alphaark"}
                      for v in NATIVE_PROFILES.values() if v.listed and v.id not in COMMUNITY_NATIVE_IDS}}
    text = bundle.guide(VERSION, doc, community=True)
    assert "5 个模型包、5 个可选配置" in text
    assert "3 个正式包、2 个社区包" in text and "所有配置单人、联机通用" in text and "仅供单人" not in text
    # Published catalogs from before 0.4.0 remain usable.
    before = {"models": {k: v for k, v in doc["models"].items() if k != "alphaark_v040"}}
    assert "4 个模型包、4 个可选配置" in bundle.guide(VERSION, before, community=True)
    legacy = {"models": {k: v for k, v in before["models"].items() if k != "metav3_split_d2"}}
    older = bundle.guide(VERSION, legacy, community=True)
    assert "3 个模型包、3 个可选配置" in older and "所有配置单人、联机通用" in older
    assert all(NATIVE_PROFILES[k].display_name in text for k in bundle.FULL_COMMUNITY.values())
    assert "通用条件" not in text and "血狼" not in text and "幻雨之秋" in text
    assert {"siracusa_v23", "victoria_v1"} <= set(UNIVERSAL_ALPHAARK_IDS)
    assert len(doc["models"]) == 11


def test_unexpected_community_catalog_is_rejected_before_install(tmp_path):
    (tmp_path / "weights_manifest.json").write_bytes(b"{}")
    (tmp_path / "runners_manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="社区目录"):
        bundle.check_community(tmp_path)


def test_community_inputs_remain_isolated_after_failure(tmp_path, monkeypatch):
    import os
    cache = "STRONGHOLD_COMMUNITY_CACHE_DIR"
    runners = "STRONGHOLD_COMMUNITY_RUNNERS_DIR"
    monkeypatch.setenv(cache, "original")
    monkeypatch.delenv(runners, raising=False)
    with pytest.raises(RuntimeError):
        with bundle.community_inputs(tmp_path):
            assert os.environ[cache] == os.environ[runners] == str(tmp_path.resolve())
            raise RuntimeError("cancel")
    assert os.environ[cache] == "original" and runners not in os.environ
