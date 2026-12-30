"""Combine a verified on-demand release and its public catalog for offline distribution.

Never copy a user's working tree, logs, settings or training directories.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile

MAA = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAA), str(MAA.parent / "stronghold_rl_ai")]

from agent.model_catalog import BOOTSTRAP_SHA256, GAME, digest, parse_catalog, require
from agent.model_library import ModelLibrary
from agent.model_community import ALPHAARK_COMPAT_PACK_ID, COMMUNITY_NATIVE_PACK_MAP
from agent.model_feeds import ModelFeeds, parse_community_installable, parse_runners_manifest
from agent.model_registry import ARCHIVED_NATIVE_IDS, NATIVE_PROFILES, package_profiles
from agent.portable_assets import package_files


FULL_COMMUNITY = {k: v for k, v in COMMUNITY_NATIVE_PACK_MAP.items() if v not in ARCHIVED_NATIVE_IDS}

# Pin the exact public manifests used for this release. Reproducible packaging
# must not pick up new or unrelated entries from a working model directory.
WEIGHTS_SHA = "b50bd35d7047bf9a791e1ce2caa9a94b8f02c6625af283e9734822fdf1050a1d"
RUNNERS_SHA = "6aaee734ac4045bb4714c0a46ac4c4e76550431ca91f34f353c7d52ad4611c23"


def check_community(inputs: Path) -> tuple[bytes, dict]:
    raw = (inputs / "weights_manifest.json").read_bytes()
    info = (inputs / "runners_manifest.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == WEIGHTS_SHA and
            hashlib.sha256(info).hexdigest() == RUNNERS_SHA, "社区目录与本次发布基准不一致")
    _, packs = parse_community_installable(raw)
    _, runners = parse_runners_manifest(info)
    for key in FULL_COMMUNITY:
        pack = packs[key]
        require(pack["auto_download"] and pack["files"], "社区权重缺少发布许可或文件")
        for file in pack["files"]:
            path = inputs / key / file["local_relpath"]
            require(path.is_file() and digest(path) == file["sha256"], f"社区权重校验失败 {key}/{path.name}")
    for item in runners.values():
        for field, sha in (("asset", "sha256"), ("source_asset", "source_sha256")):
            path = inputs / item[field]
            require(path.is_file() and digest(path) == item[sha], f"运行器或对应源码校验失败 {path.name}")
    return raw, runners


@contextmanager
def community_inputs(folder: Path):
    keys = ("STRONGHOLD_COMMUNITY_CACHE_DIR", "STRONGHOLD_COMMUNITY_RUNNERS_DIR")
    original = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update({key: str(folder.resolve()) for key in keys})
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def community_sources(inputs: Path, runners: dict, tmp: Path) -> dict[str, Path]:
    # Keep the exact engine, adapter, vendored dependencies and upstream notices.
    # Only replace the packaging helper's machine-specific defaults.
    files = {"weights_manifest.json": inputs / "weights_manifest.json",
             "upstream-runners.json": inputs / "runners_manifest.json"}
    for item in runners.values():
        name = item["source_asset"]
        with zipfile.ZipFile(inputs / name) as src, zipfile.ZipFile(
                tmp / name, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as dst:
            require({"LICENSE", "NOTICE.md", "BUILD.txt", "build_community_runners.py"}
                    <= set(src.namelist()), "社区运行器源码不完整")
            for entry in src.infolist():
                payload = src.read(entry)
                if entry.filename == "build_community_runners.py":
                    payload = Path(__file__).with_name(entry.filename).read_bytes()
                dst.writestr(entry, payload)
        files[name] = tmp / name
    credit = tmp / "社区模型说明.md"
    credit.write_text(
        "# 社区模型与对应源码\n\n"
        "- [JayziLi / Siracusa AI](https://github.com/JayziLi/siracusa-ai/tree/e2fac1ba31b8ca6428cb7bc213f12292f289c4b4) 提供叙拉古 V23 和维多利亚 V1。来源与署名见 Siracusa-AI-source.zip 中的 NOTICE.md。\n"
        "- [jiyideshenke / AlphaArk Cond](https://github.com/jiyideshenke/alpha-ark-cond/releases/tag/econ-v0.3.1-cond) 提供通用条件版，基于 [Archettto / AlphaArk](https://github.com/Archettto/alpha-ark) 续训，使用原版摆位网络。详见 AlphaArk-cond-source.zip 内的 NOTICE.md 和模型目录的 MODEL_CARD.md。\n"
        "- 三套权重原样收录，采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，限非商业用途。游戏素材归各自权利人。\n"
        "- 统一 Windows CPU 引擎以 GPL-3.0-or-later 提供。对应源码、适配改动、许可和编译说明随附。"
        "源码包内仅将构建脚本的本机默认值改为通用路径。upstream-runners.json 记录上游归档原始摘要。\n",
        encoding="utf8")
    files[credit.name] = credit
    return {"模型许可/社区/" + name: path for name, path in files.items()}


def check_program(archive: zipfile.ZipFile, version: str) -> dict[str, zipfile.ZipInfo]:
    files = {}
    seen = set()
    for entry in archive.infolist():
        top, _, name = entry.filename.partition("/")
        require(top == f"StrongholdAI-V{version}-OnDemand-Portable", "便携版根目录或版本有误")
        if entry.is_dir():
            continue
        path = PurePosixPath(name)
        require(name and path.as_posix() == name and not path.is_absolute() and ".." not in path.parts
                and ":" not in name and "\\" not in name and name.casefold() not in seen
                and entry.external_attr >> 28 != 10, "便携包内存在不安全或重复的文件名")
        seen.add(name.casefold())
        require(not name.casefold().startswith(("stronghold_maa/models/", "stronghold_maa/model_library/",
                                                "stronghold_maa/debug/")), "请使用空白按需版")
        files[name] = entry
    require({"runtime/python/python.exe", "stronghold_maa/models.on-demand", "离线自检.bat",
             "启动桌面端控制台.bat", "使用说明.md", "stronghold_maa/VERSION"} <= files.keys()
            and archive.read(files["stronghold_maa/VERSION"]).strip() == version.encode(),
            "请选择相符的按需便携版")
    return files


def stage_v040(lib: ModelLibrary, model: Path) -> None:
    """Register a pinned local release alongside the signed catalogs without modifying them."""
    from agent import alphaark_v040 as aa

    item = aa.library_item(model)
    with tempfile.TemporaryDirectory(dir=lib.home) as tmp:
        # The transactional installer consumes its staging files. Never give
        # it the original input or an existing player's installation.
        incoming = Path(tmp)
        for name in item["files"]:
            dest = incoming / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model / name.removeprefix(aa.ID + "/"), dest)
        with lib.writing() as db:
            lib.activate(db, aa.ID, item, source=incoming)
        lib.verify(aa.ID)


def stage(root: Path, assets: Path, doc: dict, community: Path | None = None,
          alphaark_v040: Path | None = None) -> dict[str, Path]:
    """Only emit a fresh registry, validated model files and their rollback objects."""
    lib = ModelLibrary(root)
    require(not root.exists(), "需使用全新的模型目录")
    root.mkdir()
    files = {}
    expected = {key for key in doc["models"] if not lib.hidden(key)}
    for key, item in doc["models"].items():
        if key not in expected:
            continue
        lib.install(key, assets)
        lib.verify(key)
        print("已安装并校验", item["name"], flush=True)
    if community is not None:
        raw, runners = check_community(community)
        feeds = ModelFeeds(lib)
        feeds._save("official", (assets / "catalog.json").read_bytes())
        feeds._save("community", raw)
        with community_inputs(community):
            for pack in FULL_COMMUNITY:
                print(lib.community_install(pack), flush=True)
                lib.community_verify(pack)
        expected.update(FULL_COMMUNITY.values())
        if alphaark_v040 is not None:
            from agent.siracusa_placement import LEADERS
            for rel, sha in LEADERS.items():
                path = lib.models / "siracusa_v23" / rel
                require(path.is_file() and digest(path) == sha,
                        f"叙拉古缺少首领摆位 {rel}，请补全离线构建目录")
        require(feeds.acknowledge("community", feeds.snapshot()["tokens"]["community"]),
                "无法登记社区清单基准")
        files.update(community_sources(community, runners, root.parent))
    if alphaark_v040 is not None and "alphaark_v040" not in expected:
        stage_v040(lib, alphaark_v040)
        expected.add("alphaark_v040")
    rows = lib.list()["models"]
    require({r["id"] for r in rows} == expected and all(
        row["profiles"] and row["installed"] == row["version"] and not row["download_bytes"]
        for row in rows), "预装模型或缓存不完整")
    with lib.connect() as db:
        active = lib.active(db)
        require(lib.catalog(db) == doc and active.keys() == expected
                and not db.execute("SELECT 1 FROM pending").fetchone()
                and db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "数据库校验失败")
        for item in active.values():
            for name, sha in item["files"].items():
                require(digest(lib.models / name) == sha and lib.cached(sha), f"模型或缓存损坏 {name}")
        files.update(package_files(root, active))
        db.execute("VACUUM")
    files["stronghold_maa/model_library/models.sqlite3"] = lib.db
    return files


def guide(version: str, doc: dict, *, community: bool = False) -> str:
    models = {key: item for key, item in doc["models"].items() if key not in ARCHIVED_NATIVE_IDS}
    if "unified_metav3" in models:
        models["unified_metav3"] = dict(models["unified_metav3"],
                                        name=NATIVE_PROFILES["unified_metav3"].display_name)
    official = len(models)
    if community:
        models.update({key: {"name": NATIVE_PROFILES[key].display_name, "adapter": "alphaark"}
                       for key in FULL_COMMUNITY.values()})
    ids = [profile["id"] for key, m in models.items() for profile in package_profiles(key, m["adapter"])]
    count = len(ids)
    entries = "\n".join(f"  · {item['name']}" for item in models.values())
    detail = (f"\n其中 {official} 个正式包、{len(models) - official} 个社区包。所有配置单人、联机通用。"
              "\n叙拉古 V23 固定铃兰并按回合切换摆位，维多利亚 V1 固定变形者集群。维多利亚以模拟评测为主，请留意实机表现。"
              "\n社区页还会列出非决策类及需独立引擎的项目。启动时自动检查公开模型清单，离线可直接使用已装模型。"
              if community else "")
    return f"""卫戍协议助手 {version} 测试版  |  含模型完整版  |  Windows 64 位  |  游戏 {GAME}

只下载这个 ZIP 就够了。已预装 {len(models)} 个模型包、{count} 个可选配置，首次使用无需联网下载模型。{detail}

1. 请完整解压到新的可写目录，例如 D:\\Games。不要在压缩包里运行，也不要覆盖旧版本。
2. 先双击「离线自检.bat」。通过后双击「启动桌面端控制台.bat」。
3. 打开「模型库」，在已安装模型旁点「选用」。切换单人和联机时沿用所选模型。
4. 首次操作请核对设备、游戏模式和画面识别结果。联机时请先在游戏中选好难度和搜寻方式。
   遇到游戏限制提示请停止托管，按提示处理。使用 AI 识图可以普通启动。
5. 默认使用兼容渲染。退出后可改用「启动桌面端控制台(硬件加速).bat」对照显示效果。

作战台设置

- 点左下角「自动表情」，分别选择联机开场、战斗胜利和失利时发送的表情编号。默认关闭。
- 配有 DirectML 运行库的版本可从「设备与偏好 → GPU 推理加速」先测速度，再选择模块。默认使用 CPU。
- 单人和联机共用「操作偏好 → 高危动作额外屏蔽」，默认开启。目标或刷新结果没核实时，不改卖、下人、换位或改给他人穿装。
- 抓包超时仅复核原动作。卡在选卡时核实原卡后补一次确认。刷新只在确认漏点且按钮可用时补点一次。继续等待本人匹配回执或下一回合，无需将整轮交给 OCR。
- 雷电 14 请在模拟器中打开本地 ADB 调试，选择「雷电 9 / 14（增强截图）」并扫描实例。先做「画面自检」。
- 托管中可单独关闭刷角标。关闭自动连打会同时关闭刷角标，本局结束后停在战报页。
- 「缪尔赛思买后即卖」默认开启，含免费领取。仅卖出本次确认新增的普通干员。已有同名干员、精锐和即将合成的第三张会保留。郁金香须经本局协议确认是她的补位才适用。
- 「设备与偏好 → 准备前复核」默认关闭。开启后可设置 1% 到 100% 的门槛及允许替代准备的动作。日志上方可查看战斗建议和托管的决策顺序。

已安装的模型
{entries}

经济与摆位可以分别选择。支持的通用模型会优先选用已安装的 GenRS5。选「跟随经济模型」可恢复原配。
首次启动会校验预装文件并创建本机链接。不支持硬链接的磁盘会改用复制。
使用已安装的模型无需点击「检查更新」。程序和模型分别更新，按需安装版需要另行安装模型。
备份请同时保留 stronghold_maa 下的 models、weights 和 model_library。自定义权重请通过工作台导入，勿直接覆盖原文件。
本版做了离线测试。程序未做代码签名，请核对来源。仅供个人学习交流，模型禁止商用。
使用前请阅读使用说明.md、NOTICE.md 和 模型许可 目录中的文件。
"""


def reuse_included_sources(src: zipfile.ZipFile, original: dict, extra: dict[str, Path]) -> None:
    """Avoid a second copy of community sources when the program already ships them."""
    for filename in ("AlphaArk-cond-source.zip", "Siracusa-AI-source.zip"):
        old_name = "模型许可/社区/" + filename
        existing = original.get("stronghold_maa/alphaark/sources/" + filename)
        if existing is None or old_name not in extra:
            continue
        with src.open(existing) as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest(extra[old_name]),
                    "社区源码和程序内附源码不同")
        del extra[old_name]


def build(program: Path, assets: Path, notices: Path, out: Path, community: Path | None = None,
          alphaark_v040: Path | None = None) -> Path:
    version = (MAA / "VERSION").read_text("ascii").strip()
    require(program.with_suffix(".zip.sha256").read_text("utf8").split()
            == [digest(program), program.name], "按需便携包校验失败")
    raw = (assets / "catalog.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BOOTSTRAP_SHA256, "请使用本版本内置校验的公开目录")
    doc = parse_catalog(raw)
    if __package__:
        from . import release_check
    else:
        import release_check
    head = release_check.require_sources()
    release_check.verify_archive(program, head)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"StrongholdAI-V{version}-FullExperience-Portable-win64.zip"
    receipt = target.with_suffix(".zip.sha256")
    require(not target.exists() and not receipt.exists(), "请选择新的输出目录")
    prefix = f"StrongholdAI-V{version}-FullExperience-Portable/"
    with tempfile.TemporaryDirectory(prefix="full-", dir=out) as tmp, zipfile.ZipFile(program) as src:
        tmp = Path(tmp)
        original = check_program(src, version)
        if alphaark_v040 is None and (MAA / "models/alphaark_v040/manifest.json").is_file():
            alphaark_v040 = MAA / "models/alphaark_v040"
        extra = stage(tmp / "stronghold_maa", assets, doc, community, alphaark_v040)
        reuse_included_sources(src, original, extra)
        extra.update({"模型许可/" + name: notices / name for name in ("LICENSE", "NOTICE.md")})
        extra["模型许可/catalog.json"] = assets / "catalog.json"
        extra["模型许可/build_full_portable.py"] = Path(__file__)
        extra["模型许可/release_check.py"] = Path(release_check.__file__)
        marker = "stronghold_maa/models.preinstalled"
        require(not original.keys() & extra.keys() and "先读我.txt" not in original
                and marker not in original, "整合包文件冲突")
        visible = dict(doc["models"])
        if alphaark_v040 is not None:
            visible["alphaark_v040"] = dict(name=NATIVE_PROFILES["alphaark_v040"].display_name, adapter="alphaark")
        text = guide(version, dict(doc, models=visible), community=community is not None)
        if alphaark_v040 is not None:
            text += ("\n本包另含 AlphaArk v0.4.0，单人和联机共用经济与摆位权重。"
                     "上游权重按 CC BY-NC 4.0 授权，许可和署名见 models/alphaark_v040/NOTICE.md。\n")
        docs = src.read(original.pop("使用说明.md")).decode("utf-8-sig").replace("\r\n", "\n")
        require("## 许可与源码" in docs, "原版缺少许可说明")
        text_md = "# " + text + "\n## 许可与源码" + docs.split("## 许可与源码", 1)[1]
        path = tmp / target.name
        with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, compresslevel=4) as dst:
            dst.writestr(prefix + marker, b"1\n")
            for name, body in [("先读我.txt", text), ("使用说明.md", text_md)]:
                dst.writestr(prefix + name, body.replace("\n", "\r\n").encode("utf-8-sig"))
            for name, entry in original.items():
                with src.open(entry) as stream, dst.open(prefix + name, "w") as result:
                    shutil.copyfileobj(stream, result, 1024 * 1024)
            for name, file in sorted(extra.items()):
                dst.write(file, prefix + name)
        checksum = digest(path)
        release_check.verify_archive(path, head)
        release_check.require_sources(expected=head)
        path.rename(target)
        receipt.write_text(f"{checksum}  {target.name}\n", encoding="utf8", newline="\n")
    print(target.name, target.stat().st_size, checksum)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("program", "assets", "notices", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--community", type=Path, help="已核验的社区权重、运行器及源码所在目录")
    parser.add_argument("--alphaark-v040", type=Path, help="AlphaArk v0.4.0 的已核验数据目录")
    build(**vars(parser.parse_args()))
