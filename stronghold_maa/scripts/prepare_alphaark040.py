# SPDX-License-Identifier: GPL-3.0-or-later
"""从固定的上游 Git 对象和旧源码包的离线依赖生成 0.4.0 构建输入及模型目录。"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
import subprocess
import zipfile

COMMIT = "74913c77c39fb62aa1d7f22954b843c08bc1e6d1"
VENDOR = "ff8cfc6344fef13f61594439b80285fb151fa14274c2e7e6f48a3e39dd14a66d"


def tree(upstream: Path, *names: str) -> dict[str, bytes]:
    # Read the pinned objects, independent of sparse checkouts and Windows CRLF.
    raw = subprocess.check_output(
        ["git", "--no-replace-objects", "-c", "core.autocrlf=false", "archive",
         "--format=zip", COMMIT, "--", *names], cwd=upstream,
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as src:
        return {name: src.read(name) for name in src.namelist() if not name.endswith("/")}


def sources(upstream: Path, vendor: Path, output: Path) -> None:
    raw = vendor.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VENDOR:
        raise ValueError("需要工作台原有的 AlphaArk 离线源码包")
    files = tree(upstream, "engine/src", "engine/Cargo.toml", "engine/Cargo.lock",
                 "engine/FRONTEND.md", "engine/PREPFIN.md", "LICENSE", "NOTICE.md", "README.md")
    with zipfile.ZipFile(io.BytesIO(raw)) as old:
        for n in old.namelist():
            if n.startswith("vendor/") or n in ("upstream-LICENSE", "upstream-NOTICE.md", "workbench-NOTICE.md"):
                files[n] = old.read(n)
    files["UPSTREAM.txt"] = f"https://github.com/Archettto/alpha-ark/tree/{COMMIT}\n".encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x") as dest:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            dest.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)



WEIGHTS = {
    "econ-v0.4.0": "fff9ab4cd64867fc10311d0bebe95e0bcd771b8488c649d2595e3241e853af3f",
    "econ-v0.4.0.json": "38fc2d6619bb91cce96203ab951a26ac0dee55e8ebf788a4f21ebe04c718064a",
    "placement-v0.3.0.genrs": "b3a5b983090815574388e5d53534c6b194c93095cae14b90e76d66c655e1fca6",
    "layer-table-solo-v0.4.0.json": "9e9f966c00b864904a034e309aeae354ea1d2319c762d2eebbfe169f7aaca17f",
    "layer-table-coop-v0.4.0.json": "cdf89a7395c4b94a81dde5e4c9d543aff952c3bfc50193d8f436bc100aa7f596",
}


def data_files(upstream: Path, assets: Path) -> dict[str, bytes]:
    # The pinned patch adds complete data files (no context or deleted lines).
    # Never invoke a shell script from a checkout or a model archive.
    base = "training/econ/versions/v3_1_1/"
    files = tree(upstream, base, "LICENSE", "NOTICE.md", "data/sp-data.patch",
                 "data/simdata_v3_1_1_diy_p1.json", "data/loadout_v3_1_1.json",
                 "data/bossrules_mode_multi_abyss.json", "data/pool/diy_pool.json",
                 "engine/tables_v3_1_1.json", "engine/diy_v3_1_1.json",
                 "training/econ/full/enemy_buffs_single20.json",
                 "training/econ/full/enemy_buffs_multi_abyss.json")
    patch = files.pop("data/sp-data.patch")
    result = {n if n.startswith(base) else Path(n).name: raw for n, raw in files.items()}
    for part in patch.split(b"diff --git ")[1:]:
        header, body = part.split(b"\n@@ ", 1)
        new = header.split(b"\n+++ b/data/versions/act3autochess-v3_1_1/", 1)[1].decode("ascii")
        if not (new.endswith(".json") and new[:-5].isidentifier()):
            raise ValueError("意外的上游数据路径")
        additions = body.split(b" @@\n", 1)[1]
        end = b"\n\\ No newline at end of file\n"
        raw = additions.removesuffix(end).splitlines(keepends=True)
        if not all(x.startswith(b"+") for x in raw):
            raise ValueError("上游数据不再是完整文件")
        result["data/" + new] = b"".join(x[1:] for x in raw)
    for name, digest in WEIGHTS.items():
        p = assets / name
        if p.stat().st_size > 32 * 1024 * 1024:
            raise ValueError(f"文件过大 {name}")
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"上游权重校验失败 {name}")
        result[name] = data
    return result


def model(upstream: Path, assets: Path, output: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent import alphaark_v040, engine_profiles
    from agent.model_registry import ALPHAARK_V040_ID

    files = data_files(upstream, assets)
    files[engine_profiles.PROFILE] = engine_profiles.descriptor(ALPHAARK_V040_ID)
    manifest = dict(variant=ALPHAARK_V040_ID, commit=COMMIT, api=1,
                    sha256={n: hashlib.sha256(b).hexdigest() for n, b in sorted(files.items())})
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    if hashlib.sha256(files["manifest.json"]).hexdigest() != alphaark_v040.MANIFEST_SHA256:
        raise ValueError("AlphaArk 0.4.0 数据清单与运行时不一致")
    dest = output / ALPHAARK_V040_ID
    dest.mkdir(parents=True, exist_ok=False)
    for n, raw in files.items():
        (dest / n).parent.mkdir(parents=True, exist_ok=True)
        (dest / n).write_bytes(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, help="生成构建源码包时提供旧版 AlphaArk-source.zip")
    parser.add_argument("--assets", type=Path, help="生成数据模型时提供官方 v0.4.0 的五个文件")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.vendor or args.assets):
        parser.error("至少提供 --vendor 或 --assets")
    if args.vendor:
        sources(args.upstream, args.vendor, args.out / "AlphaArk-source.zip")
    if args.assets:
        model(args.upstream, args.assets, args.out)


if __name__ == "__main__":
    main()
