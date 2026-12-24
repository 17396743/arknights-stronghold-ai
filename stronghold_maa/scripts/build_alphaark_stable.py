"""离线编译并打包原版低换位 AlphaArk 衍生版 models/alphaark_stable/。

严格隔离：
  - 零修改 stronghold_maa/models/alphaark/ 下任何文件；
  - 4 份原版神经网络权重 SHA-256 必须与原版发布完全一致；
  - 使用 stronghold_maa/alphaark/alphaark_cpu.rs（支持请求 JSON 可选防重复换位与 no_link 参数，
    缺省时与原版 100% 行为一致）在纯 ASCII 临时目录离线编译；
  - 编译完成后校验二进制不包含本地构建目录路径，并写出 variant="stable" 的 manifest.json。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

MAA = Path(__file__).resolve().parents[1]
WS = MAA.parent
DEFAULT_SRC = WS / "stronghold_rl_ai" / "runs" / "alpha_verify_01a279ab"
DEFAULT_DEST = MAA / "models" / "alphaark_stable"
PIN = "393a6cae23bc9e83455260c50568ac8325348459"
ASSETS = {
    "econ-v0.3.0": "ada427681431824c859ba67b968232b29745b1d8f49114aec7ba2be34098b131",
    "econ-v0.3.0.json": "b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6",
    "placement-v0.1.0.genrs": "5f449997f31c390c1328ca00ab5b4b262f62efa0a02b05f505e9ab26c34a1c7b",
    "placement-scorer-v0.1.0.bin": "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4",
}
SLUG = "act3autochess-v3_1_1"


def _put(dst: Path, data: bytes) -> None:
    if dst.is_file() and dst.read_bytes() == data:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".new")
    tmp.write_bytes(data)
    tmp.replace(dst)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _prepare(src: Path, work: Path) -> None:
    ark, native = src / "ark", src / "native"
    crate = work / "engine"
    tree = json.loads((src / "ark_tree.json").read_bytes())
    assert tree["sha"] == PIN and not tree["truncated"], "ark_tree.json 校验失败"
    blobs = {x["path"]: x["sha"] for x in tree["tree"] if x["type"] == "blob"}
    for fn in sorted((ark / "engine").rglob("*")):
        if not fn.is_file() or fn.suffix not in (".rs", ".toml", ".lock"):
            continue
        data = fn.read_bytes()
        name = fn.relative_to(ark).as_posix()
        assert blobs[name] == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(), name
        if name.endswith("/remote.rs"):
            data = data.replace(
                b"use std::os::unix::net::UnixStream;",
                b"""// Workbench change 2026-12-16. Windows CPU only, no GPU socket.
use std::fs::File as UnixStream;
fn disabled_server(_: &str) -> std::io::Result<UnixStream> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "Local CPU only"))
}""",
            ).replace(b"UnixStream::connect(&sock)", b"disabled_server(&sock)")
        if name == "engine/src/econ/tables.rs":
            data = data.replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/tables.json")',
                b'"./tables.json"',
            )
            if b"CARGO_MANIFEST_DIR" in data:
                raise RuntimeError("Unexpected absolute table path")
            data = b"// Workbench change 2026-12-16. Use the bundled tables directory.\n" + data
        if name.endswith("/version.rs"):
            data = data.replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/../training/econ/")',
                b'"./training/econ/"',
            ).replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/Stronghold-Protocol/")',
                b'"./upstream/"',
            )
            data = b"// Workbench change 2026-12-16. Resolve runtime data from the isolated runner directory.\n" + data
        _put(work / name, data)

    adapter = MAA / "alphaark" / "alphaark_cpu.rs"
    assert adapter.is_file(), f"缺少 {adapter}"
    _put(crate / "src/bin/alphaark_cpu.rs", adapter.read_bytes())
    for folder in ("vendor", "toolchain"):
        if not (work / folder).exists():
            shutil.copytree(native / folder, work / folder)
    config = b'[source.crates-io]\nreplace-with="local"\n[source.local]\ndirectory="vendor"\n'
    _put(work / ".cargo/config.toml", config)


def _build(work: Path) -> Path:
    gcc = Path(shutil.which("gcc.exe") or "")
    if not gcc.is_file() or "mingw" not in subprocess.check_output(
        [str(gcc), "-dumpmachine"], creationflags=subprocess.CREATE_NO_WINDOW
    ).decode():
        raise RuntimeError("需要 Windows MinGW GCC 工具链")
    tool = work / "toolchain/bin"
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "SYSTEMROOT",
            "COMSPEC",
            "WINDIR",
            "PATHEXT",
            "SYSTEMDRIVE",
            "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE",
        }
    }
    env.update(
        PATH=os.pathsep.join(
            map(str, (tool, gcc.parent, Path(os.environ["WINDIR"]) / "System32", os.environ["WINDIR"]))
        ),
        CARGO_HOME=str(work / "home"),
        CARGO_TARGET_DIR=str(work / "target"),
        CARGO_NET_OFFLINE="true",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_PROFILE_RELEASE_STRIP="symbols",
        CARGO_PROFILE_RELEASE_LTO="off",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="32",
        TEMP=str(work),
        TMP=str(work),
        CC=str(gcc),
        AR=str(gcc.with_name("ar.exe")),
        STRONGHOLD_ALPHAARK_LEGACY="1",
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(
            ("-C", "link-self-contained=yes", f"--remap-path-prefix={work}=.")
        ),
    )
    subprocess.run(
        [str(tool / "cargo.exe"), "build", "--release", "--frozen", "--jobs", "5", "--bin", "alphaark_cpu"],
        cwd=work / "engine",
        env=env,
        stdin=subprocess.DEVNULL,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
    )
    return work / "target/release/alphaark_cpu.exe"


def _install(src: Path, work: Path, built_exe: Path, dst: Path) -> dict[str, str]:
    binary = built_exe.read_bytes().lower()
    for prefix in (str(work), work.as_posix()):
        if any(prefix.lower().encode(codec) in binary for codec in ("utf8", "utf-16-le")):
            raise RuntimeError("alphaark_cpu.exe 包含本地构建目录路径")

    files: dict[str, Path] = {name: src / "models" / name for name in ASSETS}
    if {k: _sha(f) for k, f in files.items()} != ASSETS:
        raise RuntimeError("原版 AlphaArk 权重 SHA-256 校验失败")
    files["alphaark_cpu.exe"] = built_exe

    ark = src / "ark"
    for name in ("tables_v3_1_1.json", "diy_v3_1_1.json"):
        files[name] = ark / "engine" / name
    raw = src / "native/formal_data/data/versions" / SLUG
    assert len(list(raw.glob("*.json"))) == 16, "formal_data json 数量异常"
    for path in raw.glob("*.json"):
        files["data/" + path.name] = path
    econ = ark / "training/econ/versions/v3_1_1"
    for path in econ.rglob("*.json"):
        files[path.relative_to(ark).as_posix()] = path
    for name in ("LICENSE", "NOTICE.md"):
        files[name] = ark / name
        files["upstream-" + name] = src / "up" / name
    files["SHA256SUMS"] = src / "models/SHA256SUMS"
    # The upstream notices are pinned in manifest.json. A local notice must never overwrite them.
    files["workbench-NOTICE.md"] = MAA / "alphaark/NOTICE.md"

    for name, path in files.items():
        _put(dst / name, path.read_bytes())
    _put(dst / "README.md", (MAA / "alphaark/README.md").read_bytes())

    srczip = work / "AlphaArk-stable-source.zip"
    with zipfile.ZipFile(srczip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(MAA / "alphaark" / "alphaark_cpu.rs", "alphaark_cpu.rs")
        z.write(Path(__file__), "build_alphaark_stable.py")
        for name in ("LICENSE", "NOTICE.md", "upstream-LICENSE", "upstream-NOTICE.md", "workbench-NOTICE.md"):
            z.write(dst / name, name)
        z.writestr(
            "BUILD.txt",
            "AlphaArk stable (low-reposition) adapter built from pin " + PIN + ".\n"
            "Uses original v0.3.0 econ and v0.1.0 placement/scorer weights unchanged.\n",
        )
    _put(dst / srczip.name, srczip.read_bytes())

    hashes = {name: _sha(path) for name, path in sorted(files.items())}
    manifest = {"commit": PIN, "api": 1, "variant": "stable", "sha256": hashes}
    _put(dst / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return hashes


def main() -> int:
    ap = argparse.ArgumentParser(description="离线编译并打包 alphaark_stable")
    ap.add_argument("--work", type=Path, default=None, help="可选复用纯 ASCII 编译工作目录")
    ap.add_argument("--keep-work", action="store_true", help="配合 --work 保留 Cargo 缓存目录以便增量编译")
    args = ap.parse_args()
    src = DEFAULT_SRC.resolve()
    dst = DEFAULT_DEST.resolve()
    if args.work is not None:
        work = args.work.resolve()
        if not str(work).isascii():
            raise ValueError("--work 必须为纯 ASCII 路径")
        work.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[build_stable] 准备离线源码与工具链: {work}", flush=True)
            _prepare(src, work)
            print("[build_stable] 编译 alphaark_cpu.exe (jobs=5, BELOW_NORMAL)...", flush=True)
            built_exe = _build(work)
            hashes = _install(src, work, built_exe, dst)
            print(
                f"[build_stable] 安装完成: {dst} | 文件数={len(hashes)} | "
                f"alphaark_cpu.exe={hashes['alphaark_cpu.exe'][:16]} | "
                f"econ-v0.3.0={hashes['econ-v0.3.0'][:16]}",
                flush=True,
            )
        finally:
            if not args.keep_work:
                shutil.rmtree(work, ignore_errors=True)
        return 0
    parent = tempfile.gettempdir()
    if os.name == "nt" and not parent.isascii():
        parent = WS.anchor
    with tempfile.TemporaryDirectory(prefix="aa_stable_bld_", dir=parent) as tmp:
        work = Path(tmp)
        print(f"[build_stable] 准备离线源码与工具链: {work}", flush=True)
        _prepare(src, work)
        print("[build_stable] 编译 alphaark_cpu.exe (jobs=5, BELOW_NORMAL)...", flush=True)
        built_exe = _build(work)
        hashes = _install(src, work, built_exe, dst)
        print(
            f"[build_stable] 安装完成: {dst} | 文件数={len(hashes)} | "
            f"alphaark_cpu.exe={hashes['alphaark_cpu.exe'][:16]} | "
            f"econ-v0.3.0={hashes['econ-v0.3.0'][:16]}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
