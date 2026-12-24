"""Build the independent, stdin-only CPU runner and stage its exact source and weights.

Requires an AlphaArk 7fe74d6 checkout, v0.3.2 assets, the V3_1_1 data tree
and a locked Windows GNU Rust toolchain. No installation or networking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

MAA = Path(__file__).resolve().parents[1]
PIN = "7fe74d65d6de1d714be5e34b2bdf54d84c04758b"
ASSETS = {
    "econ-v0.3.2": "2e51dfd217980aad5158dc97c5221c68218aa0aa0d561cb1267a8db8915aa41c",
    "econ-v0.3.2.json": "b64b91aad4e715c2234b2abe6691124f7758ac757077980a92ee06dbd1fc7de6",
    "placement-v0.2.0.genrs": "f97cef538b69e0e194a7924ef482cf2c3ec282c14700ec036704024c09bfa82a",
    "placement-scorer-v0.1.0.bin": "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4",
}
SLUG = "act3autochess-v3_1_1"


def put(dst: Path, data: bytes):
    if dst.is_file() and dst.read_bytes() == data:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".new")
    tmp.write_bytes(data)
    tmp.replace(dst)


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(src: Path, work: Path):
    ark, native = src / "ark", src / "native"
    crate = work / "engine"
    tree = json.loads((src / "ark_tree.json").read_bytes())
    assert tree["sha"] == PIN and not tree["truncated"]
    blobs = {x["path"]: x["sha"] for x in tree["tree"] if x["type"] == "blob"}
    for fn in sorted((ark / "engine").rglob("*")):
        if not fn.is_file() or fn.suffix not in (".rs", ".toml", ".lock", ".json"):
            continue
        data = fn.read_bytes()
        name = fn.relative_to(ark).as_posix()
        assert blobs[name] == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(), name
        if name.endswith("/remote.rs"):
            data = data.replace(b"use std::os::unix::net::UnixStream;", b"""// Workbench change 2026-12-16. Windows CPU only, no GPU socket.
use std::fs::File as UnixStream;
fn disabled_server(_: &str) -> std::io::Result<UnixStream> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "Local CPU only"))
}""").replace(b"UnixStream::connect(&sock)", b"disabled_server(&sock)")
        if name == "engine/src/econ/tables.rs":
            # env! expands to a literal path even under rustc --remap-path-prefix.
            data = data.replace(b'concat!(env!("CARGO_MANIFEST_DIR"), "/tables.json")', b'"./tables.json"')
            if b'CARGO_MANIFEST_DIR' in data:
                raise RuntimeError("Unexpected absolute table path")
            data = b"// Workbench change 2026-12-16. Use the bundled tables directory.\n" + data
        if name.endswith("/version.rs"):
            # The distributed data live next to the executable, never in the build path.
            data = data.replace(b'concat!(env!("CARGO_MANIFEST_DIR"), "/../training/econ/")',
                                b'"./training/econ/"').replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/Stronghold-Protocol/")', b'"./upstream/"')
            data = b"// Workbench change 2026-12-16. Resolve runtime data from the isolated runner directory.\n" + data
        put(work / name, data)
    adapter = MAA / "alphaark" / "alphaark_cpu.rs"
    if adapter.exists():
        put(crate / "src/bin/alphaark_cpu.rs", adapter.read_bytes())
    for folder in ("vendor", "toolchain"):
        if not (work / folder).exists():
            shutil.copytree(native / folder, work / folder)
    config = b'[source.crates-io]\nreplace-with="local"\n[source.local]\ndirectory="vendor"\n'
    put(work / ".cargo/config.toml", config)


def build(work: Path, lib_only: bool):
    gcc = Path(shutil.which("gcc.exe") or "")
    if not gcc.is_file() or "mingw" not in subprocess.check_output([str(gcc), "-dumpmachine"]).decode():
        raise RuntimeError("Windows MinGW GCC required")
    tool = work / "toolchain/bin"
    vars = {k: v for k, v in os.environ.items() if k.upper() in {
        "SYSTEMROOT", "COMSPEC", "WINDIR", "PATHEXT", "SYSTEMDRIVE", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"}}
    vars.update(
        PATH=os.pathsep.join(map(str, (tool, gcc.parent, Path(os.environ["WINDIR"]) / "System32", os.environ["WINDIR"]))),
        CARGO_HOME=str(work / "home"), CARGO_TARGET_DIR=str(work / "target"), CARGO_NET_OFFLINE="true",
        TEMP=str(work), TMP=str(work), CC=str(gcc), AR=str(gcc.with_name("ar.exe")),
        # v0.3.2 must keep the default release profile (LTO=fat, codegen-units=1,
        # debug=1): builds with LTO off / codegen-units=32 crash with 0xC00000FD.
        RUSTFLAGS=f"-C link-self-contained=yes --remap-path-prefix={work}=.")
    goal = ["--lib"] if lib_only else ["--bin", "alphaark_cpu"]
    subprocess.run([str(tool / "cargo.exe"), "build", "--release", "--frozen", "--jobs", "5", *goal],
                   cwd=work / "engine", env=vars, stdin=subprocess.DEVNULL, check=True,
                   creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)


def install(src: Path, work: Path, dst: Path, *, stable_dst: Path | None = None):
    if stable_dst is not None:
        original, stable = dst.resolve(), stable_dst.resolve()
        if original.is_relative_to(stable) or stable.is_relative_to(original):
            raise ValueError("Use separate directories for original and low-reposition models")
    ark = src / "ark"
    binary = (work / "target/release/alphaark_cpu.exe").read_bytes().lower()
    for prefix in (str(work), work.as_posix()):
        if any(prefix.lower().encode(codec) in binary for codec in ("utf8", "utf-16-le")):
            raise RuntimeError("AlphaArk binary contains a local build directory")
    files = {name: src / "models" / name for name in ASSETS}
    if {k: sha(f) for k, f in files.items()} != ASSETS:
        raise RuntimeError("AlphaArk release weight mismatch")
    files["alphaark_cpu.exe"] = work / "target/release/alphaark_cpu.exe"
    for name in ("tables_v3_1_1.json", "diy_v3_1_1.json"):
        files[name] = ark / "engine" / name
    raw = src / "native/formal_data/data/versions" / SLUG
    assert len(list(raw.glob("*.json"))) == 16
    for path in raw.glob("*.json"):
        files["data/" + path.name] = path
    econ = ark / "training/econ/versions/v3_1_1"
    for path in econ.rglob("*.json"):
        files[path.relative_to(ark).as_posix()] = path
    # These two upstream tables live outside versions/v3_1_1. Keep them in
    # the release manifest without changing the runner's SH_* settings.
    for table in ("enemy_buffs_multi_abyss.json", "enemy_buffs_multi_abyss_1212.json"):
        relative = "training/econ/full/" + table
        files[relative] = ark / relative
    for name in ("LICENSE", "NOTICE.md"):
        files[name] = ark / name
        files["upstream-" + name] = src / "up" / name
    files["SHA256SUMS"] = src / "models/SHA256SUMS"
    # The upstream notices are pinned in manifest.json. A local notice must never overwrite them.
    files["workbench-NOTICE.md"] = MAA / "alphaark/NOTICE.md"
    for name, path in files.items():
        put(dst / name, path.read_bytes())
    put(dst / "README.md", (MAA / "alphaark/README.md").read_bytes())
    srczip = work / "AlphaArk-source.zip"
    with zipfile.ZipFile(srczip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for folder in ("engine", "vendor", ".cargo"):
            for f in sorted((work / folder).rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(work).as_posix())
        for name in ("LICENSE", "NOTICE.md", "upstream-LICENSE", "upstream-NOTICE.md", "workbench-NOTICE.md"):
            z.write(dst / name, name)
        z.write(Path(__file__), "build_alphaark.py")
        z.writestr("BUILD.txt", (
            "AlphaArk " + PIN + " (v0.3.2) with the included Windows offline adapter (updated 2026-12-24).\n"
            "Requires cargo/rustc 1.100.1 and a MinGW-w64 gcc toolchain; crates are vendored in vendor/.\n"
            "Build from engine/ with: cargo build --release --frozen --offline --bin alphaark_cpu\n"
            "Keep the default release profile (LTO = fat, codegen-units = 1, debug = 1): builds of v0.3.2\n"
            "with LTO off or codegen-units = 32 can crash with 0xC00000FD at startup.\n"
            "Set RUSTFLAGS=-C link-self-contained=yes --remap-path-prefix=<extract-dir>=. to keep local build paths out of the binary.\n"
            "The binary reads its models and runtime data from the bundled models/alphaark folder.\n"))
    put(dst / srczip.name, srczip.read_bytes())
    hashes = {name: sha(path) for name, path in sorted(files.items())}
    manifest = {"commit": PIN, "api": 1, "sha256": hashes}
    put(dst / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    if stable_dst is not None:
        # The same CPU runner implements both strategies. The low-reposition
        # variant sends its own layout options and does not run the reranker.
        for name in (*hashes, "README.md", srczip.name):
            put(stable_dst / name, (dst / name).read_bytes())
        stable_manifest = {**manifest, "variant": "stable"}
        put(stable_dst / "manifest.json", (json.dumps(stable_manifest, indent=2) + "\n").encode())
    print("Built", len(files), "components", hashes["alphaark_cpu.exe"])


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--source", required=True, type=Path)
    arg.add_argument("--work", required=True, type=Path)
    arg.add_argument("--lib-only", action="store_true")
    arg.add_argument("--dest", type=Path, default=MAA / "models/alphaark")
    arg.add_argument("--stable-dest", type=Path, help="Also install low-reposition mode in a separate directory")
    a = arg.parse_args()
    if a.lib_only and a.stable_dest is not None:
        arg.error("--stable-dest requires a full build")
    work, src = a.work.resolve(), a.source.resolve()
    if not str(work).isascii() or not work.is_dir() or work == Path(work.anchor):
        raise ValueError("Use a dedicated existing ASCII build directory")
    prepare(src, work)
    build(work, a.lib_only)
    if not a.lib_only:
        install(src, work, a.dest.resolve(), stable_dst=a.stable_dest)


if __name__ == "__main__":
    main()
