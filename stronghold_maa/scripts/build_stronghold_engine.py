# SPDX-License-Identifier: GPL-3.0-or-later
"""离线构建单一 Windows CPU 引擎。固定输入为三个已发布的源码归档，不读取旧程序。"""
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
SRC = MAA / "alphaark"
INPUTS = {
    "standard": ("AlphaArk-source.zip", "b675a8a6bbc8a1ff38671e943a861a09a066699094ef3f0f79295cfe3f1d3c6c"),
    "conditional": ("AlphaArk-cond-source.zip", "bf923c38de490bd4873d5920dcf06d1749e15cbe363a58f2f451e7c26ef70fcc"),
    "ops15": ("Siracusa-AI-source.zip", "6590b5cd9055c521b305aa021e9d1e27f22af1c0b055764788cb9b38835737dc"),
}
ADAPTERS = {"standard": "alphaark_cpu.rs", "conditional": "alphaark_cpu_cond.rs", "ops15": "siracusa_cpu.rs"}
# 已发布的社区源码去除了构建脚本中的本机路径，参与编译的源码完全相同。
RELEASE_SOURCES = {
    "conditional": "ca7414678b46c45e0eae341e2c3bd86ca6b0e18c5f6e14106272941ba4d715af",
    "ops15": "16c6e235181738a730cfbc5c18e346e5fc8aa38e43c6430e365ac401e4f6ac98",
}
OUT = "stronghold_engine_cpu.exe"


def digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def emit(path: Path, data: str | bytes) -> None:
    raw = data.replace("\r\n", "\n").encode("utf-8") if isinstance(data, str) else data
    if path.is_file() and path.read_bytes() == raw:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def replace(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"源码基线不匹配 {old[:80]!r}")
    return text.replace(old, new)


def features(name: str, text: str) -> str:
    # 标准网、双网、幻雨与血狼共用特征构造。开关进程内只写一次。
    # 模型目录是每个工作进程的固定工作目录，不把构建机路径编进发行版。
    if name == "version.rs":
        text = replace(text, 'concat!(env!("CARGO_MANIFEST_DIR"), "/../training/econ/")', '"./training/econ/"')
        return replace(text, 'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/Stronghold-Protocol/")', '"./upstream/"')
    text = text.replace('env!("CARGO_MANIFEST_DIR"), "/../data/', '"./data/')
    text = text.replace('env!("CARGO_MANIFEST_DIR"),"/../data/', '"./data/')
    text = text.replace('env!("CARGO_MANIFEST_DIR")', '"."')
    if name == "gen.rs":
        # The v0.4.0 release uses the same weights for both kinds of rounds.
        return replace(text, 'G.get_or_init(|| load_env("ECON_GEN_RS_NORMAL")).as_ref()',
                       """if std::env::var_os("ECON_GEN_RS_NORMAL") == std::env::var_os("ECON_GEN_RS") {
        return rs();
    }
    G.get_or_init(|| load_env("ECON_GEN_RS_NORMAL")).as_ref()""")
    if name == "lib.rs":
        return text + """
pub static FEATURE_CAP: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
pub static ALLOW_LINK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
pub static LEGACY_PROJECTION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
"""
    if name == "econ/tokens.rs":
        # 血狼 0.3.0 训练时的固定词序。普通权重的 off[t][12] 仍为 -1，前 12 列不变。
        text = replace(text, "pub const TI: usize = 12;", """
pub const TI: usize = 13;
fn strategy_token(band: Option<&str>) -> i16 {
    const IDS: [&str; 14] = [
        "band_cannot", "band_lmlee", "band_smith", "band_damaztic",
        "band_jesica", "band_mlynar", "band_kjerag", "band_harold",
        "band_bond", "band_pepe", "band_ioleta", "band_sarkazb",
        "band_amiya", "band_weakness",
    ];
    IDS.iter().position(|id| Some(*id) == band).map_or(0, |i| i as i16 + 1)
}""")
        text = replace(text, "            if map_feat() {",
                       "            tk.i[oi + 12] = strategy_token(self.band_id.as_deref());\n            if map_feat() {")
    if name == "econ/encode.rs":
        return replace(text, "crate::jsmath::min(3.0, ",
                       "crate::jsmath::min(*crate::FEATURE_CAP.get_or_init(|| 3.0), ")
    if name == "econ/attn.rs":
        text = replace(text, "pub dyn_w: usize,", "pub dyn_w: usize, pub enc_relu: bool,")
        text = replace(text, 'd, heads, dyn_w: u("dyn"),',
                       'd, heads, dyn_w: u("dyn"), enc_relu: spec["act"].as_str() == Some("relu"),')
        return replace(text, "for a in w.z.iter_mut() { *a = gelu(*a); }",
                       "for a in w.z.iter_mut() { *a = if self.enc_relu { a.max(0.0) } else { gelu(*a) }; }")
    if name == "econ/cands.rs":
        text = replace(text, "if rejects_golden_target && d.ch(p.id).is_golden",
                       "if !*crate::LEGACY_PROJECTION.get_or_init(|| false) && rejects_golden_target && d.ch(p.id).is_golden")
        return replace(text, "if no_link() || ex.linked.contains(&src.uid)",
                       "if !*crate::ALLOW_LINK.get_or_init(|| true) || no_link() || ex.linked.contains(&src.uid)")
    return text


def adapter(arch: str) -> str:
    """沿用已验证的候选与摆位算法。所有架构共用唯一的入口、配置解析、握手和消息循环。"""
    src = (SRC / ADAPTERS[arch]).read_text(encoding="utf-8")
    body, main = src.split("fn main() -> Result<()> {")
    body = replace(body, "use stronghold_rs as aa;", f"use engine_{arch} as aa;")
    body = body.replace("use std::io::{self, BufRead, Write};", "")
    if arch == "standard":
        i = body.index("// The low-reposition build")
        j = body.index("use aa::diy::", i)
        body = body[:i] + body[j:]
        body = replace(body, "struct Engine {", "struct Engine {\n    version: String,\n    classic: bool,\n    offer_lock: bool,")
        body = replace(body, "fn new() -> Result<Self> {", """fn new(cfg: &super::Profile) -> Result<Self> {
        let classic = cfg.legacy && cfg.legacy_rules.as_ref().is_some_and(|r| r.classic_layout);
        let econ_model = format!("econ-v{}", cfg.econ);
        let placement_model = format!("placement-v{}.genrs", cfg.placement);
        let spec = std::fs::read_to_string(format!("{}.json", econ_model)).map_err(|e| e.to_string())?;
        let meta: Value = serde_json::from_str(&spec).map_err(|e| e.to_string())?;
        let width = if cfg.strategy_embedding { 13 } else { 12 };
        let rows = meta["off"].as_array().ok_or("缺少特征表")?;
        if rows.len() != 5 || rows.iter().any(|row| row.as_array().map(Vec::len) != Some(width)) {
            return Err("经济网络的策略特征列与配置不符".into());
        }
        if meta["act"].as_str().unwrap_or("gelu") != cfg.activation {
            return Err("经济网络的激活函数与配置不符".into());
        }""")
        body = replace(body, "gen: GenRs,", "gen: &'static GenRs,\n    prep: Option<Preparation>,\n    placement: String,")
        body = replace(body, "scorer: ScorerRs,", "scorer: Option<ScorerRs>,")
        body = replace(body, "let sh = Shared::load(Some(ECON_MODEL));",
                       "let (sh, gen, prep) = load_standard(cfg, &econ_model, &placement_model)?;")
        body = replace(body, "gen: GenRs::load(PLACEMENT_MODEL)?,", """gen,
            version: cfg.econ.clone(), placement: cfg.placement.clone(),
            classic, offer_lock: cfg.offer_lock,""")
        body = replace(body, 'scorer: ScorerRs::load("placement-scorer-v0.1.0.bin")?,',
                       'scorer: if prep.is_some() { None } else { Some(ScorerRs::load("placement-scorer-v0.1.0.bin")?) }, prep,')
        body = replace(body, 'if LEGACY_ASSETS { "0.3.0" } else { "0.3.2" }', 'self.version')
        body = replace(body, 'if LEGACY_ASSETS { "0.1.0" } else { "0.2.0" }, "scorer":"0.1.0"',
                       'self.placement, "scorer":if self.prep.is_some() { "prepfin" } else { "0.1.0" },'
                       ' "coop":self.prep.as_ref().is_some_and(|p| p.coop)')
        body = replace(body, 'let mut g = self.seat(q)?;', 'let mut g = self.seat(q)?;\n        self.prepare_observation(q, &mut g)?;')
        body = replace(body, '"layout" => self.layout(q, &mut g),', """
            "swaps" => self.prep_swaps(q, &mut g),
            "layout" => match (&self.prep, q["field_uid"].as_u64()) {
                (Some(_), Some(uid)) => self.prep_field(&mut g, u32::try_from(uid).map_err(|_| "bad identity")?),
                (Some(prep), None) => self.prep_layout(q, &mut g, prep),
                _ => self.layout(q, &mut g),
            },""")
        body = body.replace("self\n                        .scorer", "scorer").replace("self.scorer", "scorer")
        body = replace(body, "let move_penalty = q", 'let scorer = self.scorer.as_ref().ok_or("missing legacy scorer")?;\n        let move_penalty = q')
        body = replace(body, "let s = teach::state_of(g, &wave, leader);",
                       "let wave = if self.gen.has_ways() { teach::prep_wave(g).0 } else { wave };\n        let s = teach::state_of(g, &wave, leader);")
        body += '\ninclude!("prepfin_bridge.rs");\n'
        # 0.3.0 的摆位候选没有当前站位、换位罚分和增量上场。复用同一生成器与评分器。
        for key in ("move_penalty", "turn_penalty", "cycle_penalty"):
            stmt = f'let {key} = q["{key}"].as_f64().unwrap_or(0.0).max(0.0);'
            body = replace(body, stmt, stmt.replace("= q", "= if self.classic { 0.0 } else { q").replace(";", " };"))
        for key in ("include_current", "match_identical", "incremental_field"):
            body = replace(body, f"let {key} = flag(", f"let {key} = !self.classic && flag(")
        body = replace(body, "if !leader && incoming.is_none() && !valid_indices.is_empty()",
                       "if !self.classic && !leader && incoming.is_none() && !valid_indices.is_empty()")
        # 延迟领取的晋升牌不能占用真实商店的槽位。
        body = replace(body, 'let promo = flag(&q["promo"]);',
                       'let promo = flag(&q["promo"]);\n        let waiting_offer = self.offer_lock && !promo && flag(&q["waiting_offer"]);\n'
                       '        let as_offer_slots = promo || waiting_offer;\n'
                       '        let shop_width = (sh.d.shop_slots(g.shop.level).0 + 1).clamp(1, 6) as usize;')
        body = replace(body, "g.shop.slots = vec![None; width];",
                       "g.shop.slots = vec![None; if waiting_offer { shop_width } else { width }];")
        i = body.index("let as_offer_slots")
        j = body.index("    fn rank(", i)
        body = body[:i] + body[i:j].replace("if promo {", "if as_offer_slots {") + body[j:]
        config = """
    aa::FEATURE_CAP.set(f64::from(cfg.feature_layer_cap) / 100.0).map_err(|_| "配置重复")?;
    aa::ALLOW_LINK.set(cfg.allow_link).map_err(|_| "配置重复")?;
    aa::LEGACY_PROJECTION.set(cfg.legacy && cfg.legacy_rules.as_ref().is_some_and(|r| r.legacy_projection))
        .map_err(|_| "配置重复")?;
    if cfg.feature_layer_cap == 999 { std::env::set_var("ECON_LAYER_FULL", "1"); }
    if cfg.offer_lock { std::env::set_var("SH_OFFER_LOCK", "1"); }
    let engine = Engine::new(cfg)?;
"""
    else:
        config = """
    let root = std::env::current_dir().and_then(std::fs::canonicalize).map_err(|e| e.to_string())?;
    let profile = load_profile(&root)?;
"""
        if arch == "ops15":
            config += """
    if profile.resolved_econ_version() != cfg.econ || profile.placement_version != cfg.placement {
        return Err("模型数据与引擎配置不匹配".into());
    }
    configure_runtime_env(&profile);
"""
        else:
            config += """
    if profile.econ_version != cfg.econ || profile.placement_version != cfg.placement {
        return Err("条件网络数据与引擎配置不匹配".into());
    }
"""
        config += "    let engine = Engine::new(profile)?;\n"
    if arch != "ops15":
        cfg = main[main.index("    for (k, v) in ["):main.index("    let engine = Engine::new(")]
        config = cfg + config
    return body.rstrip() + """

pub(super) fn open(cfg: &super::Profile) -> Result<super::Brain> {
""" + config + """    Ok(Box::new(move |q| engine.request(q)))
}
"""


def offline_only(name: str, text: str) -> str:
    """构建实机库时移除训练端的推理服务、教师和求解器网络入口。"""
    if name == "econ/remote.rs":
        return """
use super::cands::Cand;
use super::tokens::Toks;
pub struct Remote;
pub fn init(_: &str, _: usize) -> Option<&'static Remote> { None }
pub fn get() -> Option<&'static Remote> { None }
pub fn stats() -> (u64, u64, u64) { (0, 0, 0) }
impl Remote {
    pub fn forward(&self, _: &Toks, _: &[Cand]) -> (Vec<f32>, f32) {
        unreachable!("远程推理未编入实机引擎")
    }
}
"""
    signature = {
        "teach.rs": "fn post_sync(port: u16, body: &str, tag: &str) -> Result<(u16, String), String> {",
        "stake.rs": "fn post(port: u16, body: &str) -> Result<Value, String> {",
    }.get(name)
    if signature is not None:
        start = text.index(signature)
        end = text.index("\n}", start) + 2
        stub = signature.replace("port:", "_port:").replace("body:", "_body:").replace("tag:", "_tag:")
        text = text[:start] + stub + '\n    Err("实机引擎仅支持本地推理".into())\n}' + text[end:]
    if "std::net::" in text:
        raise ValueError(f"{name} 出现未处理的网络接口")
    return text


def validate_offline_binary(exe: Path, local_paths: tuple[Path, ...] = ()) -> None:
    raw = exe.read_bytes().lower()
    for key in (b"ws2_32.dll", b"wsock32.dll", b"winhttp.dll", b"wininet.dll",
                b"nvcuda.dll", b"nvrtc64_", b"cublas64_", b"cudart64_"):
        if key in raw:
            raise ValueError(f"实机引擎仍引用网络或显卡依赖 {key.decode()}")

    # Rebuilds from the distribution must work offline, without the older
    # community runner builder and its separate download/patch workflow.
    forbidden = {"runner-build", "sh-model-library-", "community-bridge", "nvcuda.dll", "nvrtc64_"}
    for path in (Path.home(), *local_paths):
        forbidden.update((str(path.resolve()), path.resolve().as_posix()))
    for token in forbidden:
        for codec in ("utf-8", "utf-16-le"):
            if token.encode(codec).lower() in raw:
                raise ValueError(f"{exe.name} 含本机构建路径或禁用依赖 ({codec})")


def prepare(work: Path, archives: dict[str, Path]) -> None:
    for arch, (name, expected) in INPUTS.items():
        path = archives[arch]
        if digest(path) not in {expected, RELEASE_SOURCES.get(arch)}:
            raise ValueError(f"{name} 摘要不符")
        lib = work / "crates" / arch
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if member.endswith("/") or ".." in Path(member).parts or ":" in member or "\\" in member:
                    continue
                if arch == "conditional" and member == "data/strategy_ids.json":
                    emit(work / "crates" / member, z.read(member))
                if arch == "ops15" and member.startswith("engine/vendor/serde_json/"):
                    emit(work / "json" / member.removeprefix("engine/vendor/serde_json/"), z.read(member))
                if member.startswith("vendor/") and arch == "standard":
                    emit(work / member, z.read(member))
                if member.startswith("engine/src/") and not member.startswith("engine/src/bin/"):
                    rel = member[len("engine/src/"):]
                    data = z.read(member)
                    if rel.endswith(".rs"):
                        text = offline_only(rel, data.decode("utf-8").replace("\r\n", "\n"))
                        data = (features(rel, text) if arch == "standard" else text).encode()
                    emit(lib / "src" / rel, data)
            manifest = z.read("engine/Cargo.toml").decode().split("[profile.release]")[0]
            manifest = manifest.split("[patch.crates-io]")[0]
            emit(lib / "Cargo.toml", manifest.replace('name = "stronghold_rs"', f'name = "engine_{arch}"'))
        emit(work / "src" / f"{arch}.rs", adapter(arch))
    for name in ("stronghold_engine_cpu.rs", "engine_profiles.json", "sbp.rs", "prepfin_bridge.rs"):
        emit(work / "src" / name, (SRC / name).read_text("utf-8"))
    deps = "".join(f'engine_{key} = {{ path = "crates/{key}" }}\n' for key in INPUTS)
    emit(work / "Cargo.toml", """[package]
name = "stronghold_engine_cpu"
version = "1.0.0"
edition = "2021"
autobins = false

[[bin]]
name = "stronghold_engine_cpu"
path = "src/stronghold_engine_cpu.rs"

[dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = { version = "1", features = ["preserve_order", "float_roundtrip"] }
""" + deps + """
[patch.crates-io]
serde_json = { path = "json" }

[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
debug = 1
strip = "symbols"
""")
    emit(work / ".cargo/config.toml", """[source.crates-io]
replace-with = "vendor"
[source.vendor]
directory = "vendor"
[net]
offline = true
""")


def compile_engine(work: Path, tool: Path, gcc: Path, *, check_only: bool = False) -> Path:
    windir = Path(os.environ["WINDIR"])
    paths = [tool / "bin", gcc.parent, windir / "System32", windir]
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "SYSTEMDRIVE", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"
    }}
    flags = ["-C", "link-self-contained=yes", "-C", "link-arg=-Wl,--no-insert-timestamp",
             "-C", "link-arg=-Wl,--stack,33554432"]
    for directory, label in ((work, "."), (tool, "rust"), (gcc.parent, "gcc")):
        flags.extend("--remap-path-prefix=" + v + "=" + label for v in (str(directory), directory.as_posix()))
    env.update(PATH=os.pathsep.join(map(str, paths)), CARGO_HOME=str(work / "home"),
               CARGO_NET_OFFLINE="true", TEMP=str(work), TMP=str(work), CC=str(gcc),
               AR=str(gcc.with_name("ar.exe")), CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
    def cargo(*args: str) -> None:
        subprocess.run([str(tool / "bin/cargo.exe"), *args], check=True, cwd=work, env=env,
                       stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    cargo("generate-lockfile", "--offline")
    cargo("check" if check_only else "build", "--frozen", "--release", "--jobs", "5", "--bin", "stronghold_engine_cpu")
    return work / "target/release" / OUT


def add_gpu_bridge(work: Path) -> None:
    """Offload only the trained economic encoder, preserving each native CPU path."""
    # Release the stdin lock between requests so the encoder can read its binary reply.
    main = work / "src/stronghold_engine_cpu.rs"
    text = replace(main.read_text("utf-8"), "let mut input = io::stdin().lock();", "let input = io::stdin();")
    emit(main, replace(text, "take(&mut input, MAX_LINE", "take(input.lock(), MAX_LINE"))
    bridge = (SRC / "gpu_bridge.rs").read_text("utf-8")
    for arch in INPUTS:
        path = work / "crates" / arch / "src/econ/attn.rs"
        text = path.read_text("utf-8")
        start = text.index("        for l in &self.layers {")
        end = text.index("        let h = room(" if arch == "ops15" else "        let mut h = Vec::new();", start)
        arg = "x" if arch == "ops15" else "&mut x"
        block = text[start:end]
        # Standard and conditional use Vec ownership in their CPU loop.
        if arch != "ops15":
            block = block.replace(".apply(&x,", ".apply(x,")
        wrapped = "        gpu_bridge::encode(" + arg + ", d, |x| {\n" + block + "        });\n"
        emit(path, text[:start] + wrapped + text[end:] + "\nmod gpu_bridge;\n")
        emit(path.parent / "attn/gpu_bridge.rs", bridge)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--toolchain", required=True, type=Path)
    ap.add_argument("--gcc", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dist", type=Path)
    ap.add_argument("--gpu-bridge", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    work = args.work.resolve()
    if work.is_relative_to(MAA) or MAA.is_relative_to(work):
        raise ValueError("编译目录必须独立于实机源码")
    archives = {key: args.inputs / v[0] for key, v in INPUTS.items()}
    prepare(work, archives)
    add_gpu_bridge(work)
    exe = compile_engine(work, args.toolchain.resolve(), args.gcc.resolve(), check_only=args.check)
    if args.check:
        return
    validate_offline_binary(exe, (work, args.toolchain, args.gcc.parent))
    if Path(__file__).with_name("build_community_runners.py").is_file():
        from build_community_runners import verify_binary_sanitized
        verify_binary_sanitized(exe, work, (args.toolchain, args.gcc.parent))
    dist = args.dist or work / "dist"
    dist.mkdir(exist_ok=True, parents=True)
    name = OUT
    shutil.copyfile(exe, dist / name)
    info = {"schema": 1, "name": name, "sha256": digest(exe), "bytes": exe.stat().st_size,
            "profiles_sha256": digest(work / "src/engine_profiles.json"), "source": {p.name: digest(p) for p in archives.values()}}
    emit(dist / "manifest.json", json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
