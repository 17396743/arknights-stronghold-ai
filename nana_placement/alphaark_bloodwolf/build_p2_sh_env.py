"""
离线编译 P2 增强版 AlphaArk 引擎（零修改原版源码与现有 bin/sh_env.exe）：
  - bin/sh_env_p2.exe
  - bin/alphaark_cpu_p2.exe

在 build_relocatable_sh_env.py 既有补丁（13 列编码、14 非复奏策略、Windows 可重定位）基础上，
额外叠加 3 个环境变量门控的最小外科补丁（默认全部为 0，严格向后兼容）：
  1) SH_LAYERS_CAP999=1：解除 tokens.rs:354 与 encode.rs:63 的 300L 观测硬截断（3.0 -> 9.99，对齐 player.rs BOND_LAYER_CAP=999.0）；
  2) ECON_NO_LINK=1：在 cands.rs:358-374 屏蔽 ECON_REAL=1 下会被 placement-v0.1.0.genrs 覆盖的无效 Act::Link 枚举；
  3) ECON_EQUIP_REPLACE=1：在 cands.rs:383 放开满槽装备替换（同装备自替且不合成时跳过），
     并修正 morph_equip 中 items1/board/hand 克隆路径，模拟 FIFO remove(0) 后再 push（对齐 player.rs:1165-1174）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import build_relocatable_sh_env as base_build  # noqa: E402
from superstack_reward import load_superstack_run  # noqa: E402

OUT_DIR = _HERE / "bin"
OUT_BIN_P2 = OUT_DIR / "sh_env_p2.exe"
OUT_CPU_BIN_P2 = OUT_DIR / "alphaark_cpu_p2.exe"
T_LINK = 11


def _patch_p2_tokens_rs(data: bytes) -> bytes:
    """在 econ/tokens.rs 中将层数观测上限改为 SH_LAYERS_CAP999 门控（9.99 或 3.0）。"""
    helper = (
        b"\n/// SH_LAYERS_CAP999 == \"1\": unclip bond layer observation from 300L (3.0) to 999L (9.99)\n"
        b"pub fn layers_cap() -> f64 {\n"
        b"    static M: std::sync::OnceLock<f64> = std::sync::OnceLock::new();\n"
        b"    *M.get_or_init(|| if std::env::var(\"SH_LAYERS_CAP999\").ok().as_deref() == Some(\"1\") { 9.99 } else { 3.0 })\n"
        b"}\n"
    )
    data = base_build._replace_once(
        data,
        b"crate::jsmath::min(3.0, z(layers) / 100.0)",
        b"crate::jsmath::min(layers_cap(), z(layers) / 100.0)",
        "p2 tokens.rs layers_cap",
    )
    return data + helper


def _patch_p2_encode_rs(data: bytes) -> bytes:
    """在 econ/encode.rs 中将层数观测上限改为 SH_LAYERS_CAP999 门控（9.99 或 3.0）。"""
    helper = (
        b"\n/// SH_LAYERS_CAP999 == \"1\": unclip bond layer observation from 300L (3.0) to 999L (9.99)\n"
        b"fn layers_cap() -> f64 {\n"
        b"    static M: std::sync::OnceLock<f64> = std::sync::OnceLock::new();\n"
        b"    *M.get_or_init(|| if std::env::var(\"SH_LAYERS_CAP999\").ok().as_deref() == Some(\"1\") { 9.99 } else { 3.0 })\n"
        b"}\n"
    )
    data = base_build._replace_once(
        data,
        b"crate::jsmath::min(3.0, layers / 100.0)",
        b"crate::jsmath::min(layers_cap(), layers / 100.0)",
        "p2 encode.rs layers_cap",
    )
    return data + helper


def _patch_p2_cands_rs(data: bytes) -> bytes:
    """在 econ/cands.rs 中加入 ECON_NO_LINK 与 ECON_EQUIP_REPLACE 门控及 morph_equip FIFO 修复。"""
    # 1) 新增两个环境变量开关辅助函数
    data = base_build._replace_once(
        data,
        b'/// ECON_MORPHFEAT == "1"\n'
        b'pub fn morph_on() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_MORPHFEAT").ok().as_deref() == Some("1")) }',
        b'/// ECON_NO_LINK == "1": skip dead Act::Link enumeration (overwritten by placement-v0.1.0.genrs under ECON_REAL=1)\n'
        b'pub fn no_link() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_NO_LINK").ok().as_deref() == Some("1")) }\n'
        b'/// ECON_EQUIP_REPLACE == "1": allow full-slot equipment replacement (matches player.rs attach FIFO remove(0))\n'
        b'pub fn equip_replace() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_EQUIP_REPLACE").ok().as_deref() == Some("1")) }\n'
        b'/// ECON_MORPHFEAT == "1"\n'
        b'pub fn morph_on() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_MORPHFEAT").ok().as_deref() == Some("1")) }',
        "p2 cands.rs env helpers",
    )

    # 2) morph_equip 中模拟 FIFO remove(0) 后再 push（对齐 player.rs:1165-1174）
    data = base_build._replace_once(
        data,
        b"        let items0: Vec<u16> = p.items.iter().map(|x| x.id).collect();\n"
        b"        let mut items1 = items0.clone(); items1.push(it.id);",
        b"        let cap = d.equip_slots(p.id) as usize;\n"
        b"        let items0: Vec<u16> = p.items.iter().map(|x| x.id).collect();\n"
        b"        let mut items1 = items0.clone();\n"
        b"        if equip_replace() && cap > 0 { while items1.len() >= cap { items1.remove(0); } }\n"
        b"        items1.push(it.id);",
        "p2 cands.rs morph_equip items1 FIFO",
    )
    data = base_build._replace_once(
        data,
        b"        let mut board = self.board.clone();\n"
        b"        for x in board.v.iter_mut() { if x.1.uid == p.uid { x.1.items.push(it.clone()); } }\n"
        b"        let mut hand = self.hand.clone();\n"
        b"        for q in hand.iter_mut().flatten() { if q.uid == p.uid { q.items.push(it.clone()); } }",
        b"        let mut board = self.board.clone();\n"
        b"        for x in board.v.iter_mut() { if x.1.uid == p.uid { if equip_replace() && cap > 0 { while x.1.items.len() >= cap { x.1.items.remove(0); } } x.1.items.push(it.clone()); } }\n"
        b"        let mut hand = self.hand.clone();\n"
        b"        for q in hand.iter_mut().flatten() { if q.uid == p.uid { if equip_replace() && cap > 0 { while q.items.len() >= cap { q.items.remove(0); } } q.items.push(it.clone()); } }",
        "p2 cands.rs morph_equip board/hand FIFO",
    )

    # 3) 包裹 T_LINK 枚举循环
    old_link = (
        b"        for src in &fielded {\n"
        b"            let lk = match &gn.traits[src.id as usize].link { Some(l) => l.clone(), None => continue };\n"
        b"            if ex.linked.contains(&src.uid) { continue; }\n"
        b"            for tgt in &fielded {\n"
        b"                if tgt.uid == src.uid || self.econ_links.iter().find(|x| x.0 == src.uid).map(|x| x.1) == Some(tgt.uid) { continue; }\n"
        b"                if let Link::Cap { bonds: Some(bs), .. } = &lk { if !d.ch(tgt.id).bond_names.iter().any(|b| bs.contains(b)) { continue; } }\n"
        b"                let mut c = cand(T_LINK, Act::Link(src.uid, tgt.uid));\n"
        b"                c.a = tabs.vocab.chess_idx[src.id as usize]; c.b = tabs.vocab.chess_idx[tgt.id as usize];\n"
        b"                let mut dy = c.dy; self.piece_dyn(tabs, tgt.id, tgt.items.len(), Some(tgt), \"board\", 0.0, ctx, &mut dy, PIECE_DYN);\n"
        b"                if morph { let items: Vec<u16> = tgt.items.iter().map(|x| x.id).collect(); self.morph_piece(tgt.id, &items, &mut dy, MP_B); }\n"
        b"                c.dy = dy;\n"
        b"                let mut tot = 0.0; for (_, v) in gn.base_rates(d, tgt.id) { let x = v.get(2).copied().unwrap_or(f64::NAN); tot += if x != 0.0 && !x.is_nan() { x } else { 0.0 }; }\n"
        b"                self.misc(&mut c, 0.0, 0.0, hand_free);\n"
        b"                c.dy[MISC + 5] = crate::jsmath::min(3.0, tot / 20.0) as f32;\n"
        b"                out.push(c);\n"
        b"            }\n"
        b"        }"
    )
    new_link = b"        if !no_link() {\n" + b"\n".join(
        (b"    " + line) for line in old_link.split(b"\n")
    ) + b"\n        }"
    data = base_build._replace_once(data, old_link, new_link, "p2 cands.rs T_LINK gate")

    # 4) 放开满槽装备替换（过滤同装备自替，除非触发合成）
    data = base_build._replace_once(
        data,
        b"                if !consume && p.items.len() >= cap { continue; }",
        b"                if !consume && p.items.len() >= cap {\n"
        b"                    let same_oldest = p.items.first().map(|x| x.id) == Some(it.id);\n"
        b"                    if !equip_replace() || cap == 0 || (same_oldest && !self.completes_item_merge(it.id)) { continue; }\n"
        b"                }",
        "p2 cands.rs equip_replace gate",
    )
    return data


def _run_verify(
    sh_env: Path,
    model_path: Path,
    data_root: Path,
    *,
    games: int,
    seed0: int,
    equip_replace: bool,
    label: str,
) -> dict[str, Any]:
    out_dir = Path(tempfile.mkdtemp(prefix=f"aa_p2_chk_{label}_"))
    try:
        env = base_build._smoke_env(base_build.SRC, "band_bonus")
        scorer = base_build.SRC / "models" / "placement-scorer-v0.1.0.bin"
        if scorer.is_file():
            env["ECON_GEN_SCORER"] = str(scorer)
            env["ECON_GEN_SCORER_K"] = "16"
        env["ECON_ITEM_DESTROY"] = "1"
        env.pop("SH_SUMMON_PLACE", None)
        env["SH_DEV_FIXES"] = "all"
        env["SH_LIVE_LAYERS"] = "all"
        env["SH_NO_AUTOSELL"] = "1"
        env["SH_LAYERS_CAP999"] = "1"
        env["ECON_NO_LINK"] = "1"
        env["ECON_EQUIP_REPLACE"] = "1" if equip_replace else "0"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(sh_env), str(out_dir), "policy", str(games), str(seed0), str(model_path), "1", "12"],
            cwd=str(data_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"[{label}] sh_env_p2 失败 rc={proc.returncode}:\n{proc.stderr[-1500:]}")

        gj = json.loads((out_dir / "games.json").read_text(encoding="utf-8"))
        errs = [g for g in gj["games"] if g.get("err")]
        ct = np.fromfile(out_dir / "ct.u8", dtype=np.uint8)
        n_link = int(np.sum(ct == T_LINK))
        rows, s = load_superstack_run(out_dir)
        s_out = {
            "label": label,
            "dt": round(dt, 2),
            "games": len(gj["games"]),
            "errs": len(errs),
            "err_samples": [g.get("err") for g in errs[:3]],
            "n_link": n_link,
            "n_cands": int(len(ct)),
            "faWin": s["faWin"],
            "hcClear": s["hcClear"],
            "dead": s["dead"],
            "fs_avg": s["fs_avg_layers"],
            "fs_max": s["fs_max_layers"],
            "mir_avg": s["mir_avg_layers"],
            "mir_max": s["mir_max_layers"],
            "dual_avg": s["dual_sum_avg"],
            "dual_max": s["dual_sum_max"],
        }
        print(
            f"[verify:{label}] {dt:.1f}s | g={s_out['games']} err={s_out['errs']} T_LINK={n_link}/{s_out['n_cands']} | "
            f"R14={s['faWin']*100:.1f}% R15={s['hcClear']*100:.1f}% Dead={s['dead']*100:.1f}% | "
            f"FS={s['fs_avg_layers']:.1f}L(max{s['fs_max_layers']:.0f}) MIR={s['mir_avg_layers']:.1f}L(max{s['mir_max_layers']:.0f}) "
            f"dual={s['dual_sum_avg']:.1f}L(max{s['dual_sum_max']:.0f})",
            flush=True,
        )
        return s_out
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def main() -> int:
    verify_only = "--verify-only" in sys.argv[1:]
    if not verify_only:
        with base_build.build_workdir("aa_bw_build_p2_") as tmp:
            work = Path(tmp)
            base_build.prepare(base_build.SRC, work)
            # 叠加 3 个 P2 外科补丁
            for rel, fn in (
                ("engine/src/econ/tokens.rs", _patch_p2_tokens_rs),
                ("engine/src/econ/encode.rs", _patch_p2_encode_rs),
                ("engine/src/econ/cands.rs", _patch_p2_cands_rs),
            ):
                p = work / rel
                base_build._put(p, fn(p.read_bytes()))
                print(f"[patch_p2] 已应用补丁：{rel}", flush=True)

            built_env, built_cpu = base_build.build_bins(work)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_env, OUT_BIN_P2)
            shutil.copy2(built_cpu, OUT_CPU_BIN_P2)
            print(
                f"[build_p2] 已输出：{OUT_BIN_P2} ({OUT_BIN_P2.stat().st_size / 1e6:.2f} MB) | "
                f"{OUT_CPU_BIN_P2} ({OUT_CPU_BIN_P2.stat().st_size / 1e6:.2f} MB)",
                flush=True,
            )

    # 本地验证：使用 P1 最优模型 out/econ_superstack_bonus（零触碰原版与旧二进制）
    model_path = _HERE / "out" / "econ_superstack_bonus"
    assert model_path.is_file(), f"缺少验证模型：{model_path}"
    data_root = base_build.SRC / "ark"
    if not (data_root / "training" / "econ").is_dir():
        raise RuntimeError(f"data_root 异常：{data_root}")

    res_off = _run_verify(OUT_BIN_P2, model_path, data_root, games=32, seed0=9710000, equip_replace=False, label="eq0")
    res_on = _run_verify(OUT_BIN_P2, model_path, data_root, games=32, seed0=9710000, equip_replace=True, label="eq1")

    assert res_on["errs"] == 0, f"Check A 失败：ECON_EQUIP_REPLACE=1 存在报错 {res_on['err_samples']}"
    assert res_off["errs"] == 0, f"Check B 失败：ECON_EQUIP_REPLACE=0 存在报错 {res_off['err_samples']}"
    assert res_on["n_link"] == 0, f"Check A 失败：T_LINK 计数={res_on['n_link']} != 0"
    assert res_off["n_link"] == 0, f"Check B 失败：T_LINK 计数={res_off['n_link']} != 0"

    r14_drop = res_off["faWin"] - res_on["faWin"]
    print(
        f"[verify:summary] Check A/B 全通过！0 报错、T_LINK=0 | "
        f"R14(eq0->eq1): {res_off['faWin']*100:.1f}% -> {res_on['faWin']*100:.1f}% (delta={-r14_drop*100:+.1f}%)",
        flush=True,
    )
    if r14_drop > 0.15:
        print("WARN_R14_DROP_GT_15", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
