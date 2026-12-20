"""
离线编译可重定位 Windows 版 AlphaArk 多策略无复奏引擎：
  - bin/sh_env.exe（仿真 + 14 个非复奏纯被动策略 + 13 列 Token 编码 + 兼容原版 12 列权重）
  - bin/alphaark_cpu.exe（桌面端隔离推理引擎，支持 13 列带策略嵌入的血狼权重）

零修改原版目录（alpha_verify_01a279ab / models/alphaark），完全离线编译（不联网）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
SRC = WS / "stronghold_rl_ai" / "runs" / "alpha_verify_01a279ab"
ALPHAARK_CPU_SRC = WS / "stronghold_maa" / "alphaark" / "alphaark_cpu.rs"
OUT_DIR = Path(__file__).resolve().parent / "bin"
OUT_BIN = OUT_DIR / "sh_env.exe"
OUT_CPU_BIN = OUT_DIR / "alphaark_cpu.exe"

NON_BONUS_BANDS: tuple[str, ...] = (
    "band_cannot",
    "band_lmlee",
    "band_smith",
    "band_damaztic",
    "band_jesica",
    "band_mlynar",
    "band_kjerag",
    "band_harold",
    "band_bond",
    "band_pepe",
    "band_ioleta",
    "band_sarkazb",
    "band_amiya",
    "band_weakness",
)


def _put(dst: Path, data: bytes) -> None:
    if dst.is_file() and dst.read_bytes() == data:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".new")
    tmp.write_bytes(data)
    tmp.replace(dst)


def _replace_once(data: bytes, old: bytes, new: bytes, label: str) -> bytes:
    cnt = data.count(old)
    assert cnt == 1, f"{label}: expected 1 match, got {cnt}"
    return data.replace(old, new, 1)


def _patch_tokens_rs(data: bytes) -> bytes:
    data = _replace_once(
        data,
        b"pub const TI: usize = 12;",
        b"""pub const TI: usize = 13;
pub const NON_BONUS_BANDS: [&str; 14] = [
    "band_cannot", "band_lmlee", "band_smith", "band_damaztic",
    "band_jesica", "band_mlynar", "band_kjerag", "band_harold",
    "band_bond", "band_pepe", "band_ioleta", "band_sarkazb",
    "band_amiya", "band_weakness",
];
pub fn band_code(band: Option<&str>) -> i16 {
    let b = match band { Some(s) => s, None => return 0 };
    NON_BONUS_BANDS.iter().position(|x| *x == b).map(|i| i as i16 + 1).unwrap_or(0)
}""",
        "tokens.rs TI",
    )
    data = _replace_once(
        data,
        b"""            if map_feat() {
                tk.i[oi + 6] = stage_code(self.stage_id.as_deref());
                if let Some(s) = self.stage_id.as_deref() { for (j, v) in tile_counts(&map_tiles(d, s), self.deploy_field_of()).iter().enumerate() { tk.i[oi + 7 + j] = *v; } }
            }""",
        b"""            if map_feat() {
                tk.i[oi + 6] = stage_code(self.stage_id.as_deref());
                if let Some(s) = self.stage_id.as_deref() { for (j, v) in tile_counts(&map_tiles(d, s), self.deploy_field_of()).iter().enumerate() { tk.i[oi + 7 + j] = *v; } }
            }
            tk.i[oi + 12] = band_code(self.band_id.as_deref());""",
        "tokens.rs global band_code",
    )
    return data


def _patch_env_rs(data: bytes) -> bytes:
    data = _replace_once(
        data,
        b'pub const PORTED_BANDS: [&str; 1] = ["band_bonus"];',
        b"""pub const NON_BONUS_BANDS: [&str; 14] = [
    "band_cannot", "band_lmlee", "band_smith", "band_damaztic",
    "band_jesica", "band_mlynar", "band_kjerag", "band_harold",
    "band_bond", "band_pepe", "band_ioleta", "band_sarkazb",
    "band_amiya", "band_weakness",
];
pub const PORTED_BANDS: [&str; 15] = [
    "band_bonus",
    "band_cannot", "band_lmlee", "band_smith", "band_damaztic",
    "band_jesica", "band_mlynar", "band_kjerag", "band_harold",
    "band_bond", "band_pepe", "band_ioleta", "band_sarkazb",
    "band_amiya", "band_weakness",
];
pub fn parse_band_pool(spec: &str) -> Result<Vec<String>, String> {
    let s = spec.trim();
    if s.is_empty() { return Ok(vec![DEFAULT_BAND.to_string()]); }
    if s == "non_bonus" || s == "multi" {
        return Ok(NON_BONUS_BANDS.iter().map(|x| x.to_string()).collect());
    }
    let mut out = vec![];
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() { continue; }
        if !PORTED_BANDS.contains(&p) {
            return Err(format!("ECON_BAND={}: unsupported strategy '{}' (ported: {}, non_bonus)", spec, p, PORTED_BANDS.join(", ")));
        }
        out.push(p.to_string());
    }
    if out.is_empty() { return Err(format!("ECON_BAND={}: empty pool", spec)); }
    Ok(out)
}
pub fn resolve_band(spec: &str, seed: u32) -> String {
    let pool = parse_band_pool(spec).unwrap_or_else(|e| panic!("{}", e));
    pool[(seed as usize) % pool.len()].clone()
}""",
        "env.rs PORTED_BANDS",
    )
    data = _replace_once(
        data,
        b"        self.funds = 0.0; // \xe5\xa4\x8d\xe5\xa5\x8f keeps no funds",
        b"        if !self.keeps_funds() { self.funds = 0.0; }",
        "env.rs ps_end_prep keeps_funds",
    )
    data = _replace_once(
        data,
        b"""    if !PORTED_BANDS.contains(&cfg.band.as_str()) { panic!("ECON_BAND={}: this strategy's effects are not ported (ported: {})", cfg.band, PORTED_BANDS.join(", ")); }
    if !d.band_ids().contains(&cfg.band) { panic!("ECON_BAND={}: not a strategy of this mode (bot.js botPickBand is not ported)", cfg.band); }
    g.band_id = Some(cfg.band.clone());
    g.lp = d.start_lp(&cfg.band) as f64;""",
        b"""    let band_now = resolve_band(&cfg.band, seed);
    if !d.band_ids().contains(&band_now) { panic!("ECON_BAND={}: '{}' is not a strategy of this mode", cfg.band, band_now); }
    g.band_id = Some(band_now.clone());
    g.lp = d.start_lp(&band_now) as f64;
    g.sync_command();""",
        "env.rs run_game_cap band draft",
    )
    data = _replace_once(
        data,
        b"""        gc.band_id = Some(cfg.band.clone());
        gc.lp = d.start_lp(&cfg.band) as f64;""",
        b"""        let band_now = resolve_band(&cfg.band, g.seed);
        gc.band_id = Some(band_now.clone());
        gc.lp = d.start_lp(&band_now) as f64;
        gc.sync_command();""",
        "env.rs core_group_values band",
    )
    return data


def _patch_sh_env_rs(data: bytes) -> bytes:
    data = _replace_once(
        data,
        b'    if !stronghold_rs::env::PORTED_BANDS.contains(&band.as_str()) { eprintln!("ECON_BAND={}: this strategy\'s effects (command, opening strategy, band rules) are not ported (ported: {})", band, stronghold_rs::env::PORTED_BANDS.join(", ")); std::process::exit(2); }',
        b'    if let Err(e) = stronghold_rs::env::parse_band_pool(&band) { eprintln!("{}", e); std::process::exit(2); }',
        "sh_env.rs ECON_BAND validation",
    )
    return data


def _patch_effects_rs(data: bytes) -> bytes:
    old_block = b"""    /// \xe5\xa4\x8d\xe5\xa5\x8f (band_bonus) command passive: promote_char_extra_award on onMerge; the item onPrice discount (none queued)
    fn band_handler(&mut self, hook: Hook, ev: &mut Ev) {
        match hook {
            Hook::Merge => {
                if ev.kind == Some("chess") {
                    for (n, count) in self.command_buffs("promote_char_extra_award") {
                        let k = self.rc_bump("command:promote");
                        if k <= n { for _ in 0..count as i64 { self.push_reward_offer("command", None, None, None, None); } }
                    }
                }
            }
            Hook::Price => { if ev.kind == Some("item") { modify_price(ev, -0.0); } }
            _ => {}
        }
    }
    /// the live command skill's buffs of `key` \xe2\x86\x92 (n, count)
    fn command_buffs(&self, key: &str) -> Vec<(f64, f64)> {
        let eff = match self.command.as_ref().and_then(|c| c.current_effect_id.clone()) { Some(e) => e, None => return vec![] };
        let mut out = vec![];
        for b in self.d.file("bands").and_then(|x| x.as_object()).map(|o| o.values().collect::<Vec<_>>()).unwrap_or_default() {
            for s in b.get("skills").and_then(|x| x.as_array()).cloned().unwrap_or_default() {
                if s.get("effectId").and_then(|x| x.as_str()) != Some(eff.as_str()) { continue; }
                for bf in s.get("buffs").and_then(|x| x.as_array()).cloned().unwrap_or_default() {
                    if bf.get("key").and_then(|x| x.as_str()) == Some(key) { out.push((bnum(bf.get("bb").and_then(|x| x.get("n")), 0.0), bnum(bf.get("bb").and_then(|x| x.get("count")), 0.0))); }
                }
                return out;
            }
        }
        out
    }"""

    new_block = b"""    /// Current active command skill's raw buffs array from bands.json
    pub fn current_command_buffs(&self) -> Vec<Value> {
        let eff = match self.command.as_ref().and_then(|c| c.current_effect_id.clone()) { Some(e) => e, None => return vec![] };
        for b in self.d.file("bands").and_then(|x| x.as_object()).map(|o| o.values().collect::<Vec<_>>()).unwrap_or_default() {
            for s in b.get("skills").and_then(|x| x.as_array()).cloned().unwrap_or_default() {
                if s.get("effectId").and_then(|x| x.as_str()) == Some(eff.as_str()) {
                    return s.get("buffs").and_then(|x| x.as_array()).cloned().unwrap_or_default();
                }
            }
        }
        vec![]
    }
    /// Whether the active strategy carries unspent funds across rounds (coin_carry_over, e.g. band_cannot)
    pub fn keeps_funds(&self) -> bool {
        self.current_command_buffs().iter().any(|bf| bf.get("key").and_then(|x| x.as_str()) == Some("coin_carry_over"))
    }
    /// Per-round counter backed by self.counters (matches JS bands/meta.js roundCounter / bumpRound)
    fn band_round_counter(&mut self, key: &str) -> f64 {
        let rk = format!("{}:r", key);
        if self.counter(&rk) != self.round as f64 {
            self.set_counter(&rk, self.round as f64);
            self.set_counter(key, 0.0);
        }
        self.counter(key)
    }
    fn band_bump_round(&mut self, key: &str, n: f64) -> f64 {
        let _ = self.band_round_counter(key);
        self.inc_counter(key, n)
    }
    /// Multi-strategy passive command handler (ports bands/meta.js + bandCommandEffects.js for all 14 non-bonus bands + band_bonus)
    fn band_handler(&mut self, hook: Hook, ev: &mut Ev) {
        let buffs = self.current_command_buffs();
        if buffs.is_empty() {
            if hook == Hook::Price && ev.kind == Some("item") { modify_price(ev, -0.0); }
            return;
        }
        let bb_num = |bf: &Value, k: &str, d: f64| bnum(bf.get("bb").and_then(|x| x.get(k)), d);
        let bb_str = |bf: &Value, k: &str| bf.get("bbStr").and_then(|x| x.get(k)).and_then(|x| x.as_str()).map(|s| s.to_string());
        match hook {
            Hook::Income => {
                let r_ev = ev.round.unwrap_or(self.round);
                for bf in &buffs {
                    match bf.get("key").and_then(|x| x.as_str()).unwrap_or("") {
                        "give_coin_in_round" => {
                            let target_r = bb_num(bf, "round", -1.0).trunc() as i64;
                            if r_ev == target_r {
                                ev.income = bb_num(bf, "coin", 0.0).trunc().max(0.0);
                            }
                        }
                        "coin_carry_over" => {
                            let cap = bb_num(bf, "capital", 0.0).trunc();
                            let left = self.funds;
                            if cap > 0.0 && left >= cap {
                                let interest = bb_num(bf, "interest", 0.0).trunc();
                                let max_b = bb_num(bf, "max", f64::INFINITY).trunc();
                                let bonus = ((left / cap).floor() * interest).min(max_b);
                                if bonus > 0.0 {
                                    ev.income = ev.income.trunc() + bonus;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Hook::RoundStart => {
                let r = self.round;
                for bf in &buffs {
                    if bf.get("key").and_then(|x| x.as_str()) == Some("gain_bond_char_per_round") {
                        let r0 = bb_num(bf, "round", 1.0).trunc() as i64;
                        let every = 1i64.max(bb_num(bf, "preround", 1.0).trunc() as i64);
                        let cnt = 1i64.max(bb_num(bf, "count", 1.0).trunc() as i64);
                        if r >= r0 && (r - r0) % every == 0 {
                            let bid = bb_str(bf, "bond").and_then(|s| self.d.bid(&s));
                            let max_t = self.shop.level.max(1);
                            for _ in 0..cnt {
                                if let Some(id) = self.roll_chess(max_t, None, bid, None, false, &[]) {
                                    self.grant_chess(id, false, true, "band");
                                }
                            }
                        }
                    }
                }
            }
            Hook::PrepStart => {
                let r = self.round;
                for bf in &buffs {
                    match bf.get("key").and_then(|x| x.as_str()).unwrap_or("") {
                        "prep_start_gain_chess_from_pool_in_round" => {
                            let target_r = bb_num(bf, "round", -1.0).trunc() as i64;
                            if r != target_r { continue; }
                            let cnt = 1i64.max(bb_num(bf, "count", 1.0).trunc() as i64);
                            if let Some(pool) = bb_str(bf, "pool") {
                                for _ in 0..cnt {
                                    if let Some((kind, id, golden)) = self.roll_pool(&pool) {
                                        if kind == Kind::Chess { self.grant_chess(id, golden, true, "band"); }
                                        else if kind == Kind::Item { self.grant_item(id, true, "band"); }
                                    }
                                }
                            }
                        }
                        "prep_start_random_equip_in_round" => {
                            let target_r = bb_num(bf, "round", -1.0).trunc() as i64;
                            if r != target_r { continue; }
                            let lvl = self.shop.level.clamp(1, 6);
                            if let Some(id) = self.roll_item_id(None, Some(lvl), 6, lvl, &[]) {
                                self.grant_item(id, true, "band");
                            }
                        }
                        "preparation_start_gain_chess_from_round" => {
                            let target_r = bb_num(bf, "round", -1.0).trunc() as i64;
                            if r != target_r { continue; }
                            let cnt = 1i64.max(bb_num(bf, "count", 1.0).trunc() as i64);
                            let cid_str = bb_str(bf, "chess").or_else(|| bb_str(bf, "chess_id"));
                            let typ = bb_str(bf, "type").unwrap_or_default();
                            if let Some(s) = cid_str {
                                for _ in 0..cnt {
                                    if typ == "equip" || typ == "trap" {
                                        if let Some(iid) = self.d.iid(&s) { self.grant_item(iid, false, "band"); }
                                    } else if typ == "char" {
                                        if let Some(cid) = self.d.cid(&s) { self.grant_chess(cid, false, false, "band"); }
                                    } else if let Some(iid) = self.d.iid(&s) {
                                        self.grant_item(iid, false, "band");
                                    } else if let Some(cid) = self.d.cid(&s) {
                                        self.grant_chess(cid, false, false, "band");
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Hook::Price => {
                if ev.kind == Some("item") { modify_price(ev, -0.0); }
                if ev.kind == Some("chess") {
                    if let Some(sl) = ev.slot.clone() {
                        for bf in &buffs {
                            let k = bf.get("key").and_then(|x| x.as_str()).unwrap_or("");
                            if k == "round_buy_bond_char_price" || k == "first_buy_in_round_char_price_change" {
                                let bid = bb_str(bf, "bond").and_then(|s| self.d.bid(&s));
                                if bid.map(|b| self.d.ch(sl.id).bonds.contains(&b)).unwrap_or(false)
                                    && self.counter("band:sciurus:r") != self.round as f64
                                {
                                    let p = bb_num(bf, "price", 1.0).trunc();
                                    ev.price = ev.price.min(p);
                                }
                            }
                        }
                    }
                }
            }
            Hook::Buy => {
                if ev.kind == Some("chess") {
                    if let Some(sl) = ev.slot.clone() {
                        for bf in &buffs {
                            let k = bf.get("key").and_then(|x| x.as_str()).unwrap_or("");
                            if k == "round_buy_bond_char_price" || k == "first_buy_in_round_char_price_change" {
                                let bid = bb_str(bf, "bond").and_then(|s| self.d.bid(&s));
                                if bid.map(|b| self.d.ch(sl.id).bonds.contains(&b)).unwrap_or(false) {
                                    self.set_counter("band:sciurus:r", self.round as f64);
                                }
                            } else if k == "buy_bond_char_gain_coin" || k == "round_start_gain_coin_by_bond_char_chess_buy" {
                                let bid = bb_str(bf, "bond").and_then(|s| self.d.bid(&s));
                                if bid.map(|b| self.d.ch(sl.id).bonds.contains(&b)).unwrap_or(false) {
                                    let n = bb_num(bf, "count", 1.0).trunc();
                                    let max_c = bb_num(bf, "max_count", f64::INFINITY).trunc();
                                    let used = self.band_round_counter("band:mlynar");
                                    let add = n.min(max_c - used);
                                    if add > 0.0 {
                                        self.add_pending_funds(add);
                                        self.band_bump_round("band:mlynar", add);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Hook::LevelUp => {
                for bf in &buffs {
                    let k = bf.get("key").and_then(|x| x.as_str()).unwrap_or("");
                    if k == "shop_up_bond_refresh_once" || k == "up_shop_next_refresh_must_present_bond_char" {
                        if let Some(lvlist) = bb_str(bf, "lvlist") {
                            let hit = lvlist.split(',').filter_map(|s| s.trim().parse::<i64>().ok()).any(|lv| lv == ev.level);
                            if hit { self.inc_counter("band:pepe:special", 1.0); }
                        }
                    }
                }
            }
            Hook::Refresh => {
                if ev.trigger { return; }
                for bf in &buffs {
                    let k = bf.get("key").and_then(|x| x.as_str()).unwrap_or("");
                    if k == "shop_up_bond_refresh_once" || k == "up_shop_next_refresh_must_present_bond_char" {
                        if self.counter("band:pepe:special") > 0.0 {
                            self.inc_counter("band:pepe:special", -1.0);
                            if let Some(bid) = bb_str(bf, "bond").and_then(|s| self.d.bid(&s)) {
                                let max_t = self.shop.level.max(1);
                                let fz = self.shop.frozen;
                                for i in 0..self.shop.slots.len() {
                                    let need_swap = match &self.shop.slots[i] {
                                        Some(s) if s.kind == Kind::Chess && !s.sold => !self.d.ch(s.id).bonds.contains(&bid),
                                        _ => false,
                                    };
                                    if !need_swap { continue; }
                                    if let Some(id) = self.roll_chess(max_t, None, Some(bid), None, false, &[]) {
                                        self.set_shop_slot(i, Some((Kind::Chess, id, None, Some(fz))));
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                    } else if k == "refresh_shop_count_gain_coin_bond_char_chess" {
                        let every = bb_num(bf, "refresh_count", 0.0).trunc() as i64;
                        let max_c = bb_num(bf, "max_count", f64::INFINITY).trunc();
                        if every > 0 && self.rc.refreshes > 0 && self.rc.refreshes % every == 0 {
                            if self.band_round_counter("band:chiave") < max_c {
                                let bid = bb_str(bf, "bond").and_then(|s| self.d.bid(&s));
                                let max_t = self.shop.level.max(1);
                                if let Some(id) = self.roll_chess(max_t, None, bid, None, false, &[]) {
                                    if self.grant_chess(id, false, true, "band").is_some() {
                                        self.band_bump_round("band:chiave", 1.0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Hook::Merge => {
                if ev.kind == Some("chess") {
                    for bf in &buffs {
                        if bf.get("key").and_then(|x| x.as_str()) == Some("promote_char_extra_award") {
                            let n = bb_num(bf, "n", 0.0);
                            let count = bb_num(bf, "count", 0.0);
                            let k = self.rc_bump("command:promote");
                            if k <= n { for _ in 0..count as i64 { self.push_reward_offer("command", None, None, None, None); } }
                        }
                    }
                }
            }
            _ => {}
        }
    }"""

    return _replace_once(data, old_block, new_block, "effects.rs band_handler")


def prepare(src: Path, work: Path) -> None:
    ark, native = src / "ark", src / "native"
    for fn in sorted((ark / "engine").rglob("*")):
        if not fn.is_file() or fn.suffix not in (".rs", ".toml", ".lock"):
            continue
        data = fn.read_bytes()
        rel = fn.relative_to(ark).as_posix()
        if rel.endswith("/remote.rs"):
            data = data.replace(
                b"use std::os::unix::net::UnixStream;",
                b"""// Bloodwolf Windows build patch: disable Unix socket.
use std::fs::File as UnixStream;
fn disabled_server(_: &str) -> std::io::Result<UnixStream> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "Local CPU only"))
}""",
            ).replace(b"UnixStream::connect(&sock)", b"disabled_server(&sock)")
        elif rel == "engine/src/econ/tables.rs":
            data = data.replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/tables.json")',
                b'"./tables.json"',
            )
        elif rel.endswith("/version.rs"):
            old_fn = b"""pub fn econ_path(name: &str) -> String {
    if is_base() { return format!("{}{}", ECON_DIR, name); }
    let p = format!("{}versions/{}/{}", ECON_DIR, tag(), name);
    if !std::path::Path::new(&p).exists() { panic!("ECON_VERSION {}: missing {} (node econ/versions/build_version.mjs {})", version(), p, version()); }
    p
}"""
            new_fn = b"""pub fn econ_path(name: &str) -> String {
    let base_dir = env_nonempty("SH_ECON_DIR")
        .map(|r| format!("{}/", r.trim_end_matches(&['/', '\\\\'][..])))
        .unwrap_or_else(|| "./training/econ/".to_string());
    if is_base() { return format!("{}{}", base_dir, name); }
    let p = format!("{}versions/{}/{}", base_dir, tag(), name);
    if !std::path::Path::new(&p).exists() { panic!("ECON_VERSION {}: missing {} (SH_ECON_DIR={})", version(), p, base_dir); }
    p
}"""
            assert old_fn in data, "version.rs econ_path signature changed!"
            data = data.replace(old_fn, new_fn)
            data = data.replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/../training/econ/")',
                b'"./training/econ/"',
            ).replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/Stronghold-Protocol/")',
                b'"./upstream/"',
            )
        elif rel == "engine/src/econ/tokens.rs":
            data = _patch_tokens_rs(data)
        elif rel == "engine/src/env.rs":
            data = _patch_env_rs(data)
        elif rel == "engine/src/bin/sh_env.rs":
            data = _patch_sh_env_rs(data)
        elif rel == "engine/src/effects.rs":
            data = _patch_effects_rs(data)
        _put(work / rel, data)

    # 同时引入桌面端推理二进制源码（原样读取，不改动原文件）
    assert ALPHAARK_CPU_SRC.is_file(), f"缺少 {ALPHAARK_CPU_SRC}"
    _put(work / "engine" / "src" / "bin" / "alphaark_cpu.rs", ALPHAARK_CPU_SRC.read_bytes())

    for folder in ("vendor", "toolchain"):
        dst_f = work / folder
        if not dst_f.exists():
            shutil.copytree(native / folder, dst_f)
    _put(
        work / ".cargo" / "config.toml",
        b'[source.crates-io]\nreplace-with="local"\n[source.local]\ndirectory="vendor"\n',
    )


def build_workdir(prefix: str) -> tempfile.TemporaryDirectory:
    """每次编译独占新目录。MinGW 链接器在部分 Windows 环境下无法写入中文路径。"""
    parent = tempfile.gettempdir()
    if os.name == "nt" and not parent.isascii():
        parent = WS.anchor
    return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)


def build_bins(work: Path) -> tuple[Path, Path]:
    gcc = Path(shutil.which("gcc.exe") or "")
    if not gcc.is_file():
        raise RuntimeError("未找到 MinGW gcc.exe")
    tool = work / "toolchain" / "bin"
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
        # 临时目录可能包含空格，按 Cargo 的参数分隔符传递完整路径。
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(("-C", "link-self-contained=yes", f"--remap-path-prefix={work}=.")),
    )
    t0 = time.perf_counter()
    print(f"[build_bins] 开始离线编译 sh_env.exe + alphaark_cpu.exe (work={work})...", flush=True)
    subprocess.run(
        [
            str(tool / "cargo.exe"),
            "build",
            "--release",
            "--frozen",
            "--jobs",
            "6",
            "--bin",
            "sh_env",
            "--bin",
            "alphaark_cpu",
        ],
        cwd=work / "engine",
        env=env,
        stdin=subprocess.DEVNULL,
        check=True,
    )
    built_env = work / "target" / "release" / "sh_env.exe"
    built_cpu = work / "target" / "release" / "alphaark_cpu.exe"
    assert built_env.is_file(), f"未产出 {built_env}"
    assert built_cpu.is_file(), f"未产出 {built_cpu}"
    print(
        f"[build_bins] 编译成功！耗时 {time.perf_counter() - t0:.1f}s | "
        f"sh_env={built_env.stat().st_size / 1e6:.2f}MB, alphaark_cpu={built_cpu.stat().st_size / 1e6:.2f}MB",
        flush=True,
    )
    return built_env, built_cpu


def _smoke_env(src: Path, econ_band: str) -> dict[str, str]:
    ark = src / "ark"
    models = src / "models"
    env = dict(os.environ)
    env.update(
        {
            "ECON_VERSION": "act3autochess@V3_1_1",
            "ECON_BAND": econ_band,
            "SH_DATA_DIR": str(src / "native/formal_data/data/versions/act3autochess-v3_1_1"),
            "SH_ECON_DIR": str(ark / "training/econ"),
            "ECON_REAL": "1",
            "ECON_REAL_PICK": "all",
            "ECON_PHI": "0",
            "ECON_SALT": "0",
            "ECON_NOHUNT": "1",
            "ECON_PICK_METRIC": "mean",
            "ECON_REAL_RW": "1",
            "ECON_COMP": "0",
            "ECON_REAL_TB_MODE": "linear",
            "ECON_REAL_TB_FA": "0.5",
            "ECON_REAL_TB_HC": "0.5",
            "ECON_REAL_TB_CAP": "20",
            "ECON_REAL_TB_K": "1",
            "ECON_DIY": "1",
            "ECON_DIY_POOL": str(ark / "data/pool/diy_pool.json"),
            "SH_DIY": str(ark / "engine/diy_v3_1_1.json"),
            "ECON_MORPHFEAT": "1",
            "ECON_LINEUP14": "1",
            "SH_TABLES": str(ark / "engine/tables_v3_1_1.json"),
            "SH_LOADOUT": str(ark / "data/loadout_v3_1_1.json"),
            "ECON_POTENTIAL": "1",
            "ECON_CULTIVATE": "6=3,*=0",
            "SH_SIMDATA": str(ark / "data/simdata_v3_1_1_diy_p1.json"),
            "ECON_GEN_RS": str(models / "placement-v0.1.0.genrs"),
            "ECON_GEN_MODE": "b",
            "SH_ENEMY_BUFFS": str(ark / "training/econ/full/enemy_buffs_single20.json"),
            "ECON_DIY_TIERS": "5",
            "ECON_OFFER_WAIT": "1",
            "SH_ITEM_ROW": "1",
            "ECON_ITEM_DESTROY": "0",
            "ECON_OFFER_FEAT": "1",
            "ECON_MERGE_FEAT": "1",
            "SH_COCOON_FIX": "1",
            "SH_NO_AUTOSELL": "1",
            "SH_DEV_FIXES": "all",
            "SH_OFFER_LOCK": "1",
            "SH_LIVE_LAYERS": "all",
            "SH_REAL_FIXES": "all",
            "SH_MAP_FEAT": "1",
            "ECON_NO_ITEM_SELL": "1",
            "SH_CORE_CHOICE": "model",
            "SH_TOK": "1",
        }
    )
    return env


def smoke_test_binary(sh_env: Path, src: Path) -> None:
    out_dir = Path(tempfile.mkdtemp(prefix="aa_bw_mb_smoke_"))
    try:
        models = src / "models"
        env = _smoke_env(src, "non_bonus")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(sh_env), str(out_dir), "policy", "28", "9700000", str(models / "econ-v0.3.0"), "1", "8"],
            cwd=str(out_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"sh_env 28 局多策略冒烟失败 rc={proc.returncode}:\n{proc.stderr[-1500:]}")
        gj = json.loads((out_dir / "games.json").read_text(encoding="utf-8"))
        tk = json.loads((out_dir / "tok.json").read_text(encoding="utf-8"))
        assert int(tk["TI"]) == 13, f"expected TI=13, got {tk['TI']}"
        games = gj["games"]
        assert len(games) == 28, f"expected 28 games, got {len(games)}"
        errs = [g for g in games if g.get("err")]
        assert not errs, f"多策略冒烟存在报错：{errs[:3]}"

        # 校验 14 个非复奏策略精确各 2 局，且 Global Token 第 12 列精确等于 1–14
        tn = np.fromfile(out_dir / "tn.u8", dtype=np.uint8).astype(np.int64)
        toff = np.concatenate([[0], np.cumsum(tn)])
        ti = np.fromfile(out_dir / "ti.i16", dtype=np.int16).reshape(int(tk["T"]), int(tk["TI"]))
        tf = np.fromfile(out_dir / "tf.f16", dtype=np.float16).reshape(int(tk["T"]), int(tk["TF"])).astype(np.float32)

        counts: dict[str, int] = {}
        lmlee_checked = False
        sarkazb_checked = False
        for g in games:
            b = g["band"]
            counts[b] = counts.get(b, 0) + 1
            expected_code = NON_BONUS_BANDS.index(b) + 1
            s0, n = int(g["start"]), int(g["n"])
            assert n > 0
            g_idx = toff[s0 : s0 + n]
            codes = np.unique(ti[g_idx, 12])
            assert len(codes) == 1 and int(codes[0]) == expected_code, f"{b} token col12={codes} != {expected_code}"
            rounds = np.rint(tf[g_idx, 0] * 14.0).astype(np.int32)
            golds = tf[g_idx, 1] * 20.0
            hps = tf[g_idx, 2] * 40.0
            if b == "band_sarkazb":
                assert float(hps[rounds == 1][0]) == 40.0, f"band_sarkazb R1 HP={hps[rounds == 1][0]} != 40"
                sarkazb_checked = True
            if b == "band_lmlee":
                r1_g = golds[rounds == 1]
                r2_g = golds[rounds == 2]
                r3_g = golds[rounds == 3]
                assert len(r1_g) > 0 and float(r1_g.max()) == 0.0, f"band_lmlee R1 gold={r1_g}"
                assert len(r2_g) > 0 and float(r2_g.max()) == 0.0, f"band_lmlee R2 gold={r2_g}"
                assert len(r3_g) > 0 and float(r3_g.max()) >= 15.0, f"band_lmlee R3 gold={r3_g}"
                lmlee_checked = True

        assert set(counts.keys()) == set(NON_BONUS_BANDS), f"策略集合不完整：{counts}"
        assert all(v == 2 for v in counts.values()), f"28 局应为 14×2 均衡：{counts}"
        assert sarkazb_checked and lmlee_checked
        print(
            f"[smoke_test] 28 局 14 策略无复奏全绿通过！耗时 {dt:.2f}s | TI=13 编码/歌利亚40血/老鲤R1-2零金R3爆发全通过 | "
            f"{proc.stdout.strip().splitlines()[-1]}",
            flush=True,
        )
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def main() -> int:
    with build_workdir("aa_bw_build_") as tmp:
        work = Path(tmp)
        prepare(SRC, work)
        built_env, built_cpu = build_bins(work)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_env, OUT_BIN)
        shutil.copy2(built_cpu, OUT_CPU_BIN)
        print(
            f"[build_bins] 已输出：{OUT_BIN} ({OUT_BIN.stat().st_size / 1e6:.2f} MB) | "
            f"{OUT_CPU_BIN} ({OUT_CPU_BIN.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
        smoke_test_binary(OUT_BIN, SRC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
