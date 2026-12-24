// SPDX-License-Identifier: GPL-3.0-or-later
// Workbench adapter, 2026-12-16; model and rules updated for AlphaArk v0.3.2 on 2026-12-24. Use the original AlphaArk candidate generator,
// tokenizer, attention network, placement generator and scorer on an observed seat.
// No replay of a simulated shop, no networking and no input-device access here.
use aa::diy::{BringSt, DiyPick, ViewGuard};
use aa::econ::{
    attn::{forward_toks, AttnWork},
    cands::{Act, EnumExtra},
    encode::St,
};
use aa::env::Shared;
use aa::game::{Dir, Game, Key, Kind, Loc, Offer, OfferSlot, Phase, Piece, Slot};
use aa::gen::{GenRs, ScorerRs};
use aa::teach::{self, Plan, WaveJs};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use stronghold_rs as aa;

type Result<T> = std::result::Result<T, String>;
fn arr(x: &Value) -> &[Value] {
    x.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn num(x: &Value, d: i64) -> i64 {
    x.as_i64().unwrap_or(d)
}
fn flag(x: &Value) -> bool {
    x.as_bool().unwrap_or(false)
}
fn text(x: &Value) -> &str {
    x.as_str().unwrap_or("")
}
fn uids(x: &Value) -> Vec<u32> {
    arr(x)
        .iter()
        .filter_map(|v| u32::try_from(v.as_u64()?).ok())
        .collect()
}
fn key(v: &Value) -> Result<Key> {
    let (c, r) = (num(&v[0], -99), num(&v[1], -99));
    if !(0..=6).contains(&c) || !(0..=3).contains(&r) {
        return Err("tile out of bounds".into());
    }
    Ok((12 - r as i32, 3 + c as i32))
}
fn plan_json(p: &Plan) -> Value {
    Value::Array(p.iter().map(|(u,(r,c),d)|json!({"uid":u,"cell":[c-3,12-r],"dir":d.as_str().to_ascii_lowercase()})).collect())
}
fn parse_plan(rows: &[Value]) -> Result<Plan> {
    rows.iter()
        .map(|v| {
            let uid = v[0]
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or("bad plan uid")?;
            let (a, b) = text(&v[1]).split_once(',').ok_or("bad plan tile")?;
            let k = (a.parse().map_err(|_| "row")?, b.parse().map_err(|_| "col")?);
            Ok((uid, k, Dir::parse(text(&v[2])).ok_or("bad direction")?))
        })
        .collect()
}

struct Engine {
    sh: Shared,
    gen: GenRs,
    scorer: ScorerRs,
    names: HashMap<String, u16>,
    items: HashMap<String, u16>,
}
impl Engine {
    fn new() -> Result<Self> {
        let sh = Shared::load(Some("econ-v0.3.2"));
        if sh.attn.is_none() {
            return Err("no attention weights".into());
        }
        let mut names = HashMap::new();
        for (i, r) in sh.d.chess.iter().enumerate() {
            if !r.is_diy && !r.is_golden && !r.name.is_empty() && r.visible {
                let prior = names.insert(r.name.clone(), i as u16);
                if let Some(old) = prior {
                    if sh.d.ch_raw(old).tier != r.tier {
                        return Err(format!("ambiguous {}", r.name));
                    }
                }
            }
        }
        let mut items = HashMap::new();
        for (i, r) in sh.d.items.iter().enumerate() {
            if !r.is_golden && !r.name.is_empty() {
                items.insert(r.name.clone(), i as u16);
            }
        }
        // Some enhanced items have a different display name from the base item.
        for (i, r) in sh.d.items.iter().enumerate() {
            if r.is_golden && !r.name.is_empty() {
                items.entry(r.name.clone()).or_insert(i as u16);
            }
        }
        Ok(Self {
            sh,
            gen: GenRs::load("placement-v0.2.0.genrs")?,
            scorer: ScorerRs::load("placement-scorer-v0.1.0.bin")?,
            names,
            items,
        })
    }

    fn item(&self, v: &Value) -> Result<u16> {
        let name = v.as_str().unwrap_or(text(&v["name"]));
        let id = *self
            .items
            .get(name)
            .ok_or_else(|| format!("unknown item {}", name))?;
        if flag(&v["elite"]) {
            Ok(self.sh.d.it(id).golden.unwrap_or(id))
        } else {
            Ok(id)
        }
    }

    fn seat<'a>(&'a self, q: &Value) -> Result<Game<'a>> {
        let sh = &self.sh;
        let mut g = Game::new(&sh.d, 1);
        // Remove every randomized setup field read by the policy. A missing boss
        // stays unknown. No privileged map, future waves or simulated rolls.
        g.round = num(&q["round"], 1);
        g.shop.level = num(&q["level"], 1);
        if !(1..=15).contains(&g.round) || !(1..=6).contains(&g.shop.level) {
            return Err("bad round/level".into());
        }
        g.phase = Phase::Prep;
        g.real_battles = true;
        g.stage_id = match text(&q["map"]) {
            "" => None,
            id => {
                let s = format!("act3autochess_{}", id);
                if sh.d.rec("stages", &s).is_none() {
                    return Err(format!("unknown map {}", id));
                }
                Some(s)
            }
        };
        g.setup.stage_id = g.stage_id.clone();
        g.setup.factions.clear();
        g.setup.type_slots.clear();
        g.setup.picks.fill(None);
        g.boss_id = q["boss"]
            .as_str()
            .filter(|x| x.starts_with("boss_"))
            .map(str::to_owned);
        g.setup.boss_id = g.boss_id.clone();
        g.setup.hidden_boss_id = if g.round == 15 {
            g.boss_id.clone()
        } else {
            None
        };
        g.bond_choice = None;
        g.disabled_bonds.clear();
        g.static_inactive_bonds = sh.d.mode_inactive_bonds.clone();
        g.banned_chess.clear();
        let bid = |s: &str| {
            sh.d.bonds
                .iter()
                .position(|b| b.name == s || b.id == s)
                .map(|i| i as u8)
        };
        for name in arr(&q["bans"]) {
            if let Some(id) = bid(text(name)) {
                g.disabled_bonds.push(id);
            }
        }
        for (i, ch) in sh.d.chess.iter().enumerate() {
            if ch.bonds.iter().any(|b| g.disabled_bonds.contains(b)) {
                g.banned_chess.push(i as u16);
            }
        }
        g.pool = aa::pool::SharedPool::new(&sh.d, &g.banned_chess);
        if let Some(layers) = q["layers"].as_object() {
            for (k, v) in layers {
                if let Some(id) = bid(k) {
                    g.layers.push((id, num(v, 0).clamp(0, 999) as f64));
                }
            }
        }
        g.band_id = Some(
            q["band"]
                .as_str()
                .filter(|s| s.starts_with("band_"))
                .unwrap_or("band_bonus")
                .into(),
        );
        g.funds = num(&q["money"], 0).clamp(0, 999) as f64;
        g.lp = num(&q["hp"], 30).clamp(0, 999) as f64;
        g.shop.frozen = flag(&q["frozen"]);
        g.shop.free_refreshes = num(&q["free"], 0).clamp(0, 99);
        g.shop.upgrade_price = num(&q["upgrade"], 99).clamp(0, 999) as f64;
        g.deploy_cap_bonus = num(&q["cap"], 8).clamp(1, 12) - sh.d.deploy_cap();
        g.preps_ended = g.round - 1;
        let boss = g.round >= 14;
        let wave = aa::waves::Wave {
            template_id: None,
            spawns: vec![],
            time_limit: 0.,
            pick: None,
        };
        if boss {
            g.boss_wave = Some(wave);
        } else {
            g.wave = Some(wave);
        }
        let mut names = self.names.clone();
        if let Some(tab) = sh.diy {
            let mut st = BringSt {
                tier: 5,
                picks: vec![],
                used_owned: vec![],
                off: g.diy_off(),
                tab,
            };
            if let Some(ti) = tab.tier_ix(5) {
                let t = &tab.tiers[ti];
                for (ci, c) in t.cands.iter().enumerate() {
                    if st.picks.len() >= t.cap || names.contains_key(&c.name) {
                        continue;
                    }
                    let si = st.picks.len();
                    let base = t.slots[si];
                    let golden = sh.d.golden_chess(base).ok_or("invalid DIY slot")?;
                    names.insert(c.name.clone(), base);
                    st.picks.push(DiyPick {
                        base,
                        golden,
                        tier: 5,
                        ti,
                        ci,
                        si,
                    });
                }
            }
            // Only observed cards enter the seat, even with the T5 loadout installed.
            g.diy_apply(&st);
        }
        let op = |v: &Value| -> Result<u16> {
            let name = text(&v["name"]);
            let id = *names
                .get(name)
                .ok_or_else(|| format!("unknown operator {}", name))?;
            if flag(&v["elite"]) {
                Ok(sh.d.golden_chess(id).unwrap_or(id))
            } else {
                Ok(id)
            }
        };
        if let Some(tiles) = q["tiles"].as_array() {
            let mut dm = vec![];
            for t in tiles {
                let k = key(t)?;
                if dm.iter().any(|&(cell, _)| cell == k) {
                    return Err("duplicate map tile".into());
                }
                dm.push((k, !flag(&t[2])));
            }
            dm.sort_by_key(|x| x.0);
            g.deploy_map = Some(dm);
        }
        g.deploy_map_now();
        let mut ids = HashSet::new();
        g.uid_seq = 10000;
        for (area, max) in [("board", 24), ("bench", 10), ("bag", 5)] {
            if arr(&q[area]).len() > max {
                return Err("too many pieces".into());
            }
            for v in arr(&q[area]) {
                let uid = u32::try_from(num(&v["uid"], 0)).map_err(|_| "bad identity")?;
                if uid == 0 || uid >= 10000 || !ids.insert(uid) {
                    return Err("repeated identity".into());
                }
                let mut p = if area == "bag" {
                    g.new_piece(Kind::Item, self.item(v)?)
                } else {
                    let mut p = g.new_piece(Kind::Chess, op(v)?);
                    for it in arr(&v["items"]).iter().take(4) {
                        p.items.push(g.new_piece(Kind::Item, self.item(it)?));
                    }
                    p
                };
                p.uid = uid;
                if area == "board" {
                    let pos = key(&v["cell"])?;
                    if g.board.has(pos) {
                        return Err("two pieces on one tile".into());
                    }
                    p.dir = Some(
                        Dir::parse(&text(&v["dir"]).to_ascii_uppercase()).unwrap_or(Dir::Right),
                    );
                    g.board.set(pos, p);
                } else {
                    let idx = num(&v["slot"], -1) as usize;
                    if idx >= max {
                        return Err("invalid slot".into());
                    }
                    let target = if area == "bag" {
                        &mut g.temp[idx]
                    } else {
                        &mut g.hand[idx]
                    };
                    if target.is_some() {
                        return Err("duplicate slot".into());
                    }
                    *target = Some(p);
                }
            }
        }
        if g.deploy_count() > g.deploy_cap() {
            return Err("invalid field count".into());
        }
        // An unrecognised occupied slot is not an empty slot. Tokens block room
        // without becoming candidates for an anonymous sale.
        for (k, limit) in [("unknown_bench", 10), ("unknown_bag", 5)] {
            for n in arr(&q[k]) {
                let idx = num(n, -1) as usize;
                if idx >= limit {
                    return Err("invalid obscured slot".into());
                }
                let p = g.new_piece(Kind::Token, 0);
                let target = if k == "unknown_bench" {
                    &mut g.hand[idx]
                } else {
                    &mut g.temp[idx]
                };
                if target.is_none() {
                    *target = Some(p);
                }
            }
        }
        for v in arr(&q["links"]) {
            if let (Some(a), Some(b)) = (v[0].as_u64(), v[1].as_u64()) {
                if ids.contains(&(a as u32)) && ids.contains(&(b as u32)) {
                    g.econ_links.push((a as u32, b as u32));
                }
            }
        }
        g.bonds = g.compute_bonds();
        let promo = flag(&q["promo"]);
        let width = num(
            &q["width"],
            if promo {
                3
            } else {
                sh.d.shop_slots(g.shop.level).0 + 1
            },
        )
        .clamp(1, 6) as usize;
        g.shop.slots = vec![None; width];
        let mut offers = vec![];
        let mut seen_slots = HashSet::new();
        for v in arr(&q["shop"]) {
            let idx = num(&v["idx"], -1) as usize;
            if idx >= width || !seen_slots.insert(idx) {
                return Err("invalid shop index".into());
            }
            let (kind, id, default) = if text(&v["kind"]) == "equipment" {
                let id = self.item(v)?;
                (Kind::Item, id, sh.d.item_price(id))
            } else {
                let id = op(v)?;
                (Kind::Chess, id, sh.d.chess_price(id))
            };
            if promo {
                offers.push((
                    idx,
                    OfferSlot {
                        kind,
                        id,
                        price: 0.,
                        sold: false,
                    },
                ));
            } else {
                g.shop.slots[idx] = Some(Slot {
                    kind,
                    id,
                    base_price: v["price"].as_f64().unwrap_or(default),
                    frozen: g.shop.frozen,
                    sold: false,
                });
            }
        }
        if promo {
            offers.sort_by_key(|x| x.0);
            if offers.is_empty() || offers.iter().enumerate().any(|(i, x)| i != x.0) {
                return Err("unreadable free choice".into());
            }
            g.offers.push(Offer {
                tier: None,
                source: "merge".into(),
                label: None,
                slots: offers.into_iter().map(|x| x.1).collect(),
                picks: Some(1),
                taken: 0,
                due: g.round,
            });
        }
        Ok(g)
    }

    fn rank(&self, q: &Value, g: &mut Game, phase: &str) -> Result<Value> {
        let sh = &self.sh;
        let stats = St {
            refreshes: num(&q["refreshes"], 0),
            buys: num(&q["buys"], 0),
            sells: num(&q["sells"], 0),
            steps: num(&q["steps"], 0),
        };
        let ctx = g.cctx(&sh.tabs);
        let ex = EnumExtra {
            froze: flag(&q["froze"]),
            fielded: &uids(&q["fielded"]),
            benched: &uids(&q["benched"]),
            linked: &uids(&q["linked"]),
        };
        let cands = match phase {
            "offer" => g.enumerate_offer(&sh.tabs, &ctx),
            "econ" => g.enumerate_econ(&sh.tabs, &sh.gains, &ctx, &ex),
            "card" => {
                let cards = arr(&q["cards"]);
                if cards.is_empty() || cards.len() > 6 {
                    return Err("invalid number of reward cards".into());
                }
                let available: Vec<_> = (0..cards.len()).collect();
                g.enumerate_cards(&sh.tabs, cards, &available, &|g, k| g.bounty_kill_chance(k))
            }
            "diy" => {
                let tab = sh.diy.ok_or("missing T5 table")?;
                let st = BringSt {
                    tier: 5,
                    picks: vec![],
                    used_owned: vec![],
                    off: g.diy_off(),
                    tab,
                };
                g.diy_candidates(&sh.tabs, &st)
            }
            _ => return Err("unknown phase".into()),
        };
        if cands.is_empty() {
            return Err("no legal choices".into());
        }
        let score = if phase == "diy" || phase == "card" {
            None
        } else {
            let s = g.score_lineup(&sh.tabs, &sh.score, num(&q["enemies"], 0) as f64);
            Some((s.total, s.dmg, s.surv, s.pen))
        };
        let tk = g.tokens(&sh.tabs, &ctx, &stats, phase, score, &cands);
        let (logits, value) = forward_toks(
            sh.attn.as_ref().ok_or("missing network")?,
            &mut AttnWork::default(),
            &tk,
            &cands,
        );
        if !value.is_finite()
            || logits.len() != cands.len()
            || !logits.iter().all(|x| x.is_finite())
        {
            return Err("invalid attention result".into());
        }
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by(|i, j| logits[*j].partial_cmp(&logits[*i]).unwrap());
        let mut ranked = Vec::new();
        for i in order {
            let act = &cands[i].act;
            let mut d: Value = serde_json::from_str(&act.json()).map_err(|e| e.to_string())?;
            d["logit"] = json!(logits[i]);
            d["index"] = json!(i);
            if let Act::Buy(slot) = act {
                let card = g.shop.slots[*slot].clone().ok_or("missing card")?;
                d["price"] = json!(g.price_of(&card) as i64);
            }
            if let Act::Diy(ti, ci) = act {
                if let Some(tab) = sh.diy {
                    d["name"] = json!(tab.tiers[*ti].cands[*ci].name);
                }
            }
            ranked.push(d);
        }
        Ok(
            json!({"phase":phase,"ranked":ranked,"value":value,"tokens":tk.n(),"features":aa::econ::cands::dyn_w()}),
        )
    }

    fn layout(&self, q: &Value, g: &mut Game) -> Result<Value> {
        let sh = &self.sh;
        let incoming = q["field_uid"].as_u64().map(|u| u as u32);
        let original: HashSet<Key> = g.board.v.iter().map(|x| x.0).collect();
        if let Some(uid) = incoming {
            if !matches!(g.find(uid), Some(Loc::Hand(_))) || !g.apply_cand(&Act::Field(uid)) {
                return Err("cannot field that unit".into());
            }
        }
        let chosen: Vec<Piece> = g
            .board
            .v
            .iter()
            .filter(|x| x.1.kind == Kind::Chess)
            .map(|x| x.1.clone())
            .collect();
        if chosen.is_empty() {
            return Ok(json!({"plan":[],"source":"empty","scored":0}));
        }
        let mut seed = g.clone();
        // Original layoutOnly and link strategy provide one candidate. Exactly the
        // fielded identities must be retained even if the legacy deploy heuristic fails.
        let plan = seed.plan_layout(&chosen);
        for _ in 0..3 {
            let mut moved = false;
            for p in &chosen {
                if let Some(&(_, k, d)) = plan.iter().find(|x| x.0 == p.uid) {
                    let loc = seed.find(p.uid);
                    if loc == Some(Loc::Board(k))
                        && seed.piece(p.uid).and_then(|v| v.dir) == Some(d)
                    {
                        continue;
                    }
                    if seed.move_to_board(p.uid, k.0, k.1, d).is_ok() && loc != Some(Loc::Board(k))
                    {
                        moved = true;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        seed.auto_links(&sh.gains);
        seed.place_links(&sh.gains);
        if chosen
            .iter()
            .all(|p| matches!(seed.find(p.uid), Some(Loc::Board(_))))
        {
            *g = seed;
        }
        let leader = g.round >= 14;
        // The live client never provides a simulation seed or hidden spawn list.
        let wave = WaveJs {
            template_id: None,
            spawns: vec![],
            routes: json!([]),
            time_limit: 0.,
            overrides: Value::Null,
            actions: vec![],
            leader,
        };
        let s = teach::state_of(g, &wave, leader);
        let request = json!({"state":s,"seed":num(&q["seed"],0),"mode":if leader{"b"}else{"a"},"K":if leader{0}else{16},"plans":!leader});
        let reply = self.gen.respond(&request)?;
        if let Some(why) = reply["fallback"].as_str() {
            if why.starts_with("feats:") {
                return Err(why.into());
            }
        }
        let rows: Vec<Vec<Value>> = if leader {
            vec![arr(&reply["plan"]).to_vec()]
        } else {
            arr(&reply["plans"])
                .iter()
                .map(|x| arr(x).to_vec())
                .collect()
        };
        let plans: Vec<Plan> = rows.iter().map(|x| parse_plan(x)).collect::<Result<_>>()?;
        if plans.is_empty() {
            return Err("empty set of layouts".into());
        }
        let values = if leader {
            vec![0.0]
        } else {
            self.scorer
                .heads(&self.gen, &s, &rows)?
                .iter()
                .zip(&plans)
                .map(|(h, p)| self.scorer.objective(&h.0, teach::prep_positional(g, p)))
                .collect::<Vec<f32>>()
        };
        if values.len() != plans.len() || !values.iter().all(|v| v.is_finite()) {
            return Err("invalid placement scores".into());
        }
        let dm = g.deploy_map_now();
        let mut best: Option<usize> = None;
        for (i, p) in plans.iter().enumerate() {
            if p.len() != chosen.len()
                || p.iter().map(|x| x.1).collect::<HashSet<_>>().len() != p.len()
                || !chosen.iter().all(|c| {
                    p.iter()
                        .any(|x| x.0 == c.uid && g.legal(c, x.1 .0, x.1 .1, None))
                })
                || !p.iter().all(|x| dm.iter().any(|t| t.0 == x.1))
            {
                continue;
            }
            // A mid-shop field action moves only its own piece. The full re-layout
            // is a separate operation once the economy policy ends its turn.
            if let Some(u) = incoming {
                if !p.iter().any(|x| x.0 == u && !original.contains(&x.1)) {
                    continue;
                }
            }
            if best.map_or(true, |j| values[i] > values[j]) {
                best = Some(i);
            }
        }
        let mut source = if leader {
            text(&reply["src"])
        } else {
            "scorer"
        };
        let out = if let Some(i) = best {
            let mut chosen_plan = plans[i].clone();
            if let Some(uid) = incoming {
                chosen_plan.retain(|x| x.0 == uid);
            }
            plan_json(&chosen_plan)
        } else if let Some(uid) = incoming {
            // AlphaArk's own Field placement order, restricted to still-free cells.
            let p = g.piece(uid).ok_or("unknown field identity")?.clone();
            let mut legal = vec![];
            for (k, _) in dm {
                if !original.contains(&k) && g.legal(&p, k.0, k.1, None) {
                    legal.push((uid, k, Dir::Right));
                    break;
                }
            }
            if legal.is_empty() {
                return Err("no free legal tile".into());
            }
            source = "field";
            plan_json(&legal)
        } else {
            return Err("no complete valid layout".into());
        };
        Ok(
            json!({"plan":out,"source":source,"picked":best,"scored":if leader{0}else{plans.len()},
                  "samples":if leader{0}else{16},"fallback":reply["fallback"],"scores":values}),
        )
    }

    fn request(&self, q: &Value) -> Result<Value> {
        let _clear = ViewGuard::new();
        if q["api"] != 1 {
            return Err("workbench protocol mismatch".into());
        }
        if q["op"] == "status" {
            return Ok(json!({"econ":"0.3.2","placement":"0.2.0","scorer":"0.1.0",
                             "device":self.gen.isa_name(),"names":self.names.len(),"items":self.items.len()}));
        }
        if q["op"] == "catalog" {
            let mut ops: Vec<_> = self.names.keys().collect();
            if let Some(tab) = self.sh.diy {
                if let Some(ti) = tab.tier_ix(5) {
                    let t = &tab.tiers[ti];
                    ops.extend(t.cands.iter().take(t.cap).map(|c| &c.name));
                }
            }
            let mut gear: Vec<_> = self.items.keys().collect();
            ops.sort();
            gear.sort();
            return Ok(json!({"operators":ops,"items":gear}));
        }
        let mut g = self.seat(q)?;
        match text(&q["op"]) {
            "rank" => self.rank(q, &mut g, if flag(&q["promo"]) { "offer" } else { "econ" }),
            "layout" => self.layout(q, &mut g),
            "card" => self.rank(q, &mut g, "card"),
            "diy" => self.rank(q, &mut g, "diy"),
            "tiles" => Ok(
                json!({"tiles":g.deploy_map_now().iter().map(|((r,c),m)|json!([c-3,12-r,!m])).collect::<Vec<_>>() }),
            ),
            _ => Err("unknown request".into()),
        }
    }
}

fn main() -> Result<()> {
    // Only the data alongside this binary are ever read. In particular a user's
    // SH_* or ECON_* variables cannot activate training, a server or another policy.
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    std::env::set_current_dir(exe.parent().ok_or("no runner directory")?)
        .map_err(|e| e.to_string())?;
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key.starts_with("SH_") || key.starts_with("ECON_") {
            std::env::remove_var(name);
        }
    }
    for (k, v) in [
        ("ECON_VERSION", "act3autochess@V3_1_1"),
        ("SH_DATA_DIR", "data"),
        ("SH_TABLES", "tables_v3_1_1.json"),
        ("SH_DIY", "diy_v3_1_1.json"),
        ("ECON_DIY", "1"),
        ("ECON_DIY_TIERS", "5"),
        ("SH_MAP_FEAT", "1"),
        // Never equip 投机骰子 (upstream default since 2026-12-23): the official
        // game makes it replace the strategy, which the nets cannot play.
        ("SH_EQUIP_BAN", "chess_item_5_06:chess_"),
        // On in live play (the real game has no ×1.3 solo march speed from R3).
        ("SH_REAL_FIXES", "all"),
        ("ECON_NO_ITEM_SELL", "1"),
        ("ECON_MORPHFEAT", "1"),
        ("ECON_OFFER_WAIT", "1"),
        ("ECON_OFFER_FEAT", "1"),
        ("ECON_MERGE_FEAT", "1"),
        ("SH_ITEM_ROW", "1"),
        ("ECON_POTENTIAL", "1"),
        ("ECON_CULTIVATE", "6=3,*=0"),
        ("SH_NO_AUTOSELL", "1"),
    ] {
        std::env::set_var(k, v);
    }
    let engine = Engine::new()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lock().lines() {
        let line = row.map_err(|x| x.to_string())?;
        let result = serde_json::from_str(&line)
            .map_err(|e| e.to_string())
            .and_then(|v| engine.request(&v));
        let value = match result {
            Ok(v) => json!({"api":1,"result":v}),
            Err(why) => json!({"api":1,"error":why}),
        };
        writeln!(out, "{}", value)
            .and_then(|_| out.flush())
            .map_err(|x| x.to_string())?;
    }
    Ok(())
}
