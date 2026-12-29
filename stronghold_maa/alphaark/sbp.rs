// SPDX-License-Identifier: GPL-3.0-or-later
//! 只在进程边界转换字段，原生协议和 SBP 共用同一套候选生成与计分。
use super::{Brain, Profile, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Session {
    pub started: bool,
    pub closed: bool,
    match_id: Option<String>,
    last: u64,
    pending: BTreeMap<u64, (Value, usize)>,
}

fn list<'a>(s: &'a Value, key: &str, limit: usize) -> Result<&'a [Value]> {
    match &s[key] {
        Value::Null => Ok(&[]),
        Value::Array(v) if v.len() <= limit => Ok(v),
        _ => Err(format!("{} 列表无效", key)),
    }
}

fn identifier(v: &Value) -> Result<&str> {
    v.as_str()
        .filter(|s| !s.is_empty() && s.len() <= 96)
        .ok_or_else(|| "缺少有效请求标识".to_owned())
}

fn canonical_slot(columns: &[Value], row: &Value) -> Result<usize> {
    let slot = row["slot"].as_u64().filter(|v| *v < 6).ok_or("无效卡位")?;
    columns
        .iter()
        .position(|x| x.as_u64() == Some(slot))
        .ok_or_else(|| "卡位不在本次商店中".into())
}

fn translate(s: &Value, phase: &str) -> Result<(Value, Vec<Value>)> {
    if !matches!(s["mode"].as_str(), Some("solo" | "coop"))
        || !matches!(s["round"].as_u64(), Some(1..=15))
        || !matches!(s["level"].as_u64(), Some(1..=6))
    {
        return Err("对局模式、回合或等级缺失".into());
    }
    let promo = phase == "promo";
    let op = match phase {
        "prep" | "promo" => "rank",
        "placement" => "layout",
        "reward" => "card",
        _ => return Err("不支持的决策阶段".into()),
    };
    let mut q = json!({"api":1,"op":op,"promo":promo,"is_coop":s["mode"]=="coop",
        "band":s["strategy"]["id"], "strategy_skill_ready":s["strategy"]["skill"]["ready"]});
    for (src, dst) in [
        ("round", "round"),
        ("level", "level"),
        ("hp", "hp"),
        ("money", "money"),
        ("deploy_cap", "cap"),
        ("upgrade_cost", "upgrade"),
        ("free_refreshes", "free"),
        ("shop_locked", "frozen"),
        ("bonds", "layers"),
        ("banned_bonds", "bans"),
        ("map_id", "map"),
        ("boss_id", "boss"),
        ("seed", "seed"),
        ("incoming_uid", "field_uid"),
        ("tiles", "tiles"),
        ("unknown_bench", "unknown_bench"),
        ("unknown_bag", "unknown_bag"),
        ("links", "links"),
        ("reward_choices", "cards"),
    ] {
        if !s[src].is_null() {
            q[dst] = s[src].clone();
        }
    }
    for field in [
        "refreshes",
        "buys",
        "sells",
        "steps",
        "froze",
        "fielded",
        "benched",
        "linked",
    ] {
        if !s["history"][field].is_null() {
            q[field] = s["history"][field].clone();
        }
    }
    for field in [
        "include_current",
        "match_identical",
        "incremental_field",
        "move_penalty",
        "cycle_penalty",
        "turn_penalty",
    ] {
        if !s["layout"][field].is_null() {
            q[field] = s["layout"][field].clone();
        }
    }
    for (src, dst, limit) in [
        ("board", "board", 12),
        ("bench", "bench", 10),
        ("equip_bag", "bag", 5),
    ] {
        let mut units = Vec::new();
        for u in list(s, src, limit)? {
            let mut unit = json!({"name":u["name"],"uid":u["uid"],"elite":u["elite"],
                            "items":u["items"],"slot":u["slot"]});
            if src == "board" {
                unit["cell"] = json!([u["col"], u["row"]]);
                unit["dir"] = u["dir"].clone();
            }
            units.push(unit);
        }
        q[dst] = json!(units);
    }
    // 按屏幕物理槽位保留空洞，装备列顺序与模型的内部顺序在这里互转。
    let cards = list(s, if promo { "promo_choices" } else { "shop" }, 6)?;
    let columns = list(s, "shop_slots", 6)?.to_vec();
    for (i, slot) in columns.iter().enumerate() {
        if !matches!(slot.as_u64(), Some(0..=5)) || columns[..i].contains(slot) {
            return Err("商店物理槽位重复或越界".into());
        }
    }
    if !columns.is_empty() {
        q["width"] = json!(columns.len());
    }
    let mut shop = Vec::new();
    let mut seen = Vec::new();
    for card in cards {
        if card["bought"] == true {
            continue;
        }
        let kind = match card["kind"].as_str() {
            Some("operator") => "operator",
            Some("equipment") => "equipment",
            _ => return Err("未确认的卡片类型".into()),
        };
        let idx = canonical_slot(&columns, card)?;
        if seen.contains(&idx) {
            return Err("多个商品共用同一卡位".into());
        }
        seen.push(idx);
        let row = json!({"idx":idx,"kind":kind,"name":card["name"],"price":card["base_cost"]});
        shop.push(row);
    }
    q["shop"] = json!(shop);
    q["no_link"] = json!(s["allow_link"] == false);
    if phase == "reward" {
        // 联机其他人已选过的卡不参与排名。回传的依然是原画面上的选择编号。
        let mut reward_slots = Vec::new();
        for card in list(s, "reward_choices", 6)? {
            let slot = &card["index"];
            if !matches!(slot.as_u64(), Some(0..=5)) || reward_slots.contains(slot) {
                return Err("奖励卡编号重复或越界".into());
            }
            reward_slots.push(slot.clone());
        }
        return Ok((q, reward_slots));
    }
    Ok((q, columns))
}

fn candidate(a: &Value, slots: &[Value]) -> Result<Option<Value>> {
    let mut v = match a["kind"].as_str().unwrap_or("") {
        "refresh" => json!({"kind":"refresh_shop"}),
        "freeze" => json!({"kind":"toggle_lock_shop"}),
        "level" => json!({"kind":"level_up"}),
        "end" => json!({"kind":"end_prep"}),
        "buy" | "offer" => {
            let i = a["idx"].as_u64().ok_or("商店动作缺少槽位")? as usize;
            let slot = slots.get(i).ok_or("模型返回了不存在的卡位")?;
            if a["kind"] == "offer" {
                json!({"kind":"choose_reward","index":slot})
            } else {
                json!({"kind":"buy_shop","slot":slot})
            }
        }
        "card" => {
            let i = a["idx"].as_u64().ok_or("奖励卡缺少编号")? as usize;
            let idx = slots.get(i).ok_or("奖励编号不在候选中")?;
            json!({"kind":"choose_reward","index":idx})
        }
        "field" => json!({"kind":"deploy","uid":a["uid"]}),
        "sell" => json!({"kind":"sell","uid":a["uid"]}),
        "bench" => json!({"kind":"retreat_to_bench","uid":a["uid"]}),
        "equip" => json!({"kind":"equip","item_uid":a["item"],"target_uid":a["target"]}),
        "link" => json!({"kind":"link","uid":a["source"],"target_uid":a["target"]}),
        "strategy_skill" => json!({"kind":"use_strategy_skill","target_uid":a["target_uid"]}),
        _ => return Ok(None),
    };
    if a["logit"].is_number() {
        v["score"] = a["logit"].clone();
    }
    Ok(Some(v))
}

fn decide(engine: &Brain, state: &Value, phase: &str) -> Result<Vec<Value>> {
    let (q, slots) = translate(state, phase)?;
    let payload = engine(&q)?;
    let mut candidates = Vec::new();
    if phase == "placement" {
        let placements: Vec<Value> = list(&payload, "plan", 12)?
            .iter()
            .map(|p| json!({"uid":p["uid"],"col":p["cell"][0],"row":p["cell"][1],"dir":p["dir"]}))
            .collect();
        if !placements.is_empty() {
            candidates.push(json!({"kind":"set_formation","placements":placements}));
        }
    } else {
        for row in list(&payload, "ranked", 512)? {
            if let Some(v) = candidate(row, &slots)? {
                candidates.push(v);
            }
        }
    }
    Ok(candidates)
}

impl Session {
    pub fn handle(&mut self, q: &Value, id: &str, cfg: &Profile, engine: &Brain) -> Result<Value> {
        if q["protocol"] != "sbp:1" {
            return Err("不允许切换协议".into());
        }
        let ty = q["type"].as_str().ok_or("缺少消息类型")?;
        let rid = identifier(&q["request_id"])?;
        if matches!(ty, "decide" | "action_feedback" | "session_end")
            && (self.match_id.is_none() || self.match_id.as_deref() != q["match_id"].as_str())
        {
            return Err("对局编号已过期".into());
        }
        let mut reply = match ty {
            "hello" if !self.started => {
                self.started = true;
                json!({"type":"hello_ack","engine_id":id,"engine_version":"1",
                    "trust_tier":"trusted_pinned","capabilities":["economy","placement","reward"],
                    "supports_strategy_skill":cfg.active_strategy.is_some(),"game_versions":[cfg.rule_version],
                    "recommended_mode":"both","legacy":cfg.legacy,"layer_cap":cfg.feature_layer_cap})
            }
            "session_start" if self.started && self.match_id.is_none() => {
                let key = identifier(&q["match_id"])?;
                self.match_id = Some(key.to_owned());
                self.last = 0;
                self.pending.clear();
                json!({"type":"session_ack","match_id":key})
            }
            "decide" if self.started => {
                let seq = q["state_seq"].as_u64().ok_or("缺少状态版本")?;
                let state = &q["snapshot"];
                if seq <= self.last
                    || state["state_seq"] != seq
                    || state["phase"] != q["phase"]
                    || state["timeout_ms"] != q["timeout_ms"]
                    || state["game_version"] != cfg.rule_version
                    || !matches!(q["timeout_ms"].as_u64(), Some(1..=30000))
                {
                    return Err("过期、超时或局面版本不符".into());
                }
                self.last = seq;
                let candidates = decide(engine, state, identifier(&q["phase"])?)?;
                self.pending
                    .insert(seq, (q["request_id"].clone(), candidates.len()));
                if self.pending.len() > 8 {
                    self.pending.pop_first();
                }
                json!({"type":"decision","match_id":self.match_id,"state_seq":seq,"candidates":candidates})
            }
            "action_feedback" if self.started => {
                let seq = q["state_seq"].as_u64().ok_or("缺少回执版本")?;
                let (prior, count) = self.pending.get(&seq).ok_or("没有对应的待确认动作")?;
                if prior != &q["decision_id"]
                    || !q["ok"].is_boolean()
                    || q["action_index"]
                        .as_u64()
                        .is_none_or(|i| i >= *count as u64)
                {
                    return Err("回执与候选不匹配".into());
                }
                self.pending.remove(&seq);
                json!({"type":"feedback_ack","match_id":self.match_id,"state_seq":seq})
            }
            "session_end" if self.started => {
                let key = self.match_id.take();
                self.pending.clear();
                json!({"type":"session_ended","match_id":key})
            }
            "shutdown" if self.started => {
                self.closed = true;
                json!({"type":"shutdown_ack"})
            }
            _ => return Err("未握手、对局不符或请求顺序无效".into()),
        };
        reply["protocol"] = json!("sbp:1");
        reply["request_id"] = json!(rid);
        Ok(reply)
    }
}
