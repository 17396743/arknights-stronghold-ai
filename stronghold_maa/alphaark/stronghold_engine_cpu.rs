// SPDX-License-Identifier: GPL-3.0-or-later
//! 单一离线推理入口。每个进程只装载一个已知配置，配置不接受脚本、插件或命令行路径。
mod conditional;
mod ops15;
mod sbp;
mod standard;

use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{self, BufRead, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, String>;
type Brain = Box<dyn Fn(&Value) -> Result<Value>>;
const MAX_LINE: u64 = 262_144;
const PROFILES: &str = include_str!("engine_profiles.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    arch: String,
    rule_version: String,
    econ: String,
    placement: String,
    activation: String,
    strategy_embedding: bool,
    feature_layer_cap: u16,
    offer_lock: bool,
    allow_link: bool,
    active_strategy: Option<String>,
    diy_tiers: Vec<u8>,
    placement_mode: String,
    legacy_rules: Option<LegacyRules>,
    #[serde(skip)]
    legacy: bool,
    #[serde(skip)]
    coop: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyRules {
    feature_layer_cap: u16,
    allow_link: bool,
    classic_layout: bool,
    legacy_projection: bool,
}

fn config() -> Result<(String, Profile)> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    let legacy = args.last().is_some_and(|v| v == "--legacy");
    if legacy {
        args.pop();
    }
    let coop = args.last().is_some_and(|v| v == "--coop");
    if coop {
        args.pop();
    }
    let meta = Path::new("engine_profile.json");
    let supplied: Option<Value> = if meta.try_exists().map_err(|e| e.to_string())? {
        if !meta.is_file()
            || meta.is_symlink()
            || fs::metadata(meta).map_err(|e| e.to_string())?.len() > 16384
        {
            return Err("无效的模型配置文件".into());
        }
        Some(
            serde_json::from_slice(&fs::read(meta).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let id = match args.as_slice() {
        [arg, name] if arg == "--model" => name.as_str(),
        [] => supplied
            .as_ref()
            .and_then(|v| v["id"].as_str())
            .unwrap_or("alphaark"),
        _ => return Err("请指定 --model 和配置编号".into()),
    };
    let spec: Value = serde_json::from_str(PROFILES).map_err(|e| e.to_string())?;
    let key = spec["profiles"][id].as_str().ok_or("未知模型配置")?;
    let flags = &spec["compatibility"][key];
    if let Some(ref data) = supplied {
        if data != &json!({"schema":1,"id":id,"switches":flags}) {
            return Err("模型开关与内置版本不符".into());
        }
    }
    let mut cfg: Profile = serde_json::from_value(flags.clone()).map_err(|e| e.to_string())?;
    if coop && cfg.placement_mode != "prepfin" {
        return Err("仅分模式层数表的模型需要 --coop".into());
    }
    cfg.coop = coop;
    // 只切换旧权重训练时的特征与候选口径。不允许外部输入任意开关。
    if legacy {
        cfg.legacy = true;
        if let Some(rules) = &cfg.legacy_rules {
            cfg.feature_layer_cap = rules.feature_layer_cap;
            cfg.allow_link = rules.allow_link;
        }
    }
    if ![300, 999].contains(&cfg.feature_layer_cap) || cfg.rule_version != "v3_1_1" {
        return Err("不支持的规则或特征版本".into());
    }
    Ok((id.to_owned(), cfg))
}

fn run() -> Result<()> {
    // 在启动推理线程之前清除训练和实验环境，规则仅由受信任的配置决定。
    for (key, _) in env::vars_os() {
        let k = key.to_string_lossy().to_ascii_uppercase();
        if ["SH_", "ECON_", "OPS15_"]
            .iter()
            .any(|prefix| k.starts_with(prefix))
        {
            env::remove_var(key);
        }
    }
    let (id, cfg) = config()?;
    let engine = match cfg.arch.as_str() {
        "attention" => standard::open(&cfg)?,
        "conditional" => conditional::open(&cfg)?,
        "ops15" => ops15::open(&cfg)?,
        _ => return Err("没有此网络架构".into()),
    };
    let mut protocol = sbp::Session::default();
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = std::io::Read::take(&mut input, MAX_LINE + 1)
            .read_until(b'\n', &mut buf)
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if n as u64 > MAX_LINE || buf.last() != Some(&b'\n') {
            return Err("消息过长或缺少换行".into());
        }
        let result = serde_json::from_slice(&buf)
            .map_err(|e| e.to_string())
            .and_then(|q: Value| {
                if protocol.started || q["protocol"] == "sbp:1" {
                    return protocol.handle(&q, &id, &cfg, &engine);
                }
                let mut value = engine(&q)?;
                if q["op"] == "status" {
                    value["unified"] = json!(1);
                    value["legacy"] = json!(cfg.legacy);
                    value["profile_id"] = json!(id);
                    value["layer_cap"] = json!(cfg.feature_layer_cap);
                    value["activation"] = json!(cfg.activation);
                    value["diy_tiers"] = json!(cfg.diy_tiers);
                    value["placement_mode"] = json!(cfg.placement_mode);
                }
                Ok(json!({"api":1,"result":value}))
            });
        let reply = result.unwrap_or_else(|why| {
            if protocol.started {
                json!({"protocol":"sbp:1","type":"error","error":why})
            } else {
                json!({"api":1,"error":why})
            }
        });
        writeln!(out, "{}", reply)
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
        if protocol.closed {
            break;
        }
    }
    Ok(())
}

fn main() {
    if let Err(why) = run() {
        eprintln!("{}", why);
        std::process::exit(2);
    }
}
