"""
===============================================================================
AlphaArk · 血狼破军极致赌狗版（bloodwolf_reward.py）遥测解析与奖励函数
===============================================================================
零修改 AlphaArk Rust 引擎仿真物理：
  - 直接从 sh_env.exe 原生输出的 games.json + tn.u8 + ti.i16 + tf.f16 提取每局完整遥测：
      * 真实战果：faWin (R14)、hid (隐藏核心解锁)、hcClear (R15)、dead、faSec/hcSec、hidSum
      * 血狼赌狗指标：max_lv / lv5 / lv6 / lv5_round / lv6_round / peak_gold / min_hp /
        total_refreshes / total_buys / 投资人(17) / 远见(15) / 奇迹(16) 激活与最高层数 /
        三位一体数 / 主核心阵营
  - 提供 3 套可切换预设（gambler_v1 / gambler_v2_wild / gambler_v2_bal），
    采用「允许前期卖血贪上限 + 终局通关门控兑现」结构，杜绝无脑送死刷分。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# 与 engine/src/econ/cands.rs BONDS[26] 100% 一致
BONDS: tuple[str, ...] = (
    "yanShip", "sargonShip", "victoriaShip", "kjeragShip", "egirShip",
    "siracusaShip", "kazimierzShip", "ursusShip", "iberiaShip", "lethaniaShip",
    "preciShip", "swiftShip", "skillfulShip", "steadShip", "deputShip",
    "visiShip", "miraShip", "investShip", "raidShip", "indomShip",
    "maniShip", "emptyShip", "soloShip", "suntShip", "docShip", "arcaneShip",
)
BOND_CN: dict[str, str] = {
    "yanShip": "炎",
    "sargonShip": "萨尔贡",
    "victoriaShip": "维多利亚",
    "kjeragShip": "谢拉格",
    "egirShip": "阿戈尔",
    "siracusaShip": "叙拉古",
    "kazimierzShip": "卡西米尔",
    "ursusShip": "乌萨斯",
    "iberiaShip": "伊比利亚",
    "lethaniaShip": "莱塔尼亚",
}
BAND_CN: dict[str, str] = {
    "band_cannot": "坎诺特(利滚利)",
    "band_lmlee": "老鲤(得闲饮茶)",
    "band_smith": "奥达(全力熔铸)",
    "band_damaztic": "变形者集群(变形同构)",
    "band_jesica": "杰西卡(集结指示)",
    "band_mlynar": "玛恩纳(业务指标)",
    "band_kjerag": "休露丝(雪域礼赠)",
    "band_harold": "哈洛德(人才盲盒)",
    "band_bond": "贾维(团伙行动)",
    "band_pepe": "佩佩(博学多通)",
    "band_ioleta": "伊奥莱塔(统御号令)",
    "band_sarkazb": "歌利亚(坚不可摧40血)",
    "band_amiya": "阿米娅(众志合一)",
    "band_weakness": "陈(以己之长)",
    "band_bonus": "复奏(二重奏)",
}
IDX_VISI = 15    # 远见
IDX_MIRA = 16    # 奇迹
IDX_INVEST = 17  # 投资人

TY_GLOBAL = 0
TY_BOND = 3

# 预设权重配置（均对标 AlphaArk 原生 R≈18..42 标度，PPO 内统一乘 REW=0.1）
BLOODWOLF_PRESETS: dict[str, dict[str, float]] = {
    "gambler_v1": {
        "surv_w": 5.0,
        "fa_w": 10.0,
        "hc_w": 22.0,
        "tb_fa": 0.5,
        "tb_hc": 0.5,
        "lv6_surv_imm": 4.0,
        "lv6_win": 14.0,
        "lv6_fast11": 4.0,
        "lv6_fast12": 2.5,
        "lv5_win": 2.0,
        "lv4_pen": 4.0,
        "inv_act_imm": 2.5,
        "inv_act_win": 6.0,
        "inv_layer_k": 0.08,
        "inv_100_win": 3.0,
        "fs_act_imm": 1.0,
        "fs_act_win": 2.5,
        "fs_layer_k": 0.05,
        "fs_100_win": 2.5,
        "fs_180_win": 2.5,
        "mir_act_imm": 0.8,
        "mir_act_win": 2.0,
        "mir_layer_k": 0.04,
        "mir_100_win": 2.0,
        "trinity2_win": 3.0,
        "trinity3_win": 7.0,
        "gold_cap": 8.0,
        "gold_slope": 0.35,
        "refresh_cap": 4.0,
        "clutch10_win": 2.5,
        "clutch5_win": 2.5,
        "hidsum_cap": 10.0,
        "hidsum_per50": 1.5,
        "loss_gate_scale": 0.20,
    },
    # 更极致赌狗加压版（若 Stage 1 风格拉差还不够疯时启用）
    "gambler_v2_wild": {
        "surv_w": 4.0,
        "fa_w": 9.0,
        "hc_w": 24.0,
        "tb_fa": 0.5,
        "tb_hc": 0.5,
        "lv6_surv_imm": 6.5,
        "lv6_win": 18.0,
        "lv6_fast11": 5.5,
        "lv6_fast12": 3.5,
        "lv5_win": 1.5,
        "lv4_pen": 6.0,
        "inv_act_imm": 4.0,
        "inv_act_win": 8.5,
        "inv_layer_k": 0.10,
        "inv_100_win": 4.5,
        "fs_act_imm": 1.5,
        "fs_act_win": 3.5,
        "fs_layer_k": 0.06,
        "fs_100_win": 3.0,
        "fs_180_win": 3.0,
        "mir_act_imm": 1.2,
        "mir_act_win": 2.5,
        "mir_layer_k": 0.05,
        "mir_100_win": 2.5,
        "trinity2_win": 4.5,
        "trinity3_win": 10.0,
        "gold_cap": 11.0,
        "gold_slope": 0.45,
        "refresh_cap": 5.5,
        "clutch10_win": 3.5,
        "clutch5_win": 3.5,
        "hidsum_cap": 12.0,
        "hidsum_per50": 1.8,
        "loss_gate_scale": 0.25,
    },
    # 胜率稳盘精修版（若 Stage 1 风格已爆表但 faWin 掉太狠时启用）
    "gambler_v2_bal": {
        "surv_w": 5.0,
        "fa_w": 14.0,
        "hc_w": 24.0,
        "tb_fa": 0.5,
        "tb_hc": 0.5,
        "lv6_surv_imm": 0.0,
        "lv6_win": 16.0,
        "lv6_fast11": 4.0,
        "lv6_fast12": 2.5,
        "lv5_win": 2.0,
        "lv4_pen": 3.5,
        "inv_act_imm": 1.0,
        "inv_act_win": 7.5,
        "inv_layer_k": 0.08,
        "inv_100_win": 3.5,
        "fs_act_imm": 0.5,
        "fs_act_win": 3.0,
        "fs_layer_k": 0.05,
        "fs_100_win": 2.5,
        "fs_180_win": 2.5,
        "mir_act_imm": 0.4,
        "mir_act_win": 2.0,
        "mir_layer_k": 0.04,
        "mir_100_win": 2.0,
        "trinity2_win": 3.5,
        "trinity3_win": 8.0,
        "gold_cap": 8.0,
        "gold_slope": 0.35,
        "refresh_cap": 4.0,
        "clutch10_win": 2.5,
        "clutch5_win": 2.5,
        "hidsum_cap": 10.0,
        "hidsum_per50": 1.5,
        "loss_gate_scale": 0.0,
    },
    # 无复奏 14 策略专属血狼预设：适度抬升通关权重应对无复奏更高难度，保持强冲 6 本与电表/贪钱驱动
    "gambler_multiband_v1": {
        "surv_w": 5.0,
        "fa_w": 12.0,
        "hc_w": 24.0,
        "tb_fa": 0.5,
        "tb_hc": 0.5,
        "lv6_surv_imm": 3.0,
        "lv6_win": 14.0,
        "lv6_fast11": 4.0,
        "lv6_fast12": 2.5,
        "lv5_win": 2.5,
        "lv4_pen": 3.5,
        "inv_act_imm": 2.0,
        "inv_act_win": 6.0,
        "inv_layer_k": 0.08,
        "inv_100_win": 3.0,
        "fs_act_imm": 1.0,
        "fs_act_win": 2.5,
        "fs_layer_k": 0.05,
        "fs_100_win": 2.5,
        "fs_180_win": 2.5,
        "mir_act_imm": 0.8,
        "mir_act_win": 2.0,
        "mir_layer_k": 0.04,
        "mir_100_win": 2.0,
        "trinity2_win": 3.0,
        "trinity3_win": 7.0,
        "gold_cap": 9.0,
        "gold_slope": 0.35,
        "refresh_cap": 4.0,
        "clutch10_win": 2.5,
        "clutch5_win": 2.5,
        "hidsum_cap": 10.0,
        "hidsum_per50": 1.5,
        "loss_gate_scale": 0.15,
    },
}


def _linear_tb(real: dict[str, Any], key: str, base_w: float, tb_k: float, cap_s: float = 20.0, rec_k: float = 1.0) -> float:
    won = bool(real.get("win" if key == "fa" else "hcl", False))
    if not won or real.get(key + "Sec") is None:
        return 0.0
    rem = float(real.get(key + "Rem") or 0.0)
    if 0.0 < cap_s < 120.0:
        rem = min(1.0, rem / (1.0 - cap_s / 120.0))
    if rec_k > 0.0:
        rem = (1.0 + rec_k) * rem / (1.0 + rec_k * rem)
    return base_w * tb_k * rem


def extract_game_telemetry(
    g: dict[str, Any],
    *,
    ti: np.ndarray | None = None,
    tf: np.ndarray | None = None,
    toff: np.ndarray | None = None,
) -> dict[str, Any]:
    """从单局 games.json 记录与对应的 token 数组（若有）提取完整血狼赌狗遥测。"""
    real = g.get("real") or {}
    dead = bool(real.get("dead", False))
    rd_end = int(real.get("round", g.get("rounds", 0)) or 0)
    win = bool(real.get("win", False))
    hid = bool(real.get("hid", False))
    hcl = bool(real.get("hcl", False))
    fa = float(real.get("fa", 0.0) or 0.0)
    hc = float(real.get("hc", 0.0) or 0.0)
    hid_sum = float(real.get("hidSum", 0.0) or 0.0)

    max_lv = 1
    lv5_r = 0
    lv6_r = 0
    peak_gold = 0.0
    min_hp = 40.0
    total_refreshes = 0.0
    total_buys = 0.0
    inv_act = False
    fs_act = False
    mir_act = False
    inv_max = 0.0
    fs_max = 0.0
    mir_max = 0.0
    top_core = "unknown"

    s0 = int(g.get("start", 0))
    n = int(g.get("n", 0))
    if ti is not None and tf is not None and toff is not None and n > 0:
        # 全局 Token 每步恒位于 toff[s]（第 0 个 Token）
        g_idx = toff[s0 : s0 + n]
        g_tf = np.asarray(tf[g_idx], dtype=np.float32)

        rounds = np.rint(g_tf[:, 0] * 14.0).astype(np.int32)
        golds = g_tf[:, 1] * 20.0
        hps = g_tf[:, 2] * 40.0
        lvs = np.rint(g_tf[:, 3] * 6.0).astype(np.int32)
        refs = g_tf[:, 6] * 16.0
        buys = g_tf[:, 7] * 10.0

        max_lv = int(lvs.max()) if len(lvs) else 1
        lv5_hits = rounds[lvs >= 5]
        lv6_hits = rounds[lvs >= 6]
        if len(lv5_hits):
            lv5_r = int(lv5_hits[0])
        if len(lv6_hits):
            lv6_r = int(lv6_hits[0])
        peak_gold = float(golds.max()) if len(golds) else 0.0
        pos_hps = hps[hps > 0.0]
        if len(pos_hps):
            min_hp = float(pos_hps.min())

        # 每回合累计最高刷新与购买次数
        for r_u in np.unique(rounds):
            m = rounds == r_u
            total_refreshes += float(refs[m].max())
            total_buys += float(buys[m].max())

        # 盟约 Token（ti[:,0]==3, ti[:,1]==bond_idx+1）
        t_start = int(toff[s0])
        t_end = int(toff[s0 + n])
        seg_ti = np.asarray(ti[t_start:t_end])
        seg_tf = np.asarray(tf[t_start:t_end], dtype=np.float32)
        is_bond = seg_ti[:, 0] == TY_BOND
        if np.any(is_bond):
            b_id = seg_ti[is_bond, 1] - 1
            b_act = seg_tf[is_bond, 1] > 0.5
            b_lay = seg_tf[is_bond, 3] * 100.0

            m_inv = b_id == IDX_INVEST
            if np.any(m_inv):
                inv_act = bool(np.any(b_act[m_inv]))
                inv_max = float(b_lay[m_inv].max())
            m_fs = b_id == IDX_VISI
            if np.any(m_fs):
                fs_act = bool(np.any(b_act[m_fs]))
                fs_max = float(b_lay[m_fs].max())
            m_mir = b_id == IDX_MIRA
            if np.any(m_mir):
                mir_act = bool(np.any(b_act[m_mir]))
                mir_max = float(b_lay[m_mir].max())

            # 终局最后一步的 10 核心阵营（按人数与层数排序）
            last_t0 = int(toff[s0 + n - 1])
            last_t1 = int(toff[s0 + n])
            lti = np.asarray(ti[last_t0:last_t1])
            ltf = np.asarray(tf[last_t0:last_t1], dtype=np.float32)
            lm = (lti[:, 0] == TY_BOND) & (lti[:, 1] >= 1) & (lti[:, 1] <= 10)
            if np.any(lm):
                c_ids = lti[lm, 1] - 1
                c_cnt = ltf[lm, 0] * 6.0
                c_lay = ltf[lm, 3] * 100.0
                best_k = int(np.argmax(c_cnt * 1000.0 + c_lay))
                top_core = BONDS[int(c_ids[best_k])]

    trinity_cnt = int(inv_act) + int(fs_act) + int(mir_act)
    band_id = str(g.get("band") or "unknown")
    return {
        "seed": int(g.get("seed", 0)),
        "band": band_id,
        "win": win,
        "hid": hid,
        "hcl": hcl,
        "dead": dead,
        "round": rd_end,
        "fa": fa,
        "hc": hc,
        "faSec": real.get("faSec"),
        "hcSec": real.get("hcSec"),
        "faRem": real.get("faRem"),
        "hcRem": real.get("hcRem"),
        "hidSum": hid_sum,
        "max_lv": max_lv,
        "lv5": max_lv >= 5,
        "lv6": max_lv >= 6,
        "lv5_round": lv5_r,
        "lv6_round": lv6_r,
        "peak_gold": round(peak_gold, 2),
        "min_hp": round(min_hp, 2),
        "total_refreshes": round(total_refreshes, 1),
        "total_buys": round(total_buys, 1),
        "inv_active": inv_act,
        "inv_max_layers": round(inv_max, 1),
        "fs_active": fs_act,
        "fs_max_layers": round(fs_max, 1),
        "mir_active": mir_act,
        "mir_max_layers": round(mir_max, 1),
        "trinity_count": trinity_cnt,
        "top_core": top_core,
    }


def compute_bloodwolf_reward(tel: dict[str, Any], preset: str = "gambler_v1") -> float:
    """计算单局血狼极致赌狗版总回报 R（未乘 REW=0.1；PPO 内部统一乘 0.1）。"""
    cfg = BLOODWOLF_PRESETS[preset]
    n_norm = 13
    s_surv = max(0, min(n_norm, tel["round"] - 1)) if tel["dead"] else n_norm
    r_surv = cfg["surv_w"] * s_surv * (s_surv + 1) / (n_norm * (n_norm + 1))
    r_base = (
        r_surv
        + cfg["fa_w"] * tel["fa"]
        + cfg["hc_w"] * tel["hc"]
        + _linear_tb(tel, "fa", cfg["fa_w"], cfg["tb_fa"])
        + _linear_tb(tel, "hc", cfg["hc_w"], cfg["tb_hc"])
    )

    win = bool(tel["win"])
    dead = bool(tel["dead"])
    win_gate = 1.0 if win else (cfg["loss_gate_scale"] * tel["fa"] if not dead else 0.0)
    rd = int(tel["round"])

    bonus = 0.0
    # 1. 极致冲 6 本
    if tel["lv6"]:
        if (not dead) or rd >= 11:
            bonus += cfg["lv6_surv_imm"]
        bonus += cfg["lv6_win"] * win_gate
        lv6_r = int(tel["lv6_round"])
        if 0 < lv6_r <= 11:
            bonus += cfg["lv6_fast11"] * win_gate
        elif lv6_r == 12:
            bonus += cfg["lv6_fast12"] * win_gate
    elif tel["lv5"]:
        bonus += cfg["lv5_win"] * win_gate
    else:
        bonus -= cfg["lv4_pen"]

    # 2. 三位一体电表倒转（投资人 / 远见 / 奇迹）
    if tel["inv_active"]:
        if (not dead) or rd >= 10:
            bonus += cfg["inv_act_imm"]
        bonus += cfg["inv_act_win"] * win_gate
        bonus += cfg["inv_layer_k"] * min(float(tel["inv_max_layers"]), 180.0) * (0.3 + 0.7 * win_gate)
        if tel["inv_max_layers"] >= 100.0:
            bonus += cfg["inv_100_win"] * win_gate

    if tel["fs_active"]:
        if (not dead) or rd >= 10:
            bonus += cfg["fs_act_imm"]
        bonus += cfg["fs_act_win"] * win_gate
        bonus += cfg["fs_layer_k"] * min(float(tel["fs_max_layers"]), 200.0) * (0.3 + 0.7 * win_gate)
        if tel["fs_max_layers"] >= 100.0:
            bonus += cfg["fs_100_win"] * win_gate
        if tel["fs_max_layers"] >= 180.0:
            bonus += cfg["fs_180_win"] * win_gate

    if tel["mir_active"]:
        if (not dead) or rd >= 10:
            bonus += cfg["mir_act_imm"]
        bonus += cfg["mir_act_win"] * win_gate
        bonus += cfg["mir_layer_k"] * min(float(tel["mir_max_layers"]), 200.0) * (0.3 + 0.7 * win_gate)
        if tel["mir_max_layers"] >= 100.0:
            bonus += cfg["mir_100_win"] * win_gate

    if tel["trinity_count"] >= 3:
        bonus += cfg["trinity3_win"] * win_gate
    elif tel["trinity_count"] >= 2:
        bonus += cfg["trinity2_win"] * win_gate

    # 3. 疯狂峰值资金 + 高刷牌周转 + 丝血锁血翻盘（仅真赢 R14 才发锁血奖）
    gold_b = min(cfg["gold_cap"], max(0.0, (float(tel["peak_gold"]) - 16.0) * cfg["gold_slope"]))
    bonus += gold_b * (0.25 + 0.75 * win_gate)

    ref_b = min(cfg["refresh_cap"], max(0.0, (float(tel["total_refreshes"]) - 20.0) * 0.12))
    bonus += ref_b * win_gate

    if win:
        if tel["min_hp"] <= 10.0:
            bonus += cfg["clutch10_win"]
        if tel["min_hp"] <= 5.0:
            bonus += cfg["clutch5_win"]

    # 4. 百层总叠层核爆 (hidSum)
    hs_b = min(cfg["hidsum_cap"], max(0.0, (float(tel["hidSum"]) - 350.0) / 50.0) * cfg["hidsum_per50"])
    bonus += hs_b * (0.3 + 0.7 * win_gate)

    total = float(r_base + bonus)
    if not math.isfinite(total):
        return 0.0
    return total


def summarize_telemetry(rows: list[dict[str, Any]], preset: str = "gambler_v1") -> dict[str, Any]:
    """聚合一组对局遥测，产出真实战果 + 血狼赌狗面板 + 综合选模分。"""
    n = max(1, len(rows))
    fa_win = sum(1 for r in rows if r["win"]) / n
    hid = sum(1 for r in rows if r["hid"]) / n
    hc_clear = sum(1 for r in rows if r["hcl"]) / n
    dead = sum(1 for r in rows if r["dead"]) / n
    lv5 = sum(1 for r in rows if r["lv5"]) / n
    lv6 = sum(1 for r in rows if r["lv6"]) / n
    avg_lv = float(np.mean([r["max_lv"] for r in rows])) if rows else 0.0
    lv6_rs = [r["lv6_round"] for r in rows if r["lv6_round"] > 0]
    avg_lv6_r = float(np.mean(lv6_rs)) if lv6_rs else 0.0
    avg_peak_g = float(np.mean([r["peak_gold"] for r in rows])) if rows else 0.0
    max_peak_g = max((r["peak_gold"] for r in rows), default=0.0)
    g25 = sum(1 for r in rows if r["peak_gold"] >= 25.0) / n
    g35 = sum(1 for r in rows if r["peak_gold"] >= 35.0) / n
    inv_r = sum(1 for r in rows if r["inv_active"]) / n
    fs_r = sum(1 for r in rows if r["fs_active"]) / n
    mir_r = sum(1 for r in rows if r["mir_active"]) / n
    inv_avg_l = float(np.mean([r["inv_max_layers"] for r in rows])) if rows else 0.0
    fs_avg_l = float(np.mean([r["fs_max_layers"] for r in rows])) if rows else 0.0
    mir_avg_l = float(np.mean([r["mir_max_layers"] for r in rows])) if rows else 0.0
    inv_max_l = max((r["inv_max_layers"] for r in rows), default=0.0)
    fs_max_l = max((r["fs_max_layers"] for r in rows), default=0.0)
    mir_max_l = max((r["mir_max_layers"] for r in rows), default=0.0)
    trin2 = sum(1 for r in rows if r["trinity_count"] >= 2) / n
    trin3 = sum(1 for r in rows if r["trinity_count"] >= 3) / n
    clutch10 = sum(1 for r in rows if r["win"] and r["min_hp"] <= 10.0) / n
    clutch5 = sum(1 for r in rows if r["win"] and r["min_hp"] <= 5.0) / n
    avg_min_hp = float(np.mean([r["min_hp"] for r in rows])) if rows else 0.0
    avg_refs = float(np.mean([r["total_refreshes"] for r in rows])) if rows else 0.0
    avg_hidsum = float(np.mean([r["hidSum"] for r in rows if r["hidSum"] > 0] or [0.0]))
    max_hidsum = max((r["hidSum"] for r in rows), default=0.0)
    fa_secs = [float(r["faSec"]) for r in rows if r["win"] and r["faSec"] is not None]
    hc_secs = [float(r["hcSec"]) for r in rows if r["hcl"] and r["hcSec"] is not None]
    avg_bw_r = float(np.mean([compute_bloodwolf_reward(r, preset) for r in rows])) if rows else 0.0
    facs = Counter(BOND_CN.get(r["top_core"], r["top_core"]) for r in rows)

    by_band: dict[str, dict[str, Any]] = {}
    band_groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        b = str(r.get("band") or "unknown")
        band_groups.setdefault(b, []).append(r)
    for b, grp in sorted(band_groups.items()):
        m = max(1, len(grp))
        by_band[b] = {
            "name": BAND_CN.get(b, b),
            "n": len(grp),
            "faWin": round(sum(1 for x in grp if x["win"]) / m, 4),
            "hid": round(sum(1 for x in grp if x["hid"]) / m, 4),
            "hcClear": round(sum(1 for x in grp if x["hcl"]) / m, 4),
            "dead": round(sum(1 for x in grp if x["dead"]) / m, 4),
            "avg_lv": round(float(np.mean([x["max_lv"] for x in grp])), 2),
            "lv6_rate": round(sum(1 for x in grp if x["lv6"]) / m, 4),
            "avg_peak_gold": round(float(np.mean([x["peak_gold"] for x in grp])), 1),
            "trinity2_rate": round(sum(1 for x in grp if x["trinity_count"] >= 2) / m, 4),
            "avg_hidSum": round(float(np.mean([x["hidSum"] for x in grp if x["hidSum"] > 0] or [0.0])), 1),
        }

    return {
        "n": len(rows),
        "bw_R": round(avg_bw_r, 3),
        "faWin": round(fa_win, 4),
        "hid": round(hid, 4),
        "hcClear": round(hc_clear, 4),
        "dead": round(dead, 4),
        "faKillSec": round(float(np.mean(fa_secs)), 2) if fa_secs else None,
        "hcKillSec": round(float(np.mean(hc_secs)), 2) if hc_secs else None,
        "avg_hidSum": round(avg_hidsum, 1),
        "max_hidSum": round(max_hidsum, 1),
        "avg_lv": round(avg_lv, 3),
        "lv5_rate": round(lv5, 4),
        "lv6_rate": round(lv6, 4),
        "avg_lv6_round": round(avg_lv6_r, 2),
        "avg_peak_gold": round(avg_peak_g, 2),
        "max_peak_gold": round(max_peak_g, 1),
        "gold25_rate": round(g25, 4),
        "gold35_rate": round(g35, 4),
        "inv_rate": round(inv_r, 4),
        "inv_avg_layers": round(inv_avg_l, 1),
        "inv_max_layers": round(inv_max_l, 1),
        "fs_rate": round(fs_r, 4),
        "fs_avg_layers": round(fs_avg_l, 1),
        "fs_max_layers": round(fs_max_l, 1),
        "mir_rate": round(mir_r, 4),
        "mir_avg_layers": round(mir_avg_l, 1),
        "mir_max_layers": round(mir_max_l, 1),
        "trinity2_rate": round(trin2, 4),
        "trinity3_rate": round(trin3, 4),
        "clutch10_rate": round(clutch10, 4),
        "clutch5_rate": round(clutch5, 4),
        "avg_min_hp": round(avg_min_hp, 2),
        "avg_refreshes": round(avg_refs, 1),
        "top_factions": facs.most_common(8),
        "by_band": by_band,
    }


def load_run_telemetry(run_dir: Path, preset: str = "gambler_v1") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """直接读取 sh_env.exe 输出目录（要求 SH_TOK=1），返回每局遥测列表与聚合汇总。"""
    gj = json.loads((run_dir / "games.json").read_text(encoding="utf-8"))
    tok_meta = json.loads((run_dir / "tok.json").read_text(encoding="utf-8"))
    ti_w, tf_w, t_tot = int(tok_meta["TI"]), int(tok_meta["TF"]), int(tok_meta["T"])
    tn = np.fromfile(run_dir / "tn.u8", dtype=np.uint8).astype(np.int64)
    toff = np.concatenate([[0], np.cumsum(tn)])
    ti = np.memmap(run_dir / "ti.i16", dtype=np.int16, mode="r", shape=(t_tot, ti_w))
    tf = np.memmap(run_dir / "tf.f16", dtype=np.float16, mode="r", shape=(t_tot, tf_w))
    rows = [extract_game_telemetry(g, ti=ti, tf=tf, toff=toff) for g in gj["games"] if not g.get("err")]
    return rows, summarize_telemetry(rows, preset=preset)
