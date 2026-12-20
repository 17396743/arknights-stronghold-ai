"""
===============================================================================
AlphaArk 复奏版（band_bonus）P0+P1 超叠奖励与完整分布遥测模块
===============================================================================
设计依据（Swarm 联合研究与反方交叉核查结论）：
  - 严格对齐 bloodwolf_reward.py 口径（TY_BOND: ti[:,0]==3, ti[:,1]==bond_idx+1,
    tf[:,1]>0.5 为激活，tf[:,3]*100.0 为层数；注：未改 Rust 前硬截断于 300.0L）；
  - 势能函数 phi(x) = 0.30*min(x,200) + 18.0*ln(1 + max(0,x-200)/100)（无封顶凹饱和）；
  - R1–R13 逐回合稠密增量塑形（alpha_dense=0.55）+ 连续早开奖（R4–R9 线性递减至 0）；
  - 彻底移除速杀尾项（tb_fa=tb_hc=0），仅对 >100s 极端刮痧施加 -0.5*(sec-100) 软罚；
  - 柔和门控 g = 0.25 + 0.75*I(win) + 0.15*I(hcl)，消除 -255 悬崖式方差爆炸；
  - 补齐 P0 统计口径：活跃局条件均值、p50/p90/max、100L+/150L+/200L+/280L+（近 300L 撞顶）占比。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from bloodwolf_reward import (
    IDX_MIRA,
    IDX_VISI,
    TY_BOND,
    extract_game_telemetry,
    summarize_telemetry,
)

ALPHA_DENSE = 0.55
EARLY_MAX_PTS = 6.0
FA_BASE_W = 35.0
HC_BASE_W = 55.0
LV6_BONUS = 12.0
DUAL_120_BONUS = 15.0
DUAL_180_BONUS = 12.0
TIMEOUT_GRACE_SEC = 100.0
TIMEOUT_PEN_PER_SEC = 0.5
DUAL_250_BONUS = 20.0
DUAL_300_BONUS = 25.0

REWARD_PRESETS: dict[str, dict[str, Any]] = {
    "p1": {
        "pot": "p1",
        "alpha_dense": ALPHA_DENSE,
        "early_max_pts": EARLY_MAX_PTS,
        "fa_base_w": FA_BASE_W,
        "hc_base_w": HC_BASE_W,
        "surv_bonus": 0.0,
        "lv6_bonus": LV6_BONUS,
        "fa_time_w": 0.0,
        "hc_time_w": 0.0,
        "time_tau": 30.0,
        "gate_base": 0.25,
        "gate_win": 0.75,
        "gate_hcl": 0.15,
        "dual_120": DUAL_120_BONUS,
        "dual_180": DUAL_180_BONUS,
        "dual_250": 0.0,
        "dual_300": 0.0,
    },
    # P2 阶段一（破限贪叠）：抬高稠密塑形与早开奖励，温和门控鼓励突破 300L/400L
    "p2_s1": {
        "pot": "p2",
        "alpha_dense": 0.60,
        "early_max_pts": 8.0,
        "fa_base_w": 22.0,
        "hc_base_w": 35.0,
        "surv_bonus": 0.0,
        "lv6_bonus": LV6_BONUS,
        "fa_time_w": 0.0,
        "hc_time_w": 0.0,
        "time_tau": 30.0,
        "gate_base": 0.45,
        "gate_win": 0.55,
        "gate_hcl": 0.15,
        "dual_120": 15.0,
        "dual_180": 15.0,
        "dual_250": DUAL_250_BONUS,
        "dual_300": DUAL_300_BONUS,
    },
    # P2 阶段二（稳盘收束 v2）：压低无门控前期稠密分，加入存活奖与强化 6 本奖，收紧终局门控
    "p2_s2": {
        "pot": "p2",
        "alpha_dense": 0.35,
        "early_max_pts": 5.0,
        "fa_base_w": 55.0,
        "hc_base_w": 70.0,
        "surv_bonus": 20.0,
        "lv6_bonus": 18.0,
        "fa_time_w": 0.0,
        "hc_time_w": 0.0,
        "time_tau": 30.0,
        "gate_base": 0.15,
        "gate_win": 0.85,
        "gate_hcl": 0.20,
        "dual_120": 15.0,
        "dual_180": 15.0,
        "dual_250": DUAL_250_BONUS,
        "dual_300": DUAL_300_BONUS,
    },
    # P2 超叠+指数速杀双修 v2：强化提速信号（tau=25s），对齐主人认可的 exp(-t/25) 曲线，仍杜绝塌缩回 5 本非叠层
    "p2_speedstack": {
        "pot": "p2",
        "alpha_dense": 0.35,
        "early_max_pts": 5.0,
        "fa_base_w": 55.0,
        "hc_base_w": 70.0,
        "surv_bonus": 20.0,
        "lv6_bonus": 18.0,
        "fa_time_w": 85.0,
        "hc_time_w": 100.0,
        "time_tau": 25.0,
        "gate_base": 0.15,
        "gate_win": 0.85,
        "gate_hcl": 0.20,
        "dual_120": 15.0,
        "dual_180": 15.0,
        "dual_250": DUAL_250_BONUS,
        "dual_300": DUAL_300_BONUS,
    },
}


def meter_potential(x: float) -> float:
    """凹饱和平滑势能函数：200L 内线性高斜率，200L 以上对数增长无硬封顶。"""
    v = max(0.0, float(x))
    if not math.isfinite(v):
        return 0.0
    if v <= 200.0:
        return 0.30 * v
    return 60.0 + 18.0 * math.log1p((v - 200.0) / 100.0)


def meter_potential_p2(x: float) -> float:
    """P2 破 300L 势能函数：300L 内线性高斜率 0.38/L，300L 以上次线性 0.22*(x-300)^0.90 持续拉升。"""
    v = max(0.0, float(x))
    if not math.isfinite(v):
        return 0.0
    if v <= 300.0:
        return 0.38 * v
    return 114.0 + 0.22 * ((v - 300.0) ** 0.90)


def early_open_bonus(first_r: int, max_pts: float = EARLY_MAX_PTS) -> float:
    """连续早开奖励：R4 及更早满额，R5–R9 线性递减至 R10 为 0.0。"""
    if first_r <= 0 or first_r >= 10:
        return 0.0
    return float(max_pts) * min(1.0, (10.0 - float(first_r)) / 6.0)


def exp_time_bonus(sec: float | None, cleared: bool, *, time_w: float, tau: float) -> float:
    """指数速杀奖励：仅在成功击杀且耗时有效时返回 time_w * exp(-max(0, sec) / tau)。"""
    if not cleared or sec is None or time_w <= 0.0:
        return 0.0
    try:
        t = float(sec)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(t) or tau <= 0.0:
        return 0.0
    return float(time_w * math.exp(-max(0.0, t) / float(tau)))


def _valid_sec(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def extract_superstack_telemetry(
    g: dict[str, Any],
    *,
    detail: dict[str, Any] | None = None,
    ti: np.ndarray | None = None,
    tf: np.ndarray | None = None,
    toff: np.ndarray | None = None,
    alpha_dense: float | None = None,
    reward_mode: str = "p1",
) -> dict[str, Any]:
    """提取通用遥测 + 逐回合远见/奇迹层数轨迹、首次激活回合与完整奖励拆解。"""
    if reward_mode not in REWARD_PRESETS:
        raise ValueError(f"未知 reward_mode={reward_mode}，可选：{list(REWARD_PRESETS)}")
    preset = REWARD_PRESETS[reward_mode]
    alpha_eff = float(preset["alpha_dense"]) if alpha_dense is None else float(alpha_dense)
    pot_fn = meter_potential_p2 if preset["pot"] == "p2" else meter_potential
    early_max = float(preset["early_max_pts"])

    tel = extract_game_telemetry(g, ti=ti, tf=tf, toff=toff)
    real = g.get("real") or {}

    fs_by_r: dict[int, float] = {}
    mir_by_r: dict[int, float] = {}
    fs_first_r = 0
    mir_first_r = 0

    s0 = int(g.get("start", 0))
    n = int(g.get("n", 0))
    if n > 0 and ti is not None and tf is not None and toff is not None:
        fs_run = 0.0
        mir_run = 0.0
        for step_k in range(n):
            t_a = int(toff[s0 + step_k])
            t_b = int(toff[s0 + step_k + 1])
            if t_b <= t_a:
                continue
            r_num = int(ti[t_a, 3])
            if r_num <= 0:
                r_num = int(round(float(tf[t_a, 0]) * 14.0))
            r_num = max(1, min(15, r_num))

            seg_ti = np.asarray(ti[t_a:t_b])
            seg_tf = np.asarray(tf[t_a:t_b], dtype=np.float32)
            is_bond = seg_ti[:, 0] == TY_BOND
            if np.any(is_bond):
                b_id = seg_ti[is_bond, 1] - 1
                b_act = seg_tf[is_bond, 1] > 0.5
                b_lay = seg_tf[is_bond, 3] * 100.0

                m_fs = b_id == IDX_VISI
                if np.any(m_fs):
                    v_fs = float(b_lay[m_fs].max())
                    if v_fs > fs_run:
                        fs_run = v_fs
                    if fs_first_r == 0 and bool(np.any(b_act[m_fs])):
                        fs_first_r = r_num

                m_mir = b_id == IDX_MIRA
                if np.any(m_mir):
                    v_mir = float(b_lay[m_mir].max())
                    if v_mir > mir_run:
                        mir_run = v_mir
                    if mir_first_r == 0 and bool(np.any(b_act[m_mir])):
                        mir_first_r = r_num

            if fs_run > fs_by_r.get(r_num, 0.0):
                fs_by_r[r_num] = fs_run
            if mir_run > mir_by_r.get(r_num, 0.0):
                mir_by_r[r_num] = mir_run

    # 确保最大层数与 extract_game_telemetry 一致（注意：bloodwolf_reward 返回 fs_max_layers / mir_max_layers）
    fs_max = max(float(tel.get("fs_max_layers", 0.0)), max(fs_by_r.values(), default=0.0))
    mir_max = max(float(tel.get("mir_max_layers", 0.0)), max(mir_by_r.values(), default=0.0))

    # 逐回合稠密增量塑形（R1–R13，不依赖终局门控）
    dense_by_r: dict[int, float] = {}
    prev_fs = 0.0
    prev_mir = 0.0
    dense_sum = 0.0
    for r_num in range(1, 14):
        cur_fs = max(prev_fs, fs_by_r.get(r_num, prev_fs))
        cur_mir = max(prev_mir, mir_by_r.get(r_num, prev_mir))
        d_phi = (pot_fn(cur_fs) - pot_fn(prev_fs)) + (
            pot_fn(cur_mir) - pot_fn(prev_mir)
        )
        r_pts = alpha_eff * d_phi
        if fs_first_r == r_num:
            r_pts += early_open_bonus(fs_first_r, early_max)
        if mir_first_r == r_num:
            r_pts += early_open_bonus(mir_first_r, early_max)
        if r_pts != 0.0:
            dense_by_r[r_num] = r_pts
            dense_sum += r_pts
        prev_fs = cur_fs
        prev_mir = cur_mir

    # 若首开发生在 R14/R15，不给早开奖（early_open_bonus 已自动为 0）
    fa = float(tel.get("fa", 0.0))
    hc = float(tel.get("hc", 0.0))
    win = bool(real.get("win") or tel.get("win"))
    hcl = bool(real.get("hcl") or tel.get("hcl"))
    fa_sec = _valid_sec(real.get("faSec") if "faSec" in real else tel.get("faSec"))
    hc_sec = _valid_sec(real.get("hcSec") if "hcSec" in real else tel.get("hcSec"))

    fa_pen = TIMEOUT_PEN_PER_SEC * max(0.0, (fa_sec or 0.0) - TIMEOUT_GRACE_SEC) if fa_sec is not None else 0.0
    hc_pen = TIMEOUT_PEN_PER_SEC * max(0.0, (hc_sec or 0.0) - TIMEOUT_GRACE_SEC) if hc_sec is not None else 0.0
    time_tau = float(preset.get("time_tau", 30.0))
    r14_time = exp_time_bonus(fa_sec, win, time_w=float(preset.get("fa_time_w", 0.0)), tau=time_tau)
    r15_time = exp_time_bonus(hc_sec, hcl, time_w=float(preset.get("hc_time_w", 0.0)), tau=time_tau)
    dead = bool(real.get("dead") or tel.get("dead"))
    surv_pts = float(preset.get("surv_bonus", 0.0)) if (not dead) else 0.0
    r14_pts = float(preset["fa_base_w"]) * fa - fa_pen + surv_pts + r14_time

    gate = (
        float(preset["gate_base"])
        + (float(preset["gate_win"]) if win else 0.0)
        + (float(preset["gate_hcl"]) if hcl else 0.0)
    )
    lv6_pts = float(preset.get("lv6_bonus", LV6_BONUS)) if int(tel.get("max_lv", 0)) >= 6 else 0.0
    dual_pts = (
        (float(preset["dual_120"]) if (fs_max >= 120.0 and mir_max >= 120.0) else 0.0)
        + (float(preset["dual_180"]) if (fs_max >= 180.0 and mir_max >= 180.0) else 0.0)
        + (float(preset["dual_250"]) if (fs_max >= 250.0 and mir_max >= 250.0) else 0.0)
        + (float(preset["dual_300"]) if (fs_max >= 300.0 and mir_max >= 300.0) else 0.0)
    )
    term_stack_pts = (1.0 - alpha_eff) * gate * (
        pot_fn(fs_max) + pot_fn(mir_max) + dual_pts
    )
    r15_pts = float(preset["hc_base_w"]) * hc - hc_pen + lv6_pts + term_stack_pts + r15_time
    total_r = dense_sum + r14_pts + r15_pts
    if not math.isfinite(total_r):
        total_r = 0.0

    # 可选 detail 解析（仅评测开启 SH_DETAIL=1 时记录小局输数与血量轨迹）
    lost_rounds: list[int] = []
    round_lp: dict[int, float] = {}
    if detail is not None and isinstance(detail.get("rounds"), list):
        for rd in detail["rounds"]:
            if not isinstance(rd, dict):
                continue
            r_num = int(rd.get("r", 0) or 0)
            if r_num <= 0:
                continue
            if "lpAfter" in rd and rd["lpAfter"] is not None:
                round_lp[r_num] = float(rd["lpAfter"])
            elif "lp" in rd and rd["lp"] is not None:
                round_lp[r_num] = float(rd["lp"])
            if 1 <= r_num <= 13:
                fight = rd.get("fight") or {}
                if len(fight.get("leaked") or ()) > 0:
                    lost_rounds.append(r_num)

    tel.update(
        {
            "fs_layers": round(fs_max, 2),
            "mir_layers": round(mir_max, 2),
            "fs_max_layers": round(fs_max, 1),
            "mir_max_layers": round(mir_max, 1),
            "fs_active": bool(tel.get("fs_active") or fs_first_r > 0),
            "mir_active": bool(tel.get("mir_active") or mir_first_r > 0),
            "dual_sum": round(fs_max + mir_max, 2),
            "fs_first_r": int(fs_first_r),
            "mir_first_r": int(mir_first_r),
            "dense_by_r": {str(k): round(v, 5) for k, v in sorted(dense_by_r.items())},
            "dense_sum": round(dense_sum, 4),
            "r14_time": round(r14_time, 4),
            "r15_time": round(r15_time, 4),
            "r14_pts": round(r14_pts, 4),
            "r15_pts": round(r15_pts, 4),
            "total_R": round(total_r, 4),
            "reward_mode": reward_mode,
            "fa_sec": round(fa_sec, 3) if fa_sec is not None else None,
            "hc_sec": round(hc_sec, 3) if hc_sec is not None else None,
            "fa_le15": bool(win and fa_sec is not None and fa_sec <= 15.0),
            "fa_le20": bool(win and fa_sec is not None and fa_sec <= 20.0),
            "fa_le25": bool(win and fa_sec is not None and fa_sec <= 25.0),
            "hc_le20": bool(hcl and hc_sec is not None and hc_sec <= 20.0),
            "hc_le25": bool(hcl and hc_sec is not None and hc_sec <= 25.0),
            "hc_le30": bool(hcl and hc_sec is not None and hc_sec <= 30.0),
            "small_losses": len(sorted(set(lost_rounds))),
            "round_lp": {str(k): round(v, 2) for k, v in sorted(round_lp.items())},
        }
    )
    return tel


def compute_superstack_step_rewards(
    tel: dict[str, Any],
    step_rounds: np.ndarray,
    *,
    rew_scale: float = 0.025,
) -> np.ndarray:
    """将逐回合 Δphi/早开奖与 R14/R15 终局分精确落到步奖励数组，保证 sum == total_R * rew_scale。"""
    n = int(len(step_rounds))
    r_arr = np.zeros(n, dtype=np.float64)
    if n <= 0:
        return r_arr

    scale = float(rew_scale)

    def _last_step_le(target_r: int) -> int:
        idxs = np.flatnonzero(step_rounds <= target_r)
        if len(idxs) > 0:
            return int(idxs[-1])
        return n - 1

    dense_by_r = tel.get("dense_by_r") or {}
    for rk, pts in dense_by_r.items():
        val = float(pts)
        if val != 0.0:
            r_arr[_last_step_le(int(rk))] += val * scale

    r14_pts = float(tel.get("r14_pts", 0.0))
    if r14_pts != 0.0:
        r_arr[_last_step_le(14)] += r14_pts * scale

    r15_pts = float(tel.get("r15_pts", 0.0))
    if r15_pts != 0.0:
        r_arr[n - 1] += r15_pts * scale

    return r_arr


def _pct(vals: list[float], q: float) -> float:
    return round(float(np.percentile(vals, q)), 2) if vals else 0.0


def summarize_superstack_telemetry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总无条件均值、活跃局条件均值、p50/p90/max、分档占比与近 300L 撞顶率。"""
    base = summarize_telemetry(rows, preset="gambler_multiband_v1")
    n = max(1, len(rows))

    tot_rs = [float(r["total_R"]) for r in rows]
    fs_all = [float(r.get("fs_layers", 0.0)) for r in rows]
    mir_all = [float(r.get("mir_layers", 0.0)) for r in rows]
    dual_all = [float(r.get("fs_layers", 0.0)) + float(r.get("mir_layers", 0.0)) for r in rows]

    fs_act_vals = [float(r.get("fs_layers", 0.0)) for r in rows if r.get("fs_active")]
    mir_act_vals = [float(r.get("mir_layers", 0.0)) for r in rows if r.get("mir_active")]
    fs_r1_list = [int(r["fs_first_r"]) for r in rows if int(r.get("fs_first_r", 0)) > 0]
    mir_r1_list = [int(r["mir_first_r"]) for r in rows if int(r.get("mir_first_r", 0)) > 0]

    def _rate(pred) -> float:
        return round(sum(1 for r in rows if pred(r)) / n, 4)

    fs_avg = round(float(np.mean(fs_all)), 2) if fs_all else 0.0
    mir_avg = round(float(np.mean(mir_all)), 2) if mir_all else 0.0
    fs_p90 = _pct(fs_all, 90)
    mir_p90 = _pct(mir_all, 90)
    dual_150 = _rate(lambda r: r.get("fs_layers", 0.0) >= 150.0 and r.get("mir_layers", 0.0) >= 150.0)
    dual_250 = _rate(lambda r: r.get("fs_layers", 0.0) >= 250.0 and r.get("mir_layers", 0.0) >= 250.0)
    dual_300 = _rate(lambda r: r.get("fs_layers", 0.0) >= 300.0 and r.get("mir_layers", 0.0) >= 300.0)
    any_300 = _rate(lambda r: max(r.get("fs_layers", 0.0), r.get("mir_layers", 0.0)) >= 300.0)
    any_400 = _rate(lambda r: max(r.get("fs_layers", 0.0), r.get("mir_layers", 0.0)) >= 400.0)

    fa_secs = [float(r["fa_sec"]) for r in rows if r.get("win") and r.get("fa_sec") is not None]
    hc_secs = [float(r["hc_sec"]) for r in rows if r.get("hcl") and r.get("hc_sec") is not None]
    r14_ts = [float(r.get("r14_time", 0.0)) for r in rows]
    r15_ts = [float(r.get("r15_time", 0.0)) for r in rows]

    fa_mean = round(float(np.mean(fa_secs)), 2) if fa_secs else float("nan")
    hc_mean = round(float(np.mean(hc_secs)), 2) if hc_secs else float("nan")
    sel_score_p2 = round(
        fs_avg
        + mir_avg
        + 0.35 * (fs_p90 + mir_p90)
        + 40.0 * dual_150
        + 60.0 * dual_250
        + 90.0 * dual_300
        + 35.0 * any_300,
        3,
    )
    fa_s = fa_mean if math.isfinite(fa_mean) else 40.0
    hc_s = hc_mean if math.isfinite(hc_mean) else 50.0
    sel_score_speedstack = round(
        sel_score_p2
        + 45.0 * max(0.0, 40.0 - fa_s) / 25.0
        + 45.0 * max(0.0, 50.0 - hc_s) / 30.0,
        3,
    )

    base.update(
        {
            "total_R": round(float(np.mean(tot_rs)), 3) if tot_rs else 0.0,
            "max_total_R": round(float(np.max(tot_rs)), 2) if tot_rs else 0.0,
            "r14_time_avg": round(float(np.mean(r14_ts)), 2) if r14_ts else 0.0,
            "r15_time_avg": round(float(np.mean(r15_ts)), 2) if r15_ts else 0.0,
            "fs_avg_layers": fs_avg,
            "fs_cond_avg": round(float(np.mean(fs_act_vals)), 2) if fs_act_vals else 0.0,
            "fs_p50": _pct(fs_all, 50),
            "fs_p90": fs_p90,
            "fs_max_layers": round(float(max(fs_all)), 1) if fs_all else 0.0,
            "fs_first_r_avg": round(float(np.mean(fs_r1_list)), 2) if fs_r1_list else 0.0,
            "fs_100_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 100.0),
            "fs_150_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 150.0),
            "fs_200_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 200.0),
            "fs_280_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 280.0),
            "fs_300_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 300.0),
            "fs_400_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 400.0),
            "mir_avg_layers": mir_avg,
            "mir_cond_avg": round(float(np.mean(mir_act_vals)), 2) if mir_act_vals else 0.0,
            "mir_p50": _pct(mir_all, 50),
            "mir_p90": mir_p90,
            "mir_max_layers": round(float(max(mir_all)), 1) if mir_all else 0.0,
            "mir_first_r_avg": round(float(np.mean(mir_r1_list)), 2) if mir_r1_list else 0.0,
            "mir_100_rate": _rate(lambda r: r.get("mir_layers", 0.0) >= 100.0),
            "mir_150_rate": _rate(lambda r: r.get("mir_layers", 0.0) >= 150.0),
            "mir_200_rate": _rate(lambda r: r.get("mir_layers", 0.0) >= 200.0),
            "mir_280_rate": _rate(lambda r: r.get("mir_layers", 0.0) >= 280.0),
            "mir_300_rate": _rate(lambda r: r.get("mir_layers", 0.0) >= 300.0),
            "mir_400_rate": _rate(lambda r: r.get("mir_layers", 0.0) >= 400.0),
            "dual_sum_avg": round(float(np.mean(dual_all)), 2) if dual_all else 0.0,
            "dual_sum_p50": _pct(dual_all, 50),
            "dual_sum_p90": _pct(dual_all, 90),
            "dual_sum_max": round(float(max(dual_all)), 1) if dual_all else 0.0,
            "dual_meter_rate": _rate(lambda r: bool(r.get("fs_active")) and bool(r.get("mir_active"))),
            "dual_60_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 60.0 and r.get("mir_layers", 0.0) >= 60.0),
            "dual_100_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 100.0 and r.get("mir_layers", 0.0) >= 100.0),
            "dual_150_rate": dual_150,
            "dual_200_rate": _rate(lambda r: r.get("fs_layers", 0.0) >= 200.0 and r.get("mir_layers", 0.0) >= 200.0),
            "dual_250_rate": dual_250,
            "dual_300_rate": dual_300,
            "any_300_rate": any_300,
            "any_400_rate": any_400,
            "faKillSec": fa_mean,
            "faKillSec_p50": round(float(np.percentile(fa_secs, 50)), 2) if fa_secs else float("nan"),
            "hcKillSec": hc_mean,
            "hcKillSec_p50": round(float(np.percentile(hc_secs, 50)), 2) if hc_secs else float("nan"),
            "fa_le15_rate": _rate(lambda r: bool(r.get("fa_le15"))),
            "fa_le20_rate": _rate(lambda r: bool(r.get("fa_le20"))),
            "fa_le25_rate": _rate(lambda r: bool(r.get("fa_le25"))),
            "hc_le25_rate": _rate(lambda r: bool(r.get("hc_le25"))),
            "hc_le30_rate": _rate(lambda r: bool(r.get("hc_le30"))),
            "sel_score": round(fs_avg + mir_avg + 0.35 * (fs_p90 + mir_p90) + 40.0 * dual_150, 3),
            "sel_score_p2": sel_score_p2,
            "sel_score_speedstack": sel_score_speedstack,
        }
    )
    return base


def load_superstack_run(
    run_dir: Path,
    *,
    alpha_dense: float | None = None,
    reward_mode: str = "p1",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取单次 sh_env 输出目录并返回逐局超叠遥测与汇总（支持有/无 detail.jsonl）。"""
    gj = json.loads((run_dir / "games.json").read_text(encoding="utf-8"))
    tok_meta = json.loads((run_dir / "tok.json").read_text(encoding="utf-8"))
    ti_w, tf_w, t_tot = int(tok_meta["TI"]), int(tok_meta["TF"]), int(tok_meta["T"])
    tn = np.fromfile(run_dir / "tn.u8", dtype=np.uint8).astype(np.int64)
    toff = np.concatenate([[0], np.cumsum(tn)])
    ti = np.memmap(run_dir / "ti.i16", dtype=np.int16, mode="r", shape=(t_tot, ti_w))
    tf = np.memmap(run_dir / "tf.f16", dtype=np.float16, mode="r", shape=(t_tot, tf_w))

    detail_by_seed: dict[int, dict[str, Any]] = {}
    det_path = run_dir / "detail.jsonl"
    if det_path.is_file():
        with det_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "seed" in obj:
                    detail_by_seed[int(obj["seed"])] = obj

    rows: list[dict[str, Any]] = []
    for g in gj["games"]:
        if g.get("err"):
            continue
        seed = int(g.get("seed", 0))
        rows.append(
            extract_superstack_telemetry(
                g,
                detail=detail_by_seed.get(seed),
                ti=ti,
                tf=tf,
                toff=toff,
                alpha_dense=alpha_dense,
                reward_mode=reward_mode,
            )
        )
    return rows, summarize_superstack_telemetry(rows)
