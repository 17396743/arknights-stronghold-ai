"""
===============================================================================
AlphaArk 原版 98% 模型「零小局奖励 + 大局指数速杀」奖励与遥测模块
===============================================================================
奖励定义（R1–R13 小局严格 0 分，含生存分归零）：
  - R14 终极突袭：r14 = 70 * fa + I(win 且 faSec 有效) * 70 * exp(-max(0, faSec) / 25)
  - R15 隐藏核心：r15 = 70 * hc + I(hcl 且 hcSec 有效) * 70 * exp(-max(0, hcSec) / 25)
  - total_R = r14 + r15（理论上限 280.0）
  - 信用分配（gamma=1.0）：R1–R13 严格 0.0，r14 落在 R14 末步，r15 落在终局末步，
    保证 sum(r_arr) == total_R * rew_scale。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from bloodwolf_reward import extract_game_telemetry, summarize_telemetry

BASE_W = 70.0
TIME_W = 70.0
TIME_TAU = 25.0


def exp_time_bonus(
    sec: float | None,
    cleared: bool,
    *,
    time_w: float = TIME_W,
    tau: float = TIME_TAU,
) -> float:
    """仅在成功击杀且耗时有效时给予指数速杀加成：time_w * exp(-max(0, sec) / tau)。"""
    if not cleared or sec is None:
        return 0.0
    try:
        t = float(sec)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(t):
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


def extract_speedkill_telemetry(
    g: dict[str, Any],
    *,
    detail: dict[str, Any] | None = None,
    ti: np.ndarray | None = None,
    tf: np.ndarray | None = None,
    toff: np.ndarray | None = None,
) -> dict[str, Any]:
    """提取通用遥测 + 零小局指数速杀得分、击杀秒数分桶与可选血量/上场轨迹。"""
    tel = extract_game_telemetry(g, ti=ti, tf=tf, toff=toff)
    real = g.get("real") or {}

    fa = float(tel.get("fa", 0.0))
    hc = float(tel.get("hc", 0.0))
    win = bool(real.get("win") or tel.get("win"))
    hcl = bool(real.get("hcl") or tel.get("hcl"))
    fa_sec = _valid_sec(real.get("faSec") if "faSec" in real else tel.get("faSec"))
    hc_sec = _valid_sec(real.get("hcSec") if "hcSec" in real else tel.get("hcSec"))

    r14_base = BASE_W * fa
    r14_time = exp_time_bonus(fa_sec, win, time_w=TIME_W, tau=TIME_TAU)
    r15_base = BASE_W * hc
    r15_time = exp_time_bonus(hc_sec, hcl, time_w=TIME_W, tau=TIME_TAU)
    r14_pts = r14_base + r14_time
    r15_pts = r15_base + r15_time
    total_r = r14_pts + r15_pts
    if not math.isfinite(total_r):
        total_r = 0.0

    # 可选 detail 解析（评测时开启 SH_DETAIL=1 以观察小局输赢与控血变化；训练期为 None 提速）
    lost_rounds: list[int] = []
    round_lp: dict[int, float] = {}
    round_board_cnt: dict[int, int] = {}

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
            board = rd.get("board")
            if isinstance(board, list):
                round_board_cnt[r_num] = len(board)
            if 1 <= r_num <= 13:
                fight = rd.get("fight") or {}
                leaked = fight.get("leaked") or ()
                if len(leaked) > 0:
                    lost_rounds.append(r_num)
    else:
        lp_seq = real.get("lp") or ()
        parsed: list[tuple[int, float]] = []
        for item in lp_seq:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                r_num = int(item[0])
                lp_val = float(item[1])
                parsed.append((r_num, lp_val))
                round_lp[r_num] = lp_val
        for i in range(len(parsed) - 1):
            r_cur, lp_cur = parsed[i]
            _r_nxt, lp_nxt = parsed[i + 1]
            if 1 <= r_cur <= 13 and lp_nxt < lp_cur - 1e-6:
                lost_rounds.append(r_cur)
        if tel["dead"] and 1 <= int(tel["round"]) <= 13:
            rd_dead = int(tel["round"])
            if rd_dead not in lost_rounds:
                lost_rounds.append(rd_dead)

    lost_rounds = sorted(set(r for r in lost_rounds if 1 <= r <= 13))
    fa_lp = real.get("faLp")
    if fa_lp is not None:
        fa_lp_f = float(fa_lp)
    elif 13 in round_lp:
        fa_lp_f = float(round_lp[13])
    else:
        fa_lp_f = float(tel["min_hp"])

    b_r1_10 = [v for k, v in round_board_cnt.items() if 1 <= k <= 10]
    b_r14 = float(round_board_cnt[14]) if 14 in round_board_cnt else float("nan")

    tel.update(
        {
            "fa_sec": round(fa_sec, 3) if fa_sec is not None else None,
            "hc_sec": round(hc_sec, 3) if hc_sec is not None else None,
            "fa_le10": bool(win and fa_sec is not None and fa_sec <= 10.0),
            "fa_le15": bool(win and fa_sec is not None and fa_sec <= 15.0),
            "hc_le15": bool(hcl and hc_sec is not None and hc_sec <= 15.0),
            "hc_le20": bool(hcl and hc_sec is not None and hc_sec <= 20.0),
            "r14_base": round(r14_base, 4),
            "r14_time": round(r14_time, 4),
            "r14_pts": round(r14_pts, 4),
            "r15_base": round(r15_base, 4),
            "r15_time": round(r15_time, 4),
            "r15_pts": round(r15_pts, 4),
            "total_R": round(total_r, 4),
            "lost_rounds": lost_rounds,
            "small_losses": len(lost_rounds),
            "fa_lp": round(fa_lp_f, 2),
            "round_lp": {str(k): round(v, 2) for k, v in sorted(round_lp.items())},
            "avg_board_r1_10": round(float(np.mean(b_r1_10)), 2) if b_r1_10 else float("nan"),
            "board_r14": b_r14,
        }
    )
    return tel


def compute_speedkill_step_rewards(
    tel: dict[str, Any],
    step_rounds: np.ndarray,
    *,
    rew_scale: float = 0.020,
) -> np.ndarray:
    """将纯大局速杀得分分配到步奖励数组：R1–R13 严格 0.0，sum(r_arr) == total_R * rew_scale。"""
    n = int(len(step_rounds))
    r_arr = np.zeros(n, dtype=np.float64)
    if n <= 0:
        return r_arr

    def _last_step_le(target_r: int) -> int:
        idxs = np.flatnonzero(step_rounds <= target_r)
        if len(idxs) > 0:
            return int(idxs[-1])
        return n - 1

    r14_pts = float(tel.get("r14_pts", 0.0))
    if r14_pts != 0.0:
        r_arr[_last_step_le(14)] += r14_pts * float(rew_scale)

    r15_pts = float(tel.get("r15_pts", 0.0))
    if r15_pts != 0.0:
        r_arr[n - 1] += r15_pts * float(rew_scale)

    return r_arr


def summarize_speedkill_telemetry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总指数速杀总分、击杀耗时均值/P50/P10、速杀率以及小局控血与电表叠层。"""
    base = summarize_telemetry(rows, preset="gambler_multiband_v1")
    n = max(1, len(rows))

    tot_rs = [float(r["total_R"]) for r in rows]
    r14s = [float(r["r14_pts"]) for r in rows]
    r15s = [float(r["r15_pts"]) for r in rows]
    r14_ts = [float(r["r14_time"]) for r in rows]
    r15_ts = [float(r["r15_time"]) for r in rows]
    fa_list = [float(r["fa"]) for r in rows]
    hc_list = [float(r["hc"]) for r in rows]
    sl_list = [int(r["small_losses"]) for r in rows]
    fa_lps = [float(r["fa_lp"]) for r in rows if not r.get("dead")]

    fa_secs = [float(r["fa_sec"]) for r in rows if r.get("win") and r.get("fa_sec") is not None]
    hc_secs = [float(r["hc_sec"]) for r in rows if r.get("hcl") and r.get("hc_sec") is not None]

    b10 = [float(r["avg_board_r1_10"]) for r in rows if math.isfinite(float(r.get("avg_board_r1_10", float("nan"))))]
    b14 = [float(r["board_r14"]) for r in rows if math.isfinite(float(r.get("board_r14", float("nan"))))]

    base.update(
        {
            "total_R": round(float(np.mean(tot_rs)), 3) if tot_rs else 0.0,
            "max_total_R": round(float(np.max(tot_rs)), 2) if tot_rs else 0.0,
            "r14_avg": round(float(np.mean(r14s)), 2) if r14s else 0.0,
            "r15_avg": round(float(np.mean(r15s)), 2) if r15s else 0.0,
            "r14_time_avg": round(float(np.mean(r14_ts)), 2) if r14_ts else 0.0,
            "r15_time_avg": round(float(np.mean(r15_ts)), 2) if r15_ts else 0.0,
            "avg_fa": round(float(np.mean(fa_list)), 4) if fa_list else 0.0,
            "avg_hc": round(float(np.mean(hc_list)), 4) if hc_list else 0.0,
            "faKillSec": round(float(np.mean(fa_secs)), 2) if fa_secs else float("nan"),
            "faKillSec_p50": round(float(np.percentile(fa_secs, 50)), 2) if fa_secs else float("nan"),
            "faKillSec_p10": round(float(np.percentile(fa_secs, 10)), 2) if fa_secs else float("nan"),
            "fa_le10_rate": round(sum(1 for r in rows if r.get("fa_le10")) / n, 4),
            "fa_le15_rate": round(sum(1 for r in rows if r.get("fa_le15")) / n, 4),
            "hcKillSec": round(float(np.mean(hc_secs)), 2) if hc_secs else float("nan"),
            "hcKillSec_p50": round(float(np.percentile(hc_secs, 50)), 2) if hc_secs else float("nan"),
            "hcKillSec_p10": round(float(np.percentile(hc_secs, 10)), 2) if hc_secs else float("nan"),
            "hc_le15_rate": round(sum(1 for r in rows if r.get("hc_le15")) / n, 4),
            "hc_le20_rate": round(sum(1 for r in rows if r.get("hc_le20")) / n, 4),
            "small_losses_avg": round(float(np.mean(sl_list)), 2) if sl_list else 0.0,
            "avg_fa_lp": round(float(np.mean(fa_lps)), 2) if fa_lps else 0.0,
            "avg_board_r1_10": round(float(np.mean(b10)), 2) if b10 else 0.0,
            "avg_board_r14": round(float(np.mean(b14)), 2) if b14 else 0.0,
        }
    )
    return base


def load_speedkill_run(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取单次 sh_env 输出目录并返回逐局遥测与汇总（支持有/无 detail.jsonl）。"""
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
        rows.append(extract_speedkill_telemetry(g, detail=detail_by_seed.get(seed), ti=ti, tf=tf, toff=toff))
    return rows, summarize_speedkill_telemetry(rows)
