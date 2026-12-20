"""
===============================================================================
AlphaArk 原版 98% 模型「输小局 +5 / 赢 14 回合 +70*削血 / 15 回合 +70*削血」奖励与遥测
===============================================================================
零改动 Rust 仿真物理，直接解析 sh_env.exe 原生输出的 games.json + detail.jsonl (SH_DETAIL=1)
+ tn.u8 + ti.i16 + tf.f16：
  - 小局判负（R1–R13）：优先依据 detail.jsonl 中每回合 fight.leaked 非空（精准免疫回血干扰），
    若无 detail.jsonl 则自动回退为 real["lp"] 掉血检测；
  - 精确总分公式：total_R = 5.0 * small_losses + 70.0 * fa + 70.0 * hc（理论满分 205.0）；
  - 逐回合精确信用分配（gamma=1.0）：把每次输小局的 +5.0 精准落在对应小回合的最后决策步，
    把 70*fa 落在 R14 末步、70*hc 落在 R15 末步，保证 sum(r_arr) == total_R * REW_SCALE。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from bloodwolf_reward import extract_game_telemetry, summarize_telemetry

SMALL_LOSS_W = 5.0
R14_WIN_W = 70.0
R15_WIN_W = 70.0


def extract_lswb_telemetry(
    g: dict[str, Any],
    *,
    detail: dict[str, Any] | None = None,
    ti: np.ndarray | None = None,
    tf: np.ndarray | None = None,
    toff: np.ndarray | None = None,
) -> dict[str, Any]:
    """提取通用血狼遥测 + 每回合小局输赢、剩余血量与场上/整备人数遥测。"""
    tel = extract_game_telemetry(g, ti=ti, tf=tf, toff=toff)
    real = g.get("real") or {}

    lost_rounds: list[int] = []
    round_lp: dict[int, float] = {}
    round_board_cnt: dict[int, int] = {}
    round_bench_cnt: dict[int, int] = {}
    bench_acts_r1_10 = 0
    deploy_gaps_r1_10: list[float] = []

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
            hand = rd.get("hand")
            if isinstance(hand, list):
                round_bench_cnt[r_num] = len(hand)
            if 1 <= r_num <= 10:
                for act in rd.get("acts") or ():
                    if isinstance(act, list) and len(act) > 0 and act[0] == "bench":
                        bench_acts_r1_10 += 1
                dep = rd.get("deploy")
                if isinstance(dep, list) and len(dep) >= 2:
                    deploy_gaps_r1_10.append(max(0.0, float(dep[1]) - float(dep[0])))
            if 1 <= r_num <= 13:
                fight = rd.get("fight") or {}
                leaked = fight.get("leaked") or ()
                if len(leaked) > 0:
                    lost_rounds.append(r_num)
    else:
        # 回退路径：无 detail.jsonl 时根据 real["lp"] 连续掉血推算小局输赢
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
    small_losses = len(lost_rounds)
    fa = float(tel["fa"])
    hc = float(tel["hc"])
    total_r = SMALL_LOSS_W * small_losses + R14_WIN_W * fa + R15_WIN_W * hc
    if not math.isfinite(total_r):
        total_r = 0.0

    fa_lp = real.get("faLp")
    if fa_lp is not None:
        fa_lp_f = float(fa_lp)
    elif 13 in round_lp:
        fa_lp_f = float(round_lp[13])
    else:
        fa_lp_f = float(tel["min_hp"])

    b_r1_10 = [v for k, v in round_board_cnt.items() if 1 <= k <= 10]
    h_r1_10 = [v for k, v in round_bench_cnt.items() if 1 <= k <= 10]
    b_r14 = float(round_board_cnt[14]) if 14 in round_board_cnt else float("nan")

    tel.update(
        {
            "lost_rounds": lost_rounds,
            "small_losses": small_losses,
            "small_loss_pts": round(SMALL_LOSS_W * small_losses, 3),
            "r14_pts": round(R14_WIN_W * fa, 3),
            "r15_pts": round(R15_WIN_W * hc, 3),
            "total_R": round(total_r, 4),
            "fa_lp": round(fa_lp_f, 2),
            "round_lp": {str(k): round(v, 2) for k, v in sorted(round_lp.items())},
            "avg_board_r1_10": round(float(np.mean(b_r1_10)), 2) if b_r1_10 else float("nan"),
            "avg_bench_r1_10": round(float(np.mean(h_r1_10)), 2) if h_r1_10 else float("nan"),
            "board_r14": b_r14,
            "bench_acts_r1_10": int(bench_acts_r1_10),
            "avg_deploy_gap_r1_10": round(float(np.mean(deploy_gaps_r1_10)), 2) if deploy_gaps_r1_10 else float("nan"),
        }
    )
    return tel


def compute_round_gae_1d(
    r_arr: np.ndarray,
    vals: np.ndarray,
    step_rounds: np.ndarray,
    *,
    gamma_round: float = 1.0,
    gamma_intra: float = 1.0,
    lam_round: float = 0.98,
    lam_intra: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """回合级双折扣 1D GAE：回合内部不衰减，仅在跨回合战斗边界按 gamma_round / lam_round 衰减。"""
    r_f = np.asarray(r_arr, dtype=np.float64)
    v_f = np.asarray(vals, dtype=np.float64)
    sr = np.asarray(step_rounds, dtype=np.int32)
    n = int(len(r_f))
    if n <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    adv = np.zeros(n, dtype=np.float64)
    last = 0.0
    for t in range(n - 1, -1, -1):
        is_re = (t == n - 1) or (sr[t + 1] > sr[t])
        vn = v_f[t + 1] if t + 1 < n else 0.0
        gam = float(gamma_round) if is_re else float(gamma_intra)
        lam = float(lam_round) if is_re else float(lam_intra)
        delta = r_f[t] + gam * vn - v_f[t]
        last = delta + gam * lam * last
        adv[t] = last
    ret = adv + v_f
    return adv.astype(np.float32), ret.astype(np.float32)


def compute_lswb_step_rewards(
    tel: dict[str, Any],
    step_rounds: np.ndarray,
    rew_scale: float = 0.1,
) -> np.ndarray:
    """将精确总分拆为逐回合稠密奖励数组 r_arr，保证 sum(r_arr) == total_R * rew_scale。"""
    n = int(len(step_rounds))
    r_arr = np.zeros(n, dtype=np.float64)
    if n <= 0:
        return r_arr

    def _last_step_le(target_r: int) -> int:
        idxs = np.flatnonzero(step_rounds <= target_r)
        if len(idxs) > 0:
            return int(idxs[-1])
        return n - 1

    for lr in tel.get("lost_rounds") or ():
        r_arr[_last_step_le(int(lr))] += SMALL_LOSS_W * rew_scale

    fa = float(tel.get("fa", 0.0))
    if fa != 0.0:
        r_arr[_last_step_le(14)] += R14_WIN_W * fa * rew_scale

    hc = float(tel.get("hc", 0.0))
    if hc != 0.0:
        r_arr[n - 1] += R15_WIN_W * hc * rew_scale

    return r_arr


def summarize_lswb_telemetry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总精确总分、小局输局数、R1–R13 逐回合输率、R14/R15 削血与上场控血行为。"""
    base = summarize_telemetry(rows, preset="gambler_multiband_v1")
    n = max(1, len(rows))
    tot_rs = [float(r["total_R"]) for r in rows]
    sl_list = [int(r["small_losses"]) for r in rows]
    fa_list = [float(r["fa"]) for r in rows]
    hc_list = [float(r["hc"]) for r in rows]
    fa_lps = [float(r["fa_lp"]) for r in rows if not r.get("dead")]

    loss_by_round: dict[str, float] = {}
    for r_num in range(1, 14):
        cnt = sum(1 for row in rows if r_num in (row.get("lost_rounds") or ()))
        loss_by_round[f"R{r_num}"] = round(cnt / n, 4)

    b10 = [float(r["avg_board_r1_10"]) for r in rows if math.isfinite(float(r.get("avg_board_r1_10", float("nan"))))]
    h10 = [float(r["avg_bench_r1_10"]) for r in rows if math.isfinite(float(r.get("avg_bench_r1_10", float("nan"))))]
    b14 = [float(r["board_r14"]) for r in rows if math.isfinite(float(r.get("board_r14", float("nan"))))]
    ba10 = [float(r.get("bench_acts_r1_10", 0)) for r in rows]
    dg10 = [float(r["avg_deploy_gap_r1_10"]) for r in rows if math.isfinite(float(r.get("avg_deploy_gap_r1_10", float("nan"))))]

    base.update(
        {
            "total_R": round(float(np.mean(tot_rs)), 3) if tot_rs else 0.0,
            "max_total_R": round(float(np.max(tot_rs)), 2) if tot_rs else 0.0,
            "small_losses_avg": round(float(np.mean(sl_list)), 2) if sl_list else 0.0,
            "small_losses_max": int(max(sl_list)) if sl_list else 0,
            "avg_fa": round(float(np.mean(fa_list)), 4) if fa_list else 0.0,
            "avg_hc": round(float(np.mean(hc_list)), 4) if hc_list else 0.0,
            "avg_fa_lp": round(float(np.mean(fa_lps)), 2) if fa_lps else 0.0,
            "avg_board_r1_10": round(float(np.mean(b10)), 2) if b10 else 0.0,
            "avg_bench_r1_10": round(float(np.mean(h10)), 2) if h10 else 0.0,
            "avg_board_r14": round(float(np.mean(b14)), 2) if b14 else 0.0,
            "bench_acts_r1_10": round(float(np.mean(ba10)), 2) if ba10 else 0.0,
            "avg_deploy_gap_r1_10": round(float(np.mean(dg10)), 2) if dg10 else 0.0,
            "loss_rate_by_round": loss_by_round,
        }
    )
    return base


def load_lswb_run(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取单次 sh_env 输出目录（games.json + detail.jsonl + tokens）并返回逐局遥测与汇总。"""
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
        rows.append(extract_lswb_telemetry(g, detail=detail_by_seed.get(seed), ti=ti, tf=tf, toff=toff))
    return rows, summarize_lswb_telemetry(rows)
