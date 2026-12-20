"""
===============================================================================
AlphaArk 复奏版（band_bonus）P0+P1 超叠训练器与三方 512 局配对盲测脚本
===============================================================================
落地 Swarm 联合研究核实的最高性价比改进（零改动 Rust 引擎）：
  1) P0 零成本止血开关：ECON_ITEM_DESTROY=1 + SH_SUMMON_PLACE=1，保留 SH_DEV_FIXES=all /
     SH_LIVE_LAYERS=all / SH_NO_AUTOSELL=1；关闭速杀时间奖励，仅保留 >100s 超时软罚；
  2) 量纲对齐（rew_scale=0.025）+ 4 轮真冻结主干 vhead 独立预热（零 KL 漂移）；
  3) 回合级 Round-GAE（gamma_round=1.0, lam_intra=1.0, lam_round=0.92）+ 逐回合 Δphi 稠密塑形；
  4) 动作感知 KL 分层松绑：仅松绑 buy/refresh (0.30x) 与 meter_op/level (0.10x)，
     绝不对 ECON_REAL=1 下被覆盖的无效 Act::Link 降 KL；
  5) approx_kl > 0.025 epoch early-stop 熔断 + 门控选模（R14>=92%, R15>=86%）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from attn_model_ext import AttnNet, pad_emb  # noqa: E402
from damaztic_reward import MorphCatalog  # noqa: E402
from lose_small_reward import compute_round_gae_1d  # noqa: E402
from superstack_reward import (  # noqa: E402
    REWARD_PRESETS,
    compute_superstack_step_rewards,
    extract_superstack_telemetry,
    load_superstack_run,
    summarize_superstack_telemetry,
)
from train_alphaark_bloodwolf import (  # noqa: E402
    T_LEVEL,
    build_sh_env_vars,
    export_rust_net,
)

T_BUY = 1
T_REFRESH = 3


def run_ss_rollout(
    sh_env: Path,
    data_root: Path,
    out_dir: Path,
    net_path: Path,
    *,
    games: int,
    seed0: int,
    greedy: bool,
    jobs: int,
    use_scorer: bool = False,
    enable_detail: bool = False,
    p2_engine: bool = False,
    equip_replace: bool = True,
) -> float:
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_sh_env_vars(
        data_root, use_scorer=use_scorer, keep_tokens=True, econ_band="band_bonus"
    )
    # P0 止血开关：允许销毁垃圾装备防 5 格死锁（SH_SUMMON_PLACE 在 25% 对局触发 unmodelled token 报错，显式关闭）
    env["ECON_ITEM_DESTROY"] = "1"
    env.pop("SH_SUMMON_PLACE", None)
    # 明确保留官服修复与不自动卖牌
    env["SH_DEV_FIXES"] = "all"
    env["SH_LIVE_LAYERS"] = "all"
    env["SH_NO_AUTOSELL"] = "1"
    # P2 外科开关（仅在 --p2-engine 时启用）
    if p2_engine:
        env["SH_LAYERS_CAP999"] = "1"
        env["ECON_NO_LINK"] = "1"
        env["ECON_EQUIP_REPLACE"] = "1" if equip_replace else "0"
    else:
        env.pop("SH_LAYERS_CAP999", None)
        env.pop("ECON_NO_LINK", None)
        env.pop("ECON_EQUIP_REPLACE", None)
    if enable_detail:
        env["SH_DETAIL"] = "1"
    else:
        env.pop("SH_DETAIL", None)
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            str(sh_env),
            str(out_dir),
            "policy",
            str(games),
            str(seed0),
            str(net_path),
            "1" if greedy else "0",
            str(jobs),
        ],
        cwd=str(data_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"sh_env failed rc={proc.returncode}:\n{proc.stderr[-1500:]}")
    return dt


class SuperStackRolloutGPU:
    """加载单轮 sh_env 输出到 GPU，执行逐回合 Δphi 奖励分配与回合级 Round-GAE。"""

    def __init__(
        self,
        rdir: Path,
        device: torch.device,
        *,
        lam_round: float = 0.92,
        rew_scale: float = 0.065,
        alpha_dense: float | None = None,
        reward_mode: str = "p1",
        cpu_rollout: bool = False,
    ) -> None:
        self.device = device
        self.cpu_rollout = bool(cpu_rollout)
        self.buf_dev = torch.device("cpu") if self.cpu_rollout else device
        gj = json.loads((rdir / "games.json").read_text(encoding="utf-8"))
        tk = json.loads((rdir / "tok.json").read_text(encoding="utf-8"))
        self.games = gj["games"]
        self.N = int(gj["N"])
        self.K = int(gj["K"])
        self.DYN = int(gj["DYN"])
        ti_w, tf_w, t_tot = int(tk["TI"]), int(tk["TF"]), int(tk["T"])

        tn_np = np.fromfile(rdir / "tn.u8", dtype=np.uint8).astype(np.int64)
        toff_np = np.concatenate([[0], np.cumsum(tn_np)])
        kc_np = np.fromfile(rdir / "kc.i32", dtype=np.int32).astype(np.int64)
        koff_np = np.concatenate([[0], np.cumsum(kc_np)])

        ti_np = np.fromfile(rdir / "ti.i16", dtype=np.int16).reshape(t_tot, ti_w)
        tf_np = np.fromfile(rdir / "tf.f16", dtype=np.float16).reshape(t_tot, tf_w)
        cp_np = np.fromfile(rdir / "cp.i16", dtype=np.int16).reshape(self.K, 2)
        cd_np = np.fromfile(rdir / "cd.f16", dtype=np.float16).reshape(self.K, self.DYN)
        ct_np = np.fromfile(rdir / "ct.u8", dtype=np.uint8)
        cA_np = np.fromfile(rdir / "cA.u16", dtype=np.uint16).astype(np.int16)
        cB_np = np.fromfile(rdir / "cB.u16", dtype=np.uint16).astype(np.int16)
        cI_np = np.fromfile(rdir / "cI.u16", dtype=np.uint16).astype(np.int16)
        cY_np = np.fromfile(rdir / "cY.u8", dtype=np.uint8)
        a_np = np.fromfile(rdir / "a.i16", dtype=np.int16).astype(np.int64)
        logp_np = np.fromfile(rdir / "logp.f32", dtype=np.float32)
        val_np = np.fromfile(rdir / "value.f32", dtype=np.float32)

        self.tels: list[dict[str, Any]] = []
        self.err_games = 0
        valid_mask = np.ones(self.N, dtype=np.bool_)
        adv = np.zeros(self.N, dtype=np.float32)
        ret = np.zeros(self.N, dtype=np.float32)
        for g in self.games:
            s0 = int(g["start"])
            n = int(g["n"])
            if g.get("err"):
                self.err_games += 1
                if n > 0:
                    valid_mask[s0 : s0 + n] = False
                continue
            tel = extract_superstack_telemetry(
                g,
                detail=None,
                ti=ti_np,
                tf=tf_np,
                toff=toff_np,
                alpha_dense=alpha_dense,
                reward_mode=reward_mode,
            )
            self.tels.append(tel)
            if n <= 0:
                continue
            g_idx = toff_np[s0 : s0 + n]
            step_rounds = ti_np[g_idx, 3].astype(np.int32)
            if not np.any(step_rounds > 0):
                step_rounds = np.rint(tf_np[g_idx, 0].astype(np.float32) * 14.0).astype(np.int32)
            r_arr = compute_superstack_step_rewards(tel, step_rounds, rew_scale=rew_scale)
            v = val_np[s0 : s0 + n].astype(np.float64)
            g_adv, g_ret = compute_round_gae_1d(
                r_arr,
                v,
                step_rounds,
                gamma_round=1.0,
                gamma_intra=1.0,
                lam_round=lam_round,
                lam_intra=1.0,
            )
            adv[s0 : s0 + n] = g_adv
            ret[s0 : s0 + n] = g_ret

        self.summary = summarize_superstack_telemetry(self.tels)
        self.valid_mask = valid_mask
        multi = (kc_np > 1) & valid_mask
        adv_norm = (adv - adv[multi].mean()) / (adv[multi].std() + 1e-8) if np.any(multi) else adv

        self.tn_np = tn_np
        self.kc_np = kc_np
        bdev = self.buf_dev
        self.ti = torch.from_numpy(ti_np).to(bdev)
        self.tf = torch.from_numpy(tf_np).to(bdev)
        self.cp = torch.from_numpy(cp_np).to(bdev)
        self.cd = torch.from_numpy(cd_np).to(bdev)
        self.ct = torch.from_numpy(ct_np).to(bdev)
        self.cA = torch.from_numpy(cA_np).to(bdev)
        self.cB = torch.from_numpy(cB_np).to(bdev)
        self.cI = torch.from_numpy(cI_np).to(bdev)
        self.cY = torch.from_numpy(cY_np).to(bdev)
        self.tn = torch.from_numpy(tn_np).to(bdev)
        self.toff = torch.from_numpy(toff_np).to(bdev)
        self.kc = torch.from_numpy(kc_np).to(bdev)
        self.koff = torch.from_numpy(koff_np).to(bdev)
        self.a = torch.from_numpy(a_np).to(bdev)
        self.logp = torch.from_numpy(logp_np).to(bdev)
        self.adv = torch.from_numpy(adv_norm.astype(np.float32)).to(bdev)
        self.ret = torch.from_numpy(ret.astype(np.float32)).to(bdev)

    def batch(self, ix_np: np.ndarray) -> dict[str, torch.Tensor]:
        bdev = self.buf_dev
        i = torch.as_tensor(ix_np, dtype=torch.long, device=bdev)
        tn = self.tn[i]
        kc = self.kc[i]
        tm_max = int(self.tn_np[ix_np].max())
        km_max = int(self.kc_np[ix_np].max())
        ar_t = torch.arange(tm_max, device=bdev)
        ar_k = torch.arange(km_max, device=bdev)
        tm = ar_t[None] < tn[:, None]
        km = ar_k[None] < kc[:, None]
        tix = torch.where(tm, self.toff[i][:, None] + ar_t[None], torch.zeros_like(tm, dtype=torch.long))
        kix = torch.where(km, self.koff[i][:, None] + ar_k[None], torch.zeros_like(km, dtype=torch.long))
        out = {
            "ti": self.ti[tix] * tm[..., None],
            "tf": self.tf[tix].float(),
            "tmask": tm,
            "ct": self.ct[kix].long(),
            "cA": self.cA[kix].long(),
            "cB": self.cB[kix].long(),
            "cI": self.cI[kix].long(),
            "cY": self.cY[kix].long(),
            "cd": self.cd[kix].float(),
            "cp": torch.where(
                km[..., None],
                self.cp[kix].long(),
                torch.full((len(ix_np), km_max, 2), -1, dtype=torch.long, device=bdev),
            ),
            "cmask": km,
        }
        if bdev != self.device:
            out = {k: v.to(self.device, non_blocking=True) for k, v in out.items()}
        out["_kix"] = kix  # 保留在 buf_dev 供索引 rla_flat
        return out


def compute_ref_logp(ref: torch.nn.Module, roll: SuperStackRolloutGPU, use_bf16: bool) -> torch.Tensor:
    out = torch.zeros(roll.K, dtype=torch.float32, device=roll.buf_dev)
    step = 1024 if roll.cpu_rollout else 2048
    with torch.no_grad():
        for j in range(0, roll.N, step):
            ix = np.arange(j, min(j + step, roll.N))
            b = roll.batch(ix)
            with torch.autocast(device_type=roll.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                rlg, _ = ref(b)
            km = b["cmask"]
            km_buf = km if roll.buf_dev == roll.device else km.to(roll.buf_dev)
            out[b["_kix"][km_buf]] = torch.log_softmax(rlg.float(), dim=1)[km].to(roll.buf_dev)
    return out


def format_ss_panel(s: dict[str, Any], *, is_p2: bool = False, reward_mode: str = "p1") -> str:
    if reward_mode == "p2_speedstack":
        sel = s.get("sel_score_speedstack", s.get("sel_score_p2", s["sel_score"]))
    elif is_p2:
        sel = s.get("sel_score_p2", s["sel_score"])
    else:
        sel = s["sel_score"]
    extra = (
        f" A300={s.get('any_300_rate', 0.0)*100:.1f}% A400={s.get('any_400_rate', 0.0)*100:.1f}%"
        f" D250={s.get('dual_250_rate', 0.0)*100:.1f}% D300={s.get('dual_300_rate', 0.0)*100:.1f}%"
        if (is_p2 or s.get("any_300_rate", 0.0) > 0.0)
        else ""
    )
    return (
        f"R={s['total_R']:.1f} Sel={sel:.1f} | "
        f"R14={s['faWin']*100:.1f}%({s['faKillSec']:.1f}s) R15={s['hcClear']*100:.1f}%({s['hcKillSec']:.1f}s) Dead={s['dead']*100:.1f}% | "
        f"FS={s['fs_avg_layers']:.1f}L(条{s['fs_cond_avg']:.1f} p50={s['fs_p50']:.0f} p90={s['fs_p90']:.0f} m{s['fs_max_layers']:.0f} "
        f"150:{s['fs_150_rate']*100:.0f}% 200:{s['fs_200_rate']*100:.0f}% 300:{s.get('fs_300_rate', 0.0)*100:.0f}% R{s['fs_first_r_avg']:.1f}) | "
        f"MIR={s['mir_avg_layers']:.1f}L(条{s['mir_cond_avg']:.1f} p50={s['mir_p50']:.0f} p90={s['mir_p90']:.0f} m{s['mir_max_layers']:.0f} "
        f"150:{s['mir_150_rate']*100:.0f}% 200:{s['mir_200_rate']*100:.0f}% 300:{s.get('mir_300_rate', 0.0)*100:.0f}% R{s['mir_first_r_avg']:.1f}) | "
        f"D100={s['dual_100_rate']*100:.0f}% D150={s['dual_150_rate']*100:.0f}%{extra} Lv6={s['lv6_rate']*100:.0f}%"
    )


def run_train(args: argparse.Namespace) -> int:
    if args.smoke:
        args.iters = 2
        args.games = 32
        args.jobs = 12
        args.eval_games = 32
        args.eval_every = 2
        args.vwarm = 1

    catalog = MorphCatalog(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())

    max_chess_idx = (max(catalog.meter_chess_idxs) if catalog.meter_chess_idxs else 1) + 8
    meter_op_lut = torch.zeros(max_chess_idx, dtype=torch.bool, device=device)
    for idx in catalog.meter_chess_idxs:
        meter_op_lut[idx] = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    cur_net_path = args.out_dir / "cur"

    def _load(pt: Path) -> torch.nn.Module:
        s = torch.load(pt, map_location="cpu", weights_only=False)
        sd = s["net"] if "net" in s else s.get("model", s)
        m = AttnNet(dyn=int(sd["ldyn.weight"].shape[1]))
        m.load_state_dict(pad_emb(dict(sd), m))
        return m.to(device)

    net = _load(args.init_pt)
    ref = _load(args.ref_pt)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    vopt = torch.optim.Adam(net.vhead.parameters(), lr=args.vhead_lr, eps=1e-5)

    def _log(rec: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    is_p2_mode = args.reward_mode != "p1"
    eq_rep = not args.no_equip_replace
    alpha_eff = (
        float(REWARD_PRESETS[args.reward_mode]["alpha_dense"])
        if args.alpha_dense is None
        else float(args.alpha_dense)
    )
    print(
        f"[SUPERSTACK-PPO] mode={args.reward_mode} dev={device} bf16={use_bf16} iters={args.iters} games={args.games} jobs={args.jobs} "
        f"lr={args.lr} klc={args.klc} ent={args.ent_start}->{args.ent_end} vwarm={args.vwarm} "
        f"lam_r={args.lam_round} rew_scale={args.rew_scale} alpha_dense={alpha_eff} "
        f"gate=({args.gate_fa:.2f},{args.gate_hc:.2f}) cpu_roll={args.cpu_rollout} meter_ops={len(catalog.meter_chess_idxs)} "
        f"P0=(ITEM_DESTROY=1,TB=0) P2=(on={args.p2_engine},EQ_REP={int(eq_rep)})",
        flush=True,
    )

    t_all = time.perf_counter()
    export_rust_net(net, cur_net_path)
    ev0_dir = args.out_dir / "eval_init"
    dt_ev0 = run_ss_rollout(
        args.sh_env, args.data_root, ev0_dir, cur_net_path,
        games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs,
        enable_detail=True, p2_engine=args.p2_engine, equip_replace=eq_rep,
    )
    _, init_sum = load_superstack_run(ev0_dir, alpha_dense=alpha_eff, reward_mode=args.reward_mode)
    shutil.rmtree(ev0_dir, ignore_errors=True)
    print(f"[INIT EVAL {args.eval_games}g {dt_ev0:.1f}s] {format_ss_panel(init_sum, is_p2=is_p2_mode, reward_mode=args.reward_mode)}", flush=True)
    _log({"event": "init_eval", "iter": -1, **init_sum})

    rng = np.random.default_rng(20261219 + args.seed0 % 997)
    best_gated_sel = -1e9
    best_fallback_r = -1e9
    has_gated = False

    for it in range(args.iters):
        t0 = time.perf_counter()
        is_warm = it < args.vwarm
        if not is_warm:
            act_iters = max(1, args.iters - args.vwarm)
            frac = (it - args.vwarm) / max(1, act_iters - 1)
            ent_now = args.ent_start + (args.ent_end - args.ent_start) * frac
            lr_now = args.lr * (0.28 + 0.72 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = float(lr_now)
        else:
            ent_now = args.ent_start

        for name, p in net.named_parameters():
            p.requires_grad_(name.startswith("vhead.") if is_warm else True)

        export_rust_net(net, cur_net_path)
        rdir = args.out_dir / "roll"
        dt_roll = run_ss_rollout(
            args.sh_env, args.data_root, rdir, cur_net_path,
            games=args.games, seed0=args.seed0 + it * 10000, greedy=False, jobs=args.jobs,
            enable_detail=False, p2_engine=args.p2_engine, equip_replace=eq_rep,
        )

        roll = SuperStackRolloutGPU(
            rdir,
            device,
            lam_round=args.lam_round,
            rew_scale=args.rew_scale,
            alpha_dense=alpha_eff,
            reward_mode=args.reward_mode,
            cpu_rollout=args.cpu_rollout,
        )
        shutil.rmtree(rdir, ignore_errors=True)
        rla_flat = compute_ref_logp(ref, roll, use_bf16)

        t_up0 = time.perf_counter()
        net.train()
        acc = np.zeros(6, dtype=np.float64)
        nmb = 0
        early_stop = False

        valid_idxs = np.flatnonzero(roll.valid_mask)
        for _ep in range(args.epochs):
            perm = rng.permutation(valid_idxs)
            ep_kl = 0.0
            ep_n = 0
            for j in range(0, len(perm), args.mb):
                ix = perm[j : j + args.mb]
                if len(ix) < 8:
                    continue
                b = roll.batch(ix)
                ix_b = torch.as_tensor(ix, dtype=torch.long, device=roll.buf_dev)
                ai = roll.a[ix_b].to(device, non_blocking=True)
                blogp = roll.logp[ix_b].to(device, non_blocking=True)
                Ab = roll.adv[ix_b].to(device, non_blocking=True)
                Rtb = roll.ret[ix_b].to(device, non_blocking=True)
                rla = rla_flat[b["_kix"]].to(device, non_blocking=True).masked_fill(~b["cmask"], -1e9)

                if is_warm:
                    vopt.zero_grad(set_to_none=True)
                else:
                    opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg, v = net(b)
                la = torch.log_softmax(lg.float(), dim=1)
                v = v.float()
                cm = b["cmask"]
                lp = la.gather(1, ai[:, None])[:, 0]
                m = (cm.sum(1) > 1).float()
                ms = m.sum().clamp(min=1.0)
                ratio = torch.exp(lp - blogp)
                pl = -(torch.min(ratio * Ab, ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * Ab) * m).sum() / ms
                vl = ((v - Rtb) ** 2).mean()

                cA_safe = b["cA"].clamp(0, max_chess_idx - 1)
                cB_safe = b["cB"].clamp(0, max_chess_idx - 1)
                has_buy = ((b["ct"] == T_BUY) & cm).any(dim=1)
                has_refresh = ((b["ct"] == T_REFRESH) & cm).any(dim=1)
                has_meter_op = ((meter_op_lut[cA_safe] | meter_op_lut[cB_safe]) & cm).any(dim=1)
                has_level = ((b["ct"] == T_LEVEL) & cm).any(dim=1)

                # 靶向熵：重点鼓励远见/奇迹干员与升本探索
                ent_step = -(torch.exp(la) * cm * la.masked_fill(~cm, 0.0)).sum(1)
                ent_w = torch.where(
                    has_meter_op | has_level,
                    torch.full_like(ent_step, 1.6),
                    torch.ones_like(ent_step),
                )
                ent = (ent_step * ent_w).mean()

                # 动作感知 KL 分层：绝不对无效 Act::Link 降 KL
                kl_step = (torch.exp(rla) * (rla - la)).masked_fill(~cm, 0.0).sum(1)
                kl_w = torch.ones_like(kl_step)
                kl_w = torch.where(has_buy | has_refresh, torch.full_like(kl_step, 0.30), kl_w)
                kl_w = torch.where(has_meter_op | has_level, torch.full_like(kl_step, 0.10), kl_w)
                klbc = (kl_step * kl_w).mean()

                if is_warm:
                    if not torch.isfinite(vl):
                        raise RuntimeError(f"Non-finite vl at warm iter={it}: {vl.item()}")
                    vl.backward()
                    torch.nn.utils.clip_grad_norm_(net.vhead.parameters(), 1.0)
                    vopt.step()
                else:
                    loss = pl - ent_now * ent + args.klc * klbc + args.vf_coef * vl
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss at iter={it}: {loss.item()}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()

                approx_kl = ((blogp - lp) * m).sum() / ms
                clip_f = (((ratio - 1.0).abs() > args.clip).float() * m).sum() / ms
                ak = float(approx_kl.item())
                acc += np.array([pl.item(), vl.item(), ent_step.mean().item(), ak, klbc.item(), clip_f.item()])
                nmb += 1
                ep_kl += ak
                ep_n += 1

            if (not is_warm) and ep_n > 0 and (ep_kl / ep_n) > 0.025:
                early_stop = True
                break

        dt_up = time.perf_counter() - t_up0
        st = acc / max(1, nmb)
        tr = roll.summary
        err_games = roll.err_games
        del roll, rla_flat

        tag = " [VWARM]" if is_warm else (" [KLSTOP]" if early_stop else "")
        err_tag = f" err={err_games}" if err_games > 0 else ""
        print(
            f"[IT {it:02d}/{args.iters}] {time.perf_counter()-t0:.1f}s (roll {dt_roll:.1f}s upd {dt_up:.1f}s) | "
            f"R={tr['total_R']:.1f} R14={tr['faWin']*100:.1f}%({tr['faKillSec']:.1f}s) R15={tr['hcClear']*100:.1f}%({tr['hcKillSec']:.1f}s) "
            f"FS={tr['fs_avg_layers']:.1f}L(p90={tr['fs_p90']:.0f},m{tr['fs_max_layers']:.0f}) "
            f"MIR={tr['mir_avg_layers']:.1f}L(p90={tr['mir_p90']:.0f},m{tr['mir_max_layers']:.0f}) "
            f"D150={tr['dual_150_rate']*100:.0f}% A300={tr.get('any_300_rate', 0.0)*100:.1f}% | "
            f"vl={st[1]:.3f} ent={st[2]:.3f} kl={st[3]:.4f}{err_tag}{tag}",
            flush=True,
        )
        _log({
            "event": "train", "iter": it, "roll_sec": round(dt_roll, 2), "upd_sec": round(dt_up, 2),
            "vl": round(float(st[1]), 4), "ent": round(float(st[2]), 4),
            "kl": round(float(st[3]), 5), "klbc": round(float(st[4]), 4),
            "err_games": int(err_games), "kl_stop": bool(early_stop), **tr,
        })

        if (it + 1) % args.eval_every == 0 or (it + 1) == args.iters:
            export_rust_net(net, cur_net_path)
            ev_dir = args.out_dir / f"eval_{it:03d}"
            dt_ev = run_ss_rollout(
                args.sh_env, args.data_root, ev_dir, cur_net_path,
                games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs,
                enable_detail=True, p2_engine=args.p2_engine, equip_replace=eq_rep,
            )
            _, ev_sum = load_superstack_run(ev_dir, alpha_dense=alpha_eff, reward_mode=args.reward_mode)
            shutil.rmtree(ev_dir, ignore_errors=True)
            print(f"  >>> [EVAL@{it:02d} {args.eval_games}g {dt_ev:.1f}s] {format_ss_panel(ev_sum, is_p2=is_p2_mode, reward_mode=args.reward_mode)}", flush=True)
            _log({"event": "eval", "iter": it, **ev_sum})

            payload = {"net": net.state_dict(), "iter": it, "eval": ev_sum}
            torch.save(payload, args.out_dir / f"net_{it:03d}.pt")
            gated_ok = (ev_sum["faWin"] >= args.gate_fa) and (ev_sum["hcClear"] >= args.gate_hc)
            if args.reward_mode == "p2_speedstack":
                sel_now = float(ev_sum.get("sel_score_speedstack", ev_sum["sel_score_p2"]))
            elif is_p2_mode:
                sel_now = float(ev_sum.get("sel_score_p2", ev_sum["sel_score"]))
            else:
                sel_now = float(ev_sum["sel_score"])
            r_now = float(ev_sum["total_R"])
            save_best = False
            if gated_ok:
                if (not has_gated) or (sel_now > best_gated_sel):
                    has_gated = True
                    best_gated_sel = sel_now
                    save_best = True
            elif (not has_gated) and (r_now > best_fallback_r):
                best_fallback_r = r_now
                save_best = True
            if save_best:
                torch.save(payload, args.out_dir / "best.pt")
                export_rust_net(net, args.out_dir / "best")
                print(
                    f"      ★ 新最优 best.pt (gated={gated_ok}, Sel={sel_now:.2f}, FS={ev_sum['fs_avg_layers']:.1f}L, "
                    f"MIR={ev_sum['mir_avg_layers']:.1f}L, R14={ev_sum['faWin']*100:.1f}%, R15={ev_sum['hcClear']*100:.1f}%)",
                    flush=True,
                )

    if not (args.out_dir / "best").is_file():
        export_rust_net(net, args.out_dir / "best")
        torch.save({"net": net.state_dict(), "iter": args.iters - 1}, args.out_dir / "best.pt")
    print(f"✅ 训练完成（mode={args.reward_mode}）！耗时 {(time.perf_counter() - t_all)/60:.1f} 分钟 | 导出: {args.out_dir / 'best'}", flush=True)
    return 0


def run_eval(args: argparse.Namespace) -> int:
    is_p2_mode = args.reward_mode != "p1"
    eq_rep = not args.no_equip_replace
    alpha_eff = (
        float(REWARD_PRESETS[args.reward_mode]["alpha_dense"])
        if args.alpha_dense is None
        else float(args.alpha_dense)
    )
    tmp_root = Path(tempfile.mkdtemp(prefix="aa_ss_eval_"))
    try:
        def _eval_one(label: str, model_path: Path, sub: str) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
            d = tmp_root / sub
            dt = run_ss_rollout(
                args.sh_env, args.data_root, d, model_path,
                games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs,
                use_scorer=args.use_scorer, enable_detail=True,
                p2_engine=args.p2_engine, equip_replace=eq_rep,
            )
            rows, s = load_superstack_run(d, alpha_dense=alpha_eff, reward_mode=args.reward_mode)
            print(f"\n==================== {label} (N={args.games}, scorer={args.use_scorer}, {dt:.1f}s) ====================")
            print(f"  {format_ss_panel(s, is_p2=is_p2_mode, reward_mode=args.reward_mode)}")
            print(
                f"  速杀分桶: R14[均{s['faKillSec']:.2f}s p50={s.get('faKillSec_p50', float('nan')):.2f}s "
                f"<=15s:{s.get('fa_le15_rate', 0.0)*100:.1f}% <=20s:{s.get('fa_le20_rate', 0.0)*100:.1f}% <=25s:{s.get('fa_le25_rate', 0.0)*100:.1f}%] | "
                f"R15[均{s['hcKillSec']:.2f}s p50={s.get('hcKillSec_p50', float('nan')):.2f}s "
                f"<=25s:{s.get('hc_le25_rate', 0.0)*100:.1f}% <=30s:{s.get('hc_le30_rate', 0.0)*100:.1f}%]"
            )
            print(
                f"  分档占比: FS[>=100:{s['fs_100_rate']*100:.1f}% >=150:{s['fs_150_rate']*100:.1f}% "
                f">=200:{s['fs_200_rate']*100:.1f}% >=300:{s.get('fs_300_rate', 0.0)*100:.1f}% >=400:{s.get('fs_400_rate', 0.0)*100:.1f}%] | "
                f"MIR[>=100:{s['mir_100_rate']*100:.1f}% >=150:{s['mir_150_rate']*100:.1f}% "
                f">=200:{s['mir_200_rate']*100:.1f}% >=300:{s.get('mir_300_rate', 0.0)*100:.1f}% >=400:{s.get('mir_400_rate', 0.0)*100:.1f}%]"
            )
            print(
                f"  双表分布: 双开={s['dual_meter_rate']*100:.1f}% 双>=60:{s['dual_60_rate']*100:.1f}% "
                f"双>=100:{s['dual_100_rate']*100:.1f}% 双>=150:{s['dual_150_rate']*100:.1f}% "
                f"双>=200:{s['dual_200_rate']*100:.1f}% 双>=250:{s.get('dual_250_rate', 0.0)*100:.1f}% "
                f"双>=300:{s.get('dual_300_rate', 0.0)*100:.1f}% | "
                f"之和 均{s['dual_sum_avg']:.1f} p50={s['dual_sum_p50']:.0f} p90={s['dual_sum_p90']:.0f} 高{s['dual_sum_max']:.0f}"
            )
            return rows, s, dt

        def _top5(rows: list[dict[str, Any]], title: str) -> list[dict[str, Any]]:
            ranked = sorted(
                [r for r in rows if r.get("win")],
                key=lambda r: (float(r.get("fs_layers", 0.0)) + float(r.get("mir_layers", 0.0)), float(r.get("hcl", False))),
                reverse=True,
            )[:5]
            print(f"\n================ {title} ================")
            for idx, r in enumerate(ranked, 1):
                print(
                    f"  #{idx} seed={r['seed']} | 远见={r['fs_layers']:.1f}L(首开R{r['fs_first_r']}) + "
                    f"奇迹={r['mir_layers']:.1f}L(首开R{r['mir_first_r']}) = {r['dual_sum']:.1f}L | "
                    f"R14={'胜' if r['win'] else '败'}({r['fa_sec']}s) R15={'清' if r['hcl'] else '未'}({r['hc_sec']}s) "
                    f"L{r['max_lv']} 小局输={r['small_losses']} 最低血={r['min_hp']:.0f}"
                )
            return ranked

        if args.reward_mode == "p2_speedstack":
            main_label = "复奏 P2 超叠速杀双修版 (p2_speedstack)"
            wild_label = "P2 纯超叠稳盘版 (p2_s2_champ)"
            wild_top5_title = "Top 5 p2_s2_champ 纯超叠稳盘神仙局"
        elif is_p2_mode:
            main_label = "复奏 P2 胜率收束版 (p2_s2_champ)"
            wild_label = "复奏 P2 破限贪叠版 (p2_s1_wild)"
            wild_top5_title = "Top 5 p2_s1_wild 破限贪叠神仙局"
        else:
            main_label = "复奏 P0+P1 超叠版"
            wild_label = "对照模型"
            wild_top5_title = "Top 5 对照模型 双电表神仙局"
        m_rows, m_sum, dt_m = _eval_one(main_label, args.model, "trained")
        ranked = _top5(m_rows, f"Top 5 {main_label} 双电表神仙局")

        payload: dict[str, Any] = {
            "band": "band_bonus",
            "reward_mode": args.reward_mode,
            "p0_switches": {"ECON_ITEM_DESTROY": 1, "SH_SUMMON_PLACE": 0, "SH_DEV_FIXES": "all", "SH_LIVE_LAYERS": "all", "TB": 0},
            "p2_switches": {
                "enabled": bool(args.p2_engine),
                "SH_LAYERS_CAP999": int(args.p2_engine),
                "ECON_NO_LINK": int(args.p2_engine),
                "ECON_EQUIP_REPLACE": int(args.p2_engine and eq_rep),
            },
            "seed0": args.seed0,
            "games": args.games,
            "use_scorer": bool(args.use_scorer),
            "trained": m_sum,
            "trained_sec": round(dt_m, 2),
            "highlights": ranked,
        }
        if args.wild is not None and args.wild.is_file():
            w_rows, w_sum, dt_w = _eval_one(wild_label, args.wild, "wild")
            payload["wild"] = w_sum
            payload["wild_sec"] = round(dt_w, 2)
            payload["wild_highlights"] = _top5(w_rows, wild_top5_title)
        if args.base is not None and args.base.is_file():
            base_label = "P1 冠军 (net_035, 同 P2 引擎)" if is_p2_mode else "基线 bw_stage1 (同 P0 开关)"
            _, b_sum, dt_b = _eval_one(base_label, args.base, "base")
            payload["base"] = b_sum
            payload["base_sec"] = round(dt_b, 2)
        if args.orig is not None and args.orig.is_file():
            orig_label = args.orig_label or ("初版血狼 (bw_stage1, 同 P2 引擎)" if is_p2_mode else "原版 AlphaArk v0.3.0")
            _, o_sum, dt_o = _eval_one(orig_label, args.orig, "orig")
            payload["orig"] = o_sum
            payload["orig_label"] = orig_label
            payload["orig_sec"] = round(dt_o, 2)

        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n[已保存配对盲测报告] {args.save}")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaArk 复奏版 P0+P1 超叠训练与三方盲测")
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--sh-env", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--alpha-dense", type=float, default=None)
    ap.add_argument("--reward-mode", choices=["p1", "p2_s1", "p2_s2", "p2_speedstack"], default="p1")
    ap.add_argument("--p2-engine", action="store_true")
    ap.add_argument("--cpu-rollout", action="store_true")
    ap.add_argument("--no-equip-replace", action="store_true")
    ap.add_argument("--gate-fa", type=float, default=0.92)
    ap.add_argument("--gate-hc", type=float, default=0.86)
    # train args
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--ref-pt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--iters", type=int, default=45)
    ap.add_argument("--games", type=int, default=768)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=9)
    ap.add_argument("--eval-seed0", type=int, default=9750000)
    ap.add_argument("--seed0", type=int, default=10200000)
    ap.add_argument("--lr", type=float, default=2.2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--clip", type=float, default=0.18)
    ap.add_argument("--vf-coef", type=float, default=0.20)
    ap.add_argument("--ent-start", type=float, default=0.0020)
    ap.add_argument("--ent-end", type=float, default=0.0005)
    ap.add_argument("--klc", type=float, default=0.0020)
    ap.add_argument("--vwarm", type=int, default=3)
    ap.add_argument("--lam-round", type=float, default=0.92)
    ap.add_argument("--rew-scale", type=float, default=0.065)
    ap.add_argument("--vhead-lr", type=float, default=5e-4)
    ap.add_argument("--smoke", action="store_true")
    # eval args
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--wild", type=Path, default=None)
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--orig", type=Path, default=None)
    ap.add_argument("--orig-label", type=str, default=None)
    ap.add_argument("--use-scorer", action="store_true")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "eval":
        return run_eval(args)
    return run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
