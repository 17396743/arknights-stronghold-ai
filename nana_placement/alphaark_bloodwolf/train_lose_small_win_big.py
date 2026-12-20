"""
===============================================================================
AlphaArk 原版 98% 模型「输小局 +5 / 赢 14 回合 +70*削血 / 15 回合 +70*削血」
RTX 5090 BF16 PPO 实验训练器 + 512 局配对盲测脚本
===============================================================================
特性：
  - 从原版 AlphaArk v0.3.0 (econ-v0.3.0.pt, band_bonus) 无损热启动（pad_emb 13 列兼容）；
  - 启用 SH_DETAIL=1 精准识别每小局 R1–R13 漏怪判负（免疫回血干扰）；
  - 严格执行用户指定奖励：total_R = 5 * small_losses + 70 * fa + 70 * hc，
    并通过逐回合稠密信用分配（sum == total_R * REW_SCALE）加速 PPO 收敛；
  - 温和统一 KL（默认 klc=0.0025，无硬编码控血脚本），纯粹观察神经网络自主涌现的控血卖血策略！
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
from lose_small_reward import (  # noqa: E402
    compute_lswb_step_rewards,
    compute_round_gae_1d,
    extract_lswb_telemetry,
    load_lswb_run,
    summarize_lswb_telemetry,
)
from train_alphaark_bloodwolf import (  # noqa: E402
    REW_SCALE,
    build_sh_env_vars,
    export_rust_net,
)


def run_lswb_rollout(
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
) -> float:
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_sh_env_vars(
        data_root, use_scorer=use_scorer, keep_tokens=True, econ_band="band_bonus"
    )
    env["SH_DETAIL"] = "1"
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


class LswbRolloutGPU:
    """加载单轮 sh_env 输出到 GPU，执行精确逐回合信用分配与 GAE 计算。"""

    def __init__(
        self,
        rdir: Path,
        device: torch.device,
        *,
        gamma_round: float = 1.0,
        lam_round: float = 0.98,
        lam_intra: float = 1.0,
        rew_scale: float = 0.028,
    ) -> None:
        self.device = device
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

        detail_by_seed: dict[int, dict[str, Any]] = {}
        det_path = rdir / "detail.jsonl"
        if not det_path.is_file():
            raise RuntimeError(f"SH_DETAIL=1 enabled but missing {det_path}")
        with det_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "seed" in obj:
                    detail_by_seed[int(obj["seed"])] = obj

        self.tels: list[dict[str, Any]] = []
        adv = np.zeros(self.N, dtype=np.float32)
        ret = np.zeros(self.N, dtype=np.float32)
        for g in self.games:
            seed = int(g.get("seed", 0))
            tel = extract_lswb_telemetry(g, detail=detail_by_seed.get(seed), ti=ti_np, tf=tf_np, toff=toff_np)
            self.tels.append(tel)
            s0 = int(g["start"])
            n = int(g["n"])
            if n <= 0:
                continue
            g_idx = toff_np[s0 : s0 + n]
            step_rounds = ti_np[g_idx, 3].astype(np.int32)
            if not np.any(step_rounds > 0):
                step_rounds = np.rint(tf_np[g_idx, 0].astype(np.float32) * 14.0).astype(np.int32)
            r_arr = compute_lswb_step_rewards(tel, step_rounds, rew_scale=rew_scale)
            v = val_np[s0 : s0 + n].astype(np.float64)
            g_adv, g_ret = compute_round_gae_1d(
                r_arr,
                v,
                step_rounds,
                gamma_round=gamma_round,
                gamma_intra=1.0,
                lam_round=lam_round,
                lam_intra=lam_intra,
            )
            adv[s0 : s0 + n] = g_adv
            ret[s0 : s0 + n] = g_ret

        self.summary = summarize_lswb_telemetry(self.tels)
        multi = kc_np > 1
        adv_norm = (adv - adv[multi].mean()) / (adv[multi].std() + 1e-8) if np.any(multi) else adv

        self.tn_np = tn_np
        self.kc_np = kc_np
        self.ti = torch.from_numpy(ti_np).to(device)
        self.tf = torch.from_numpy(tf_np).to(device)
        self.cp = torch.from_numpy(cp_np).to(device)
        self.cd = torch.from_numpy(cd_np).to(device)
        self.ct = torch.from_numpy(ct_np).to(device)
        self.cA = torch.from_numpy(cA_np).to(device)
        self.cB = torch.from_numpy(cB_np).to(device)
        self.cI = torch.from_numpy(cI_np).to(device)
        self.cY = torch.from_numpy(cY_np).to(device)
        self.tn = torch.from_numpy(tn_np).to(device)
        self.toff = torch.from_numpy(toff_np).to(device)
        self.kc = torch.from_numpy(kc_np).to(device)
        self.koff = torch.from_numpy(koff_np).to(device)
        self.a = torch.from_numpy(a_np).to(device)
        self.logp = torch.from_numpy(logp_np).to(device)
        self.adv = torch.from_numpy(adv_norm.astype(np.float32)).to(device)
        self.ret = torch.from_numpy(ret.astype(np.float32)).to(device)

    def batch(self, ix_np: np.ndarray) -> dict[str, torch.Tensor]:
        i = torch.as_tensor(ix_np, dtype=torch.long, device=self.device)
        tn = self.tn[i]
        kc = self.kc[i]
        tm_max = int(self.tn_np[ix_np].max())
        km_max = int(self.kc_np[ix_np].max())
        ar_t = torch.arange(tm_max, device=self.device)
        ar_k = torch.arange(km_max, device=self.device)
        tm = ar_t[None] < tn[:, None]
        km = ar_k[None] < kc[:, None]
        tix = torch.where(tm, self.toff[i][:, None] + ar_t[None], torch.zeros_like(tm, dtype=torch.long))
        kix = torch.where(km, self.koff[i][:, None] + ar_k[None], torch.zeros_like(km, dtype=torch.long))
        return {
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
                torch.full((len(ix_np), km_max, 2), -1, dtype=torch.long, device=self.device),
            ),
            "cmask": km,
            "_kix": kix,
        }


def compute_ref_logp(ref: torch.nn.Module, roll: LswbRolloutGPU, use_bf16: bool) -> torch.Tensor:
    out = torch.zeros(roll.K, dtype=torch.float32, device=roll.device)
    with torch.no_grad():
        for j in range(0, roll.N, 2048):
            ix = np.arange(j, min(j + 2048, roll.N))
            b = roll.batch(ix)
            with torch.autocast(device_type=roll.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                rlg, _ = ref(b)
            km = b["cmask"]
            out[b["_kix"][km]] = torch.log_softmax(rlg.float(), dim=1)[km]
    return out


def format_lswb_panel(s: dict[str, Any]) -> str:
    return (
        f"Score={s['total_R']:.2f}(max{s['max_total_R']:.0f}) | "
        f"SmallLoss={s['small_losses_avg']:.2f}/13(max{s['small_losses_max']}) | "
        f"R14={s['faWin']*100:.1f}%(dmg{s['avg_fa']*100:.1f}%) Hid={s['hid']*100:.1f}% "
        f"R15={s['hcClear']*100:.1f}%(dmg{s['avg_hc']*100:.1f}%) Dead={s['dead']*100:.1f}% | "
        f"MinHP={s['avg_min_hp']:.1f} R14LP={s['avg_fa_lp']:.1f} | "
        f"Lv={s['avg_lv']:.2f} Lv6={s['lv6_rate']*100:.1f}% | "
        f"Board(R1-10={s['avg_board_r1_10']:.2f} vs R14={s['avg_board_r14']:.2f}, Bench={s['avg_bench_r1_10']:.2f}) | "
        f"BenchAct={s.get('bench_acts_r1_10', 0.0):.2f} Gap={s.get('avg_deploy_gap_r1_10', 0.0):.2f}"
    )


def format_round_curve(s: dict[str, Any]) -> str:
    lbr = s.get("loss_rate_by_round") or {}
    return " ".join(f"{k}:{lbr.get(k, 0.0)*100:.0f}%" for k in [f"R{i}" for i in range(1, 14)])


def run_train(args: argparse.Namespace) -> int:
    if args.smoke:
        args.iters = 2
        args.games = 32
        args.jobs = 12
        args.eval_games = 32
        args.eval_every = 2
        args.vwarm = 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())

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

    print(
        f"[LSWB-PPO] dev={device} bf16={use_bf16} iters={args.iters} games={args.games} jobs={args.jobs} "
        f"lr={args.lr} klc={args.klc} ent={args.ent_start}->{args.ent_end} vwarm={args.vwarm} "
        f"gamma_r={args.gamma_round} lam_r={args.lam_round} lam_in={args.lam_intra} "
        f"rew_scale={args.rew_scale} vhead_lr={args.vhead_lr}",
        flush=True,
    )

    t_all = time.perf_counter()
    export_rust_net(net, cur_net_path)
    ev0_dir = args.out_dir / "eval_init"
    dt_ev0 = run_lswb_rollout(
        args.sh_env, args.data_root, ev0_dir, cur_net_path,
        games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs,
    )
    _, init_sum = load_lswb_run(ev0_dir)
    shutil.rmtree(ev0_dir, ignore_errors=True)
    print(f"[INIT EVAL {args.eval_games}g {dt_ev0:.1f}s] {format_lswb_panel(init_sum)}", flush=True)
    print(f"      LossCurve: {format_round_curve(init_sum)}", flush=True)
    _log({"event": "init_eval", "iter": -1, **init_sum})

    rng = np.random.default_rng(20261218 + args.seed0 % 997)
    best_score = -1e9

    for it in range(args.iters):
        t0 = time.perf_counter()
        is_warm = it < args.vwarm
        if not is_warm:
            act_iters = max(1, args.iters - args.vwarm)
            frac = (it - args.vwarm) / max(1, act_iters - 1)
            ent_now = args.ent_start + (args.ent_end - args.ent_start) * frac
            lr_now = args.lr * (0.30 + 0.70 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = float(lr_now)
        else:
            ent_now = args.ent_start

        for name, p in net.named_parameters():
            p.requires_grad_(name.startswith("vhead.") if is_warm else True)

        export_rust_net(net, cur_net_path)
        rdir = args.out_dir / "roll"
        dt_roll = run_lswb_rollout(
            args.sh_env, args.data_root, rdir, cur_net_path,
            games=args.games, seed0=args.seed0 + it * 10000, greedy=False, jobs=args.jobs,
        )

        roll = LswbRolloutGPU(
            rdir,
            device,
            gamma_round=args.gamma_round,
            lam_round=args.lam_round,
            lam_intra=args.lam_intra,
            rew_scale=args.rew_scale,
        )
        shutil.rmtree(rdir, ignore_errors=True)
        rla_flat = compute_ref_logp(ref, roll, use_bf16)

        t_up0 = time.perf_counter()
        net.train()
        acc = np.zeros(6, dtype=np.float64)
        nmb = 0

        for _ in range(args.epochs):
            perm = rng.permutation(roll.N)
            for j in range(0, roll.N, args.mb):
                ix = perm[j : j + args.mb]
                if len(ix) < 8:
                    continue
                b = roll.batch(ix)
                ix_t = torch.as_tensor(ix, dtype=torch.long, device=device)
                ai = roll.a[ix_t]
                blogp = roll.logp[ix_t]
                Ab = roll.adv[ix_t]
                Rtb = roll.ret[ix_t]
                rla = rla_flat[b["_kix"]].masked_fill(~b["cmask"], -1e9)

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
                ent = -(torch.exp(la) * cm * la.masked_fill(~cm, 0.0)).sum(1).mean()
                klbc = (torch.exp(rla) * (rla - la)).masked_fill(~cm, 0.0).sum(1).mean()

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
                acc += np.array([pl.item(), vl.item(), ent.item(), approx_kl.item(), klbc.item(), clip_f.item()])
                nmb += 1

        dt_up = time.perf_counter() - t_up0
        st = acc / max(1, nmb)
        tr = roll.summary
        del roll, rla_flat

        print(
            f"[IT {it:02d}/{args.iters}] {time.perf_counter()-t0:.1f}s (roll {dt_roll:.1f}s upd {dt_up:.1f}s) | "
            f"Score={tr['total_R']:.1f} SL={tr['small_losses_avg']:.2f} R14={tr['faWin']*100:.1f}% R15={tr['hcClear']*100:.1f}% "
            f"Dead={tr['dead']*100:.1f}% MinHP={tr['avg_min_hp']:.1f} B10={tr['avg_board_r1_10']:.2f} | "
            f"vl={st[1]:.3f} ent={st[2]:.3f} kl={st[3]:.4f}" + (" [VWARM]" if is_warm else ""),
            flush=True,
        )
        _log({
            "event": "train", "iter": it, "roll_sec": round(dt_roll, 2), "upd_sec": round(dt_up, 2),
            "vl": round(float(st[1]), 4), "ent": round(float(st[2]), 4),
            "kl": round(float(st[3]), 5), "klbc": round(float(st[4]), 4),
            **tr,
        })

        if (it + 1) % args.eval_every == 0 or (it + 1) == args.iters:
            export_rust_net(net, cur_net_path)
            ev_dir = args.out_dir / f"eval_{it:03d}"
            dt_ev = run_lswb_rollout(
                args.sh_env, args.data_root, ev_dir, cur_net_path,
                games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs,
            )
            _, ev_sum = load_lswb_run(ev_dir)
            shutil.rmtree(ev_dir, ignore_errors=True)
            print(f"  >>> [EVAL@{it:02d} {args.eval_games}g {dt_ev:.1f}s] {format_lswb_panel(ev_sum)}", flush=True)
            print(f"      LossCurve: {format_round_curve(ev_sum)}", flush=True)
            _log({"event": "eval", "iter": it, **ev_sum})

            payload = {"net": net.state_dict(), "iter": it, "eval": ev_sum}
            torch.save(payload, args.out_dir / f"net_{it:03d}.pt")
            score_now = float(ev_sum["total_R"])
            if score_now > best_score:
                best_score = score_now
                torch.save(payload, args.out_dir / "best.pt")
                export_rust_net(net, args.out_dir / "best")
                print(
                    f"      ★ 新最优 best.pt (Score={best_score:.2f}, SL={ev_sum['small_losses_avg']:.2f}, "
                    f"R14={ev_sum['faWin']*100:.1f}%, R15={ev_sum['hcClear']*100:.1f}%, Dead={ev_sum['dead']*100:.1f}%)",
                    flush=True,
                )

    if not (args.out_dir / "best").is_file():
        export_rust_net(net, args.out_dir / "best")
        torch.save({"net": net.state_dict(), "iter": args.iters - 1}, args.out_dir / "best.pt")
    print(f"✅ 控血卖血实验训练完成！耗时 {(time.perf_counter() - t_all)/60:.1f} 分钟 | 导出: {args.out_dir / 'best'}", flush=True)
    return 0


def run_eval(args: argparse.Namespace) -> int:
    tmp_root = Path(tempfile.mkdtemp(prefix="aa_lswb_eval_"))
    try:
        m_dir = tmp_root / "trained"
        dt_m = run_lswb_rollout(
            args.sh_env, args.data_root, m_dir, args.model,
            games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs, use_scorer=args.use_scorer,
        )
        m_rows, m_sum = load_lswb_run(m_dir)
        print(f"\n==================== 控血卖血实验版 (N={args.games}, scorer={args.use_scorer}, {dt_m:.1f}s) ====================")
        print(f"  {format_lswb_panel(m_sum)}")
        print(f"  逐回合小局输率: {format_round_curve(m_sum)}")
        print(
            f"  电表与叠层    : 远见 {m_sum['fs_rate']*100:.1f}% (均{m_sum['fs_avg_layers']:.1f}L) | "
            f"奇迹 {m_sum['mir_rate']*100:.1f}% (均{m_sum['mir_avg_layers']:.1f}L) | "
            f"hidSum 均{m_sum['avg_hidSum']:.1f} (高{m_sum['max_hidSum']:.0f})"
        )

        ranked = sorted(m_rows, key=lambda r: (r["total_R"], r["small_losses"], r["hidSum"]), reverse=True)[:5]
        print("\n================ Top 5 精准控血卖血 + R14/R15 双杀神仙局 ================")
        for idx, r in enumerate(ranked, 1):
            rlp = r.get("round_lp") or {}
            lost = set(r.get("lost_rounds") or ())
            trace = " ".join(
                f"R{k}{'输' if k in lost else '胜'}({rlp.get(str(k), '?')})"
                for k in range(1, 14)
                if str(k) in rlp
            )
            print(
                f"  #{idx} seed={r['seed']} | 总分={r['total_R']:.1f} (输{r['small_losses']}小局=+{r['small_loss_pts']:.0f} "
                f"+ R14={r['r14_pts']:.1f} + R15={r['r15_pts']:.1f}) | "
                f"进R14血量={r['fa_lp']:.0f} 最低血={r['min_hp']:.0f} L{r['max_lv']} "
                f"R1-10均上场={r['avg_board_r1_10']:.1f} vs R14上场={r['board_r14']:.0f} "
                f"R14={r['faSec']}s R15={r['hcSec']}s\n      轨迹: {trace}"
            )

        payload: dict[str, Any] = {
            "band": "band_bonus",
            "seed0": args.seed0,
            "games": args.games,
            "use_scorer": bool(args.use_scorer),
            "trained": m_sum,
            "trained_sec": round(dt_m, 2),
            "highlights": ranked,
        }

        if args.base is not None and args.base.is_file():
            b_dir = tmp_root / "base"
            dt_b = run_lswb_rollout(
                args.sh_env, args.data_root, b_dir, args.base,
                games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs, use_scorer=args.use_scorer,
            )
            _, b_sum = load_lswb_run(b_dir)
            print(f"\n==================== 原版 AlphaArk v0.3.0 (N={args.games}, scorer={args.use_scorer}, {dt_b:.1f}s) ====================")
            print(f"  {format_lswb_panel(b_sum)}")
            print(f"  逐回合小局输率: {format_round_curve(b_sum)}")
            print(
                f"  电表与叠层    : 远见 {b_sum['fs_rate']*100:.1f}% (均{b_sum['fs_avg_layers']:.1f}L) | "
                f"奇迹 {b_sum['mir_rate']*100:.1f}% (均{b_sum['mir_avg_layers']:.1f}L) | "
                f"hidSum 均{b_sum['avg_hidSum']:.1f} (高{b_sum['max_hidSum']:.0f})"
            )
            payload["base"] = b_sum
            payload["base_sec"] = round(dt_b, 2)

        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n[已保存512局配对盲测报告] {args.save}")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaArk 原版 98% 模型 输小局+5 / 赢14&15+70*削血 训练与评测")
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--sh-env", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    # train args
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--ref-pt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--games", type=int, default=448)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-seed0", type=int, default=9750000)
    ap.add_argument("--seed0", type=int, default=9760000)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--clip", type=float, default=0.18)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=0.0045)
    ap.add_argument("--ent-end", type=float, default=0.0012)
    ap.add_argument("--klc", type=float, default=0.0025)
    ap.add_argument("--vwarm", type=int, default=2)
    ap.add_argument("--gamma-round", type=float, default=1.0)
    ap.add_argument("--lam-round", type=float, default=0.98)
    ap.add_argument("--lam-intra", type=float, default=1.0)
    ap.add_argument("--rew-scale", type=float, default=0.028)
    ap.add_argument("--vhead-lr", type=float, default=5e-4)
    ap.add_argument("--smoke", action="store_true")
    # eval args
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--use-scorer", action="store_true")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "eval":
        return run_eval(args)
    return run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
