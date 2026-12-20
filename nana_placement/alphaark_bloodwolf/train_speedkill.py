"""
===============================================================================
AlphaArk 原版 98% 模型「零小局奖励 + 大局指数速杀 70*削血 + 70*exp(-t/25)」
RTX 5090 BF16 PPO 大 Batch 训练器 + 512 局真实摆位配对盲测脚本
===============================================================================
特性：
  - R1–R13 小局严格 0 分（含生存分归零），彻底消除前期求稳包袱，全部梯度指向大局爆发速杀；
  - R14 / R15 均采用 70*削血 + I(击杀)*70*exp(-t/25)，打破原版 20 秒封顶天花板；
  - 自动对齐原版价值头量纲（rew_scale=0.020，195*0.020=3.90）+ 3 轮主干冻结零漂移 vhead 预热；
  - 训练采样关闭 SH_DETAIL 提速以支撑 768 局大 Batch + 稳健 gamma=1.0, lam=0.95，评测开启 SH_DETAIL=1。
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
from speedkill_reward import (  # noqa: E402
    compute_speedkill_step_rewards,
    extract_speedkill_telemetry,
    load_speedkill_run,
    summarize_speedkill_telemetry,
)
from train_alphaark_bloodwolf import (  # noqa: E402
    build_sh_env_vars,
    export_rust_net,
)


def run_sk_rollout(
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
) -> float:
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_sh_env_vars(
        data_root, use_scorer=use_scorer, keep_tokens=True, econ_band="band_bonus"
    )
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


class SpeedKillRolloutGPU:
    """加载单轮 sh_env 输出到 GPU，执行零小局指数速杀奖励分配与稳健 GAE 计算。"""

    def __init__(
        self,
        rdir: Path,
        device: torch.device,
        *,
        lam: float = 0.95,
        rew_scale: float = 0.020,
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

        self.tels: list[dict[str, Any]] = []
        adv = np.zeros(self.N, dtype=np.float32)
        ret = np.zeros(self.N, dtype=np.float32)
        lam_f = float(lam)
        for g in self.games:
            tel = extract_speedkill_telemetry(g, detail=None, ti=ti_np, tf=tf_np, toff=toff_np)
            self.tels.append(tel)
            s0 = int(g["start"])
            n = int(g["n"])
            if n <= 0:
                continue
            g_idx = toff_np[s0 : s0 + n]
            step_rounds = ti_np[g_idx, 3].astype(np.int32)
            if not np.any(step_rounds > 0):
                step_rounds = np.rint(tf_np[g_idx, 0].astype(np.float32) * 14.0).astype(np.int32)
            r_arr = compute_speedkill_step_rewards(tel, step_rounds, rew_scale=rew_scale)
            v = val_np[s0 : s0 + n].astype(np.float64)
            last = 0.0
            for t in range(n - 1, -1, -1):
                vn = v[t + 1] if t + 1 < n else 0.0
                delta = r_arr[t] + vn - v[t]
                last = delta + lam_f * last
                adv[s0 + t] = last
            ret[s0 : s0 + n] = adv[s0 : s0 + n] + val_np[s0 : s0 + n]

        self.summary = summarize_speedkill_telemetry(self.tels)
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


def compute_ref_logp(ref: torch.nn.Module, roll: SpeedKillRolloutGPU, use_bf16: bool) -> torch.Tensor:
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


def format_sk_panel(s: dict[str, Any]) -> str:
    return (
        f"Score={s['total_R']:.2f}(max{s['max_total_R']:.1f}) | "
        f"R14={s['faWin']*100:.1f}%({s['faKillSec']:.2f}s p50={s['faKillSec_p50']:.1f}s <=10s:{s['fa_le10_rate']*100:.1f}% <=15s:{s['fa_le15_rate']*100:.1f}%) | "
        f"R15={s['hcClear']*100:.1f}%({s['hcKillSec']:.2f}s p50={s['hcKillSec_p50']:.1f}s <=15s:{s['hc_le15_rate']*100:.1f}% <=20s:{s['hc_le20_rate']*100:.1f}%) | "
        f"Dead={s['dead']*100:.1f}% SL={s['small_losses_avg']:.2f} MinHP={s['avg_min_hp']:.1f} | "
        f"Lv={s['avg_lv']:.2f}(L5={s['lv5_rate']*100:.1f}% L6={s['lv6_rate']*100:.1f}%) | "
        f"FS={s['fs_rate']*100:.0f}%({s['fs_avg_layers']:.0f}L) Mir={s['mir_rate']*100:.0f}%({s['mir_avg_layers']:.0f}L)"
    )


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
        f"[SPEEDKILL-PPO] dev={device} bf16={use_bf16} iters={args.iters} games={args.games} jobs={args.jobs} "
        f"lr={args.lr} klc={args.klc} ent={args.ent_start}->{args.ent_end} vwarm={args.vwarm} "
        f"lam={args.lam} rew_scale={args.rew_scale} vhead_lr={args.vhead_lr}",
        flush=True,
    )

    t_all = time.perf_counter()
    export_rust_net(net, cur_net_path)
    ev0_dir = args.out_dir / "eval_init"
    dt_ev0 = run_sk_rollout(
        args.sh_env, args.data_root, ev0_dir, cur_net_path,
        games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs, enable_detail=True,
    )
    _, init_sum = load_speedkill_run(ev0_dir)
    shutil.rmtree(ev0_dir, ignore_errors=True)
    print(f"[INIT EVAL {args.eval_games}g {dt_ev0:.1f}s] {format_sk_panel(init_sum)}", flush=True)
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
        dt_roll = run_sk_rollout(
            args.sh_env, args.data_root, rdir, cur_net_path,
            games=args.games, seed0=args.seed0 + it * 10000, greedy=False, jobs=args.jobs, enable_detail=False,
        )

        roll = SpeedKillRolloutGPU(rdir, device, lam=args.lam, rew_scale=args.rew_scale)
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
            f"Score={tr['total_R']:.1f} R14={tr['faWin']*100:.1f}%({tr['faKillSec']:.1f}s) "
            f"R15={tr['hcClear']*100:.1f}%({tr['hcKillSec']:.1f}s) Dead={tr['dead']*100:.1f}% SL={tr['small_losses_avg']:.2f} | "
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
            dt_ev = run_sk_rollout(
                args.sh_env, args.data_root, ev_dir, cur_net_path,
                games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs, enable_detail=True,
            )
            _, ev_sum = load_speedkill_run(ev_dir)
            shutil.rmtree(ev_dir, ignore_errors=True)
            print(f"  >>> [EVAL@{it:02d} {args.eval_games}g {dt_ev:.1f}s] {format_sk_panel(ev_sum)}", flush=True)
            _log({"event": "eval", "iter": it, **ev_sum})

            payload = {"net": net.state_dict(), "iter": it, "eval": ev_sum}
            torch.save(payload, args.out_dir / f"net_{it:03d}.pt")
            score_now = float(ev_sum["total_R"])
            if score_now > best_score:
                best_score = score_now
                torch.save(payload, args.out_dir / "best.pt")
                export_rust_net(net, args.out_dir / "best")
                print(
                    f"      ★ 新最优 best.pt (Score={best_score:.2f}, R14={ev_sum['faWin']*100:.1f}%@{ev_sum['faKillSec']:.2f}s, "
                    f"R15={ev_sum['hcClear']*100:.1f}%@{ev_sum['hcKillSec']:.2f}s, Dead={ev_sum['dead']*100:.1f}%)",
                    flush=True,
                )

    if not (args.out_dir / "best").is_file():
        export_rust_net(net, args.out_dir / "best")
        torch.save({"net": net.state_dict(), "iter": args.iters - 1}, args.out_dir / "best.pt")
    print(f"✅ 零小局指数速杀训练完成！耗时 {(time.perf_counter() - t_all)/60:.1f} 分钟 | 导出: {args.out_dir / 'best'}", flush=True)
    return 0


def run_eval(args: argparse.Namespace) -> int:
    tmp_root = Path(tempfile.mkdtemp(prefix="aa_sk_eval_"))
    try:
        m_dir = tmp_root / "trained"
        dt_m = run_sk_rollout(
            args.sh_env, args.data_root, m_dir, args.model,
            games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs,
            use_scorer=args.use_scorer, enable_detail=True,
        )
        m_rows, m_sum = load_speedkill_run(m_dir)
        print(f"\n==================== 零小局指数速杀版 (N={args.games}, scorer={args.use_scorer}, {dt_m:.1f}s) ====================")
        print(f"  {format_sk_panel(m_sum)}")
        print(
            f"  耗时分位      : R14 均{m_sum['faKillSec']:.2f}s / P50={m_sum['faKillSec_p50']:.2f}s / P10={m_sum['faKillSec_p10']:.2f}s | "
            f"R15 均{m_sum['hcKillSec']:.2f}s / P50={m_sum['hcKillSec_p50']:.2f}s / P10={m_sum['hcKillSec_p10']:.2f}s"
        )
        print(
            f"  得分拆解与控血: R14均{m_sum['r14_avg']:.1f}(时+{m_sum['r14_time_avg']:.1f}) + R15均{m_sum['r15_avg']:.1f}(时+{m_sum['r15_time_avg']:.1f}) | "
            f"进R14血量={m_sum['avg_fa_lp']:.1f} 小局均输={m_sum['small_losses_avg']:.2f} | hidSum 均{m_sum['avg_hidSum']:.1f} (高{m_sum['max_hidSum']:.0f})"
        )

        ranked = sorted(m_rows, key=lambda r: (r["total_R"], -(r["fa_sec"] or 999.0) - (r["hc_sec"] or 999.0)), reverse=True)[:5]
        print("\n================ Top 5 极速蒸发 R14 + R15 神仙局 ================")
        for idx, r in enumerate(ranked, 1):
            rlp = r.get("round_lp") or {}
            lost = set(r.get("lost_rounds") or ())
            trace = " ".join(
                f"R{k}{'输' if k in lost else '胜'}({rlp.get(str(k), '?')})"
                for k in range(1, 14)
                if str(k) in rlp
            )
            print(
                f"  #{idx} seed={r['seed']} | 总分={r['total_R']:.1f} "
                f"(R14={r['r14_pts']:.1f}@{r['fa_sec']}s + R15={r['r15_pts']:.1f}@{r['hc_sec']}s) | "
                f"小局输={r['small_losses']} 进R14血={r['fa_lp']:.0f} L{r['max_lv']} "
                f"远见={r.get('fs_layers', 0):.0f}L 奇迹={r.get('mir_layers', 0):.0f}L hidSum={r.get('hidSum', 0):.0f}\n"
                f"      血量轨迹: {trace}"
            )

        payload: dict[str, Any] = {
            "band": "band_bonus",
            "reward_formula": "R1-13=0; R14=70*fa+I(win)*70*exp(-faSec/25); R15=70*hc+I(hcl)*70*exp(-hcSec/25)",
            "seed0": args.seed0,
            "games": args.games,
            "use_scorer": bool(args.use_scorer),
            "trained": m_sum,
            "trained_sec": round(dt_m, 2),
            "highlights": ranked,
        }

        if args.base is not None and args.base.is_file():
            b_dir = tmp_root / "base"
            dt_b = run_sk_rollout(
                args.sh_env, args.data_root, b_dir, args.base,
                games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs,
                use_scorer=args.use_scorer, enable_detail=True,
            )
            _, b_sum = load_speedkill_run(b_dir)
            print(f"\n==================== 原版 AlphaArk v0.3.0 (N={args.games}, scorer={args.use_scorer}, {dt_b:.1f}s) ====================")
            print(f"  {format_sk_panel(b_sum)}")
            print(
                f"  耗时分位      : R14 均{b_sum['faKillSec']:.2f}s / P50={b_sum['faKillSec_p50']:.2f}s / P10={b_sum['faKillSec_p10']:.2f}s | "
                f"R15 均{b_sum['hcKillSec']:.2f}s / P50={b_sum['hcKillSec_p50']:.2f}s / P10={b_sum['hcKillSec_p10']:.2f}s"
            )
            print(
                f"  得分拆解与控血: R14均{b_sum['r14_avg']:.1f}(时+{b_sum['r14_time_avg']:.1f}) + R15均{b_sum['r15_avg']:.1f}(时+{b_sum['r15_time_avg']:.1f}) | "
                f"进R14血量={b_sum['avg_fa_lp']:.1f} 小局均输={b_sum['small_losses_avg']:.2f} | hidSum 均{b_sum['avg_hidSum']:.1f} (高{b_sum['max_hidSum']:.0f})"
            )
            payload["base"] = b_sum
            payload["base_sec"] = round(dt_b, 2)

        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n[已保存512局速杀盲测报告] {args.save}")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaArk 原版 98% 模型 零小局+指数速杀 训练与评测")
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--sh-env", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    # train args
    ap.add_argument("--init-pt", type=Path, default=None)
    ap.add_argument("--ref-pt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--games", type=int, default=768)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--eval-seed0", type=int, default=9750000)
    ap.add_argument("--seed0", type=int, default=9950000)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--clip", type=float, default=0.18)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=0.0012)
    ap.add_argument("--ent-end", type=float, default=0.0002)
    ap.add_argument("--klc", type=float, default=0.0020)
    ap.add_argument("--vwarm", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--rew-scale", type=float, default=0.020)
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
