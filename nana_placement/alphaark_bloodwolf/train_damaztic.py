"""
===============================================================================
AlphaArk · 血狼变形者集群专精版（train_damaztic.py）多阶段迭代 BF16 PPO 训练器
===============================================================================
核心机制：
  1. 100% 锁定「变形者集群（band_damaztic）」，复用 13 列 AttnNet（TI=13，band=4）；
  2. 同构体穿戴步 KL 彻底松绑（morph_kl_mult=0.05–0.08x）+ 多目标同构体穿戴靶向熵探索
     （morph_ent_mult=2.8 -> 1.5 -> 0.85），直接打破原版 Top 4 干员固化习惯；
  3. 跨轮 EMA 逆频新颖度奖励（严格胜率门控）+ 5/6 阶核心穿戴加赏 + 留包/未配对扣分；
  4. 训练期支持可选 Ban 课程（--hardban / --ban-w）迫使探索奥术/精准/灵巧之外的丰富盟约，
     而贪心验证集始终 100% 干净自然分布（hardban=0, ban_w=""），确保实机完全无偏！
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from attn_model_ext import AttnNet, pad_emb  # noqa: E402
from damaztic_reward import (  # noqa: E402
    DAMAZTIC_PRESETS,
    MorphCatalog,
    MorphDiversityTracker,
    compute_damaztic_reward,
    extract_damaztic_telemetry,
    load_damaztic_run,
    summarize_damaztic_telemetry,
)
from train_alphaark_bloodwolf import (  # noqa: E402
    REW_SCALE,
    build_sh_env_vars,
    export_rust_net,
)

T_BUY = 1
T_REFRESH = 3
T_LEVEL = 4
T_EQUIP = 8


def run_damaztic_rollout(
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
    hardban: float = 0.0,
    ban_w: str = "",
) -> float:
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_sh_env_vars(
        data_root, use_scorer=use_scorer, keep_tokens=True, econ_band="band_damaztic"
    )
    if hardban > 0.0:
        env["ECON_HARDBAN"] = f"{hardban:.4f}"
    else:
        env.pop("ECON_HARDBAN", None)
    if ban_w.strip():
        env["SH_BAN_W"] = ban_w.strip()
    else:
        env.pop("SH_BAN_W", None)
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


class DamazticRolloutGPU:
    """加载单轮 sh_env 输出到 GPU，同时提取变形同构体深度遥测与 EMA 多样性回报。"""

    def __init__(
        self,
        rdir: Path,
        device: torch.device,
        catalog: MorphCatalog,
        preset: str,
        tracker: MorphDiversityTracker,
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
        self.game_rewards_list: list[float] = []
        for g in self.games:
            tel = extract_damaztic_telemetry(g, catalog, ti=ti_np, tf=tf_np, toff=toff_np)
            self.tels.append(tel)
            self.game_rewards_list.append(compute_damaztic_reward(tel, preset=preset, tracker=tracker))
        self.summary = summarize_damaztic_telemetry(self.tels, preset=preset, tracker=tracker)

        adv = np.zeros(self.N, dtype=np.float32)
        ret = np.zeros(self.N, dtype=np.float32)
        for g, r_g in zip(self.games, self.game_rewards_list):
            s0 = int(g["start"])
            n = int(g["n"])
            if n <= 0:
                continue
            v = val_np[s0 : s0 + n].astype(np.float64)
            r_arr = np.zeros(n, dtype=np.float64)
            r_arr[-1] = float(r_g) * REW_SCALE
            last = 0.0
            for t in range(n - 1, -1, -1):
                vn = v[t + 1] if t + 1 < n else 0.0
                delta = r_arr[t] + vn - v[t]
                last = delta + 0.95 * last
                adv[s0 + t] = last
            ret[s0 : s0 + n] = adv[s0 : s0 + n] + val_np[s0 : s0 + n]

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


def compute_ref_logp(ref: torch.nn.Module, roll: DamazticRolloutGPU, use_bf16: bool) -> torch.Tensor:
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


def format_damaztic_panel(s: dict[str, Any]) -> str:
    return (
        f"dmR={s['dm_R']:.2f} fa={s['faWin']*100:.1f}% hid={s['hid']*100:.1f}% hc={s['hcClear']*100:.1f}% "
        f"dead={s['dead']*100:.1f}% hidSum={s['avg_hidSum']:.0f}(m{s['max_hidSum']:.0f}) | "
        f"Lv={s['avg_lv']:.2f} Lv6={s['lv6_rate']*100:.1f}% Tr2={s['trinity2_rate']*100:.1f}% "
        f"Fs={s['fs_rate']*100:.0f}%({s['fs_avg_layers']:.0f}L) Mir={s['mir_rate']*100:.0f}%({s['mir_avg_layers']:.0f}L) "
        f"D60={s.get('dual_meter_60_rate', 0.0)*100:.0f}% | "
        f"MorphPair={s['morph_paired_avg']:.2f}/g BagW={s['morph_bag_waste_avg']:.2f} "
        f"Multi2={s['morph_multi2_rate']*100:.0f}% T56={s['morph_t56_share']*100:.0f}% T6={s['morph_t6_share']*100:.0f}% | "
        f"UniqOp={s['unique_carriers']} H={s['carrier_entropy']:.2f} "
        f"Top4={s['top4_carrier_share']*100:.1f}% Top3B={s['top3_bond_share']*100:.1f}% Covs={s['avg_active_covs']:.2f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaArk 血狼变形者集群专精版 RTX 5090 PPO 训练器")
    ap.add_argument("--init-pt", type=Path, required=True)
    ap.add_argument("--ref-pt", type=Path, required=True)
    ap.add_argument("--sh-env", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--preset", default="damaztic_explore_v1", choices=sorted(DAMAZTIC_PRESETS.keys()))
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--games", type=int, default=448)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-seed0", type=int, default=9905000)
    ap.add_argument("--seed0", type=int, default=9920000)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--clip", type=float, default=0.18)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=0.0028)
    ap.add_argument("--ent-end", type=float, default=0.0010)
    ap.add_argument("--klc", type=float, default=0.006)
    ap.add_argument("--level-kl-mult", type=float, default=0.15)
    ap.add_argument("--morph-kl-mult", type=float, default=0.05)
    ap.add_argument("--buy-kl-mult", type=float, default=0.35)
    ap.add_argument("--refresh-kl-mult", type=float, default=0.35)
    ap.add_argument("--meter-kl-mult", type=float, default=0.25)
    ap.add_argument("--buy-partner-kl-mult", type=float, default=0.25)
    ap.add_argument("--morph-ent-mult", type=float, default=2.8)
    ap.add_argument("--hardban", type=float, default=0.0)
    ap.add_argument("--ban-w", default="")
    ap.add_argument("--vwarm", type=int, default=2)
    ap.add_argument("--reset-tracker", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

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

    # GPU 查找表：标记全部 47 件 giveBondId 配对装备的 item_idx + 全部远见/奇迹干员的 chess_idx
    max_item_idx = max(max(catalog.give_bond_idxs), catalog.morph_idx) + 8
    gb_lut = torch.zeros(max_item_idx, dtype=torch.bool, device=device)
    for idx in catalog.give_bond_idxs:
        gb_lut[idx] = True
    max_chess_idx = (max(catalog.meter_chess_idxs) if catalog.meter_chess_idxs else 1) + 8
    meter_op_lut = torch.zeros(max_chess_idx, dtype=torch.bool, device=device)
    for idx in catalog.meter_chess_idxs:
        meter_op_lut[idx] = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"
    cur_net_path = args.out_dir / "cur"

    tracker = MorphDiversityTracker(decay=0.88)

    def _load(pt: Path, load_tracker: bool = False) -> torch.nn.Module:
        s = torch.load(pt, map_location="cpu", weights_only=False)
        sd = s["net"] if "net" in s else s.get("model", s)
        if load_tracker and isinstance(s, dict) and s.get("tracker"):
            tracker.load_state_dict(s["tracker"])
        m = AttnNet(dyn=int(sd["ldyn.weight"].shape[1]))
        m.load_state_dict(pad_emb(dict(sd), m))
        return m.to(device)

    net = _load(args.init_pt, load_tracker=not args.reset_tracker)
    ref = _load(args.ref_pt, load_tracker=False)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

    def _log(rec: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[AlphaArk-Damaztic] dev={device} bf16={use_bf16} preset={args.preset} iters={args.iters} "
        f"games={args.games} jobs={args.jobs} lr={args.lr} klc={args.klc} "
        f"lv_kl={args.level_kl_mult} morph_kl={args.morph_kl_mult} buy_op_kl={args.buy_kl_mult} "
        f"ref_kl={args.refresh_kl_mult} meter_kl={args.meter_kl_mult} buy_kl={args.buy_partner_kl_mult} morph_ent={args.morph_ent_mult} "
        f"vwarm={args.vwarm} reset_tracker={args.reset_tracker} "
        f"hardban={args.hardban} ban_w='{args.ban_w}'",
        flush=True,
    )

    t_all = time.perf_counter()
    # 初始 256 局干净未见种子评测（严禁开 hardban/ban_w）
    export_rust_net(net, cur_net_path)
    ev0_dir = args.out_dir / "eval_init"
    dt_ev0 = run_damaztic_rollout(
        args.sh_env, args.data_root, ev0_dir, cur_net_path,
        games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs,
    )
    ev0_rows, init_sum = load_damaztic_run(ev0_dir, catalog, preset=args.preset, tracker=tracker)
    shutil.rmtree(ev0_dir, ignore_errors=True)
    if tracker.updates == 0:
        tracker.update(ev0_rows)
    print(f"[INIT EVAL {args.eval_games}g {dt_ev0:.1f}s] {format_damaztic_panel(init_sum)}", flush=True)
    print(f"      TopCarriers={init_sum['top_carriers'][:8]}", flush=True)
    print(f"      TopMorphBonds={init_sum['top_morph_bonds'][:8]}", flush=True)
    _log({"event": "init_eval", "iter": -1, **init_sum})

    rng = np.random.default_rng(20261217 + args.seed0 % 997)
    best_score = -1e9

    for it in range(args.iters):
        t0 = time.perf_counter()
        frac = it / max(1, args.iters - 1)
        ent_now = args.ent_start + (args.ent_end - args.ent_start) * frac
        lr_now = args.lr * (0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = float(lr_now)

        export_rust_net(net, cur_net_path)
        rdir = args.out_dir / "roll"
        dt_roll = run_damaztic_rollout(
            args.sh_env, args.data_root, rdir, cur_net_path,
            games=args.games, seed0=args.seed0 + it * 10000, greedy=False, jobs=args.jobs,
            hardban=args.hardban, ban_w=args.ban_w,
        )

        roll = DamazticRolloutGPU(rdir, device, catalog=catalog, preset=args.preset, tracker=tracker)
        shutil.rmtree(rdir, ignore_errors=True)
        rla_flat = compute_ref_logp(ref, roll, use_bf16)

        t_up0 = time.perf_counter()
        net.train()
        is_warm = it < args.vwarm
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

                # 识别同构体穿戴步 / 多目标同构体穿戴步 / 远见奇迹干员步 / 商店买牌步 / 配对装备购买步 / 升本步
                cI_safe = b["cI"].clamp(0, max_item_idx - 1)
                cA_safe = b["cA"].clamp(0, max_chess_idx - 1)
                cB_safe = b["cB"].clamp(0, max_chess_idx - 1)
                is_gb = gb_lut[cI_safe]
                is_morph_cand = (b["ct"] == T_EQUIP) & (b["cI"] == catalog.morph_idx) & cm
                is_morph_equip = ((b["ct"] == T_EQUIP) & ((b["cI"] == catalog.morph_idx) | is_gb) & cm).any(dim=1)
                is_morph_multi = is_morph_cand.sum(dim=1) >= 2
                has_buy = ((b["ct"] == T_BUY) & cm).any(dim=1)
                has_refresh = ((b["ct"] == T_REFRESH) & cm).any(dim=1)
                has_meter_op = ((meter_op_lut[cA_safe] | meter_op_lut[cB_safe]) & cm).any(dim=1)
                is_buy_partner = ((b["ct"] == T_BUY) & is_gb & cm).any(dim=1)
                has_level = ((b["ct"] == T_LEVEL) & cm).any(dim=1)

                ent_step = -(torch.exp(la) * cm * la.masked_fill(~cm, 0.0)).sum(1)
                ent_w = torch.where(
                    is_morph_multi,
                    torch.full_like(ent_step, float(args.morph_ent_mult)),
                    torch.ones_like(ent_step),
                )
                ent = (ent_step * ent_w).mean()

                kl_step = (torch.exp(rla) * (rla - la)).masked_fill(~cm, 0.0).sum(1)
                kl_w = torch.ones_like(kl_step)
                kl_w = torch.where(has_buy, torch.full_like(kl_step, float(args.buy_kl_mult)), kl_w)
                kl_w = torch.where(has_refresh, torch.full_like(kl_step, float(args.refresh_kl_mult)), kl_w)
                kl_w = torch.where(has_meter_op, torch.full_like(kl_step, float(args.meter_kl_mult)), kl_w)
                kl_w = torch.where(is_buy_partner, torch.full_like(kl_step, float(args.buy_partner_kl_mult)), kl_w)
                kl_w = torch.where(has_level, torch.full_like(kl_step, float(args.level_kl_mult)), kl_w)
                kl_w = torch.where(is_morph_equip, torch.full_like(kl_step, float(args.morph_kl_mult)), kl_w)
                klbc = (kl_step * kl_w).mean()

                loss = (args.klc * klbc if is_warm else (pl - ent_now * ent + args.klc * klbc)) + args.vf_coef * vl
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
        tracker.update(roll.tels)
        del roll, rla_flat

        print(
            f"[IT {it:02d}/{args.iters}] {time.perf_counter()-t0:.1f}s (roll {dt_roll:.1f}s upd {dt_up:.1f}s) | "
            f"dmR={tr['dm_R']:.1f} fa={tr['faWin']*100:.1f}% hc={tr['hcClear']*100:.1f}% Lv6={tr['lv6_rate']*100:.0f}% | "
            f"Fs={tr['fs_rate']*100:.0f}%({tr['fs_avg_layers']:.0f}L) Mir={tr['mir_rate']*100:.0f}%({tr['mir_avg_layers']:.0f}L) | "
            f"Pair={tr['morph_paired_avg']:.2f} Uniq={tr['unique_carriers']} Top4={tr['top4_carrier_share']*100:.0f}% "
            f"T56={tr['morph_t56_share']*100:.0f}% | vl={st[1]:.3f} ent={st[2]:.3f} kl={st[3]:.4f}"
            + (" [VWARM]" if is_warm else ""),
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
            dt_ev = run_damaztic_rollout(
                args.sh_env, args.data_root, ev_dir, cur_net_path,
                games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs,
            )
            _, ev_sum = load_damaztic_run(ev_dir, catalog, preset=args.preset, tracker=tracker)
            shutil.rmtree(ev_dir, ignore_errors=True)
            print(f"  >>> [EVAL@{it:02d} {args.eval_games}g {dt_ev:.1f}s] {format_damaztic_panel(ev_sum)}", flush=True)
            print(f"      TopCarriers={ev_sum['top_carriers'][:10]}", flush=True)
            print(f"      TopMorphBonds={ev_sum['top_morph_bonds'][:8]}", flush=True)
            _log({"event": "eval", "iter": it, **ev_sum})

            snap_pt = args.out_dir / f"net_{it:03d}.pt"
            payload = {
                "net": net.state_dict(),
                "iter": it,
                "preset": args.preset,
                "eval": ev_sum,
                "tracker": tracker.state_dict(),
            }
            torch.save(payload, snap_pt)
            # 选模复合分：平衡高胜率 + 高 6 本 + 远见/奇迹高叠层 + 生效同构体 + 5/6阶占比 + 广度
            sel_score = (
                48.0 * ev_sum["faWin"]
                + 58.0 * ev_sum["hcClear"]
                + 14.0 * ev_sum["lv6_rate"]
                + 10.0 * ev_sum["trinity2_rate"]
                + 8.0 * ev_sum["fs_rate"]
                + 6.0 * ev_sum["mir_rate"]
                + 0.20 * min(220.0, ev_sum["fs_avg_layers"])
                + 0.14 * min(240.0, ev_sum["mir_avg_layers"])
                + 12.0 * ev_sum.get("dual_meter_60_rate", 0.0)
                + 3.5 * ev_sum["morph_paired_avg"]
                + 5.0 * ev_sum["morph_t56_share"]
                + 4.5 * ev_sum["carrier_entropy"]
                + 0.15 * min(65, ev_sum["unique_carriers"])
                - 35.0 * max(0.0, ev_sum["top4_carrier_share"] - 0.25)
                - 15.0 * max(0.0, ev_sum["top3_bond_share"] - 0.45)
            )
            if sel_score > best_score and ev_sum["faWin"] >= 0.78:
                best_score = sel_score
                torch.save(payload, args.out_dir / "best.pt")
                export_rust_net(net, args.out_dir / "best")
                print(
                    f"      ★ 新变形者集群最优 best.pt (sel={best_score:.2f}, fa={ev_sum['faWin']*100:.1f}%, "
                    f"hc={ev_sum['hcClear']*100:.1f}%, Lv6={ev_sum['lv6_rate']*100:.1f}%, "
                    f"Uniq={ev_sum['unique_carriers']}, Top4={ev_sum['top4_carrier_share']*100:.1f}%)",
                    flush=True,
                )

        torch.save(
            {
                "net": net.state_dict(),
                "opt": opt.state_dict(),
                "iter": it,
                "preset": args.preset,
                "tracker": tracker.state_dict(),
            },
            args.out_dir / "state.pt",
        )

    if not (args.out_dir / "best").is_file():
        export_rust_net(net, args.out_dir / "best")
        torch.save(
            {"net": net.state_dict(), "iter": args.iters - 1, "preset": args.preset, "tracker": tracker.state_dict()},
            args.out_dir / "best.pt",
        )
    print(f"✅ 变形者集群阶段训练完成！耗时 {(time.perf_counter() - t_all)/60:.1f} 分钟 | 导出: {args.out_dir / 'best'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
