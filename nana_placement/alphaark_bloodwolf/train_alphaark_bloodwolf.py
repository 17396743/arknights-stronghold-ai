"""
===============================================================================
AlphaArk · 血狼破军极致赌狗版 RTX 5090 BF16 PPO 微调训练器
===============================================================================
核心特性：
  - 基于 AlphaArk v0.3.0 1.09M AttnNet（econ-v0.3.0.pt）无损热启动；
  - 完全冻结原版 2.21M 摆位生成器（placement-v0.1.0.genrs）与摆位物理，
    利用编译版 Rust 引擎 sh_env.exe 高速并发采样；
  - 动作感知 KL 锚定：对含升本候选（T_LEVEL=4）的决策步松绑（默认 0.20x），
    对装备/换人/链接微操步保持 1.0x 原版参考锚定，保住顶级微操同时解放 6 本电表；
  - 全 GPU Rollout + BF16 Autocast + 参考网 logp 缓存 + 每轮后自动清理临时大数组；
  - 定期 200 局固定未见种子贪心评测，记录完整战果与血狼赌狗面板，自动导出 Rust 权重。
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
from bloodwolf_reward import (  # noqa: E402
    BAND_CN,
    BLOODWOLF_PRESETS,
    compute_bloodwolf_reward,
    extract_game_telemetry,
    summarize_telemetry,
)


T_LEVEL = 4  # engine/src/econ/cands.rs: 0=End,1=Buy,2=Sell,3=Refresh,4=Level,...
BAND_CODE_CANNOT = 1
BAND_CODE_LMLEE = 2
REW_SCALE = 0.1


def export_rust_net(model: torch.nn.Module, path: Path) -> None:
    """导出与 AlphaArk stronghold-rs / alphaark_cpu.exe 100% 字节兼容的 f32 LE 权重 + .json。"""
    tensors: list[list[Any]] = []
    buf: list[np.ndarray] = []
    for k, v in model.state_dict().items():
        if k == "off":
            continue
        tensors.append([k, list(v.shape)])
        buf.append(v.detach().float().cpu().numpy().ravel())
    tmp_w = Path(str(path) + ".tmp")
    tmp_j = Path(str(path) + ".json.tmp")
    np.concatenate(buf).astype("<f4").tofile(tmp_w)
    spec = dict(
        kind="attn",
        d=int(model.d),
        heads=int(model.xattn.num_heads),
        layers=len(model.enc.layers),
        ffn=int(model.enc.layers[0].linear1.out_features),
        dyn=int(model.dyn),
        off=model.off.tolist(),
        chess_off=int(model.sec_off["chess"]),
        item_off=int(model.sec_off["item"]),
        tensors=tensors,
    )
    tmp_j.write_text(json.dumps(spec), encoding="utf-8")
    os.replace(tmp_w, path)
    os.replace(tmp_j, Path(str(path) + ".json"))


def build_sh_env_vars(
    data_root: Path,
    *,
    use_scorer: bool = False,
    keep_tokens: bool = True,
    econ_band: str = "non_bonus",
) -> dict[str, str]:
    """构造与 AlphaArk v0.3.0 正式评测/工作台 100% 对齐的 V3_1_1 环境变量（支持多策略无复奏池）。"""
    env = dict(os.environ)
    env.update(
        {
            "ECON_VERSION": "act3autochess@V3_1_1",
            "ECON_BAND": econ_band,
            "SH_DATA_DIR": str(data_root / "data"),
            "SH_ECON_DIR": str(data_root / "training" / "econ"),
            "ECON_REAL": "1",
            "ECON_REAL_PICK": "all",
            "ECON_PHI": "0",
            "ECON_SALT": "0",
            "ECON_NOHUNT": "1",
            "ECON_PICK_METRIC": "mean",
            "ECON_REAL_RW": "1",
            "ECON_COMP": "0",
            "ECON_REAL_TB_MODE": "linear",
            "ECON_REAL_TB_FA": "0.5",
            "ECON_REAL_TB_HC": "0.5",
            "ECON_REAL_TB_CAP": "20",
            "ECON_REAL_TB_K": "1",
            "ECON_DIY": "1",
            "ECON_DIY_POOL": str(data_root / "diy_pool.json"),
            "SH_DIY": str(data_root / "diy_v3_1_1.json"),
            "ECON_MORPHFEAT": "1",
            "ECON_LINEUP14": "1",
            "SH_TABLES": str(data_root / "tables_v3_1_1.json"),
            "SH_LOADOUT": str(data_root / "loadout_v3_1_1.json"),
            "ECON_POTENTIAL": "1",
            "ECON_CULTIVATE": "6=3,*=0",
            "SH_SIMDATA": str(data_root / "simdata_v3_1_1_diy_p1.json"),
            "ECON_GEN_RS": str(data_root / "placement-v0.1.0.genrs"),
            "ECON_GEN_MODE": "b",
            "SH_ENEMY_BUFFS": str(data_root / "enemy_buffs_single20.json"),
            "ECON_DIY_TIERS": "5",
            "ECON_OFFER_WAIT": "1",
            "SH_ITEM_ROW": "1",
            "ECON_ITEM_DESTROY": "0",
            "ECON_OFFER_FEAT": "1",
            "ECON_MERGE_FEAT": "1",
            "SH_COCOON_FIX": "1",
            "SH_NO_AUTOSELL": "1",
            "SH_DEV_FIXES": "all",
            "SH_OFFER_LOCK": "1",
            "SH_LIVE_LAYERS": "all",
            "SH_REAL_FIXES": "all",
            "SH_MAP_FEAT": "1",
            "ECON_NO_ITEM_SELL": "1",
            "SH_CORE_CHOICE": "model",
            "SH_TOK": "1" if keep_tokens else "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    if use_scorer:
        scorer = data_root / "placement-scorer-v0.1.0.bin"
        if scorer.is_file():
            env["ECON_GEN_SCORER"] = str(scorer)
            env["ECON_GEN_SCORER_K"] = "16"
    else:
        env.pop("ECON_GEN_SCORER", None)
    return env


def run_sh_env_rollout(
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
    econ_band: str = "non_bonus",
) -> float:
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_sh_env_vars(data_root, use_scorer=use_scorer, keep_tokens=True, econ_band=econ_band)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(sh_env), str(out_dir), "policy", str(games), str(seed0), str(net_path), "1" if greedy else "0", str(jobs)],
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


class RolloutGPU:
    """加载单轮 sh_env 输出到 GPU，同时完成血狼遥测与终局奖励计算。"""

    def __init__(self, rdir: Path, device: torch.device, preset: str) -> None:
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

        # 提取全量遥测并按每局计算血狼终局奖励
        self.tels: list[dict[str, Any]] = []
        self.game_rewards_list: list[float] = []
        for g in self.games:
            tel = extract_game_telemetry(g, ti=ti_np, tf=tf_np, toff=toff_np)
            self.tels.append(tel)
            self.game_rewards_list.append(compute_bloodwolf_reward(tel, preset=preset))
        self.summary = summarize_telemetry(self.tels, preset=preset)

        # GAE (gamma=1.0, lam=0.95)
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


def compute_ref_logp(ref: torch.nn.Module, roll: RolloutGPU, use_bf16: bool) -> torch.Tensor:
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


def format_panel(s: dict[str, Any]) -> str:
    return (
        f"R={s['bw_R']:.2f} fa={s['faWin']*100:.1f}% hid={s['hid']*100:.1f}% hc={s['hcClear']*100:.1f}% "
        f"dead={s['dead']*100:.1f}% hidSum={s['avg_hidSum']:.0f}(m{s['max_hidSum']:.0f}) | "
        f"Lv={s['avg_lv']:.2f} Lv6={s['lv6_rate']*100:.1f}%(R{s['avg_lv6_round']:.1f}) "
        f"PeakG={s['avg_peak_gold']:.1f}(m{s['max_peak_gold']:.0f}) Ref={s['avg_refreshes']:.1f} | "
        f"Inv={s['inv_rate']*100:.1f}%(m{s['inv_max_layers']:.0f}) "
        f"Fs={s['fs_rate']*100:.1f}%(m{s['fs_max_layers']:.0f}) "
        f"Mir={s['mir_rate']*100:.1f}%(m{s['mir_max_layers']:.0f}) "
        f"Tr2={s['trinity2_rate']*100:.1f}% Cl10={s['clutch10_rate']*100:.1f}% Cl5={s['clutch5_rate']*100:.1f}%"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaArk 血狼破军极致赌狗版 RTX 5090 PPO 训练器")
    ap.add_argument("--init-pt", type=Path, required=True)
    ap.add_argument("--ref-pt", type=Path, required=True)
    ap.add_argument("--sh-env", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--preset", default="gambler_multiband_v1", choices=sorted(BLOODWOLF_PRESETS.keys()))
    ap.add_argument("--econ-band", default="non_bonus", help="策略池（默认 non_bonus = 14 个非复奏纯被动策略）")
    ap.add_argument("--iters", type=int, default=45)
    ap.add_argument("--games", type=int, default=448)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--eval-games", "--val-games", dest="eval_games", type=int, default=224)
    ap.add_argument("--eval-every", "--val-every", dest="eval_every", type=int, default=9)
    ap.add_argument("--eval-seed0", "--val-seed0", dest="eval_seed0", type=int, default=9805000)
    ap.add_argument("--seed0", type=int, default=9820000)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--epochs", "--ppo-epochs", dest="epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--clip", type=float, default=0.18)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-start", type=float, default=0.0028)
    ap.add_argument("--ent-end", type=float, default=0.0008)
    ap.add_argument("--klc", "--kl-coef", dest="klc", type=float, default=0.006)
    ap.add_argument("--upgrade-kl-mult", "--kl-level-scale", dest="upgrade_kl_mult", type=float, default=0.15)
    ap.add_argument("--econ-band-kl-mult", type=float, default=0.45, help="坎诺特/老鲤经济步 KL 松绑系数")
    ap.add_argument("--vwarm", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if "band_bonus" in [x.strip() for x in args.econ_band.split(",")]:
        raise ValueError("禁止将 band_bonus(复奏) 加入无复奏多策略训练池！")

    if args.smoke:
        args.iters = 2
        args.games = 56
        args.jobs = 12
        args.eval_games = 28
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

    def _log(rec: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[AlphaArk-Bloodwolf-MB] dev={device} bf16={use_bf16} band={args.econ_band} preset={args.preset} "
        f"iters={args.iters} games={args.games} jobs={args.jobs} lr={args.lr} klc={args.klc} "
        f"up_kl={args.upgrade_kl_mult} econ_kl={args.econ_band_kl_mult}",
        flush=True,
    )

    def _format_band_brief(by_band: dict[str, Any]) -> str:
        focus = ("band_cannot", "band_lmlee", "band_smith", "band_damaztic", "band_sarkazb", "band_ioleta")
        parts = []
        for bid in focus:
            if bid in by_band:
                x = by_band[bid]
                short = BAND_CN.get(bid, bid).split("(")[0]
                parts.append(f"{short}:{x['faWin']*100:.0f}%/{x['hcClear']*100:.0f}%(L6={x['lv6_rate']*100:.0f}%,G={x['avg_peak_gold']:.0f})")
        return " | ".join(parts)

    t_all = time.perf_counter()
    # 初始贪心基线评测
    export_rust_net(net, cur_net_path)
    ev0_dir = args.out_dir / "eval_init"
    dt_ev0 = run_sh_env_rollout(
        args.sh_env, args.data_root, ev0_dir, cur_net_path,
        games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs, econ_band=args.econ_band,
    )
    from bloodwolf_reward import load_run_telemetry
    _, init_sum = load_run_telemetry(ev0_dir, preset=args.preset)
    shutil.rmtree(ev0_dir, ignore_errors=True)
    print(f"[INIT EVAL {args.eval_games}g {dt_ev0:.1f}s] {format_panel(init_sum)}", flush=True)
    print(f"      Bands: {_format_band_brief(init_sum.get('by_band', {}))}", flush=True)
    _log({"event": "init_eval", "iter": -1, **init_sum})

    rng = np.random.default_rng(20261217)
    best_bw_r = -1e9

    for it in range(args.iters):
        t0 = time.perf_counter()
        frac = it / max(1, args.iters - 1)
        ent_now = args.ent_start + (args.ent_end - args.ent_start) * frac
        lr_now = args.lr * (0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = float(lr_now)

        export_rust_net(net, cur_net_path)
        rdir = args.out_dir / "roll"
        dt_roll = run_sh_env_rollout(
            args.sh_env, args.data_root, rdir, cur_net_path,
            games=args.games, seed0=args.seed0 + it * 10000, greedy=False, jobs=args.jobs, econ_band=args.econ_band,
        )

        roll = RolloutGPU(rdir, device, preset=args.preset)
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
                ent = -(torch.exp(la) * cm * la.masked_fill(~cm, 0.0)).sum(1).mean()

                # 动作感知 + 策略感知 KL：
                # 1) 含升本动作 (T_LEVEL=4) 的步松绑至 upgrade_kl_mult (0.15x)；
                # 2) 坎诺特(1)/老鲤(2) 经济步 (phase==1) 额外放宽至 econ_band_kl_mult (0.45x)，解放留钱吃息与 R3 核爆；
                # 3) 其余纯微操步保持 1.0x 原版参考锚定。
                has_level = ((b["ct"] == T_LEVEL) & cm).any(dim=1)
                g_band = b["ti"][:, 0, 12]
                g_phase = b["ti"][:, 0, 4]
                is_econ_band = ((g_band == BAND_CODE_CANNOT) | (g_band == BAND_CODE_LMLEE)) & (g_phase == 1)
                kl_step = (torch.exp(rla) * (rla - la)).masked_fill(~cm, 0.0).sum(1)
                kl_w = torch.ones_like(kl_step)
                kl_w = torch.where(is_econ_band, torch.full_like(kl_step, float(args.econ_band_kl_mult)), kl_w)
                kl_w = torch.where(has_level, torch.full_like(kl_step, float(args.upgrade_kl_mult)), kl_w)
                klbc = (kl_step * kl_w).mean()

                loss = (1.0 * klbc if is_warm else (pl - ent_now * ent + args.klc * klbc)) + args.vf_coef * vl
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
            f"trR={tr['bw_R']:.1f} fa={tr['faWin']*100:.1f}% hc={tr['hcClear']*100:.1f}% "
            f"Lv6={tr['lv6_rate']*100:.1f}% Inv={tr['inv_rate']*100:.1f}% PeakG={tr['avg_peak_gold']:.1f} | "
            f"vl={st[1]:.3f} ent={st[2]:.3f} kl={st[3]:.4f} klBC={st[4]:.3f}"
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
            dt_ev = run_sh_env_rollout(
                args.sh_env, args.data_root, ev_dir, cur_net_path,
                games=args.eval_games, seed0=args.eval_seed0, greedy=True, jobs=args.jobs, econ_band=args.econ_band,
            )
            _, ev_sum = load_run_telemetry(ev_dir, preset=args.preset)
            shutil.rmtree(ev_dir, ignore_errors=True)
            print(f"  >>> [EVAL@{it:02d} {args.eval_games}g {dt_ev:.1f}s] {format_panel(ev_sum)}", flush=True)
            print(f"      Bands: {_format_band_brief(ev_sum.get('by_band', {}))}", flush=True)
            print(f"      Factions={ev_sum['top_factions'][:6]}", flush=True)
            _log({"event": "eval", "iter": it, **ev_sum})

            snap_pt = args.out_dir / f"net_{it:03d}.pt"
            torch.save({"net": net.state_dict(), "iter": it, "preset": args.preset, "eval": ev_sum}, snap_pt)
            if ev_sum["bw_R"] > best_bw_r and ev_sum["faWin"] >= 0.30:
                best_bw_r = ev_sum["bw_R"]
                torch.save({"net": net.state_dict(), "iter": it, "preset": args.preset, "eval": ev_sum}, args.out_dir / "best.pt")
                export_rust_net(net, args.out_dir / "best")
                print(f"      ★ 新血狼最优 best.pt (bw_R={best_bw_r:.2f}, fa={ev_sum['faWin']*100:.1f}%, Lv6={ev_sum['lv6_rate']*100:.1f}%)", flush=True)

        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "iter": it, "preset": args.preset}, args.out_dir / "state.pt")

    if not (args.out_dir / "best").is_file():
        export_rust_net(net, args.out_dir / "best")
        torch.save({"net": net.state_dict(), "iter": args.iters - 1, "preset": args.preset}, args.out_dir / "best.pt")
    print(f"✅ 训练完成！总耗时 {(time.perf_counter() - t_all)/60:.1f} 分钟 | 导出: {args.out_dir / 'best'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
