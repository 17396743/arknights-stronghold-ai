"""
===============================================================================
军哥（血狼破军）AI 专用 RTX 5090 多核 BF16 PPO 训练器（train_junge_ppo.py）
===============================================================================
特点：
  - 零修改 stronghold_rl_ai 核心，直接复用其 StrongholdActorCritic / load_model /
    save_checkpoint / Round-GAE / Phase-Balance / Segmented Anchor-KL / HL-Gauss；
  - 支持从最新校准 3.13M 底座 solo20_tiny3_tile.pt 无损热启动；
  - Turn 0 选策与 R1-R2 零 KL 约束（--anchor-early-mult 0.0）彻底解放军哥策略偏好；
  - 前 N 轮价值头预热（--vf-warmup-updates 4）防止回报尺度切换震荡策略；
  - 定时 128 局固定开发集双维评测（R14/R15 胜率 + 军哥灵魂指标），自动存 best.pt /
    best_clear.pt / upd_XXXX.pt 并在结束时导出标准 2119/56 opset 17 ONNX。
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# 优先导入同沙盒内校准版 stronghold_rl_ai
_HERE = Path(__file__).resolve().parent
_SANDBOX_RL_DIR: Path | None = None
for _cand in (_HERE.parent / "stronghold_rl_ai", _HERE.parent.parent / "stronghold_rl_ai"):
    if (_cand / "env.py").is_file():
        _SANDBOX_RL_DIR = _cand.resolve()
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import checkpoint_config as _ckpt_cfg_mod  # noqa: E402
import env as _env_mod  # noqa: E402
import model as _model_mod  # noqa: E402
from checkpoint_config import load_model  # noqa: E402
from env import (  # noqa: E402
    ACT_PICK_STRAT_START,
    ACT_PLACE_START,
    ACT_UPGRADE,
    NUM_STRAT_CANDIDATES,
    TOTAL_ROUNDS,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
)
from junge_env import JUNGE_GREED_STRATS, JungeStrongholdEnv  # noqa: E402
from train import (  # noqa: E402
    _torch_normalized_entropy,
    save_checkpoint,
)
from v8_algo import compute_phase_loss_weights, compute_round_level_gae  # noqa: E402

if _SANDBOX_RL_DIR is not None:
    assert (
        Path(_env_mod.__file__).resolve().parent
        == Path(_model_mod.__file__).resolve().parent
        == Path(_ckpt_cfg_mod.__file__).resolve().parent
        == _SANDBOX_RL_DIR
    ), (
        f"跨目录混导拦截: env={_env_mod.__file__}, model={_model_mod.__file__}, "
        f"ckpt_cfg={_ckpt_cfg_mod.__file__}, expected={_SANDBOX_RL_DIR}"
    )


def compute_junge_anchor_kl(
    student_logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    mask: torch.Tensor,
    obs: torch.Tensor,
    *,
    base_coef: float,
    early_mult: float = 0.0,
    upgrade_mult: float = 0.08,
    shop_mult: float = 0.35,
    place_mult: float = 1.0,
) -> torch.Tensor:
    """
    动作感知分段锚定 KL：
      - Turn 0 选策与 R1-R2：early_mult=0.0，彻底解放军哥策略与前期经济；
      - 逐格摆位步 (28..55)：place_mult=1.0，100% 保留底座精锐摆位肌肉记忆与 0 封锁格纪律；
      - 可升本商店步 (mask[:, ACT_UPGRADE])：upgrade_mult=0.08，松绑 4 本底座拉扯，放手冲 5/6 本；
      - 其余商店步：shop_mult=0.35，兼顾 6 核战力稳态与投资人/非维多利亚分化。
    """
    neg_large = torch.tensor(-1e9, dtype=torch.float32, device=student_logits.device)
    s_masked = torch.where(mask, student_logits.float(), neg_large)
    a_masked = torch.where(mask, anchor_logits.float(), neg_large)
    log_p_s = F.log_softmax(s_masked, dim=-1)
    log_p_a = F.log_softmax(a_masked, dim=-1)
    p_a = torch.where(mask, log_p_a.exp(), torch.zeros_like(log_p_a))
    diff = torch.where(mask, log_p_a - log_p_s, torch.zeros_like(log_p_a))
    kl_per_step = (p_a * diff).sum(dim=-1).clamp_min(0.0)

    is_early_round = obs[:, 0] <= (2.5 / float(TOTAL_ROUNDS))
    strat_end = min(mask.shape[-1], ACT_PICK_STRAT_START + NUM_STRAT_CANDIDATES)
    is_strat_pick = mask[:, ACT_PICK_STRAT_START:strat_end].any(dim=-1)
    is_place = mask[:, ACT_PLACE_START:].any(dim=-1)
    is_upgrade_avail = (~is_place) & (~is_strat_pick) & mask[:, ACT_UPGRADE]

    seg_w = torch.full_like(kl_per_step, float(shop_mult))
    seg_w = torch.where(is_place, torch.full_like(seg_w, float(place_mult)), seg_w)
    seg_w = torch.where(is_upgrade_avail, torch.full_like(seg_w, float(upgrade_mult)), seg_w)
    seg_w = torch.where(is_early_round | is_strat_pick, torch.full_like(seg_w, float(early_mult)), seg_w)
    return float(base_coef) * (kl_per_step * seg_w).mean()


def _make_junge_env(
    data_dir: Path,
    seed: int,
    junge_preset: str,
    junge_overrides: dict[str, float] | None,
    shaping_enabled: bool,
    pure_outcome_base: bool = False,
) -> JungeStrongholdEnv:
    use_pure_base = (not shaping_enabled) or bool(pure_outcome_base)
    return JungeStrongholdEnv(
        data_dir=data_dir,
        seed=seed,
        difficulty_mode="mode_single_20",
        enable_v8_obs=True,
        enable_tile_placement=True,
        r14_primary_clear=True,
        smooth_boss_reward=not use_pure_base,
        pure_outcome_reward=use_pure_base,
        stage2_focus_weight=0.0,
        upgrade_elite_gate=False,
        boss_hp_scale=1.0,
        junge_preset=junge_preset,
        junge_cfg=junge_overrides,
        shaping_enabled=shaping_enabled,
    )


def _worker_loop(
    conn: Any,
    count: int,
    data_dir_str: str,
    seed_base: int,
    junge_preset: str,
    junge_overrides: dict[str, float] | None,
    pure_outcome_base: bool = False,
) -> None:
    envs = [
        _make_junge_env(Path(data_dir_str), seed_base + i, junge_preset, junge_overrides, True, pure_outcome_base)
        for i in range(count)
    ]
    next_seed = seed_base + count
    ep_rets = np.zeros(count, dtype=np.float32)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs = np.zeros((count, V8_OBS_DIM), dtype=np.float32)
                mask = np.zeros((count, V8_NUM_ACTIONS), dtype=np.bool_)
                for i, e in enumerate(envs):
                    o, info = e.reset(seed=seed_base + i)
                    obs[i] = o
                    mask[i] = info["action_mask"]
                ep_rets.fill(0.0)
                conn.send((obs, mask))
            elif cmd == "step":
                obs = np.zeros((count, V8_OBS_DIM), dtype=np.float32)
                mask = np.zeros((count, V8_NUM_ACTIONS), dtype=np.bool_)
                rews = np.zeros(count, dtype=np.float32)
                dones = np.zeros(count, dtype=np.bool_)
                rends = np.zeros(count, dtype=np.bool_)
                fin: list[dict[str, Any]] = []
                for i, e in enumerate(envs):
                    o, r, d, _, info = e.step(int(payload[i]))
                    rews[i] = r
                    dones[i] = d
                    rends[i] = bool(info.get("round_ended", False))
                    ep_rets[i] += float(r)
                    if d:
                        info["episode_return"] = float(ep_rets[i])
                        fin.append(info)
                        ep_rets[i] = 0.0
                        o_n, info_n = e.reset(seed=next_seed)
                        next_seed += 1
                        obs[i] = o_n
                        mask[i] = info_n["action_mask"]
                    else:
                        obs[i] = o
                        mask[i] = info["action_mask"]
                conn.send((obs, mask, rews, dones, rends, fin))
            elif cmd == "close":
                break
    finally:
        conn.close()


class JungeSubprocVecEnv:
    """Windows spawn 安全的多进程并行军哥仿真环境。"""

    def __init__(
        self,
        num_envs: int,
        num_workers: int,
        data_dir: Path,
        seed_base: int,
        junge_preset: str,
        junge_overrides: dict[str, float] | None,
        pure_outcome_base: bool = False,
    ) -> None:
        self.num_envs = int(num_envs)
        n_w = max(1, min(int(num_workers), self.num_envs))
        ctx = mp.get_context("spawn")
        base_cnt = self.num_envs // n_w
        rem = self.num_envs % n_w
        self._slices: list[tuple[int, int]] = []
        self._conns: list[Any] = []
        self._procs: list[Any] = []
        cur = 0
        for w in range(n_w):
            cnt = base_cnt + (1 if w < rem else 0)
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(c_conn, cnt, str(data_dir), seed_base + cur * 10007, junge_preset, junge_overrides, pure_outcome_base),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self._slices.append((cur, cur + cnt))
            self._conns.append(p_conn)
            self._procs.append(proc)
            cur += cnt

    def reset_all(self) -> tuple[np.ndarray, np.ndarray]:
        for c in self._conns:
            c.send(("reset", None))
        obs = np.zeros((self.num_envs, V8_OBS_DIM), dtype=np.float32)
        mask = np.zeros((self.num_envs, V8_NUM_ACTIONS), dtype=np.bool_)
        for (a, b), c in zip(self._slices, self._conns):
            o, m = c.recv()
            obs[a:b] = o
            mask[a:b] = m
        return obs, mask

    def step_all(self, actions: np.ndarray):
        for (a, b), c in zip(self._slices, self._conns):
            c.send(("step", actions[a:b]))
        obs = np.zeros((self.num_envs, V8_OBS_DIM), dtype=np.float32)
        mask = np.zeros((self.num_envs, V8_NUM_ACTIONS), dtype=np.bool_)
        rews = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.bool_)
        rends = np.zeros(self.num_envs, dtype=np.bool_)
        fin: list[dict[str, Any]] = []
        for (a, b), c in zip(self._slices, self._conns):
            o, m, r, d, re, f = c.recv()
            obs[a:b] = o
            mask[a:b] = m
            rews[a:b] = r
            dones[a:b] = d
            rends[a:b] = re
            fin.extend(f)
        return obs, mask, rews, dones, rends, fin

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()


@torch.no_grad()
def evaluate_junge(
    model: nn.Module,
    device: torch.device,
    data_dir: Path,
    *,
    num_episodes: int,
    seed_base: int,
    batch_envs: int = 32,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """在纯真实胜负口径（不加塑形）下批量贪心评测，同时统计完整军哥风格遥测。"""
    was_train = model.training
    model.eval()
    try:
        bn = max(1, min(batch_envs, num_episodes))
        envs = [_make_junge_env(data_dir, seed_base + i, "v1", None, False) for i in range(bn)]
        cur_obs = np.zeros((bn, V8_OBS_DIM), dtype=np.float32)
        cur_mask = np.zeros((bn, V8_NUM_ACTIONS), dtype=np.bool_)
        active = np.ones(bn, dtype=np.bool_)
        next_ep = 0
        for i in range(bn):
            o, info = envs[i].reset(seed=seed_base + next_ep)
            next_ep += 1
            cur_obs[i] = o
            cur_mask[i] = info["action_mask"]

        rows: list[dict[str, Any]] = []
        amp_ok = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        while bool(active.any()):
            ids = np.flatnonzero(active)
            x = torch.from_numpy(cur_obs[ids]).to(device)
            m = torch.from_numpy(cur_mask[ids]).to(device)
            if amp_ok:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, m)
            else:
                logits, _ = model(x, m)
            acts = torch.argmax(logits, dim=-1).cpu().numpy()
            for lk, si in enumerate(ids):
                o, _, done, _, info = envs[int(si)].step(int(acts[lk]))
                if done:
                    rows.append({
                        "r14": bool(info.get("cleared", False)),
                        "r15": bool(info.get("r15_boss_cleared", False)),
                        "r14_dmg": float(info.get("r14_boss_dmg_ratio", 0.0) or 0.0),
                        "round": int(info.get("round", 0)),
                        "level": int(info.get("level", 1)),
                        "strategy": str(info.get("strategy", "")),
                        "lv5": bool(info.get("junge_lv5", False)),
                        "lv6": bool(info.get("junge_lv6", False)),
                        "peak_gold": int(info.get("junge_peak_gold", 0)),
                        "spent": int(info.get("junge_total_spent", 0)),
                        "sells": int(info.get("junge_sells", 0)),
                        "inv": bool(info.get("junge_inv_active", False)),
                        "fs": bool(info.get("junge_fs_active", False)),
                        "mir": bool(info.get("junge_mir_active", False)),
                        "max_fs": int(info.get("junge_max_fs", 0)),
                        "max_mir": int(info.get("junge_max_mir", 0)),
                        "max_inv": int(info.get("junge_max_inv", 0)),
                        "top_core": str(info.get("junge_top_core", "")),
                        "core_layers": int(info.get("junge_core_layers", 0)),
                    })
                    if next_ep < num_episodes:
                        o_n, info_n = envs[int(si)].reset(seed=seed_base + next_ep)
                        next_ep += 1
                        cur_obs[si] = o_n
                        cur_mask[si] = info_n["action_mask"]
                    else:
                        active[si] = False
                else:
                    cur_obs[si] = o
                    cur_mask[si] = info["action_mask"]

        n = len(rows)
        strats = Counter(r["strategy"] for r in rows)
        facs = Counter(r["top_core"] for r in rows)
        r14_rate = sum(r["r14"] for r in rows) / n
        r15_rate = sum(r["r15"] for r in rows) / n
        greed3_rate = sum(r["strategy"] in JUNGE_GREED_STRATS for r in rows) / n
        turtle_rate = strats.get("band_sarkazb", 0) / n
        lv5_rate = sum(r["lv5"] for r in rows) / n
        lv6_rate = sum(r["lv6"] for r in rows) / n
        avg_lv = float(np.mean([r["level"] for r in rows]))
        avg_peak = float(np.mean([r["peak_gold"] for r in rows]))
        max_peak = max(r["peak_gold"] for r in rows)
        avg_spent = float(np.mean([r["spent"] for r in rows]))
        avg_layers = float(np.mean([r["core_layers"] for r in rows]))
        inv_rate = sum(r["inv"] for r in rows) / n
        fs_rate = sum(r["fs"] for r in rows) / n
        mir_rate = sum(r["mir"] for r in rows) / n
        non_vic_rate = sum(r["top_core"] != "维多利亚" for r in rows) / n

        # 军哥综合选模分：真胜率绝对兜底 + 军哥五大灵魂加权
        style_score = (
            greed3_rate * 26.0
            - turtle_rate * 40.0
            + lv6_rate * 24.0
            + min(1.0, max(0.0, (avg_peak - 12.0) / 8.0)) * 10.0
            + (inv_rate * 12.0 + fs_rate * 8.0 + mir_rate * 4.0)
            + non_vic_rate * 6.0
        )
        # 强制胜率门槛：低于 48% R14 扣大惩罚防选出自杀模型
        win_penalty = 0.0 if r14_rate >= 0.48 else (0.48 - r14_rate) * 320.0
        composite = r14_rate * 150.0 + r15_rate * 75.0 + style_score - win_penalty

        return {
            "n": n,
            "r14_rate": round(r14_rate, 4),
            "r15_rate": round(r15_rate, 4),
            "avg_lv": round(avg_lv, 3),
            "lv5_rate": round(lv5_rate, 4),
            "lv6_rate": round(lv6_rate, 4),
            "greed3_rate": round(greed3_rate, 4),
            "turtle_rate": round(turtle_rate, 4),
            "avg_peak_gold": round(avg_peak, 2),
            "max_peak_gold": int(max_peak),
            "avg_spent": round(avg_spent, 1),
            "avg_core_layers": round(avg_layers, 1),
            "inv_rate": round(inv_rate, 4),
            "fs_rate": round(fs_rate, 4),
            "mir_rate": round(mir_rate, 4),
            "max_fs": max(r["max_fs"] for r in rows),
            "max_mir": max(r["max_mir"] for r in rows),
            "max_inv": max(r["max_inv"] for r in rows),
            "top_strats": strats.most_common(6),
            "top_factions": facs.most_common(6),
            "style_score": round(style_score, 2),
            "composite": round(composite, 2),
        }
    finally:
        if was_train:
            model.train()


def main() -> int:
    ap = argparse.ArgumentParser(description="军哥 AI 专用 RTX 5090 BF16 PPO 训练器")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, required=True)
    ap.add_argument("--anchor-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--preset", default="v1", choices=["v1", "v2_sharp", "v2_wild", "v3_bloodwolf", "v3_polish", "v4_outcome_polish"])
    ap.add_argument("--pure-outcome-base", action="store_true", help="底层环境使用 pure_outcome_reward=True (对齐底座原配方)")
    ap.add_argument("--junge-overrides", type=str, default="", help="JSON 格式覆盖军哥奖励权重")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--env-workers", type=int, default=8)
    ap.add_argument("--steps-per-env", type=int, default=256)
    ap.add_argument("--ppo-updates", type=int, default=80)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--minibatch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--clip-coef", type=float, default=0.14)
    ap.add_argument("--target-kl", type=float, default=0.015)
    ap.add_argument("--ent-coef-start", type=float, default=0.004)
    ap.add_argument("--ent-coef-end", type=float, default=0.0012)
    ap.add_argument("--strat-ent-mult", type=float, default=5.0)
    ap.add_argument("--upgrade-ent-mult", type=float, default=2.0)
    ap.add_argument("--anchor-kl-coef", type=float, default=0.045)
    ap.add_argument("--anchor-kl-end", type=float, default=0.015)
    ap.add_argument("--anchor-early-mult", type=float, default=0.0)
    ap.add_argument("--anchor-upgrade-mult", type=float, default=0.08)
    ap.add_argument("--anchor-shop-mult", type=float, default=0.35)
    ap.add_argument("--vf-warmup-updates", type=int, default=4)
    ap.add_argument("--vf-coef", type=float, default=0.6)
    ap.add_argument("--strat-loss-weight", type=float, default=6.0)
    ap.add_argument("--place-loss-weight", type=float, default=0.65)
    ap.add_argument("--gamma-round", type=float, default=0.96)
    ap.add_argument("--lam-round", type=float, default=0.95)
    ap.add_argument("--eval-interval", type=int, default=16)
    ap.add_argument("--eval-episodes", type=int, default=128)
    ap.add_argument("--eval-seed-base", type=int, default=850000000)
    ap.add_argument("--snapshot-interval", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.num_envs = 16
        args.env_workers = 4
        args.steps_per_env = 64
        args.ppo_updates = 2
        args.vf_warmup_updates = 1
        args.eval_interval = 2
        args.eval_episodes = 16
        args.snapshot_interval = 2

    overrides = json.loads(args.junge_overrides) if args.junge_overrides.strip() else None

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())

    out_dir = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = log_dir / "metrics.jsonl"

    init_payload = torch.load(args.init_from, map_location="cpu", weights_only=False)
    model = load_model(init_payload, device)
    model.train()

    anchor_payload = torch.load(args.anchor_ckpt, map_location="cpu", weights_only=False)
    anchor_model = load_model(anchor_payload, device)
    anchor_model.eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    def _log(rec: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[JungePPO] device={device} bf16={use_bf16} preset={args.preset} updates={args.ppo_updates} envs={args.num_envs}x{args.steps_per_env}", flush=True)

    # 初始基线评测
    t_start = time.perf_counter()
    init_ev = evaluate_junge(
        model, device, args.data_dir,
        num_episodes=args.eval_episodes, seed_base=args.eval_seed_base,
        batch_envs=min(64, args.eval_episodes), use_bf16=use_bf16,
    )
    print(
        f"[INIT EVAL] R14={init_ev['r14_rate']*100:.1f}% R15={init_ev['r15_rate']*100:.1f}% "
        f"Lv={init_ev['avg_lv']:.2f} Lv6={init_ev['lv6_rate']*100:.1f}% "
        f"Greed3={init_ev['greed3_rate']*100:.1f}% Turtle={init_ev['turtle_rate']*100:.1f}% "
        f"PeakG={init_ev['avg_peak_gold']:.1f}(max {init_ev['max_peak_gold']}) "
        f"Inv/Fs/Mir={init_ev['inv_rate']*100:.0f}/{init_ev['fs_rate']*100:.0f}/{init_ev['mir_rate']*100:.0f}% "
        f"Comp={init_ev['composite']:.1f}",
        flush=True,
    )
    _log({"event": "init_eval", "update": 0, **init_ev})

    vec = JungeSubprocVecEnv(
        num_envs=args.num_envs,
        num_workers=args.env_workers,
        data_dir=args.data_dir,
        seed_base=args.seed * 1000 + 100000,
        junge_preset=args.preset,
        junge_overrides=overrides,
        pure_outcome_base=bool(args.pure_outcome_base),
    )

    best_comp = -1e9
    best_clear = -1.0
    total_env_steps = 0

    try:
        obs_np, mask_np = vec.reset_all()
        T = args.steps_per_env
        N = args.num_envs

        buf_obs = np.zeros((T, N, V8_OBS_DIM), dtype=np.float32)
        buf_mask = np.zeros((T, N, V8_NUM_ACTIONS), dtype=np.bool_)
        buf_act = np.zeros((T, N), dtype=np.int64)
        buf_logp = np.zeros((T, N), dtype=np.float32)
        buf_val = np.zeros((T, N), dtype=np.float32)
        buf_rew = np.zeros((T, N), dtype=np.float32)
        buf_done = np.zeros((T, N), dtype=np.bool_)
        buf_rend = np.zeros((T, N), dtype=np.bool_)

        for upd in range(1, args.ppo_updates + 1):
            t_u = time.perf_counter()
            frac = (upd - 1) / max(1, args.ppo_updates - 1)
            lr_now = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            ent_now = args.ent_coef_start + (args.ent_coef_end - args.ent_coef_start) * frac
            kl_now = args.anchor_kl_coef + (args.anchor_kl_end - args.anchor_kl_coef) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            model.eval()
            fin_eps: list[dict[str, Any]] = []
            with torch.no_grad():
                for t in range(T):
                    buf_obs[t] = obs_np
                    buf_mask[t] = mask_np
                    x_t = torch.from_numpy(obs_np).to(device)
                    m_t = torch.from_numpy(mask_np).to(device)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            act_t, logp_t, val_t = model.act(x_t, m_t, deterministic=False)
                    else:
                        act_t, logp_t, val_t = model.act(x_t, m_t, deterministic=False)
                    act_np = act_t.cpu().numpy()
                    buf_act[t] = act_np
                    buf_logp[t] = logp_t.float().cpu().numpy()
                    buf_val[t] = val_t.float().cpu().numpy()

                    obs_np, mask_np, r_np, d_np, re_np, fin = vec.step_all(act_np)
                    buf_rew[t] = r_np
                    buf_done[t] = d_np
                    buf_rend[t] = re_np
                    if fin:
                        fin_eps.extend(fin)

                x_last = torch.from_numpy(obs_np).to(device)
                m_last = torch.from_numpy(mask_np).to(device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, next_val_t = model(x_last, m_last)
                else:
                    _, next_val_t = model(x_last, m_last)
                next_val_np = next_val_t.float().cpu().numpy()

            total_env_steps += T * N
            adv_np, ret_np = compute_round_level_gae(
                buf_rew, buf_val, buf_done, buf_rend, next_val_np,
                gamma_round=args.gamma_round, lam_round=args.lam_round,
            )

            # 展平批量
            B = T * N
            b_obs = buf_obs.reshape(B, V8_OBS_DIM)
            b_mask = buf_mask.reshape(B, V8_NUM_ACTIONS)
            b_act = buf_act.reshape(B)
            b_logp = buf_logp.reshape(B)
            b_adv = adv_np.reshape(B)
            b_ret = ret_np.reshape(B)
            b_pw = compute_phase_loss_weights(
                b_mask,
                strat_weight=args.strat_loss_weight,
                shop_weight=1.0,
                place_weight=args.place_loss_weight,
            ).astype(np.float32)

            b_adv_norm = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            t_obs = torch.from_numpy(b_obs).to(device)
            t_mask = torch.from_numpy(b_mask).to(device)
            t_act = torch.from_numpy(b_act).to(device)
            t_old_logp = torch.from_numpy(b_logp).to(device)
            t_adv = torch.from_numpy(b_adv_norm).to(device)
            t_ret = torch.from_numpy(b_ret).to(device)
            t_pw = torch.from_numpy(b_pw).to(device)

            is_vf_warmup = upd <= args.vf_warmup_updates
            model.train()
            inds = np.arange(B)
            pg_losses, v_losses, ent_vals, kl_vals, akl_vals = [], [], [], [], []
            early_stop = False

            for ep in range(args.ppo_epochs):
                np.random.shuffle(inds)
                for start in range(0, B, args.minibatch_size):
                    mb = inds[start : start + args.minibatch_size]
                    mb_obs = t_obs[mb]
                    mb_mask = t_mask[mb]
                    mb_act = t_act[mb]
                    mb_old_lp = t_old_logp[mb]
                    mb_adv = t_adv[mb]
                    mb_ret = t_ret[mb]
                    mb_pw = t_pw[mb]

                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            new_lp, _raw_ent, new_val, v_logits, _, new_logits = model.evaluate_actions_full(
                                mb_obs, mb_mask, mb_act
                            )
                    else:
                        new_lp, _raw_ent, new_val, v_logits, _, new_logits = model.evaluate_actions_full(
                            mb_obs, mb_mask, mb_act
                        )

                    if v_logits is not None and getattr(model, "use_hl_gauss_value", False):
                        v_loss = model.hl_gauss_value_loss(v_logits, mb_ret, weights=mb_pw)
                    else:
                        v_loss = ((new_val.float() - mb_ret.float()) ** 2 * mb_pw).sum() / mb_pw.sum().clamp_min(1e-6)

                    if is_vf_warmup:
                        loss = args.vf_coef * v_loss
                        pg_l_v = 0.0
                        ent_v = 0.0
                        approx_kl_v = 0.0
                        akl_v = 0.0
                    else:
                        log_ratio = new_lp.float() - mb_old_lp.float()
                        ratio = log_ratio.exp()
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        approx_kl_v = float(approx_kl.item())
                        if args.target_kl > 0.0 and approx_kl_v > args.target_kl * 1.5:
                            early_stop = True
                            break

                        pg1 = -mb_adv * ratio
                        pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                        pg_loss = (torch.maximum(pg1, pg2) * mb_pw).sum() / mb_pw.sum().clamp_min(1e-6)

                        norm_ent = _torch_normalized_entropy(new_logits, mb_mask)
                        is_st = mb_mask[:, ACT_PICK_STRAT_START : ACT_PICK_STRAT_START + NUM_STRAT_CANDIDATES].any(dim=-1)
                        is_pl = mb_mask[:, ACT_PLACE_START:].any(dim=-1)
                        is_up = (~is_pl) & (~is_st) & mb_mask[:, ACT_UPGRADE]
                        ent_w = mb_pw * torch.where(
                            is_st,
                            torch.full_like(mb_pw, float(args.strat_ent_mult)),
                            torch.where(is_up, torch.full_like(mb_pw, float(args.upgrade_ent_mult)), torch.ones_like(mb_pw)),
                        )
                        ent_loss = (norm_ent * ent_w).sum() / mb_pw.sum().clamp_min(1e-6)

                        akl = torch.tensor(0.0, device=device)
                        if kl_now > 0.0:
                            with torch.no_grad():
                                if use_bf16:
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                        anch_logits, _ = anchor_model(mb_obs, mb_mask)
                                else:
                                    anch_logits, _ = anchor_model(mb_obs, mb_mask)
                            akl = compute_junge_anchor_kl(
                                new_logits, anch_logits, mb_mask, mb_obs,
                                base_coef=kl_now,
                                early_mult=args.anchor_early_mult,
                                upgrade_mult=args.anchor_upgrade_mult,
                                shop_mult=args.anchor_shop_mult,
                                place_mult=1.0,
                            )

                        loss = pg_loss + args.vf_coef * v_loss - ent_now * ent_loss + akl
                        pg_l_v = float(pg_loss.item())
                        ent_v = float(ent_loss.item())
                        akl_v = float(akl.item())

                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss at upd={upd}: {loss.item()}")

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

                    pg_losses.append(pg_l_v)
                    v_losses.append(float(v_loss.item()))
                    ent_vals.append(ent_v)
                    kl_vals.append(approx_kl_v)
                    akl_vals.append(akl_v)
                if early_stop:
                    break

            dt_u = time.perf_counter() - t_u
            tr_r14 = float(np.mean([e["cleared"] for e in fin_eps])) if fin_eps else 0.0
            tr_ret = float(np.mean([e["episode_return"] for e in fin_eps])) if fin_eps else 0.0
            tr_lv6 = float(np.mean([e.get("junge_lv6", False) for e in fin_eps])) if fin_eps else 0.0
            tr_g3 = float(np.mean([e.get("strategy", "") in JUNGE_GREED_STRATS for e in fin_eps])) if fin_eps else 0.0

            if upd == 1 or upd % 4 == 0 or upd == args.ppo_updates:
                print(
                    f"[UPD {upd:03d}/{args.ppo_updates}] {dt_u:.1f}s | eps={len(fin_eps)} "
                    f"trR14={tr_r14*100:.1f}% trRet={tr_ret:.1f} trLv6={tr_lv6*100:.0f}% trG3={tr_g3*100:.0f}% "
                    f"vL={np.mean(v_losses):.3f} kl={np.mean(kl_vals):.4f} akl={np.mean(akl_vals):.4f} ent={np.mean(ent_vals):.3f}"
                    + (" [VF_WARM]" if is_vf_warmup else ""),
                    flush=True,
                )
            _log({
                "event": "ppo_train", "update": upd, "env_steps": total_env_steps,
                "sec": round(dt_u, 2), "tr_r14": round(tr_r14, 4), "tr_ret": round(tr_ret, 2),
                "tr_lv6": round(tr_lv6, 4), "tr_greed3": round(tr_g3, 4),
                "v_loss": round(float(np.mean(v_losses)), 4), "kl": round(float(np.mean(kl_vals)), 5),
            })

            if args.snapshot_interval > 0 and (upd % args.snapshot_interval == 0 or upd == args.ppo_updates):
                save_checkpoint(
                    model, None, ckpt_dir / f"upd_{upd:04d}.pt",
                    meta={"stage": "junge_ppo", "preset": args.preset, "update": upd, "env_steps": total_env_steps},
                )

            if upd % args.eval_interval == 0 or upd == args.ppo_updates:
                ev = evaluate_junge(
                    model, device, args.data_dir,
                    num_episodes=args.eval_episodes, seed_base=args.eval_seed_base,
                    batch_envs=min(64, args.eval_episodes), use_bf16=use_bf16,
                )
                print(
                    f"  >>> [EVAL@{upd:03d}] R14={ev['r14_rate']*100:.1f}% R15={ev['r15_rate']*100:.1f}% "
                    f"Lv={ev['avg_lv']:.2f} Lv6={ev['lv6_rate']*100:.1f}% "
                    f"Greed3={ev['greed3_rate']*100:.1f}% Turtle={ev['turtle_rate']*100:.1f}% "
                    f"PeakG={ev['avg_peak_gold']:.1f}(max {ev['max_peak_gold']}) "
                    f"Inv/Fs/Mir={ev['inv_rate']*100:.0f}/{ev['fs_rate']*100:.0f}/{ev['mir_rate']*100:.0f}% "
                    f"Style={ev['style_score']:.1f} Comp={ev['composite']:.1f}",
                    flush=True,
                )
                print(f"      Strats={ev['top_strats']} | Factions={ev['top_factions']}", flush=True)
                _log({"event": "ppo_eval", "update": upd, "env_steps": total_env_steps, **ev})

                meta_ev = {
                    "stage": "junge_ppo", "preset": args.preset, "update": upd,
                    "env_steps": total_env_steps, "eval": ev,
                }
                save_checkpoint(model, optimizer, ckpt_dir / "latest.pt", meta=meta_ev)
                if ev["composite"] > best_comp:
                    best_comp = ev["composite"]
                    save_checkpoint(model, None, ckpt_dir / "best.pt", meta=meta_ev)
                    print(f"      ★ 新综合最优 best.pt (Comp={best_comp:.2f})", flush=True)
                if ev["r14_rate"] > best_clear and ev["greed3_rate"] >= 0.20:
                    best_clear = ev["r14_rate"]
                    save_checkpoint(model, None, ckpt_dir / "best_clear.pt", meta=meta_ev)

        # 导出 best.onnx
        best_pt = ckpt_dir / "best.pt"
        if not best_pt.exists():
            best_pt = ckpt_dir / "latest.pt"
        best_payload = torch.load(best_pt, map_location="cpu", weights_only=False)
        exp_model = load_model(best_payload, "cpu")
        onnx_path = out_dir / "best.onnx"
        exp_model.export_onnx(onnx_path)
        print(f"✅ 训练完成！耗时 {(time.perf_counter() - t_start)/60:.1f} 分钟 | 导出 ONNX: {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB)", flush=True)
        return 0
    finally:
        vec.close()


if __name__ == "__main__":
    raise SystemExit(main())
