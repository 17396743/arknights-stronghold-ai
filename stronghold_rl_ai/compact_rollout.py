"""Seeded solo-20 evaluation and supervised rollouts for compact V8 students."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from env import StrongholdRLEnv, V8_OBS_DIM, V8_NUM_ACTIONS

ROOT = Path(__file__).resolve().parent
SETTINGS = dict(
    focus_faction=None, allowed_strategies=None, stage2_focus_weight=0.6,
    enable_tile_placement=True, enable_v8_obs=True, upgrade_elite_gate=True,
    stack_boss_reward=False, smooth_boss_reward=True, negative_hp_penalty=False,
    difficulty_mode="mode_single_20", r14_primary_clear=True, boss_hp_scale=1.0,
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_policy(path: Path):
    import torch
    from checkpoint_config import load_model

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if (ckpt["obs_dim"], ckpt["num_actions"]) != (V8_OBS_DIM, V8_NUM_ACTIONS):
        raise ValueError("Expected a V8 checkpoint")
    return load_model(ckpt, "cuda")


def rollout(policy, start, episodes, batch=64, teacher=None, save=None):
    """Run every seed to termination. DAgger labels come from the same observation."""
    import torch

    begin = time.perf_counter()
    n = min(batch, episodes)
    envs = [StrongholdRLEnv(data_dir=ROOT / "data", **SETTINGS) for _ in range(n)]
    obs = np.empty((n, V8_OBS_DIM), np.float32)
    mask = np.empty((n, V8_NUM_ACTIONS), bool)
    seeds = np.arange(start, start + n)
    active = np.ones(n, bool)
    steps = np.zeros(n, int)
    returns = np.zeros(n, np.float64)
    results, samples = [], []
    next_seed = start + n

    def reset(i, seed):
        seeds[i] = seed
        steps[i] = 0
        returns[i] = 0.0
        obs[i], info = envs[i].reset(seed=int(seed))
        mask[i] = info["action_mask"]

    for i in range(n):
        reset(i, start + i)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=save is not None):
        while active.any():
            ids = np.flatnonzero(active)
            x = torch.from_numpy(obs[ids]).cuda()
            m = torch.from_numpy(mask[ids]).cuda()
            logits, value = policy(x, m)
            actions = logits.argmax(1).cpu().numpy()
            if not mask[ids, actions].all():
                raise RuntimeError("Illegal action")
            if save is not None:
                if teacher is not None:
                    logits, value = teacher(x, m)
                samples.append((obs[ids].astype(np.float16), mask[ids],
                                logits.float().masked_fill(~m, 0).cpu().numpy(),
                                value.float().cpu().numpy(), seeds[ids]))
            for i, a in zip(ids, actions):
                steps[i] += 1
                obs[i], reward, done, truncated, info = envs[i].step(int(a))
                returns[i] += reward
                if truncated:
                    raise RuntimeError("Unexpected truncated episode")
                if done:
                    results.append(dict(seed=int(seeds[i]), steps=int(steps[i]), last_round=info["round"],
                                        episode_return=float(returns[i]),
                                        cleared=bool(info["cleared"]), r15=bool(info["r15_boss_cleared"])))
                    if next_seed < start + episodes:
                        reset(i, next_seed)
                        next_seed += 1
                    else:
                        active[i] = False
                else:
                    mask[i] = info["action_mask"]
    if save is not None:
        arrays = dict(zip(("obs", "mask", "logits", "value", "seed"), map(np.concatenate, zip(*samples))))
        tmp = save.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(save)
    assert sorted(r["seed"] for r in results) == list(range(start, start + episodes))
    summary = dict(seed=start, episodes=episodes, clear=sum(r["cleared"] for r in results),
                   avg_reward=sum(r["episode_return"] for r in results) / episodes,
                   r15=sum(r["r15"] for r in results), steps=sum(r["steps"] for r in results),
                   seconds=round(time.perf_counter() - begin, 2))
    print(summary, flush=True)
    return dict(**summary, games=sorted(results, key=lambda r: r["seed"]))


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--groups", type=int, default=1)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--record", action="store_true", help="Store BF16 training rollouts")
    p.add_argument("--teacher", type=Path, help="Label student trajectories with this teacher")
    args = p.parse_args()
    if min(args.groups, args.episodes, args.batch) < 1 or (args.teacher and not args.record):
        p.error("Invalid group size or teacher without --record")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    policy = load_policy(args.model)
    teacher = load_policy(args.teacher) if args.teacher else None
    meta = dict(settings=SETTINGS, device=torch.cuda.get_device_name(), torch=torch.__version__,
                precision="bf16" if args.record else "fp32", batch=args.batch,
                model_sha256=sha(args.model), params=policy.param_count(),
                teacher_sha256=sha(args.teacher or args.model) if args.record else None)
    print(meta, flush=True)
    for k in range(args.groups):
        start = args.start + k * args.episodes
        prefix = args.out / str(start)
        data = rollout(policy, start, args.episodes, args.batch, teacher,
                       prefix.with_suffix(".npz") if args.record else None)
        prefix.with_suffix(".json").write_text(json.dumps(dict(**meta, **data), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
