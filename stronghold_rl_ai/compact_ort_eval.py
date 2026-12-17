"""Replay compact_rollout seeds independently on the CPU with ONNX Runtime."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import time
import zipfile

import numpy as np

from compact_rollout import ROOT, SETTINGS
from env import StrongholdRLEnv, V8_NUM_ACTIONS, V8_OBS_DIM

CHAMPION = "generalist_solo20_v84_champ.onnx"


def model_bytes(path: Path) -> bytes:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as package:
            return package.read(CHAMPION)
    return path.read_bytes()


def session_for(path: Path, digest: str, threads: int):
    import onnxruntime as ort

    data = model_bytes(path)
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError("Model changed during evaluation")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def predict(session, obs, mask):
    if not mask.any(axis=1).all():
        raise ValueError("Empty action mask")
    logits, value = session.run(["logits", "value"], {"obs": obs, "action_mask": mask})
    if logits.shape != mask.shape or value.shape != (len(mask),):
        raise ValueError("Unexpected policy output dimensions")
    if not np.isfinite(logits[mask]).all() or not np.isfinite(value).all():
        raise ValueError("Non-finite model output")
    actions = logits.argmax(axis=1)
    if not mask[np.arange(len(mask)), actions].all():
        raise ValueError("Model selected an illegal action")
    return actions


def new_env():
    return StrongholdRLEnv(data_dir=ROOT / "data", **SETTINGS)


def play_batch(session, seeds):
    envs = [new_env() for _ in seeds]
    obs = np.empty((len(seeds), V8_OBS_DIM), dtype=np.float32)
    mask = np.empty((len(seeds), V8_NUM_ACTIONS), dtype=bool)
    for i, seed in enumerate(seeds):
        obs[i], info = envs[i].reset(seed=seed)
        mask[i] = info["action_mask"]
    active = np.ones(len(seeds), dtype=bool)
    returns = np.zeros(len(seeds), dtype=np.float64)
    games = []
    for step in range(1, 3001):
        ids = np.flatnonzero(active)
        for i, action in zip(ids, predict(session, obs[ids], mask[ids])):
            obs[i], reward, done, truncated, info = envs[i].step(int(action))
            returns[i] += reward
            if truncated:
                raise RuntimeError(f"Truncated seed {seeds[i]}")
            if done:
                games.append(dict(seed=seeds[i], steps=step, last_round=int(info["round"]),
                                  episode_return=float(returns[i]),
                                  cleared=bool(info["cleared"]), r15=bool(info["r15_boss_cleared"])))
                active[i] = False
            else:
                mask[i] = info["action_mask"]
        if not active.any():
            return games
    raise RuntimeError(f"Step limit exceeded for seeds {seeds}")


def play_group(path, digest, threads, batch, seeds):
    session = session_for(path, digest, threads)
    games = []
    for i in range(0, len(seeds), batch):
        games.extend(play_batch(session, seeds[i:i + batch]))
    return games


def latency(session, seed, repeats=100):
    """Measure batch-one session.run, with the rollout worker pool stopped."""
    obs, info = new_env().reset(seed=seed)
    inputs = {"obs": obs[None], "action_mask": info["action_mask"][None]}
    for _ in range(10):
        session.run(["logits", "value"], inputs)
    ms = []
    for _ in range(repeats):
        t = time.perf_counter_ns()
        session.run(["logits", "value"], inputs)
        ms.append((time.perf_counter_ns() - t) / 1e6)
    return dict(batch=1, warmup=10, repeats=repeats, seed=seed, mean=round(float(np.mean(ms)), 3),
                p50=round(float(np.median(ms)), 3), p95=round(float(np.percentile(ms, 95)), 3))


def main():
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="Single-file V8 ONNX or v84_solo20_upgrade_pack.zip")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--threads", type=int, default=1, help="ORT intra-op threads per worker")
    p.add_argument("--batch", type=int, default=10)
    args = p.parse_args()
    if min(args.episodes, args.workers, args.threads, args.batch) < 1:
        p.error("Episodes, workers, threads and batch must all be positive")
    if args.out.resolve() == args.model.resolve():
        p.error("Output must differ from the model path")
    data = model_bytes(args.model)
    digest, size = hashlib.sha256(data).hexdigest(), len(data)
    del data
    seeds = list(range(args.start, args.start + args.episodes))
    workers = min(args.workers, args.episodes)
    print(f"{args.model.name} {digest} | CPU workers={workers} episodes={args.episodes}", flush=True)
    begin = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(play_group, args.model, digest, args.threads, args.batch, seeds[i::workers])
                for i in range(workers)]
        games = sorted((game for job in jobs for game in job.result()), key=lambda r: r["seed"])
    elapsed = time.perf_counter() - begin
    if [row["seed"] for row in games] != seeds:
        raise RuntimeError("Missing or duplicate seeds")
    report = dict(
        settings=SETTINGS, device="CPUExecutionProvider", ort=ort.__version__, numpy=np.__version__,
        python=platform.python_version(), workers=workers, threads=args.threads, batch=args.batch,
        model=CHAMPION if args.model.suffix.lower() == ".zip" else args.model.name,
        model_sha256=digest, model_bytes=size, seed=args.start, episodes=len(games),
        clear=sum(g["cleared"] for g in games), r15=sum(g["r15"] for g in games),
        avg_reward=sum(g["episode_return"] for g in games) / len(games),
        steps=sum(g["steps"] for g in games), seconds=round(elapsed, 3),
        latency_ms=latency(session_for(args.model, digest, args.threads), args.start),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(**report, games=games), indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(report, flush=True)


if __name__ == "__main__":
    main()
