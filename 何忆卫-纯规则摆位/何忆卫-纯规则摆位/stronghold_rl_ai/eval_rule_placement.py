"""Reproducible solo-20 evaluation of roster decisions and placement separately.

Example: python eval_rule_placement.py --model path/to/generalist.onnx --output results.json
No model is loaded when running only the pure rule policy.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import platform
from math import comb
from pathlib import Path
from statistics import mean
import time
from typing import Any
import zipfile

import numpy as np

from env import ACT_PLACE_START, BOARD_COLS, V8_NUM_ACTIONS, V8_OBS_DIM, StrongholdRLEnv
from rule_placement import plan_placement
from solo_rules import DEFAULT_TRIALS, SoloRulePolicy, make_env


def _weights(path: Path) -> bytes:
    if path.suffix.lower() != ".zip":
        return path.read_bytes()
    with zipfile.ZipFile(path) as package:
        names = [n for n in package.namelist()
                 if Path(n).name.startswith("generalist") and n.endswith(".onnx")]
        if len(names) != 1:
            raise ValueError("压缩包需包含唯一的 generalist*.onnx，也可直接指定 .onnx 文件")
        return package.read(names[0])


def _load_model(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(_weights(path), options, providers=["CPUExecutionProvider"])
    inputs = {x.name: x.shape[-1] for x in session.get_inputs()}
    if inputs.get("obs") != V8_OBS_DIM or inputs.get("action_mask") != V8_NUM_ACTIONS:
        raise ValueError(f"对照需要 V8 模型，实际输入为 {inputs}")
    return session


def _model_action(session, obs, mask) -> int:
    logits = session.run(None, {"obs": obs[None, :], "action_mask": mask[None, :]})[0][0]
    return int(np.argmax(np.where(mask, logits, -np.inf)))


def _execute_plan(env: StrongholdRLEnv, trials: int, forecast_only: bool) -> tuple[int, float, np.ndarray, dict]:
    preview = env.catalog.waves.forecast_wave(env.round_num)[1] if forecast_only else env.current_preview
    start = time.perf_counter()
    plan = plan_placement(
        env.map_data, env._pending_place_units, preview, env.round_num,
        catalog=env.catalog.waves, combat_kwargs=env.build_combat_kwargs() if trials else {},
        hp=env.hp, trials=trials, uncertain=forecast_only,
    )
    elapsed = 1000 * (time.perf_counter() - start)
    if not plan.placed or len(plan.placed) != len(env._pending_place_units):
        raise RuntimeError("站位没有包含全部待部署干员")
    for p in plan.placed:
        act = ACT_PLACE_START + BOARD_COLS * p.row + p.col
        if not env.in_placement_phase or not env.action_mask()[act]:
            raise RuntimeError(f"非法格位 {p.unit.name} ({p.col},{p.row})")
        obs, _, _, _, info = env.step(act)
    # In the no-preview stress test, the environment still determines facing
    # from its own flying flag. The rule player sends only the tile actions.
    actual = env.last_placement.placed
    if env.in_placement_phase or len(actual) != len(plan.placed) or any(
        (p.unit, p.col, p.row) != (q.unit, q.col, q.row)
        or (not forecast_only and p.facing != q.facing)
        for p, q in zip(plan.placed, actual)
    ):
        raise RuntimeError("预测站位与环境实际落点或朝向不符")
    return plan.trials, round(elapsed, 2), obs, info


def _wave_metrics(env: StrongholdRLEnv, rnd: int, before: int) -> dict[str, Any]:
    result = env.last_combat
    survived = env.hp > 0
    if rnd >= 14:
        passed = env.real_r14_cleared if rnd == 14 else env.r15_boss_cleared
        damage = env.r14_boss_dmg_ratio if rnd == 14 else env.r15_boss_dmg_ratio
    else:
        passed = result.leaks == 0
        damage = None
    return dict(passed=bool(passed), survived=survived, hp_loss=env.total_hp_damage_taken - before,
                leaks=result.leaks, ranged_deaths=result.ranged_deaths, boss_damage=damage,
                tiles=[(p.col, p.row, p.facing) for p in env.last_placement.placed])


def _episode(env: StrongholdRLEnv, seed: int, mode: str, trials: int,
             session=None, forecast_only: bool = False) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    rules = SoloRulePolicy(trials=trials)
    samples = []
    pre_boss_damage = 0
    while not env.done:
        rnd = env.round_num
        if not env.in_placement_phase:
            mask = info["action_mask"]
            action = rules.select_action(env) if mode == "rule" else _model_action(session, obs, mask)
            if not mask[action]:
                raise RuntimeError(f"非法动作 {action}，种子 {seed}，回合 {rnd}")
            obs, _, _, _, info = env.step(action)
        elif mode == "model":
            # Clone *before* the first tile action. Each branch must settle via
            # the normal step function, with shared immutable catalog data only.
            other = copy.deepcopy(env, {id(env.catalog): env.catalog, id(env.map_data): env.map_data})
            before = env.total_hp_damage_taken
            hp = env.hp
            roster = [(u.name, u.elite) for u in env._pending_place_units]
            used, ms, _, _ = _execute_plan(other, trials, forecast_only)
            while env.in_placement_phase:
                action = _model_action(session, obs, info["action_mask"])
                obs, _, _, _, info = env.step(action)
            if env._combat_rng.getstate() != other._combat_rng.getstate():
                raise RuntimeError("对照分支的战斗随机数不同步")
            samples.append(dict(round=rnd, hp=hp, roster=roster, trials=used, ms=ms,
                                model=_wave_metrics(env, rnd, before),
                                rule=_wave_metrics(other, rnd, before)))
        else:
            _, _, obs, info = _execute_plan(env, trials, forecast_only)
        if info["round_ended"] and rnd < 14:
            pre_boss_damage = env.total_hp_damage_taken
    return dict(seed=seed, mode=mode, map=env.map_data.map_id, strategy=env.strategy_id,
                faction=info["best_core_faction"], round=env.round_num, r14=bool(env.real_r14_cleared),
                r15=bool(env.r15_boss_cleared), r14_damage=info["r14_boss_dmg_ratio"],
                pre_boss_damage=pre_boss_damage, ranged_deaths=env.total_ranged_deaths,
                hp=env.hp, paired=samples)


def _paired_wins(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """Two-sided exact binomial test on discordant R14 seeds (one pair per seed)."""
    better = sum(a and not b for a, b in pairs)
    worse = sum(b and not a for a, b in pairs)
    n = better + worse
    tail = sum(comb(n, k) for k in range(min(better, worse) + 1))
    p = min(1., 2 * tail / (1 << n))
    return dict(seeds=len(pairs), improved=better, regressed=worse, tied=len(pairs) - n,
                p_two_sided=float(f"{p:.6g}"))


def _paired_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"waves": 0}
    rule_pass = [s["rule"]["passed"] for s in samples]
    model_pass = [s["model"]["passed"] for s in samples]
    ms = [s["ms"] for s in samples]
    out = dict(waves=len(samples), rule_only=sum(a and not b for a, b in zip(rule_pass, model_pass)),
               model_only=sum(b and not a for a, b in zip(rule_pass, model_pass)),
               mean_trials=round(mean(s["trials"] for s in samples), 2),
               median_ms=round(float(np.median(ms)), 1), p95_ms=round(float(np.percentile(ms, 95)), 1))
    for key in ("model", "rule"):
        outcomes = [s[key] for s in samples]
        out[key] = dict(passed=sum(x["passed"] for x in outcomes),
                        hp_loss=sum(x["hp_loss"] for x in outcomes),
                        leaks=sum(x["leaks"] for x in outcomes),
                        ranged_deaths=sum(x["ranged_deaths"] for x in outcomes))
        if outcomes[0]["boss_damage"] is not None:
            out[key]["mean_boss_damage"] = round(mean(x["boss_damage"] for x in outcomes), 5)
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for mode in sorted({r["mode"] for r in rows}):
        selected = [r for r in rows if r["mode"] == mode]
        result[mode] = dict(episodes=len(selected), r14=sum(r["r14"] for r in selected),
                            r15=sum(r["r15"] for r in selected),
                            reached_r14=sum(r["round"] >= 14 for r in selected),
                            reached_r15=sum(r["round"] >= 15 for r in selected),
                            r15_alive=sum(r["r15"] and r["hp"] > 0 for r in selected),
                            mean_pre_boss_damage=round(mean(r["pre_boss_damage"] for r in selected), 3),
                            mean_r14_damage=round(mean(r["r14_damage"] for r in selected), 5))
    samples = [s for r in rows for s in r["paired"]]
    if samples:
        baseline = {r["seed"]: r["r14"] for r in rows if r["mode"] == "model"}
        comparisons = {}
        for mode in ("rule", "hybrid"):
            pairs = [(r["r14"], baseline[r["seed"]]) for r in rows
                     if r["mode"] == mode and r["seed"] in baseline]
            if pairs:
                comparisons[mode] = _paired_wins(pairs)
        comparisons["same_board"] = _paired_wins([
            (s["rule"]["passed"], s["model"]["passed"]) for s in samples if s["round"] == 14
        ])
        result["r14_vs_model"] = comparisons
        result["same_board"] = {
            "r1_13": _paired_summary([s for s in samples if s["round"] < 14]),
            "r14": _paired_summary([s for s in samples if s["round"] == 14]),
            "r15": _paired_summary([s for s in samples if s["round"] == 15]),
        }
    return result


def _init_worker(path: Path | None):
    global _env, _session
    _env = make_env()
    _session = _load_model(path) if path else None


def _run_job(job):
    seed, mode, trials, forecast_only = job
    return _episode(_env, seed, mode, trials, _session, forecast_only)


def main() -> None:
    parser = argparse.ArgumentParser(description="单人 20 难零锁血评测。传入 V8 权重可逐波对照。")
    parser.add_argument("--model", type=Path, help="通才 ONNX 或包含唯一通才的 ZIP")
    parser.add_argument("--players", nargs="+", choices=["rule", "model", "hybrid"],
                        help="rule 全程规则，model 全程模型并逐波对照，hybrid 模型采购和规则摆位")
    parser.add_argument("--seed-bases", type=int, nargs="+", default=[90000, 202600])
    parser.add_argument("--episodes", type=int, default=100, help="每组对局数")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--forecast-only", action="store_true", help="规则摆位只使用回合估计，模拟没有敌情预告时的情况")
    parser.add_argument("--output", type=Path, help="写出汇总及逐局逐波结果 JSON")
    args = parser.parse_args()
    players = args.players or (["rule", "model", "hybrid"] if args.model else ["rule"])
    if min(args.episodes, args.workers) < 1 or args.trials < 0:
        parser.error("对局数和进程数需为正数，试摆次数不能为负数")
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("--output 应为 .json 文件")
    if len(set(players)) != len(players):
        parser.error("评测对象不能重复")
    use_model = any(mode != "rule" for mode in players)
    if use_model and not (args.model and args.model.is_file()):
        parser.error("请用 --model 指定 V8 权重")
    seeds = [s for base in args.seed_bases for s in range(base, base + args.episodes)]
    if len(set(seeds)) != len(seeds):
        parser.error("随机种子区间不能重叠")
    model = args.model if use_model else None
    ort_version = None
    if model:
        import onnxruntime as ort
        ort_version = ort.__version__
    settings = dict(players=players, seed_bases=args.seed_bases, episodes=args.episodes,
                    trials=args.trials, forecast_only=args.forecast_only, workers=args.workers,
                    python=platform.python_version(), numpy=np.__version__,
                    onnxruntime=ort_version,
                    model_sha256=hashlib.sha256(_weights(model)).hexdigest() if model else None)
    jobs = [(seed, mode, args.trials, args.forecast_only) for seed in seeds for mode in players]
    rows = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), initializer=_init_worker,
                             initargs=(model,)) as pool:
        for i, row in enumerate(pool.map(_run_job, jobs), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(f"已完成 {i}/{len(jobs)} 局，用时 {time.perf_counter() - start:.1f} 秒", flush=True)
    summary = summarize(rows)
    groups = {str(b): summarize([r for r in rows if b <= r["seed"] < b + args.episodes])
              for b in args.seed_bases}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = dict(settings=settings, summary=summary, groups=groups, episodes=rows)
        args.output.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
