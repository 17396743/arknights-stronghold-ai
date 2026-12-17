"""
===============================================================================
军哥 AI（solo20_junge_tiny3）公平盲测与底座对照脚本（纯 ONNX Runtime）
===============================================================================
支持多进程并行评测，自动加载配套 .facing.npz 自主朝向副网络，
输出真胜率 + 军哥五大灵魂指标对照表，并可重放最燃一局逐回合高光战报。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "stronghold_rl_ai", _HERE.parent.parent / "stronghold_rl_ai"):
    if (_cand / "env.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from junge_env import JUNGE_GREED_STRATS  # noqa: E402


def _eval_chunk(args: tuple[str, str | None, str, list[int]]) -> list[dict[str, Any]]:
    onnx_str, facing_str, data_dir_str, seeds = args
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "stronghold_rl_ai", here.parent.parent / "stronghold_rl_ai"):
        if (cand / "env.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    import onnxruntime as ort
    from facing_policy import FacingPolicy
    from junge_env import JungeStrongholdEnv

    onnx_p = Path(onnx_str)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_p.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])

    fp = FacingPolicy.load(Path(facing_str), base_path=onnx_p) if facing_str else None
    env = JungeStrongholdEnv(
        data_dir=Path(data_dir_str),
        difficulty_mode="mode_single_20",
        enable_v8_obs=True,
        enable_tile_placement=True,
        pure_outcome_reward=True,
        r14_primary_clear=True,
        boss_hp_scale=1.0,
        facing_policy=fp,
        shaping_enabled=False,
    )

    out: list[dict[str, Any]] = []
    for sd in seeds:
        obs, info = env.reset(seed=int(sd))
        steps = 0
        while not env.done and steps < 3000:
            mask = info["action_mask"]
            logits, _ = sess.run(["logits", "value"], {"obs": obs[None], "action_mask": mask[None]})
            act = int(np.argmax(logits[0]))
            if not mask[act]:
                raise RuntimeError(f"Illegal action {act} on seed {sd}")
            obs, _, _, _, info = env.step(act)
            steps += 1
        bc = env._covenant_counts(env.board)
        act_b = dict(env._active_covenants(bc))
        top_core = str(info.get("junge_top_core", ""))
        out.append({
            "seed": int(sd),
            "r14": bool(info.get("cleared", False)),
            "r15": bool(info.get("r15_boss_cleared", False)),
            "r14_dmg": float(info.get("r14_boss_dmg_ratio", 0.0) or 0.0),
            "round": int(info.get("round", 0)),
            "hp": int(info.get("hp", 0)),
            "min_hp": int(info.get("junge_min_hp", 0)),
            "level": int(info.get("level", 1)),
            "lv5": bool(info.get("junge_lv5", False)),
            "lv6": bool(info.get("junge_lv6", False)),
            "lv5_r": int(info.get("junge_lv5_round", 0)),
            "lv6_r": int(info.get("junge_lv6_round", 0)),
            "strategy": str(info.get("strategy", "")),
            "top_core": top_core,
            "has_6core": bool(act_b.get(top_core, 0) >= 2),
            "core_layers": int(info.get("junge_core_layers", 0)),
            "elites": int(sum(1 for u in env.board if u.elite)),
            "equips": int(sum(len(u.equips) for u in env.board)),
            "peak_gold": int(info.get("junge_peak_gold", 0)),
            "spent": int(info.get("junge_total_spent", 0)),
            "sells": int(info.get("junge_sells", 0)),
            "free_ref": int(info.get("junge_free_refreshes", 0)),
            "inv": bool(info.get("junge_inv_active", False)),
            "fs": bool(info.get("junge_fs_active", False)),
            "mir": bool(info.get("junge_mir_active", False)),
            "max_inv": int(info.get("junge_max_inv", 0)),
            "max_fs": int(info.get("junge_max_fs", 0)),
            "max_mir": int(info.get("junge_max_mir", 0)),
        })
    return out


def eval_onnx_model(
    onnx_path: Path,
    *,
    data_dir: Path,
    seeds: list[int],
    use_facing: bool = True,
    workers: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sidecar = onnx_path.with_suffix(".facing.npz")
    facing_str = str(sidecar) if (use_facing and sidecar.is_file()) else None
    t0 = time.perf_counter()
    n_w = max(1, min(workers, len(seeds)))
    chunks = [seeds[i::n_w] for i in range(n_w)]
    tasks = [(str(onnx_path), facing_str, str(data_dir), ch) for ch in chunks if ch]
    rows: list[dict[str, Any]] = []
    if n_w == 1:
        for t in tasks:
            rows.extend(_eval_chunk(t))
    else:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            for part in ex.map(_eval_chunk, tasks):
                rows.extend(part)
    rows.sort(key=lambda r: r["seed"])
    dt = time.perf_counter() - t0

    n = len(rows)
    strats = Counter(r["strategy"] for r in rows)
    facs = Counter(r["top_core"] for r in rows)
    lv5_rs = [r["lv5_r"] for r in rows if r["lv5_r"] > 0]
    lv6_rs = [r["lv6_r"] for r in rows if r["lv6_r"] > 0]

    summary = {
        "model": onnx_path.name,
        "facing": Path(facing_str).name if facing_str else None,
        "n": n,
        "sec": round(dt, 2),
        "r14": sum(r["r14"] for r in rows),
        "r14_pct": round(100.0 * sum(r["r14"] for r in rows) / n, 2),
        "r15": sum(r["r15"] for r in rows),
        "r15_pct": round(100.0 * sum(r["r15"] for r in rows) / n, 2),
        "avg_r14_dmg": round(float(np.mean([r["r14_dmg"] for r in rows])), 4),
        "avg_lv": round(float(np.mean([r["level"] for r in rows])), 3),
        "lv5_pct": round(100.0 * sum(r["lv5"] for r in rows) / n, 1),
        "avg_lv5_r": round(float(np.mean(lv5_rs)), 2) if lv5_rs else 0.0,
        "lv6_pct": round(100.0 * sum(r["lv6"] for r in rows) / n, 1),
        "avg_lv6_r": round(float(np.mean(lv6_rs)), 2) if lv6_rs else 0.0,
        "greed3_pct": round(100.0 * sum(r["strategy"] in JUNGE_GREED_STRATS for r in rows) / n, 1),
        "bonus_pct": round(100.0 * strats.get("band_bonus", 0) / n, 1),
        "cannot_pct": round(100.0 * strats.get("band_cannot", 0) / n, 1),
        "lmlee_pct": round(100.0 * strats.get("band_lmlee", 0) / n, 1),
        "turtle_pct": round(100.0 * strats.get("band_sarkazb", 0) / n, 1),
        "peak_gold_max": max(r["peak_gold"] for r in rows),
        "peak_gold_avg": round(float(np.mean([r["peak_gold"] for r in rows])), 2),
        "avg_spent": round(float(np.mean([r["spent"] for r in rows])), 1),
        "avg_sells": round(float(np.mean([r["sells"] for r in rows])), 1),
        "avg_free_ref": round(float(np.mean([r["free_ref"] for r in rows])), 2),
        "inv_pct": round(100.0 * sum(r["inv"] for r in rows) / n, 1),
        "fs_pct": round(100.0 * sum(r["fs"] for r in rows) / n, 1),
        "mir_pct": round(100.0 * sum(r["mir"] for r in rows) / n, 1),
        "max_inv": max(r["max_inv"] for r in rows),
        "max_fs": max(r["max_fs"] for r in rows),
        "max_mir": max(r["max_mir"] for r in rows),
        "has6_pct": round(100.0 * sum(r["has_6core"] for r in rows) / n, 1),
        "avg_elites": round(float(np.mean([r["elites"] for r in rows])), 2),
        "avg_equips": round(float(np.mean([r["equips"] for r in rows])), 2),
        "avg_core_layers": round(float(np.mean([r["core_layers"] for r in rows])), 1),
        "max_core_layers": max(r["core_layers"] for r in rows),
        "clutch_wins": sum(1 for r in rows if r["r14"] and r["min_hp"] <= 5),
        "top_strats": strats.most_common(10),
        "top_factions": facs.most_common(10),
    }
    return summary, rows


def print_summary(s: dict[str, Any], tag: str) -> None:
    print(f"\n==================== {tag}: {s['model']} (facing={s['facing']}, N={s['n']}, {s['sec']}s) ====================")
    print(f"  正式通关 R14 : {s['r14']}/{s['n']} ({s['r14_pct']:.2f}%) | 隐藏通关 R15: {s['r15']}/{s['n']} ({s['r15_pct']:.2f}%) | R14均削血: {s['avg_r14_dmg']*100:.1f}%")
    print(f"  军哥策略偏好 : 复奏+坎诺特+老鲤 = {s['greed3_pct']:.1f}% (复奏{s['bonus_pct']}% / 坎诺特{s['cannot_pct']}% / 老鲤{s['lmlee_pct']}%) | 40血乌龟歌利亚 = {s['turtle_pct']:.1f}%")
    print(f"  科技冲本曲线 : 终局均本 Lv{s['avg_lv']:.2f} | 升5本 {s['lv5_pct']:.1f}% (均R{s['avg_lv5_r']:.1f}) | 升6本 {s['lv6_pct']:.1f}% (均R{s['avg_lv6_r']:.1f})")
    print(f"  经济与电表流 : 峰值资金 max={s['peak_gold_max']}g (均{s['peak_gold_avg']:.1f}g) | 均总消费 {s['avg_spent']:.1f}g | 均卖卡 {s['avg_sells']:.1f} | 均免刷 {s['avg_free_ref']:.1f}")
    print(f"  三位一体激活 : 投资人 {s['inv_pct']:.1f}% (最高{s['max_inv']}层) | 远见 {s['fs_pct']:.1f}% (最高{s['max_fs']}层) | 奇迹 {s['mir_pct']:.1f}% (最高{s['max_mir']}层)")
    print(f"  战力质量面板 : 6核 {s['has6_pct']:.1f}% | 精锐 {s['avg_elites']:.2f} | 装备 {s['avg_equips']:.1f} | 核层 均{s['avg_core_layers']:.1f} (最高{s['max_core_layers']}) | 残血翻盘(<=5血) {s['clutch_wins']}局")
    print(f"  开局策略Top8 : {s['top_strats'][:8]}")
    print(f"  核心阵营分布 : {s['top_factions'][:8]}")


def replay_wildest(onnx_path: Path, data_dir: Path, seed: int, use_facing: bool = True) -> None:
    import onnxruntime as ort
    from env import ACT_BUY_START, ACT_REFRESH, ACT_SELL_START, ACT_UPGRADE, BENCH_CAPACITY, SHOP_SLOTS
    from facing_policy import FacingPolicy
    from junge_env import JungeStrongholdEnv

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])
    sidecar = onnx_path.with_suffix(".facing.npz")
    fp = FacingPolicy.load(sidecar, base_path=onnx_path) if (use_facing and sidecar.is_file()) else None
    env = JungeStrongholdEnv(
        data_dir=data_dir,
        difficulty_mode="mode_single_20",
        enable_v8_obs=True,
        enable_tile_placement=True,
        pure_outcome_reward=True,
        r14_primary_clear=True,
        boss_hp_scale=1.0,
        facing_policy=fp,
        shaping_enabled=False,
    )
    obs, info = env.reset(seed=seed)
    print(f"\n================ 军哥 AI 最燃高光实况战报 (seed={seed}) ================")
    cur_r = 0
    snap = ""
    evs: list[str] = []
    while not env.done:
        if (not env.in_strategy_pick) and (not env.in_placement_phase) and env.round_num != cur_r:
            if cur_r > 0 and snap:
                print(f"  {snap} -> {' | '.join(evs[:9]) if evs else '稳健运营'}")
            cur_r = int(env.round_num)
            snap = f"R{cur_r:02d} L{env.level} HP{env.hp:02d} 初始{env.money:02d}g"
            evs = []
        mask = info["action_mask"]
        logits, _ = sess.run(["logits", "value"], {"obs": obs[None], "action_mask": mask[None]})
        act = int(np.argmax(logits[0]))
        if env.in_strategy_pick:
            cand_sid = env.strategy_candidates[act - 25] if 25 <= act < 28 else "?"
            print(f"  [开局选策] 候选={list(env.strategy_candidates)} -> 军哥AI秒选「{cand_sid}」| Ban={sorted(env.banned_core)}")
        elif not env.in_placement_phase:
            if act == ACT_UPGRADE:
                evs.append(f"升至L{env.level + 1}({env.upgrade_cost}g)")
            elif ACT_BUY_START <= act < ACT_BUY_START + SHOP_SLOTS:
                c = env.shop[act - ACT_BUY_START]
                if env.in_promo_shop:
                    evs.append(f"晋升白嫖「{c.name}」")
                elif c.tier >= 5 or c.name in ("见钱眼开玩偶", "精打细算玩偶", "驮兽储蓄罐", "人事部文档", "拟态物质", "星极", "吉星", "伊桑", "诗怀雅", "乌有", "奥斯塔", "缪尔赛思"):
                    evs.append(f"买「{c.name}」")
            elif ACT_SELL_START <= act < ACT_SELL_START + BENCH_CAPACITY:
                u = env.bench[act - ACT_SELL_START]
                if u.spec.name in ("伊桑", "吉星", "海沫", "温蒂", "诗怀雅", "乌有", "奥斯塔"):
                    evs.append(f"卖「{u.spec.name}」")
            elif act == ACT_REFRESH and env.free_refreshes > 0:
                evs.append("免刷")
        obs, _, _, _, info = env.step(act)
    if snap:
        print(f"  {snap} -> {' | '.join(evs[:9]) if evs else '决战收尾'}")
    print(
        f"  [终局战报] R14={'通关' if info['cleared'] else '失败'} | R15={'斩杀' if info['r15_boss_cleared'] else '未斩'} | "
        f"终局 L{env.level} HP{env.hp} | 主核={info['junge_top_core']}({info['junge_core_layers']}层) | "
        f"峰值资金={info['junge_peak_gold']}g 总消费={info['junge_total_spent']}g | "
        f"远见={info['junge_max_fs']} 奇迹={info['junge_max_mir']} 投资人={info['junge_max_inv']} | "
        f"精锐={sum(u.elite for u in env.board)} 装备={sum(len(u.equips) for u in env.board)}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="军哥 AI 盲测与底座对照脚本")
    ap.add_argument("--model", type=Path, required=True, help="军哥 AI ONNX 路径")
    ap.add_argument("--base", type=Path, default=None, help="对照底座 ONNX 路径（可选）")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--start", type=int, default=880000000)
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-facing", action="store_true")
    ap.add_argument("--show-wildest", action="store_true")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    if args.data_dir is None:
        for cand in (_HERE.parent / "stronghold_rl_ai" / "data", _HERE.parent.parent / "stronghold_rl_ai" / "data"):
            if cand.is_dir():
                args.data_dir = cand
                break
    assert args.data_dir is not None and args.data_dir.is_dir(), "未找到 data 目录"

    seeds = list(range(args.start, args.start + args.episodes))
    use_facing = not args.no_facing

    jg_sum, jg_rows = eval_onnx_model(args.model, data_dir=args.data_dir, seeds=seeds, use_facing=use_facing, workers=args.workers)
    print_summary(jg_sum, "军哥 AI (Junge)")

    payload: dict[str, Any] = {"start": args.start, "episodes": args.episodes, "junge": jg_sum}

    if args.base is not None and args.base.is_file():
        bs_sum, _ = eval_onnx_model(args.base, data_dir=args.data_dir, seeds=seeds, use_facing=use_facing, workers=args.workers)
        print_summary(bs_sum, "校准底座 (Base)")
        payload["base"] = bs_sum

    if args.show_wildest and jg_rows:
        wild = max(
            jg_rows,
            key=lambda r: (
                1 if (r["r14"] and r["r15"]) else 0,
                1 if r["r14"] else 0,
                1 if r["strategy"] in JUNGE_GREED_STRATS else 0,
                r["level"] * 12 + r["peak_gold"] + r["core_layers"] * 0.08 + (15 if r["min_hp"] <= 5 else 0),
            ),
        )
        replay_wildest(args.model, args.data_dir, int(wild["seed"]), use_facing=use_facing)
        payload["wildest_seed"] = int(wild["seed"])

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[已保存盲测报告] {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
