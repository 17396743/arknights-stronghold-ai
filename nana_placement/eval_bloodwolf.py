"""
血狼破军·要钱不要命纯规则脚本（BloodwolfGreedPolicy）多进程实战评测与狂徒遥测脚本。
支持与 NanaFullRulePolicy 同种子公平对照，输出胜率、冲本速度、峰值资金、电表层数、
残血极限翻盘次数，以及最狂野一局的逐回合高光实况战报。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_PKG_DIR = Path(__file__).resolve().parent
_WORKSPACE = _PKG_DIR.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for p in (_WORKSPACE, _RL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _resolve_rl_dir() -> Path:
    for cand in (_WORKSPACE / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
        if (cand / "env.py").is_file():
            return cand
    raise FileNotFoundError("未找到 stronghold_rl_ai/env.py")


def _seeds_for_suite(suite: str) -> list[int]:
    if suite == "fixed30":
        return list(range(90000, 90030))
    if suite == "fixed50":
        return list(range(90000, 90050))
    if suite == "fixed100":
        return list(range(90000, 90100))
    if suite == "official200":
        return list(range(90000, 90100)) + list(range(202600, 202700))
    raise ValueError(f"不支持的评测集: {suite}")


def _run_one_episode(args: tuple[int, str, bool, str, str]) -> dict[str, Any]:
    seed, variant, raw_mode, policy_kind, rl_dir_str = args
    rl_dir = Path(rl_dir_str)
    if str(rl_dir) not in sys.path:
        sys.path.insert(0, str(rl_dir))
    if str(_WORKSPACE) not in sys.path:
        sys.path.insert(0, str(_WORKSPACE))
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))

    from env import (
        ACT_BUY_START,
        ACT_REFRESH,
        ACT_SELL_START,
        ACT_UPGRADE,
        BENCH_CAPACITY,
        SHOP_SLOTS,
        StrongholdRLEnv,
    )

    env = StrongholdRLEnv(
        data_dir=rl_dir / "data",
        seed=seed,
        difficulty_mode="mode_single_20",
        enable_tile_placement=True,
        pure_outcome_reward=raw_mode,
    )
    env.reset(seed=seed)

    if policy_kind == "bloodwolf":
        from nana_placement.bloodwolf_rule_agent import BloodwolfGreedPolicy
        pol: Any = BloodwolfGreedPolicy(placement_variant=variant)
    elif policy_kind == "nana":
        from nana_placement.full_rule_agent import NanaFullRulePolicy
        pol = NanaFullRulePolicy(placement_variant=variant)
    else:
        raise ValueError(f"Unknown policy_kind: {policy_kind}")

    t0 = time.perf_counter()
    steps = 0
    last_info: dict[str, Any] = {}

    lv5_round: int | None = None
    lv6_round: int | None = None
    max_round_gold = 0
    max_round_gold_r = 1
    total_gold_spent = 0
    total_sells = 0
    total_free_refreshes = 0
    max_steps_in_round = 0
    min_hp_seen = 999
    max_fs_layers = 0
    max_mir_layers = 0
    max_inv_layers = 0
    inv_active_ever = False
    fs_active_ever = False
    mir_active_ever = False

    while not env.done and steps < 2500:
        if not env.in_strategy_pick:
            if env.money > max_round_gold:
                max_round_gold = int(env.money)
                max_round_gold_r = int(env.round_num)
            if env.hp > 0 and env.hp < min_hp_seen:
                min_hp_seen = int(env.hp)
            if env.level >= 5 and lv5_round is None:
                lv5_round = int(env.round_num)
            if env.level >= 6 and lv6_round is None:
                lv6_round = int(env.round_num)
            if env.steps_this_round > max_steps_in_round:
                max_steps_in_round = int(env.steps_this_round)

            all_c = env._covenant_counts()
            act_c = dict(env._active_covenants(all_c))
            if "投资人" in act_c:
                inv_active_ever = True
            if "远见" in act_c:
                fs_active_ever = True
            if "奇迹" in act_c:
                mir_active_ever = True
            max_fs_layers = max(max_fs_layers, int(env.layers.get("远见", 0)))
            max_mir_layers = max(max_mir_layers, int(env.layers.get("奇迹", 0)))
            max_inv_layers = max(max_inv_layers, int(env.layers.get("投资人", 0)))

        money_before = int(env.money)
        free_ref_before = int(env.free_refreshes)
        act = pol.select_action(env)

        if ACT_SELL_START <= act < ACT_SELL_START + BENCH_CAPACITY:
            total_sells += 1
        elif act == ACT_REFRESH and free_ref_before > 0:
            total_free_refreshes += 1

        _, _, done, _, last_info = env.step(act)
        if not env.in_strategy_pick and not env.in_placement_phase:
            if (ACT_BUY_START <= act < ACT_BUY_START + SHOP_SLOTS) or act in (ACT_UPGRADE, ACT_REFRESH):
                spent = money_before - int(env.money)
                if spent > 0:
                    total_gold_spent += spent
        steps += 1

    elapsed = time.perf_counter() - t0
    bc_end = env._covenant_counts(env.board)
    act_end = dict(env._active_covenants(bc_end))
    top_core = max(env.catalog.core_covenants, key=lambda c: (bc_end.get(c, 0), env.layers.get(c, 0)))
    target_used = getattr(pol, "_locked_faction", None) or top_core
    cleared_r14 = bool(last_info.get("real_r14_cleared", False))
    cleared_r15 = bool(last_info.get("r15_boss_cleared", False) and (not last_info.get("died_by_r14", False)) and env.hp > 0)
    cleared_rounds = 15 if cleared_r15 else (14 if cleared_r14 else max(0, int(env.round_num) - (0 if env.hp > 0 else 1)))
    if env.hp > 0 and env.hp < min_hp_seen:
        min_hp_seen = int(env.hp)

    return {
        "seed": seed,
        "policy": policy_kind,
        "cleared_r14": cleared_r14,
        "cleared_r15": cleared_r15,
        "cleared_rounds": cleared_rounds,
        "end_round": int(env.round_num),
        "end_hp": int(env.hp),
        "min_hp": int(min_hp_seen if min_hp_seen < 999 else env.hp),
        "level": int(env.level),
        "lv5_round": lv5_round,
        "lv6_round": lv6_round,
        "strategy": str(env.strategy_id),
        "target_faction": str(target_used),
        "top_core": str(top_core),
        "has_6core": bool(act_end.get(top_core, 0) >= 2),
        "core_layers": int(env.layers.get(top_core, 0)),
        "elites": int(sum(1 for u in env.board if u.elite)),
        "equips": int(sum(len(u.equips) for u in env.board)),
        "deploy_cap": int(env.deploy_cap),
        "max_round_gold": max_round_gold,
        "max_round_gold_r": max_round_gold_r,
        "total_gold_spent": total_gold_spent,
        "total_sells": total_sells,
        "total_free_refreshes": total_free_refreshes,
        "max_steps_in_round": max_steps_in_round,
        "inv_active": inv_active_ever,
        "fs_active": fs_active_ever,
        "mir_active": mir_active_ever,
        "max_inv_layers": max_inv_layers,
        "max_fs_layers": max_fs_layers,
        "max_mir_layers": max_mir_layers,
        "steps": steps,
        "elapsed_s": round(elapsed, 3),
    }


def summarize_results(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(rows)
    r14 = sum(1 for r in rows if r["cleared_r14"])
    r15 = sum(1 for r in rows if r["cleared_r15"])
    avg_rd = sum(r["cleared_rounds"] for r in rows) / n
    avg_lv = sum(r["level"] for r in rows) / n
    lv5_rows = [r["lv5_round"] for r in rows if r["lv5_round"] is not None]
    lv6_rows = [r["lv6_round"] for r in rows if r["lv6_round"] is not None]
    avg_lv5_r = (sum(lv5_rows) / len(lv5_rows)) if lv5_rows else 0.0
    avg_lv6_r = (sum(lv6_rows) / len(lv6_rows)) if lv6_rows else 0.0
    avg_lay = sum(r["core_layers"] for r in rows) / n
    avg_el = sum(r["elites"] for r in rows) / n
    avg_eq = sum(r["equips"] for r in rows) / n
    has6_pct = 100.0 * sum(1 for r in rows if r["has_6core"]) / n
    peak_gold_max = max(r["max_round_gold"] for r in rows)
    avg_peak_gold = sum(r["max_round_gold"] for r in rows) / n
    avg_spent = sum(r["total_gold_spent"] for r in rows) / n
    avg_sells = sum(r["total_sells"] for r in rows) / n
    avg_fref = sum(r["total_free_refreshes"] for r in rows) / n
    inv_pct = 100.0 * sum(1 for r in rows if r["inv_active"]) / n
    fs_pct = 100.0 * sum(1 for r in rows if r["fs_active"]) / n
    mir_pct = 100.0 * sum(1 for r in rows if r["mir_active"]) / n
    max_fs = max(r["max_fs_layers"] for r in rows)
    max_mir = max(r["max_mir_layers"] for r in rows)
    max_inv = max(r["max_inv_layers"] for r in rows)
    clutch_wins = sum(1 for r in rows if r["cleared_r14"] and r["min_hp"] <= 5)

    print(f"\n==================== {label} (N={n}) ====================")
    print(f"  正式通关 R14 : {r14}/{n} ({100.0 * r14 / n:.1f}%) | 隐藏通关 R15: {r15}/{n} ({100.0 * r15 / n:.1f}%)")
    print(f"  平均通关波次 : {avg_rd:.2f} | 6核率: {has6_pct:.1f}% | 精锐: {avg_el:.2f} | 装备: {avg_eq:.1f} | 核层: {avg_lay:.1f}")
    print(f"  科技冲本曲线 : 终局均本 Lv{avg_lv:.2f} | 升5本率 {100.0 * len(lv5_rows) / n:.1f}% (均R{avg_lv5_r:.1f}) | 升6本率 {100.0 * len(lv6_rows) / n:.1f}% (均R{avg_lv6_r:.1f})")
    print(f"  狂徒经济指标 : 单回合峰值资金 max={peak_gold_max}g (均{avg_peak_gold:.1f}g) | 均总消费 {avg_spent:.1f}g | 均卖卡 {avg_sells:.1f}次 | 均免刷 {avg_fref:.1f}次")
    print(f"  三位一体电表 : 投资人激活 {inv_pct:.1f}% (最高{max_inv}层) | 远见 {fs_pct:.1f}% (最高{max_fs}层) | 奇迹 {mir_pct:.1f}% (最高{max_mir}层)")
    print(f"  残血极限翻盘 : min_hp <= 5 且通 R14 = {clutch_wins} 局")

    # 暴毙波次分布
    death_rds = Counter(r["end_round"] for r in rows if not r["cleared_r14"])
    if death_rds:
        top_d = ", ".join(f"R{k}:{v}" for k, v in sorted(death_rds.items()))
        print(f"  未通R14暴毙点: {top_d}")

    # 策略分布
    by_strat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_strat[r["strategy"]].append(r)
    strat_parts = []
    for sid, srows in sorted(by_strat.items(), key=lambda kv: -len(kv[1]))[:8]:
        w14 = sum(1 for x in srows if x["cleared_r14"])
        strat_parts.append(f"{sid}:{w14}/{len(srows)}")
    print(f"  主力策略胜率 : {', '.join(strat_parts)}")

    return {
        "label": label,
        "n": n,
        "r14_rate": round(100.0 * r14 / n, 2),
        "r15_rate": round(100.0 * r15 / n, 2),
        "avg_rounds": round(avg_rd, 2),
        "avg_level": round(avg_lv, 2),
        "lv5_rate": round(100.0 * len(lv5_rows) / n, 1),
        "avg_lv5_round": round(avg_lv5_r, 2),
        "lv6_rate": round(100.0 * len(lv6_rows) / n, 1),
        "avg_lv6_round": round(avg_lv6_r, 2),
        "peak_gold_max": peak_gold_max,
        "avg_peak_gold": round(avg_peak_gold, 2),
        "avg_gold_spent": round(avg_spent, 2),
        "avg_sells": round(avg_sells, 2),
        "avg_free_refreshes": round(avg_fref, 2),
        "inv_active_pct": round(inv_pct, 1),
        "fs_active_pct": round(fs_pct, 1),
        "mir_active_pct": round(mir_pct, 1),
        "max_inv_layers": max_inv,
        "max_fs_layers": max_fs,
        "max_mir_layers": max_mir,
        "clutch_wins": clutch_wins,
        "has6_pct": round(has6_pct, 1),
        "avg_elites": round(avg_el, 2),
        "avg_equips": round(avg_eq, 2),
        "avg_core_layers": round(avg_lay, 1),
    }


def replay_wildest_game(seed: int, variant: str, raw_mode: bool, rl_dir: Path) -> None:
    from env import (
        ACT_BUY_START,
        ACT_END_BALANCED,
        ACT_REFRESH,
        ACT_SELL_START,
        ACT_UPGRADE,
        BENCH_CAPACITY,
        SHOP_SLOTS,
        StrongholdRLEnv,
    )
    from nana_placement.bloodwolf_rule_agent import BloodwolfGreedPolicy

    env = StrongholdRLEnv(
        data_dir=rl_dir / "data",
        seed=seed,
        difficulty_mode="mode_single_20",
        enable_tile_placement=True,
        pure_outcome_reward=raw_mode,
    )
    env.reset(seed=seed)
    pol = BloodwolfGreedPolicy(placement_variant=variant)

    print(f"\n================ 血狼狂徒最野高光战报 (seed={seed}) ================")
    cur_r = 0
    round_events: list[str] = []
    round_start_snap = ""
    steps = 0
    while not env.done and steps < 2500:
        if not env.in_strategy_pick and not env.in_placement_phase and env.round_num != cur_r:
            if cur_r > 0 and round_start_snap:
                ev_txt = " | ".join(round_events[:8]) if round_events else "无特殊操作"
                print(f"  {round_start_snap} -> {ev_txt}")
            cur_r = int(env.round_num)
            round_events = []
            round_start_snap = f"R{cur_r:02d} L{env.level} HP{env.hp:02d} 初始{env.money:02d}g"

        act = pol.select_action(env)
        reason = pol.last_reason
        if env.in_strategy_pick:
            print(f"  [开局选策] {reason} | Ban核心={sorted(env.banned_core)}")
        elif not env.in_placement_phase:
            if act == ACT_UPGRADE or (ACT_SELL_START <= act < ACT_SELL_START + BENCH_CAPACITY) or (
                ACT_BUY_START <= act < ACT_BUY_START + SHOP_SLOTS and any(
                    k in reason for k in ("秒抢", "白嫖", "星极", "吉星", "玩偶", "文档", "储蓄罐", "缪尔赛思", "投资人", "诗怀雅", "乌有", "奥斯塔")
                )
            ):
                round_events.append(reason)
            elif act == ACT_REFRESH and "免费" in reason:
                round_events.append("免刷")
            elif act == ACT_END_BALANCED:
                pass
        env.step(act)
        steps += 1

    if round_start_snap:
        ev_txt = " | ".join(round_events[:8]) if round_events else "无特殊操作"
        print(f"  {round_start_snap} -> {ev_txt}")
    bc_end = env._covenant_counts(env.board)
    top_core = max(env.catalog.core_covenants, key=lambda c: (bc_end.get(c, 0), env.layers.get(c, 0)))
    print(
        f"  [终局结算] R{env.round_num} L{env.level} HP{env.hp} | 主核={top_core}({env.layers.get(top_core, 0)}层)"
        f" | 远见={env.layers.get('远见', 0)} 奇迹={env.layers.get('奇迹', 0)} 投资人={env.layers.get('投资人', 0)}"
        f" | 精锐={sum(1 for u in env.board if u.elite)} 装备={sum(len(u.equips) for u in env.board)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="血狼破军·要钱不要命纯规则脚本评测")
    ap.add_argument("--suite", default="fixed50", choices=["fixed30", "fixed50", "fixed100", "official200"])
    ap.add_argument("--variant", default="fast", choices=["fast", "default"])
    ap.add_argument("--raw", action="store_true", default=True, help="使用纯胜负 Raw 模式（默认开启）")
    ap.add_argument("--compare-nana", action="store_true", help="同种子对照 NanaFullRulePolicy")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--show-wildest", action="store_true", help="打印最野一局的逐回合高光战报")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()

    rl_dir = _resolve_rl_dir()
    seeds = _seeds_for_suite(args.suite)
    t0 = time.perf_counter()

    bw_tasks = [(s, args.variant, args.raw, "bloodwolf", str(rl_dir)) for s in seeds]
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        bw_rows = list(ex.map(_run_one_episode, bw_tasks))

    bw_sum = summarize_results(bw_rows, f"BloodwolfGreedPolicy({args.variant}) [{'RAW' if args.raw else 'G'}]")

    out_payload: dict[str, Any] = {
        "suite": args.suite,
        "variant": args.variant,
        "raw": args.raw,
        "bloodwolf_summary": bw_sum,
        "bloodwolf_rows": bw_rows,
    }

    if args.compare_nana:
        nana_tasks = [(s, args.variant, args.raw, "nana", str(rl_dir)) for s in seeds]
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            nana_rows = list(ex.map(_run_one_episode, nana_tasks))
        nana_sum = summarize_results(nana_rows, f"NanaFullRulePolicy({args.variant}) [{'RAW' if args.raw else 'G'}]")
        out_payload["nana_summary"] = nana_sum
        out_payload["nana_rows"] = nana_rows

    if args.show_wildest and bw_rows:
        # 优先选通关 R14/R15 且峰值资金最高或极限残血翻盘的那一局
        wild = max(
            bw_rows,
            key=lambda r: (
                1 if r["cleared_r15"] else 0,
                1 if r["cleared_r14"] else 0,
                r["max_round_gold"] + (25 if r["min_hp"] <= 5 else 0) + r["level"] * 5,
            ),
        )
        replay_wildest_game(int(wild["seed"]), args.variant, args.raw, rl_dir)

    if args.save:
        save_p = Path(args.save)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        save_p.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[已保存评测结果] {save_p}")

    print(f"\n总耗时: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
