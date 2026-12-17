"""
AlphaArk · 血狼破军无复奏多策略版 vs AlphaArk v0.3.0 原版 配对盲测脚本。
支持开启完整桌面端配置（placement-v0.1.0.genrs + placement-scorer-v0.1.0.bin），
输出总面板 + 14 策略分项对比表，保存 JSON 报告，并从不同策略中挑出最燃 Top 5 血狼高光神仙局。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bloodwolf_reward import BAND_CN, BOND_CN, compute_bloodwolf_reward, load_run_telemetry  # noqa: E402
from train_alphaark_bloodwolf import run_sh_env_rollout  # noqa: E402


def print_report(s: dict[str, Any], tag: str, sec: float) -> None:
    print(f"\n==================== {tag} (N={s['n']}, {sec:.1f}s) ====================")
    print(
        f"  真实战果面板 : R14通关 {s['faWin']*100:.2f}% | 隐藏解锁 {s['hid']*100:.2f}% | "
        f"R15斩杀 {s['hcClear']*100:.2f}% | 阵亡率 {s['dead']*100:.2f}%"
    )
    print(
        f"  斩杀速度叠层 : R14均耗时 {s['faKillSec']}s | R15均耗时 {s['hcKillSec']}s | "
        f"总叠层 hidSum 均{s['avg_hidSum']:.1f} (最高{s['max_hidSum']:.0f})"
    )
    print(
        f"  极致冲本曲线 : 均最高本 Lv{s['avg_lv']:.2f} | 升5本 {s['lv5_rate']*100:.1f}% | "
        f"升6本 {s['lv6_rate']*100:.1f}% (均R{s['avg_lv6_round']:.1f})"
    )
    print(
        f"  卖血贪钱周转 : 峰值资金 均{s['avg_peak_gold']:.1f}g (最高{s['max_peak_gold']:.0f}g) | "
        f">=25g {s['gold25_rate']*100:.1f}% | >=35g {s['gold35_rate']*100:.1f}% | 均刷牌 {s['avg_refreshes']:.1f}次"
    )
    print(
        f"  三位一体电表 : 投资人 {s['inv_rate']*100:.1f}% (均{s['inv_avg_layers']:.1f}/最高{s['inv_max_layers']:.0f}层) | "
        f"远见 {s['fs_rate']*100:.1f}% (均{s['fs_avg_layers']:.1f}/最高{s['fs_max_layers']:.0f}层) | "
        f"奇迹 {s['mir_rate']*100:.1f}% (均{s['mir_avg_layers']:.1f}/最高{s['mir_max_layers']:.0f}层)"
    )
    print(
        f"  赌狗节目效果 : 双电表+ {s['trinity2_rate']*100:.1f}% | 三电表全开 {s['trinity3_rate']*100:.1f}% | "
        f"<=10血锁血翻盘 {s['clutch10_rate']*100:.1f}% | <=5血极限锁血 {s['clutch5_rate']*100:.1f}% | 均最低血 {s['avg_min_hp']:.1f}"
    )
    print(f"  核心阵营分布 : {s['top_factions'][:6]}")


def print_per_band_table(bw: dict[str, Any], base: dict[str, Any] | None) -> None:
    bw_bb = bw.get("by_band") or {}
    bs_bb = (base or {}).get("by_band") or {}
    if not bw_bb:
        return
    print("\n================ 14 个非复奏策略分项战绩对比（血狼无复奏版 vs 原版 v0.3.0） ================")
    header = f"{'策略':<20s} | {'N':>3s} | {'R14通关':>15s} | {'R15斩杀':>15s} | {'升6本%':>13s} | {'峰值金':>11s} | {'双电表%':>13s}"
    print(header)
    print("-" * len(header))
    for bid in sorted(bw_bb.keys(), key=lambda k: (-bw_bb[k]["hcClear"], -bw_bb[k]["faWin"], k)):
        x = bw_bb[bid]
        b = bs_bb.get(bid)
        name = BAND_CN.get(bid, bid)
        if b:
            fa_s = f"{x['faWin']*100:5.1f}%({b['faWin']*100:5.1f}%)"
            hc_s = f"{x['hcClear']*100:5.1f}%({b['hcClear']*100:5.1f}%)"
            l6_s = f"{x['lv6_rate']*100:4.0f}%({b['lv6_rate']*100:4.0f}%)"
            pg_s = f"{x['avg_peak_gold']:4.1f}({b['avg_peak_gold']:4.1f})"
            t2_s = f"{x['trinity2_rate']*100:4.0f}%({b['trinity2_rate']*100:4.0f}%)"
        else:
            fa_s = f"{x['faWin']*100:5.1f}%"
            hc_s = f"{x['hcClear']*100:5.1f}%"
            l6_s = f"{x['lv6_rate']*100:4.0f}%"
            pg_s = f"{x['avg_peak_gold']:4.1f}"
            t2_s = f"{x['trinity2_rate']*100:4.0f}%"
        print(f"{name:<20s} | {x['n']:3d} | {fa_s:>15s} | {hc_s:>15s} | {l6_s:>13s} | {pg_s:>11s} | {t2_s:>13s}")


def print_top_highlights(rows: list[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
    ranked_all = sorted(
        rows,
        key=lambda r: (
            1 if r["hcl"] else 0,
            1 if r["win"] else 0,
            compute_bloodwolf_reward(r, "gambler_multiband_v1"),
        ),
        reverse=True,
    )
    picked: list[dict[str, Any]] = []
    seen_bands: set[str] = set()
    for r in ranked_all:
        b = str(r.get("band") or "unknown")
        if b not in seen_bands:
            picked.append(r)
            seen_bands.add(b)
            if len(picked) >= k:
                break
    for r in ranked_all:
        if len(picked) >= k:
            break
        if r not in picked:
            picked.append(r)
    print(f"\n================ Top {len(picked)} 跨策略血狼无复奏高光神仙局 ================")
    for idx, r in enumerate(picked, 1):
        fac = BOND_CN.get(r["top_core"], r["top_core"])
        bname = BAND_CN.get(str(r.get("band") or ""), str(r.get("band") or ""))
        print(
            f"  #{idx} [{bname}] seed={r['seed']} | R14={'通关' if r['win'] else '败'} R15={'斩杀' if r['hcl'] else '未斩'} "
            f"(faSec={r['faSec']}s hcSec={r['hcSec']}s) | 最高L{r['max_lv']}(R{r['lv6_round']}升6) | "
            f"峰值资金={r['peak_gold']:.0f}g 刷牌={r['total_refreshes']:.0f}次 最低血={r['min_hp']:.0f} | "
            f"投资人={r['inv_max_layers']:.0f} 远见={r['fs_max_layers']:.0f} 奇迹={r['mir_max_layers']:.0f} | "
            f"总层hidSum={r['hidSum']:.0f} 主核={fac}"
        )
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaArk 血狼破军无复奏多策略版配对盲测脚本")
    ap.add_argument("--sh-env", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="血狼多策略版 Rust 权重路径（不含 .json）")
    ap.add_argument("--base", type=Path, default=None, help="原版 econ-v0.3.0 权重路径（可选对照）")
    ap.add_argument("--econ-band", default="non_bonus", help="盲测策略池（默认 non_bonus = 14 策略）")
    ap.add_argument("--seed0", type=int, default=9810000)
    ap.add_argument("--games", type=int, default=504)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--use-scorer", action="store_true", help="启用原版 placement-scorer（100% 对齐实机工作台）")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    tmp_root = Path(tempfile.mkdtemp(prefix="aa_bw_mb_eval_"))
    try:
        bw_dir = tmp_root / "bloodwolf"
        dt_bw = run_sh_env_rollout(
            args.sh_env, args.data_root, bw_dir, args.model,
            games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs,
            use_scorer=args.use_scorer, econ_band=args.econ_band,
        )
        bw_rows, bw_sum = load_run_telemetry(bw_dir, preset="gambler_multiband_v1")
        print_report(bw_sum, f"AlphaArk · 血狼破军无复奏多策略版 (band={args.econ_band}, scorer={args.use_scorer})", dt_bw)

        bs_sum = None
        payload: dict[str, Any] = {
            "econ_band": args.econ_band,
            "seed0": args.seed0,
            "games": args.games,
            "use_scorer": bool(args.use_scorer),
            "bloodwolf": bw_sum,
            "bloodwolf_sec": round(dt_bw, 2),
        }

        if args.base is not None and args.base.is_file():
            bs_dir = tmp_root / "base"
            dt_bs = run_sh_env_rollout(
                args.sh_env, args.data_root, bs_dir, args.base,
                games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs,
                use_scorer=args.use_scorer, econ_band=args.econ_band,
            )
            _, bs_sum = load_run_telemetry(bs_dir, preset="gambler_multiband_v1")
            print_report(bs_sum, f"AlphaArk v0.3.0 原版 (band={args.econ_band}, scorer={args.use_scorer})", dt_bs)
            payload["base"] = bs_sum
            payload["base_sec"] = round(dt_bs, 2)

        print_per_band_table(bw_sum, bs_sum)
        highlights = print_top_highlights(bw_rows, k=5)
        payload["highlights"] = highlights

        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n[已保存配对盲测报告] {args.save}")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
