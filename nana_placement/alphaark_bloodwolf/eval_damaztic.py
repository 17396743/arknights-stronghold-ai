"""
AlphaArk · 血狼变形者集群专精版（eval_damaztic.py）512 局三方配对盲测脚本。
同未见种子 + 完整桌面端配置（placement-v0.1.0.genrs + placement-scorer-v0.1.0.bin），
三方对比：
  1. 血狼变形者集群专精版（alphaark_damaztic）
  2. 血狼无复奏多策略版（alphaark_bloodwolf，可选）
  3. 原版 AlphaArk v0.3.0（alphaark，可选）
完整输出战果、血狼赌狗面板、变形同构体多样性审计与跨不同主穿戴干员的 Top 5 神仙局。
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

from bloodwolf_reward import BOND_CN  # noqa: E402
from damaztic_reward import (  # noqa: E402
    MorphCatalog,
    compute_damaztic_reward,
    load_damaztic_run,
)
from train_damaztic import run_damaztic_rollout  # noqa: E402


def print_damaztic_report(s: dict[str, Any], tag: str, sec: float) -> None:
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
        f"  极致冲本电表 : 均最高本 Lv{s['avg_lv']:.2f} | 升5本 {s['lv5_rate']*100:.1f}% | 升6本 {s['lv6_rate']*100:.1f}% | "
        f"双电表+ {s['trinity2_rate']*100:.1f}% | 双>=60层 {s.get('dual_meter_60_rate', 0.0)*100:.1f}%"
    )
    print(
        f"  远见奇迹叠层 : 远见 {s['fs_rate']*100:.1f}% (均{s['fs_avg_layers']:.1f}层/高{s['fs_max_layers']:.0f}层/百层{s.get('fs_100_rate', 0.0)*100:.1f}%) | "
        f"奇迹 {s['mir_rate']*100:.1f}% (均{s['mir_avg_layers']:.1f}层/高{s['mir_max_layers']:.0f}层/百层{s.get('mir_100_rate', 0.0)*100:.1f}%)"
    )
    print(
        f"  同构体效率   : 终局穿戴 {s['morph_worn_avg']:.2f}/局 | 生效跨盟约配对 {s['morph_paired_avg']:.2f}/局 | "
        f"留包浪费 {s['morph_bag_waste_avg']:.2f}/局 | 未配对浪费 {s['morph_unpaired_avg']:.2f}/局"
    )
    print(
        f"  同构体多样性 : 不同穿戴干员 {s['unique_carriers']} 种 | 干员香农熵 H={s['carrier_entropy']:.3f} | "
        f"Top4干员集中度 {s['top4_carrier_share']*100:.1f}% | Top3盟约集中度 {s['top3_bond_share']*100:.1f}%"
    )
    print(
        f"  高阶协同分布 : >=2名穿戴者 {s['morph_multi2_rate']*100:.1f}% | >=3名穿戴者 {s['morph_multi3_rate']*100:.1f}% | "
        f"5/6阶占比 {s['morph_t56_share']*100:.1f}% | 6阶占比 {s['morph_t6_share']*100:.1f}% | 均激活盟约 {s['avg_active_covs']:.2f}个"
    )
    print(f"  核心阵营分布 : {s['top_factions'][:6]}")
    print(f"  Top 15 穿戴干员 : {s['top_carriers'][:15]}")
    print(f"  Top 12 赋予盟约 : {s['top_morph_bonds'][:12]}")


def print_top_highlights(rows: list[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
    ranked = sorted(
        rows,
        key=lambda r: (
            1 if r["hcl"] else 0,
            1 if r["win"] else 0,
            r["morph_distinct_carriers"],
            compute_damaztic_reward(r, "damaztic_meters_v5"),
        ),
        reverse=True,
    )
    picked: list[dict[str, Any]] = []
    seen_lead: set[str] = set()
    for r in ranked:
        recs = r.get("morph_carrier_records") or ()
        lead = recs[0]["base_id"] if recs else "none"
        if lead not in seen_lead:
            picked.append(r)
            seen_lead.add(lead)
            if len(picked) >= k:
                break
    for r in ranked:
        if len(picked) >= k:
            break
        if r not in picked:
            picked.append(r)
    print(f"\n================ Top {len(picked)} 变形者集群跨干员同构神仙局 ================")
    for idx, r in enumerate(picked, 1):
        fac = BOND_CN.get(r["top_core"], r["top_core"])
        morph_desc = ", ".join(
            f"{rec['disp_name']}(T{rec['tier']})+{'/'.join(rec['partners'])}"
            for rec in (r.get("morph_carrier_records") or ())
        )
        print(
            f"  #{idx} seed={r['seed']} | R14={'通关' if r['win'] else '败'} R15={'斩杀' if r['hcl'] else '未斩'} "
            f"(faSec={r['faSec']}s hcSec={r['hcSec']}s) | L{r['max_lv']} 激活{r['active_covenants']}盟约 "
            f"远见{r.get('fs_max_layers', 0.0):.0f}层 奇迹{r.get('mir_max_layers', 0.0):.0f}层 hidSum={r['hidSum']:.0f} 主核={fac}\n"
            f"      同构穿戴[{r['morph_paired_fresh']}件/{r['morph_distinct_carriers']}干员]: {morph_desc}"
        )
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description="AlphaArk 血狼变形者集群专精版三方配对盲测")
    ap.add_argument("--sh-env", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="变形者集群专精版权重路径")
    ap.add_argument("--bloodwolf", type=Path, default=None, help="14策略无复奏血狼版权重路径（可选）")
    ap.add_argument("--base", type=Path, default=None, help="原版 econ-v0.3.0 权重路径（可选）")
    ap.add_argument("--seed0", type=int, default=9910000)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--use-scorer", action="store_true")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    catalog = MorphCatalog(args.data_root)
    tmp_root = Path(tempfile.mkdtemp(prefix="aa_dm_eval_"))
    try:
        dm_dir = tmp_root / "damaztic"
        dt_dm = run_damaztic_rollout(
            args.sh_env, args.data_root, dm_dir, args.model,
            games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs, use_scorer=args.use_scorer,
        )
        dm_rows, dm_sum = load_damaztic_run(dm_dir, catalog, preset="damaztic_meters_v5")
        print_damaztic_report(dm_sum, f"AlphaArk · 血狼变形者集群专精版 (scorer={args.use_scorer})", dt_dm)
        highlights = print_top_highlights(dm_rows, k=5)

        payload: dict[str, Any] = {
            "band": "band_damaztic",
            "seed0": args.seed0,
            "games": args.games,
            "use_scorer": bool(args.use_scorer),
            "damaztic": dm_sum,
            "damaztic_sec": round(dt_dm, 2),
            "highlights": highlights,
        }

        if args.bloodwolf is not None and args.bloodwolf.is_file():
            bw_dir = tmp_root / "bloodwolf"
            dt_bw = run_damaztic_rollout(
                args.sh_env, args.data_root, bw_dir, args.bloodwolf,
                games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs, use_scorer=args.use_scorer,
            )
            _, bw_sum = load_damaztic_run(bw_dir, catalog, preset="damaztic_meters_v5")
            print_damaztic_report(bw_sum, f"AlphaArk · 血狼无复奏多策略版 (scorer={args.use_scorer})", dt_bw)
            payload["bloodwolf"] = bw_sum
            payload["bloodwolf_sec"] = round(dt_bw, 2)

        if args.base is not None and args.base.is_file():
            bs_dir = tmp_root / "base"
            dt_bs = run_damaztic_rollout(
                args.sh_env, args.data_root, bs_dir, args.base,
                games=args.games, seed0=args.seed0, greedy=True, jobs=args.jobs, use_scorer=args.use_scorer,
            )
            _, bs_sum = load_damaztic_run(bs_dir, catalog, preset="damaztic_meters_v5")
            print_damaztic_report(bs_sum, f"AlphaArk v0.3.0 原版 (scorer={args.use_scorer})", dt_bs)
            payload["base"] = bs_sum
            payload["base_sec"] = round(dt_bs, 2)

        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n[已保存三方配对盲测报告] {args.save}")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
