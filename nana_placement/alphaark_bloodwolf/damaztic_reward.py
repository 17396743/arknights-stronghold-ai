"""
===============================================================================
AlphaArk · 血狼变形者集群专精版（damaztic_reward.py）深度遥测与多样性奖励
===============================================================================
零修改 Rust 仿真物理，直接从 sh_env.exe 原生输出的 games.json + tn.u8 + ti.i16 + tf.f16
解析每局完整战果、血狼赌狗指标与「变形同构体（chess_item_6_03_e_a）」深度穿戴遥测：
  - 终局场上穿戴件数 / 留包浪费件数 / 未配对浪费件数 / 真实生效跨盟约配对件数；
  - 生效穿戴的不同干员数（按 base_id 归并普通/精锐）、5/6 阶核心 C 位占比、6 阶占比；
  - 终局同时激活盟约数、通过变形同构体新赋予的盟约集合；
  - 跨轮 EMA 逆频新颖度追踪器（MorphDiversityTracker），严格胜率门控，
    驱动模型打破 Top 4 干员与 Top 3 盟约固化，在更多干员与盟约组合上验证高胜率玩法。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bloodwolf_reward import (
    BOND_CN,
    BONDS,
    IDX_MIRA,
    IDX_VISI,
    TY_BOND,
    TY_GLOBAL,
    _linear_tb,
    extract_game_telemetry,
    summarize_telemetry,
)

TY_UNIT = 1
TY_ITEM = 4
MORPH_ITEM_ID = "chess_item_6_03_e_a"

ALL_BOND_CN: dict[str, str] = {
    **BOND_CN,
    "preciShip": "精准",
    "swiftShip": "迅捷",
    "skillfulShip": "灵巧",
    "steadShip": "坚守",
    "deputShip": "协同",
    "visiShip": "远见",
    "miraShip": "奇迹",
    "investShip": "投资人",
    "raidShip": "突袭",
    "indomShip": "不屈",
    "maniShip": "调和",
    "emptyShip": "空想",
    "soloShip": "独行",
    "suntShip": "日冕",
    "docShip": "聚合",
    "arcaneShip": "奥术",
}


@dataclass(frozen=True)
class ChessMeta:
    base_id: str
    name: str
    disp_name: str
    tier: int
    is_golden: bool
    native_bonds: frozenset[str]


class MorphCatalog:
    """从 data_root 加载 vocab + chess/items/bonds 元数据，提供 O(1) Token 索引查询。"""

    def __init__(self, data_root: Path) -> None:
        vocab_p = data_root / "training" / "econ" / "versions" / "v3_1_1" / "full" / "vocab.json"
        chess_p = data_root / "data" / "chess.json"
        items_p = data_root / "data" / "items.json"
        bonds_p = data_root / "data" / "bonds.json"

        vocab = json.loads(vocab_p.read_text(encoding="utf-8"))
        chess_raw = json.loads(chess_p.read_text(encoding="utf-8"))
        items_raw = json.loads(items_p.read_text(encoding="utf-8"))
        bonds_raw = json.loads(bonds_p.read_text(encoding="utf-8"))

        chess_v: list[str] = list(vocab["chess"])
        item_v: list[str] = list(vocab.get("items") or vocab.get("item") or [])
        self.morph_idx: int = item_v.index(MORPH_ITEM_ID) + 1

        self.give_bond_map: dict[int, tuple[str, str, str]] = {}
        for idx0, iid in enumerate(item_v):
            rec = items_raw.get(iid) or {}
            gb = rec.get("giveBondId") or rec.get("giveBond")
            if gb:
                bcn = (bonds_raw.get(gb) or {}).get("name") or ALL_BOND_CN.get(gb, gb)
                self.give_bond_map[idx0 + 1] = (str(gb), str(bcn), str(rec.get("name") or iid))

        self.give_bond_idxs: frozenset[int] = frozenset(self.give_bond_map.keys())
        self.chess_meta: dict[int, ChessMeta] = {}
        meter_idxs: set[int] = set()
        for idx0, cid in enumerate(chess_v):
            rec = chess_raw.get(cid) or {}
            is_g = bool(rec.get("isGolden", False))
            base = str(rec.get("baseId") or (cid[:-2] + "_a" if cid.endswith("_b") else cid))
            nm = str(rec.get("name") or cid)
            tier = int(rec.get("tier") or 1)
            native = frozenset(str(b) for b in (rec.get("bonds") or ()))
            if "visiShip" in native or "miraShip" in native:
                meter_idxs.add(idx0 + 1)
            self.chess_meta[idx0 + 1] = ChessMeta(
                base_id=base,
                name=nm,
                disp_name=nm + ("★" if is_g else ""),
                tier=tier,
                is_golden=is_g,
                native_bonds=native,
            )
        self.meter_chess_idxs: frozenset[int] = frozenset(meter_idxs)


class MorphDiversityTracker:
    """跨轮 EMA 逆频新颖度追踪器（仅统计 R14 胜局中的生效配对变形同构体）。"""

    def __init__(self, decay: float = 0.88) -> None:
        self.decay = float(decay)
        self.ema_op_share: dict[str, float] = {}
        self.ema_bond_share: dict[str, float] = {}
        self.updates: int = 0

    def op_share(self, base_id: str) -> float:
        return float(self.ema_op_share.get(base_id, 0.0))

    def bond_share(self, bond_id: str) -> float:
        return float(self.ema_bond_share.get(bond_id, 0.0))

    def op_novelty(self, base_id: str) -> float:
        p = self.op_share(base_id)
        return 1.0 / math.sqrt(1.0 + 60.0 * max(0.0, p))

    def bond_novelty(self, bond_id: str) -> float:
        p = self.bond_share(bond_id)
        return 1.0 / math.sqrt(1.0 + 30.0 * max(0.0, p))

    def update(self, tels: list[dict[str, Any]]) -> None:
        op_cnt: Counter[str] = Counter()
        bond_cnt: Counter[str] = Counter()
        for t in tels:
            if not t.get("win"):
                continue
            for rec in t.get("morph_carrier_records") or ():
                op_cnt[rec["base_id"]] += 1
                for b in rec.get("fresh_bonds") or ():
                    bond_cnt[b] += 1
        tot_op = sum(op_cnt.values())
        if tot_op > 0:
            d = self.decay if self.updates > 0 else 0.0
            keys = set(self.ema_op_share.keys()) | set(op_cnt.keys())
            for k in keys:
                self.ema_op_share[k] = d * self.ema_op_share.get(k, 0.0) + (1.0 - d) * (op_cnt.get(k, 0) / tot_op)
        tot_b = sum(bond_cnt.values())
        if tot_b > 0:
            d = self.decay if self.updates > 0 else 0.0
            keys = set(self.ema_bond_share.keys()) | set(bond_cnt.keys())
            for k in keys:
                self.ema_bond_share[k] = d * self.ema_bond_share.get(k, 0.0) + (1.0 - d) * (bond_cnt.get(k, 0) / tot_b)
        if tot_op > 0 or tot_b > 0:
            self.updates += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "ema_op_share": dict(self.ema_op_share),
            "ema_bond_share": dict(self.ema_bond_share),
        }

    def load_state_dict(self, sd: dict[str, Any] | None) -> None:
        if not sd:
            return
        self.decay = float(sd.get("decay", self.decay))
        self.updates = int(sd.get("updates", 0))
        self.ema_op_share = {str(k): float(v) for k, v in (sd.get("ema_op_share") or {}).items()}
        self.ema_bond_share = {str(k): float(v) for k, v in (sd.get("ema_bond_share") or {}).items()}


# 三阶段变形者集群专精奖励预设（全部严格胜率门控）
DAMAZTIC_PRESETS: dict[str, dict[str, float]] = {
    "damaztic_explore_v1": {
        "surv_w": 5.0,
        "fa_w": 13.0,
        "hc_w": 26.0,
        "tb_fa": 0.5,
        "tb_hc": 0.5,
        "loss_gate_scale": 0.12,
        "lv6_surv_imm": 2.5,
        "lv6_win": 12.0,
        "lv6_fast11": 3.5,
        "lv6_fast12": 2.0,
        "lv5_win": 2.0,
        "lv4_pen": 3.5,
        "inv_act_imm": 1.5,
        "inv_act_win": 5.0,
        "inv_layer_k": 0.06,
        "inv_100_win": 2.5,
        "fs_act_imm": 0.8,
        "fs_act_win": 2.2,
        "fs_layer_k": 0.04,
        "fs_100_win": 2.0,
        "fs_180_win": 2.0,
        "mir_act_imm": 0.6,
        "mir_act_win": 1.8,
        "mir_layer_k": 0.035,
        "mir_100_win": 1.8,
        "trinity2_win": 3.0,
        "trinity3_win": 7.0,
        "gold_cap": 8.0,
        "gold_slope": 0.30,
        "refresh_cap": 3.5,
        "clutch10_win": 2.5,
        "clutch5_win": 2.0,
        "hidsum_cap": 10.0,
        "hidsum_per50": 1.4,
        # 变形同构体专精与多样性奖励
        "morph_fresh_w": 3.2,
        "morph_multi2_w": 2.8,
        "morph_multi3_w": 4.0,
        "morph_t56_w": 2.2,
        "morph_t6_w": 1.8,
        "morph_op_nov_w": 4.5,
        "morph_bond_nov_w": 3.2,
        "morph_op_crowd_pen": 3.5,
        "morph_bond_crowd_pen": 1.8,
        "morph_cov_extra_w": 1.4,
        "morph_bag_pen": 1.6,
        "morph_unpaired_pen": 1.0,
    },
    "damaztic_synergy_v2": {
        "surv_w": 5.0,
        "fa_w": 15.0,
        "hc_w": 30.0,
        "tb_fa": 0.55,
        "tb_hc": 0.55,
        "loss_gate_scale": 0.08,
        "lv6_surv_imm": 2.0,
        "lv6_win": 12.0,
        "lv6_fast11": 3.5,
        "lv6_fast12": 2.0,
        "lv5_win": 2.0,
        "lv4_pen": 3.5,
        "inv_act_imm": 1.2,
        "inv_act_win": 5.0,
        "inv_layer_k": 0.06,
        "inv_100_win": 2.5,
        "fs_act_imm": 0.6,
        "fs_act_win": 2.2,
        "fs_layer_k": 0.04,
        "fs_100_win": 2.0,
        "fs_180_win": 2.0,
        "mir_act_imm": 0.5,
        "mir_act_win": 1.8,
        "mir_layer_k": 0.035,
        "mir_100_win": 1.8,
        "trinity2_win": 3.0,
        "trinity3_win": 7.0,
        "gold_cap": 7.5,
        "gold_slope": 0.30,
        "refresh_cap": 3.0,
        "clutch10_win": 2.5,
        "clutch5_win": 2.0,
        "hidsum_cap": 10.0,
        "hidsum_per50": 1.4,
        "morph_fresh_w": 3.0,
        "morph_multi2_w": 2.5,
        "morph_multi3_w": 3.5,
        "morph_t56_w": 2.8,
        "morph_t6_w": 2.4,
        "morph_op_nov_w": 7.5,
        "morph_bond_nov_w": 5.0,
        "morph_op_crowd_pen": 4.5,
        "morph_bond_crowd_pen": 2.2,
        "morph_cov_extra_w": 1.4,
        "morph_bag_pen": 1.6,
        "morph_unpaired_pen": 1.0,
    },
    "damaztic_apex_v3": {
        "surv_w": 5.0,
        "fa_w": 17.0,
        "hc_w": 34.0,
        "tb_fa": 0.6,
        "tb_hc": 0.6,
        "loss_gate_scale": 0.05,
        "lv6_surv_imm": 1.5,
        "lv6_win": 12.0,
        "lv6_fast11": 3.5,
        "lv6_fast12": 2.0,
        "lv5_win": 2.0,
        "lv4_pen": 3.0,
        "inv_act_imm": 1.0,
        "inv_act_win": 4.5,
        "inv_layer_k": 0.05,
        "inv_100_win": 2.0,
        "fs_act_imm": 0.5,
        "fs_act_win": 2.0,
        "fs_layer_k": 0.04,
        "fs_100_win": 2.0,
        "fs_180_win": 2.0,
        "mir_act_imm": 0.4,
        "mir_act_win": 1.6,
        "mir_layer_k": 0.035,
        "mir_100_win": 1.8,
        "trinity2_win": 2.8,
        "trinity3_win": 6.5,
        "gold_cap": 7.0,
        "gold_slope": 0.28,
        "refresh_cap": 3.0,
        "clutch10_win": 2.0,
        "clutch5_win": 2.0,
        "hidsum_cap": 10.0,
        "hidsum_per50": 1.4,
        "morph_fresh_w": 2.8,
        "morph_multi2_w": 2.2,
        "morph_multi3_w": 3.0,
        "morph_t56_w": 2.5,
        "morph_t6_w": 2.2,
        "morph_op_nov_w": 5.5,
        "morph_bond_nov_w": 3.8,
        "morph_op_crowd_pen": 3.2,
        "morph_bond_crowd_pen": 1.5,
        "morph_cov_extra_w": 1.2,
        "morph_bag_pen": 1.5,
        "morph_unpaired_pen": 1.0,
    },
    # 第四阶段：在锁住同构体广度与高胜率前提下，大幅强化远见 + 奇迹双电表早开与高叠层
    "damaztic_meters_v4": {
        "surv_w": 5.0,
        "fa_w": 17.0,
        "hc_w": 36.0,
        "tb_fa": 0.6,
        "tb_hc": 0.6,
        "loss_gate_scale": 0.06,
        "lv6_surv_imm": 1.8,
        "lv6_win": 12.0,
        "lv6_fast11": 3.5,
        "lv6_fast12": 2.0,
        "lv5_win": 2.0,
        "lv4_pen": 3.0,
        "inv_act_imm": 1.0,
        "inv_act_win": 4.5,
        "inv_layer_k": 0.05,
        "inv_100_win": 2.0,
        "fs_act_imm": 2.0,
        "fs_act_win": 6.5,
        "fs_early_win": 4.0,
        "fs_layer_k": 0.14,
        "fs_layer_cap": 350.0,
        "fs_60_win": 3.0,
        "fs_100_win": 4.5,
        "fs_180_win": 5.5,
        "mir_act_imm": 1.8,
        "mir_act_win": 5.5,
        "mir_early_win": 3.5,
        "mir_layer_k": 0.12,
        "mir_layer_cap": 350.0,
        "mir_60_win": 2.5,
        "mir_100_win": 4.0,
        "mir_180_win": 5.0,
        "trinity2_win": 8.5,
        "dual_meter_60_win": 6.0,
        "dual_meter_120_win": 8.0,
        "trinity3_win": 10.0,
        "gold_cap": 7.0,
        "gold_slope": 0.28,
        "refresh_cap": 3.5,
        "clutch10_win": 2.0,
        "clutch5_win": 2.0,
        "hidsum_cap": 16.0,
        "hidsum_per50": 1.8,
        "morph_fresh_w": 2.8,
        "morph_multi2_w": 2.2,
        "morph_multi3_w": 3.0,
        "morph_t56_w": 2.5,
        "morph_t6_w": 2.2,
        "morph_op_nov_w": 5.5,
        "morph_bond_nov_w": 3.8,
        "morph_op_crowd_pen": 3.2,
        "morph_bond_crowd_pen": 1.5,
        "morph_cov_extra_w": 1.2,
        "morph_bag_pen": 1.5,
        "morph_unpaired_pen": 1.0,
    },
    # 第五阶段：锚定自家冠军底座，进一步拉升远见斜率与R7早开，同时抬高胜率权重守住 90% R14
    "damaztic_meters_v5": {
        "surv_w": 5.0,
        "fa_w": 20.0,
        "hc_w": 42.0,
        "tb_fa": 0.6,
        "tb_hc": 0.6,
        "loss_gate_scale": 0.04,
        "lv6_surv_imm": 1.8,
        "lv6_win": 13.0,
        "lv6_fast11": 3.5,
        "lv6_fast12": 2.0,
        "lv5_win": 2.0,
        "lv4_pen": 3.0,
        "inv_act_imm": 1.0,
        "inv_act_win": 4.5,
        "inv_layer_k": 0.05,
        "inv_100_win": 2.0,
        "early_round_max": 7.0,
        "fs_act_imm": 2.5,
        "fs_act_win": 8.5,
        "fs_early_win": 5.5,
        "fs_layer_k": 0.24,
        "fs_layer_cap": 400.0,
        "fs_30_win": 3.0,
        "fs_60_win": 4.5,
        "fs_100_win": 6.5,
        "fs_180_win": 7.5,
        "mir_act_imm": 2.0,
        "mir_act_win": 6.0,
        "mir_early_win": 4.0,
        "mir_layer_k": 0.16,
        "mir_layer_cap": 400.0,
        "mir_60_win": 3.5,
        "mir_100_win": 5.5,
        "mir_180_win": 7.0,
        "trinity2_win": 10.0,
        "dual_meter_60_win": 8.5,
        "dual_meter_120_win": 11.0,
        "trinity3_win": 12.0,
        "gold_cap": 7.0,
        "gold_slope": 0.28,
        "refresh_cap": 4.0,
        "clutch10_win": 2.0,
        "clutch5_win": 2.0,
        "hidsum_cap": 18.0,
        "hidsum_per50": 2.0,
        "morph_fresh_w": 2.8,
        "morph_multi2_w": 2.2,
        "morph_multi3_w": 3.0,
        "morph_t56_w": 2.5,
        "morph_t6_w": 2.2,
        "morph_op_nov_w": 5.5,
        "morph_bond_nov_w": 3.8,
        "morph_op_crowd_pen": 3.2,
        "morph_bond_crowd_pen": 1.5,
        "morph_cov_extra_w": 1.2,
        "morph_bag_pen": 1.5,
        "morph_unpaired_pen": 1.0,
    },
}


def extract_damaztic_telemetry(
    g: dict[str, Any],
    catalog: MorphCatalog,
    *,
    ti: np.ndarray | None = None,
    tf: np.ndarray | None = None,
    toff: np.ndarray | None = None,
) -> dict[str, Any]:
    """提取基础血狼遥测 + 终局变形同构体穿戴、配对、干员与盟约深度遥测。"""
    tel = extract_game_telemetry(g, ti=ti, tf=tf, toff=toff)

    morph_worn_board = 0
    morph_bag_left = 0
    morph_unpaired_board = 0
    morph_paired_fresh = 0
    morph_t56_carriers = 0
    morph_t6_carriers = 0
    active_covenants = 0
    fs_first_round = 0
    mir_first_round = 0
    carrier_records: list[dict[str, Any]] = []
    fresh_bonds_all: list[str] = []

    s0 = int(g.get("start", 0))
    n = int(g.get("n", 0))
    if ti is not None and tf is not None and toff is not None and n > 0:
        # 向量化定位远见 / 奇迹首次激活回合
        g_idx = toff[s0 : s0 + n]
        g_tf = np.asarray(tf[g_idx], dtype=np.float32)
        step_rounds = np.rint(g_tf[:, 0] * 14.0).astype(np.int32)
        step_lens = np.diff(toff[s0 : s0 + n + 1])
        all_t0 = int(toff[s0])
        all_t1 = int(toff[s0 + n])
        all_ti = np.asarray(ti[all_t0:all_t1])
        all_tf = np.asarray(tf[all_t0:all_t1], dtype=np.float32)
        tok_rounds = np.repeat(step_rounds, step_lens)
        m_fs_act = (all_ti[:, 0] == TY_BOND) & (all_ti[:, 1] == IDX_VISI + 1) & (all_tf[:, 1] > 0.5)
        if np.any(m_fs_act):
            fs_first_round = int(tok_rounds[m_fs_act].min())
        m_mir_act = (all_ti[:, 0] == TY_BOND) & (all_ti[:, 1] == IDX_MIRA + 1) & (all_tf[:, 1] > 0.5)
        if np.any(m_mir_act):
            mir_first_round = int(tok_rounds[m_mir_act].min())

        t0 = int(toff[s0 + n - 1])
        t1 = int(toff[s0 + n])
        seg_ti = np.asarray(ti[t0:t1])
        seg_tf = np.asarray(tf[t0:t1], dtype=np.float32)

        # 终局留包未穿的变形同构体
        morph_bag_left = int(((seg_ti[:, 0] == TY_ITEM) & (seg_ti[:, 1] == catalog.morph_idx)).sum())

        # 终局同时激活盟约数
        is_b = seg_ti[:, 0] == TY_BOND
        if np.any(is_b):
            active_covenants = int((seg_tf[is_b, 1] > 0.5).sum())

        # 终局场上干员（where == 1）穿戴的变形同构体
        for row in seg_ti:
            if int(row[0]) != TY_UNIT or int(row[11]) != 1:
                continue
            its = (int(row[2]), int(row[3]), int(row[4]))
            if catalog.morph_idx not in its:
                continue
            morph_worn_board += 1
            meta = catalog.chess_meta.get(int(row[1]))
            if meta is None:
                continue
            partners = [catalog.give_bond_map[x] for x in its if x != catalog.morph_idx and x in catalog.give_bond_map]
            if not partners:
                morph_unpaired_board += 1
                continue
            fresh_bs: list[str] = []
            partner_names: list[str] = []
            for gb, bcn, iname in partners:
                if gb not in meta.native_bonds and gb not in fresh_bs:
                    fresh_bs.append(gb)
                    partner_names.append(f"{bcn}({iname})")
            if not fresh_bs:
                morph_unpaired_board += 1
                continue
            morph_paired_fresh += 1
            if meta.tier >= 5:
                morph_t56_carriers += 1
            if meta.tier >= 6:
                morph_t6_carriers += 1
            fresh_bonds_all.extend(fresh_bs)
            carrier_records.append(
                {
                    "base_id": meta.base_id,
                    "name": meta.name,
                    "disp_name": meta.disp_name,
                    "tier": meta.tier,
                    "is_golden": meta.is_golden,
                    "fresh_bonds": fresh_bs,
                    "partners": partner_names,
                }
            )

    distinct_carriers = len({r["base_id"] for r in carrier_records})
    tel.update(
        {
            "morph_worn_board": morph_worn_board,
            "morph_bag_left": morph_bag_left,
            "morph_unpaired_board": morph_unpaired_board,
            "morph_paired_fresh": morph_paired_fresh,
            "morph_distinct_carriers": distinct_carriers,
            "morph_t56_carriers": morph_t56_carriers,
            "morph_t6_carriers": morph_t6_carriers,
            "morph_carrier_records": carrier_records,
            "morph_fresh_bonds": fresh_bonds_all,
            "active_covenants": active_covenants,
            "fs_first_round": fs_first_round,
            "mir_first_round": mir_first_round,
        }
    )
    return tel


def compute_damaztic_reward(
    tel: dict[str, Any],
    preset: str = "damaztic_explore_v1",
    tracker: MorphDiversityTracker | None = None,
) -> float:
    """计算单局血狼变形者集群专精回报 R（严格胜率门控 + 跨轮 EMA 逆频多样探索）。"""
    cfg = DAMAZTIC_PRESETS[preset]
    n_norm = 13
    s_surv = max(0, min(n_norm, tel["round"] - 1)) if tel["dead"] else n_norm
    r_surv = cfg["surv_w"] * s_surv * (s_surv + 1) / (n_norm * (n_norm + 1))
    r_base = (
        r_surv
        + cfg["fa_w"] * tel["fa"]
        + cfg["hc_w"] * tel["hc"]
        + _linear_tb(tel, "fa", cfg["fa_w"], cfg["tb_fa"])
        + _linear_tb(tel, "hc", cfg["hc_w"], cfg["tb_hc"])
    )

    win = bool(tel["win"])
    hcl = bool(tel["hcl"])
    dead = bool(tel["dead"])
    win_gate = (1.15 if hcl else 1.0) if win else (cfg["loss_gate_scale"] * tel["fa"] if not dead else 0.0)
    rd = int(tel["round"])

    bonus = 0.0
    # 1. 血狼 6 本 + 三位一体电表 + 资金 + 丝血翻盘 + 总叠层
    if tel["lv6"]:
        if (not dead) or rd >= 11:
            bonus += cfg["lv6_surv_imm"]
        bonus += cfg["lv6_win"] * win_gate
        lv6_r = int(tel["lv6_round"])
        if 0 < lv6_r <= 11:
            bonus += cfg["lv6_fast11"] * win_gate
        elif lv6_r == 12:
            bonus += cfg["lv6_fast12"] * win_gate
    elif tel["lv5"]:
        bonus += cfg["lv5_win"] * win_gate
    else:
        bonus -= cfg["lv4_pen"]

    if tel["inv_active"]:
        if (not dead) or rd >= 10:
            bonus += cfg["inv_act_imm"]
        bonus += cfg["inv_act_win"] * win_gate
        bonus += cfg["inv_layer_k"] * min(float(tel["inv_max_layers"]), 180.0) * (0.3 + 0.7 * win_gate)
        if tel["inv_max_layers"] >= 100.0:
            bonus += cfg["inv_100_win"] * win_gate
    early_max = int(cfg.get("early_round_max", 6))
    if tel["fs_active"]:
        if (not dead) or rd >= 9:
            bonus += cfg["fs_act_imm"]
        bonus += cfg["fs_act_win"] * win_gate
        if 0 < int(tel.get("fs_first_round", 0)) <= early_max:
            bonus += cfg.get("fs_early_win", 0.0) * win_gate
        fs_cap = float(cfg.get("fs_layer_cap", 200.0))
        bonus += cfg["fs_layer_k"] * min(float(tel["fs_max_layers"]), fs_cap) * (0.25 + 0.75 * win_gate)
        if tel["fs_max_layers"] >= 30.0:
            bonus += cfg.get("fs_30_win", 0.0) * win_gate
        if tel["fs_max_layers"] >= 60.0:
            bonus += cfg.get("fs_60_win", 0.0) * win_gate
        if tel["fs_max_layers"] >= 100.0:
            bonus += cfg["fs_100_win"] * win_gate
        if tel["fs_max_layers"] >= 180.0:
            bonus += cfg["fs_180_win"] * win_gate
    if tel["mir_active"]:
        if (not dead) or rd >= 9:
            bonus += cfg["mir_act_imm"]
        bonus += cfg["mir_act_win"] * win_gate
        if 0 < int(tel.get("mir_first_round", 0)) <= early_max:
            bonus += cfg.get("mir_early_win", 0.0) * win_gate
        mir_cap = float(cfg.get("mir_layer_cap", 200.0))
        bonus += cfg["mir_layer_k"] * min(float(tel["mir_max_layers"]), mir_cap) * (0.25 + 0.75 * win_gate)
        if tel["mir_max_layers"] >= 60.0:
            bonus += cfg.get("mir_60_win", 0.0) * win_gate
        if tel["mir_max_layers"] >= 100.0:
            bonus += cfg["mir_100_win"] * win_gate
        if tel["mir_max_layers"] >= 180.0:
            bonus += cfg.get("mir_180_win", 0.0) * win_gate

    if tel["fs_max_layers"] >= 120.0 and tel["mir_max_layers"] >= 120.0:
        bonus += cfg.get("dual_meter_120_win", 0.0) * win_gate
    if tel["fs_max_layers"] >= 60.0 and tel["mir_max_layers"] >= 60.0:
        bonus += cfg.get("dual_meter_60_win", 0.0) * win_gate

    if tel["trinity_count"] >= 3:
        bonus += cfg["trinity3_win"] * win_gate
    elif tel["trinity_count"] >= 2:
        bonus += cfg["trinity2_win"] * win_gate

    gold_b = min(cfg["gold_cap"], max(0.0, (float(tel["peak_gold"]) - 16.0) * cfg["gold_slope"]))
    bonus += gold_b * (0.25 + 0.75 * win_gate)
    ref_b = min(cfg["refresh_cap"], max(0.0, (float(tel["total_refreshes"]) - 20.0) * 0.12))
    bonus += ref_b * win_gate
    if win:
        if tel["min_hp"] <= 10.0:
            bonus += cfg["clutch10_win"]
        if tel["min_hp"] <= 5.0:
            bonus += cfg["clutch5_win"]
    hs_b = min(cfg["hidsum_cap"], max(0.0, (float(tel["hidSum"]) - 350.0) / 50.0) * cfg["hidsum_per50"])
    bonus += hs_b * (0.3 + 0.7 * win_gate)

    # 2. 变形同构体专精与跨干员/跨盟约多样性奖励
    n_fresh = min(4, int(tel.get("morph_paired_fresh", 0)))
    n_dist = int(tel.get("morph_distinct_carriers", 0))
    n_t56 = min(3, int(tel.get("morph_t56_carriers", 0)))
    n_t6 = min(2, int(tel.get("morph_t6_carriers", 0)))
    n_bag = int(tel.get("morph_bag_left", 0))
    n_unp = int(tel.get("morph_unpaired_board", 0))
    extra_covs = min(4, max(0, int(tel.get("active_covenants", 0)) - 4))

    morph_pos = 0.0
    morph_pos += cfg["morph_fresh_w"] * n_fresh
    if n_dist >= 3:
        morph_pos += cfg["morph_multi3_w"]
    elif n_dist >= 2:
        morph_pos += cfg["morph_multi2_w"]
    morph_pos += cfg["morph_t56_w"] * n_t56 + cfg["morph_t6_w"] * n_t6
    morph_pos += cfg["morph_cov_extra_w"] * extra_covs

    # EMA 逆频新颖度奖励（驱散 Top 4 干员与 Top 3 盟约垄断）
    recs = tel.get("morph_carrier_records") or ()
    seen_ops: list[str] = []
    seen_bonds: list[str] = []
    for rec in recs:
        bid = rec["base_id"]
        if bid not in seen_ops:
            seen_ops.append(bid)
        for fb in rec.get("fresh_bonds") or ():
            if fb not in seen_bonds:
                seen_bonds.append(fb)
    if tracker is not None:
        op_nov_sum = sum(tracker.op_novelty(op) for op in seen_ops[:4])
        bond_nov_sum = sum(tracker.bond_novelty(b) for b in seen_bonds[:4])
    else:
        op_nov_sum = float(min(4, len(seen_ops)))
        bond_nov_sum = float(min(4, len(seen_bonds)))
    morph_pos += cfg["morph_op_nov_w"] * op_nov_sum + cfg["morph_bond_nov_w"] * bond_nov_sum

    # 动态 EMA 垄断软阻尼（零硬编码干员名，且保底 morph_pos >= 0，不伤及基础胜率收益）
    crowd_pen = 0.0
    if tracker is not None and tracker.updates >= 2:
        for op in seen_ops[:4]:
            p_op = tracker.op_share(op)
            if p_op > 0.055:
                crowd_pen += cfg.get("morph_op_crowd_pen", 0.0) * min(p_op - 0.055, 0.20) * 10.0
        for b in seen_bonds[:4]:
            p_b = tracker.bond_share(b)
            if p_b > 0.14:
                crowd_pen += cfg.get("morph_bond_crowd_pen", 0.0) * min(p_b - 0.14, 0.20) * 10.0
    morph_pos = max(0.0, morph_pos - crowd_pen)

    bonus += morph_pos * win_gate
    bonus -= cfg["morph_bag_pen"] * n_bag + cfg["morph_unpaired_pen"] * n_unp

    total = float(r_base + bonus)
    if not math.isfinite(total):
        return 0.0
    return total


def _shannon_entropy(counter: Counter[str]) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in counter.values():
        if c > 0:
            p = c / tot
            h -= p * math.log2(p)
    return h


def summarize_damaztic_telemetry(
    rows: list[dict[str, Any]],
    preset: str = "damaztic_explore_v1",
    tracker: MorphDiversityTracker | None = None,
) -> dict[str, Any]:
    """汇总血狼通用指标 + 变形同构体穿戴效率与干员/盟约多样性完整面板。"""
    base = summarize_telemetry(rows, preset="gambler_multiband_v1")
    n = max(1, len(rows))
    avg_dm_r = float(np.mean([compute_damaztic_reward(r, preset, tracker) for r in rows])) if rows else 0.0

    worn_avg = float(np.mean([r["morph_worn_board"] for r in rows])) if rows else 0.0
    paired_avg = float(np.mean([r["morph_paired_fresh"] for r in rows])) if rows else 0.0
    bag_avg = float(np.mean([r["morph_bag_left"] for r in rows])) if rows else 0.0
    unp_avg = float(np.mean([r["morph_unpaired_board"] for r in rows])) if rows else 0.0
    multi2 = sum(1 for r in rows if r["morph_distinct_carriers"] >= 2) / n
    multi3 = sum(1 for r in rows if r["morph_distinct_carriers"] >= 3) / n
    avg_covs = float(np.mean([r["active_covenants"] for r in rows])) if rows else 0.0

    op_base_cnt: Counter[str] = Counter()
    op_name_cnt: Counter[str] = Counter()
    bond_cnt: Counter[str] = Counter()
    tot_paired = 0
    tot_t56 = 0
    tot_t6 = 0
    for r in rows:
        for rec in r.get("morph_carrier_records") or ():
            tot_paired += 1
            if rec["tier"] >= 5:
                tot_t56 += 1
            if rec["tier"] >= 6:
                tot_t6 += 1
            op_base_cnt[rec["base_id"]] += 1
            op_name_cnt[rec["name"]] += 1
            for fb in rec.get("fresh_bonds") or ():
                bond_cnt[ALL_BOND_CN.get(fb, fb)] += 1

    top4_share = sum(c for _, c in op_base_cnt.most_common(4)) / max(1, tot_paired)
    top3_bond_share = sum(c for _, c in bond_cnt.most_common(3)) / max(1, sum(bond_cnt.values()))
    t56_share = tot_t56 / max(1, tot_paired)
    t6_share = tot_t6 / max(1, tot_paired)

    fs_60_rate = sum(1 for r in rows if float(r.get("fs_max_layers", 0.0)) >= 60.0) / n
    fs_100_rate = sum(1 for r in rows if float(r.get("fs_max_layers", 0.0)) >= 100.0) / n
    mir_60_rate = sum(1 for r in rows if float(r.get("mir_max_layers", 0.0)) >= 60.0) / n
    mir_100_rate = sum(1 for r in rows if float(r.get("mir_max_layers", 0.0)) >= 100.0) / n
    dual_60_rate = sum(
        1 for r in rows if float(r.get("fs_max_layers", 0.0)) >= 60.0 and float(r.get("mir_max_layers", 0.0)) >= 60.0
    ) / n
    dual_120_rate = sum(
        1 for r in rows if float(r.get("fs_max_layers", 0.0)) >= 120.0 and float(r.get("mir_max_layers", 0.0)) >= 120.0
    ) / n

    base.update(
        {
            "dm_R": round(avg_dm_r, 3),
            "fs_60_rate": round(fs_60_rate, 4),
            "fs_100_rate": round(fs_100_rate, 4),
            "mir_60_rate": round(mir_60_rate, 4),
            "mir_100_rate": round(mir_100_rate, 4),
            "dual_meter_60_rate": round(dual_60_rate, 4),
            "dual_meter_120_rate": round(dual_120_rate, 4),
            "morph_worn_avg": round(worn_avg, 2),
            "morph_paired_avg": round(paired_avg, 2),
            "morph_bag_waste_avg": round(bag_avg, 2),
            "morph_unpaired_avg": round(unp_avg, 2),
            "morph_multi2_rate": round(multi2, 4),
            "morph_multi3_rate": round(multi3, 4),
            "morph_t56_share": round(t56_share, 4),
            "morph_t6_share": round(t6_share, 4),
            "avg_active_covs": round(avg_covs, 2),
            "unique_carriers": len(op_base_cnt),
            "carrier_entropy": round(_shannon_entropy(op_base_cnt), 3),
            "top4_carrier_share": round(top4_share, 4),
            "top3_bond_share": round(top3_bond_share, 4),
            "top_carriers": op_name_cnt.most_common(20),
            "top_morph_bonds": bond_cnt.most_common(15),
        }
    )
    return base


def load_damaztic_run(
    run_dir: Path,
    catalog: MorphCatalog,
    preset: str = "damaztic_explore_v1",
    tracker: MorphDiversityTracker | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gj = json.loads((run_dir / "games.json").read_text(encoding="utf-8"))
    tok_meta = json.loads((run_dir / "tok.json").read_text(encoding="utf-8"))
    ti_w, tf_w, t_tot = int(tok_meta["TI"]), int(tok_meta["TF"]), int(tok_meta["T"])
    tn = np.fromfile(run_dir / "tn.u8", dtype=np.uint8).astype(np.int64)
    toff = np.concatenate([[0], np.cumsum(tn)])
    ti = np.memmap(run_dir / "ti.i16", dtype=np.int16, mode="r", shape=(t_tot, ti_w))
    tf = np.memmap(run_dir / "tf.f16", dtype=np.float16, mode="r", shape=(t_tot, tf_w))
    rows = [
        extract_damaztic_telemetry(g, catalog, ti=ti, tf=tf, toff=toff)
        for g in gj["games"]
        if not g.get("err")
    ]
    return rows, summarize_damaztic_telemetry(rows, preset=preset, tracker=tracker)
