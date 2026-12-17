"""
===============================================================================
军哥（血狼破军）爱好特化强化学习环境封装（JungeStrongholdEnv）
===============================================================================
严格继承校准版 StrongholdRLEnv：
  - 100% 保持原游戏物理、2119 维观测、56 维动作掩码与全部规则不变；
  - 仅在 step() 叠加防刷分、单调里程碑 + 结果门控的「军哥偏好奖励塑形」：
      1. 策略爱好：狂爱复奏(band_bonus) / 坎诺特(band_cannot) / 老鲤(band_lmlee) 与经济策，重罚 40 血纯乌龟歌利亚(band_sarkazb)；
      2. 极速高本：鼓励健康冲 5 本、捅穿 6 本抢 T5/T6 真神（带存活与 R14 结果门控防裸升送死）；
      3. 电表倒转：理财玩偶/储蓄罐/人事部文档/拟态物质 + 投资人/远见/奇迹三位一体单调里程碑 + 单回合高资金峰值与总周转；
      4. 高上限斩杀：放大 R15 隐秘核心斩杀大奖 + 220/300/420 高叠层奖 + 莱塔尼亚/谢拉格/叙拉古/炎非垄断阵营通关加成。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# 确保能导入同级或上级 stronghold_rl_ai
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "stronghold_rl_ai", _HERE.parent.parent / "stronghold_rl_ai"):
    if (_cand / "env.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

from env import (  # noqa: E402
    ACT_BUY_START,
    ACT_REFRESH,
    ACT_SELL_START,
    ACT_UPGRADE,
    BENCH_CAPACITY,
    SHOP_SLOTS,
    StrongholdRLEnv,
)

# 军哥最爱策略分组
JUNGE_GREED_STRATS: dict[str, tuple[float, float]] = {
    # (Turn0 即时轻引导, R14 通关终局大奖)
    "band_bonus": (0.95, 4.5),     # 复奏·二重奏
    "band_cannot": (0.85, 4.0),    # 坎诺特·利滚利
    "band_lmlee": (0.75, 4.0),     # 老鲤·得闲饮茶（R1-R2空城R3核爆15金）
}
JUNGE_ECON_STRATS: frozenset[str] = frozenset({
    "band_kjerag", "band_kjerag2", "band_sargon", "band_siracusa",
    "band_mlynar", "band_victoria", "band_smith", "band_closeout", "band_jesica",
})
JUNGE_V3_ECON_STRATS: frozenset[str] = frozenset({
    "band_kjerag", "band_kjerag2", "band_sargon", "band_mlynar", "band_closeout", "band_jesica",
})
JUNGE_V3_BORING_STRATS: frozenset[str] = frozenset({
    "band_weakness", "band_amiya", "band_ioleta",
})
JUNGE_V3_GREED_STRATS: dict[str, tuple[float, float, float]] = {
    # (Turn0 即时引导, R14 通关大奖, 败局削血系数)
    "band_bonus": (4.5, 9.0, 3.0),
    "band_cannot": (5.0, 9.5, 3.0),
    "band_lmlee": (5.5, 10.5, 3.5),
}
JUNGE_V3_DISLIKED_STRATS: dict[str, tuple[float, float]] = {
    "band_sarkazb": (-4.0, -4.0),
    "band_amedic": (-1.5, -1.0),
}
JUNGE_DISLIKED_STRATS: dict[str, tuple[float, float]] = {
    # (Turn0 即时扣分, 终局扣分)
    "band_sarkazb": (-1.60, -1.50),  # 40 血纯乌龟歌利亚
    "band_amedic": (-0.35, -0.25),   # 纯防守保姆奶
}

JUNGE_FINANCE_EQUIPS: dict[str, float] = {
    "见钱眼开玩偶": 0.40,
    "精打细算玩偶": 0.60,
    "驮兽储蓄罐": 0.35,
    "人事部文档": 0.90,
    "拟态物质": 0.45,
}

# 军哥规程版偏爱的非垄断阵营通关加成（打破维多利亚 64% 单调）
JUNGE_FACTION_CLEAR_BONUS: dict[str, float] = {
    "莱塔尼亚": 2.2,
    "谢拉格": 1.5,
    "叙拉古": 1.5,
    "炎": 1.5,
}

DEFAULT_JUNGE_CFG: dict[str, float] = {
    "strat_scale": 1.0,       # 策略爱好总倍率
    "level_scale": 1.0,       # 高本冲 5/6 本总倍率
    "econ_scale": 1.0,        # 电表/玩偶/峰值资金总倍率
    "r15_bonus": 6.5,         # R15 隐秘核心斩杀额外大奖
    "r14_clear_extra": 0.0,   # 精修可加码 R14 通关主导权
    "layer_scale": 1.0,       # 高叠层爆发门控奖倍率
    "faction_div_scale": 1.0, # 莱塔尼亚/谢/叙/炎多样化通关奖倍率
    "v3_mode": 0.0,           # >0 时启用对标 base_ret(65-90) 的 V3 血狼标度
    "v4_outcome_only": 0.0,   # >0 时启用纯结果门控精修（0 即时升本奖，败局 eq_gate=0）
    "lv4_clear_penalty": 0.0, # 终局停在 <=4 本扣分（打破 4 本稳赢局部最优）
    "boring_strat_pen": 0.0,  # Turn0 选默认纯战斗策轻扣分
}

JUNGE_PRESETS: dict[str, dict[str, float]] = {
    "v1": dict(DEFAULT_JUNGE_CFG),
    # Stage 2 精修：进一步稳住高胜率同时锁定军哥高本+策略+电表魂
    "v2_sharp": {
        **DEFAULT_JUNGE_CFG,
        "strat_scale": 1.15,
        "level_scale": 1.10,
        "econ_scale": 1.05,
        "r15_bonus": 7.5,
        "r14_clear_extra": 4.0,
        "layer_scale": 1.10,
        "faction_div_scale": 1.10,
    },
    # 强风格加压版（若 Stage 1 策略/冲本仍偏保守时启用）
    "v2_wild": {
        **DEFAULT_JUNGE_CFG,
        "strat_scale": 1.55,
        "level_scale": 1.45,
        "econ_scale": 1.35,
        "r15_bonus": 8.0,
        "r14_clear_extra": 2.5,
        "layer_scale": 1.25,
        "faction_div_scale": 1.25,
    },
    # Stage 3 V3 血狼标度：严格对标 base_ret(65-90) 且远低于 HL-Gauss 上限 243.7
    "v3_bloodwolf": {
        **DEFAULT_JUNGE_CFG,
        "strat_scale": 1.0,
        "level_scale": 1.0,
        "econ_scale": 1.6,
        "r15_bonus": 12.0,
        "r14_clear_extra": 0.0,
        "layer_scale": 1.5,
        "faction_div_scale": 2.0,
        "v3_mode": 1.0,
        "lv4_clear_penalty": 5.0,
        "boring_strat_pen": 0.8,
    },
    # Stage 4 V3 精修版：锁死军哥魂的同时追加 R14 主导权拉高胜率
    "v3_polish": {
        **DEFAULT_JUNGE_CFG,
        "strat_scale": 1.0,
        "level_scale": 1.0,
        "econ_scale": 1.6,
        "r15_bonus": 12.0,
        "r14_clear_extra": 8.0,
        "layer_scale": 1.5,
        "faction_div_scale": 2.0,
        "v3_mode": 1.0,
        "lv4_clear_penalty": 4.0,
        "boring_strat_pen": 0.8,
    },
    # Stage 4b 纯结果门控精修：0 即时升本奖，仅赢下 R14 才发高本/经济/叠层/阵营大奖
    "v4_outcome_polish": {
        **DEFAULT_JUNGE_CFG,
        "strat_scale": 1.0,
        "level_scale": 1.0,
        "econ_scale": 1.0,
        "r15_bonus": 16.0,
        "r14_clear_extra": 18.0,
        "layer_scale": 1.5,
        "faction_div_scale": 2.0,
        "v3_mode": 1.0,
        "v4_outcome_only": 1.0,
        "lv4_clear_penalty": 3.0,
        "boring_strat_pen": 0.8,
    },
}


def resolve_junge_cfg(preset: str = "v1", overrides: dict[str, float] | None = None) -> dict[str, float]:
    cfg = dict(JUNGE_PRESETS.get(preset, DEFAULT_JUNGE_CFG))
    if overrides:
        for k, v in overrides.items():
            if k in cfg:
                cfg[k] = float(v)
    return cfg


class JungeStrongholdEnv(StrongholdRLEnv):
    """军哥爱好特化强化学习环境：不改任何游戏规则/观测/掩码，仅叠加防刷分偏好奖励与完整遥测。"""

    def __init__(
        self,
        *args: Any,
        junge_preset: str = "v1",
        junge_cfg: dict[str, float] | None = None,
        shaping_enabled: bool = True,
        **kwargs: Any,
    ) -> None:
        self.junge_preset = str(junge_preset or "v1")
        self.junge_cfg = resolve_junge_cfg(self.junge_preset, junge_cfg)
        self.shaping_enabled = bool(shaping_enabled)
        self._reset_junge_trackers()
        super().__init__(*args, **kwargs)

    def _reset_junge_trackers(self) -> None:
        self._jg_peak_gold: int = 0
        self._jg_total_spent: int = 0
        self._jg_total_sells: int = 0
        self._jg_free_refreshes_used: int = 0
        self._jg_min_hp: int = 999
        self._jg_inv_active: bool = False
        self._jg_fs_active: bool = False
        self._jg_mir_active: bool = False
        self._jg_inv_step10: int = 0
        self._jg_fs_step10: int = 0
        self._jg_mir_step20: int = 0
        self._jg_inv100_done: bool = False
        self._jg_fs80_done: bool = False
        self._jg_fs150_done: bool = False
        self._jg_mir100_done: bool = False
        self._jg_max_inv: int = 0
        self._jg_max_fs: int = 0
        self._jg_max_mir: int = 0
        self._jg_gold_milestones_done: set[int] = set()
        self._jg_high_merge_bonus_total: float = 0.0
        self._jg_lv5_round: int = 0
        self._jg_lv6_round: int = 0

    def reset(self, *, seed: int | None = None):
        self._reset_junge_trackers()
        obs, info = super().reset(seed=seed)
        return obs, info

    def step(self, action: int):
        was_strat_pick = bool(self.in_strategy_pick)
        was_placement = bool(self.in_placement_phase)
        level_before = int(self.level)
        money_before = int(self.money)
        elites_before = int(self.total_elites_merged)
        free_ref_before = int(self.free_refreshes)

        bought_card_name: str | None = None
        bought_card_kind: str | None = None
        if (not was_strat_pick) and (not was_placement) and (ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS):
            slot_i = action - ACT_BUY_START
            if slot_i < len(self.shop) and not self.shop[slot_i].bought:
                bought_card_name = self.shop[slot_i].name
                bought_card_kind = self.shop[slot_i].kind

        sold_op_name: str | None = None
        sold_op_elite: bool = False
        if (not was_strat_pick) and (not was_placement) and (ACT_SELL_START <= action < ACT_SELL_START + BENCH_CAPACITY):
            b_idx = action - ACT_SELL_START
            if b_idx < len(self.bench):
                sold_op_name = self.bench[b_idx].spec.name
                sold_op_elite = bool(self.bench[b_idx].elite)

        obs, base_reward, done, truncated, info = super().step(action)

        # ── 遥测更新（不触碰任何游戏状态）──
        if not self.in_strategy_pick:
            if self.money > self._jg_peak_gold:
                self._jg_peak_gold = int(self.money)
            if self.hp > 0 and self.hp < self._jg_min_hp:
                self._jg_min_hp = int(self.hp)
            if self.level >= 5 and self._jg_lv5_round == 0:
                self._jg_lv5_round = int(self.round_num)
            if self.level >= 6 and self._jg_lv6_round == 0:
                self._jg_lv6_round = int(self.round_num)

        if (not was_strat_pick) and (not was_placement):
            if (ACT_BUY_START <= action < ACT_BUY_START + SHOP_SLOTS) or action in (ACT_UPGRADE, ACT_REFRESH):
                spent = money_before - int(self.money)
                if spent > 0:
                    self._jg_total_spent += spent
            if ACT_SELL_START <= action < ACT_SELL_START + BENCH_CAPACITY:
                self._jg_total_sells += 1
            if action == ACT_REFRESH and free_ref_before > 0:
                self._jg_free_refreshes_used += 1

        cfg = self.junge_cfg
        is_v3 = cfg.get("v3_mode", 0.0) > 0.5
        is_v4 = cfg.get("v4_outcome_only", 0.0) > 0.5
        bonus = 0.0

        # 三位一体（投资人/远见/奇迹）只读激活/叠层跟踪 + 塑形奖励（避免重复计算 _covenant_counts）
        if not self.in_strategy_pick:
            all_c = self._covenant_counts()
            act_c = dict(self._active_covenants(all_c))
            e_sc_t = cfg["econ_scale"]

            if "投资人" in act_c:
                if not self._jg_inv_active:
                    self._jg_inv_active = True
                    if self.shaping_enabled:
                        bonus += (0.80 if is_v4 else (2.50 if is_v3 else 0.90)) * e_sc_t
                inv_l = int(self.layers.get("投资人", 0))
                if inv_l > self._jg_max_inv:
                    self._jg_max_inv = inv_l
                if self.shaping_enabled and (not is_v4):
                    step10 = min(8, inv_l // 10)
                    if step10 > self._jg_inv_step10:
                        bonus += 0.25 * (step10 - self._jg_inv_step10) * e_sc_t
                        self._jg_inv_step10 = step10
                    if inv_l >= 100 and not self._jg_inv100_done:
                        self._jg_inv100_done = True
                        bonus += (3.50 if is_v3 else 1.80) * e_sc_t

            if "远见" in act_c:
                if not self._jg_fs_active:
                    self._jg_fs_active = True
                    if self.shaping_enabled:
                        bonus += (0.40 if is_v4 else 0.70) * e_sc_t
                fs_l = int(self.layers.get("远见", 0))
                if fs_l > self._jg_max_fs:
                    self._jg_max_fs = fs_l
                if self.shaping_enabled and (not is_v4):
                    step10 = min(10, fs_l // 10)
                    if step10 > self._jg_fs_step10:
                        bonus += 0.20 * (step10 - self._jg_fs_step10) * e_sc_t
                        self._jg_fs_step10 = step10
                    if fs_l >= 80 and not self._jg_fs80_done:
                        self._jg_fs80_done = True
                        bonus += 1.00 * e_sc_t
                    if fs_l >= 150 and not self._jg_fs150_done:
                        self._jg_fs150_done = True
                        bonus += 2.00 * e_sc_t

            if "奇迹" in act_c:
                if not self._jg_mir_active:
                    self._jg_mir_active = True
                    if self.shaping_enabled:
                        bonus += (0.30 if is_v4 else 0.50) * e_sc_t
                mir_l = int(self.layers.get("奇迹", 0))
                if mir_l > self._jg_max_mir:
                    self._jg_max_mir = mir_l
                if self.shaping_enabled and (not is_v4):
                    step20 = min(7, mir_l // 20)
                    if step20 > self._jg_mir_step20:
                        bonus += 0.20 * (step20 - self._jg_mir_step20) * e_sc_t
                        self._jg_mir_step20 = step20
                    if mir_l >= 100 and not self._jg_mir100_done:
                        self._jg_mir100_done = True
                        bonus += 1.00 * e_sc_t

        if self.shaping_enabled:
            # 1. Turn 0 开局策略爱好
            if was_strat_pick and (not self.in_strategy_pick):
                sid = str(self.strategy_id or "")
                s_sc = cfg["strat_scale"]
                if is_v4:
                    v4_t0 = {"band_bonus": 3.5, "band_cannot": 4.0, "band_lmlee": 4.5}
                    if sid in v4_t0:
                        bonus += v4_t0[sid] * s_sc
                    elif sid in JUNGE_V3_ECON_STRATS:
                        bonus += 0.50 * s_sc
                    elif sid == "band_sarkazb":
                        bonus -= 5.0 * s_sc
                    elif sid == "band_amedic":
                        bonus -= 1.5 * s_sc
                    elif sid in JUNGE_V3_BORING_STRATS:
                        bonus -= cfg.get("boring_strat_pen", 0.0) * s_sc
                elif is_v3:
                    if sid in JUNGE_V3_GREED_STRATS:
                        bonus += JUNGE_V3_GREED_STRATS[sid][0] * s_sc
                    elif sid in JUNGE_V3_ECON_STRATS:
                        bonus += 0.60 * s_sc
                    elif sid in JUNGE_V3_DISLIKED_STRATS:
                        bonus += JUNGE_V3_DISLIKED_STRATS[sid][0] * s_sc
                    elif sid in JUNGE_V3_BORING_STRATS:
                        bonus -= cfg.get("boring_strat_pen", 0.0) * s_sc
                else:
                    if sid in JUNGE_GREED_STRATS:
                        bonus += JUNGE_GREED_STRATS[sid][0] * s_sc
                    elif sid in JUNGE_ECON_STRATS:
                        bonus += 0.30 * s_sc
                    elif sid in JUNGE_DISLIKED_STRATS:
                        bonus += JUNGE_DISLIKED_STRATS[sid][0] * s_sc

            # 2. 极速高本压制（v4_outcome_only 彻底归零即时升本奖，杜绝烂牌裸升送死）
            if self.level > level_before and (not is_v4):
                l_sc = cfg["level_scale"]
                if is_v3:
                    if self.level == 4 and self.round_num <= 7 and self.hp >= 4:
                        bonus += 1.20 * l_sc
                    elif self.level == 5 and self.hp >= 4 and len(self.board) >= 3:
                        bonus += (5.00 if self.round_num <= 10 else 3.50) * l_sc
                    elif self.level == 6 and self.hp >= 4 and len(self.board) >= 3:
                        bonus += (10.00 if self.round_num <= 13 else 7.50) * l_sc
                elif self.hp >= 5 and len(self.board) >= 3:
                    if self.level == 4 and self.round_num <= 7:
                        bonus += 0.35 * l_sc
                    elif self.level == 5:
                        bonus += (1.40 if self.round_num <= 10 else 1.00) * l_sc
                    elif self.level == 6:
                        bonus += (2.40 if self.round_num <= 13 else 1.80) * l_sc

            # 3. 理财神器 & 高本精锐/吉星/星极晋升激励
            e_sc = cfg["econ_scale"]
            if bought_card_kind == "equipment" and bought_card_name in JUNGE_FINANCE_EQUIPS:
                if bought_card_name != "精打细算玩偶" or self.round_num <= 11:
                    bonus += (0.30 if is_v4 else JUNGE_FINANCE_EQUIPS[bought_card_name]) * e_sc

            if (not is_v4) and (
                self.total_elites_merged > elites_before
                and self.level >= 4
                and self._jg_high_merge_bonus_total < 1.5
            ):
                add_m = 0.25 * e_sc
                if self.strategy_id == "band_bonus" or bought_card_name == "星极":
                    add_m = 0.35 * e_sc
                add_m = min(add_m, 1.5 - self._jg_high_merge_bonus_total)
                self._jg_high_merge_bonus_total += add_m
                bonus += add_m

            if (not is_v4) and sold_op_name == "吉星" and sold_op_elite:
                bonus += 0.50 * e_sc

            # 4. 峰值资金里程碑（v4_outcome_only 关闭局内金币刷分，仅靠终局通关门控）
            if (not self.in_strategy_pick) and (not is_v4):
                gold_ms = ((14, 0.35), (18, 0.60), (22, 0.90), (26, 1.20), (30, 1.50)) if is_v3 else ((14, 0.25), (18, 0.45), (22, 0.65), (26, 0.85))
                for gm, gv in gold_ms:
                    if self.money >= gm and gm not in self._jg_gold_milestones_done:
                        self._jg_gold_milestones_done.add(gm)
                        bonus += gv * e_sc

        # ── 终局结算：结果门控大奖 + 完整军哥遥测写入 info ──
        if done:
            bc_end = self._covenant_counts(self.board)
            top_core = max(self.catalog.core_covenants, key=lambda c: (bc_end.get(c, 0), self.layers.get(c, 0)))
            core_layers = int(self.layers.get(top_core, 0))
            cleared_r14 = bool(info.get("cleared", False))
            cleared_r15 = bool(info.get("r15_boss_cleared", False))
            r14_dmg = max(0.0, min(1.0, float(info.get("r14_boss_dmg_ratio", 0.0) or 0.0)))
            eq_gate = 1.0 if cleared_r14 else (0.0 if is_v4 else ((0.25 if is_v3 else 0.35) * r14_dmg))

            if self.shaping_enabled:
                sid = str(self.strategy_id or "")
                s_sc = cfg["strat_scale"]
                l_sc = cfg["level_scale"]
                e_sc = cfg["econ_scale"]

                # R14 额外通关权
                if cleared_r14 and cfg["r14_clear_extra"] > 0.0:
                    bonus += cfg["r14_clear_extra"]

                # R15 隐秘核心斩杀大奖
                if cleared_r15:
                    bonus += cfg["r15_bonus"]

                # 策略终局结果门控奖（防送死刷 Turn0 分）
                if is_v4:
                    v4_win = {"band_bonus": 10.0, "band_cannot": 10.5, "band_lmlee": 11.5}
                    if sid in v4_win and cleared_r14:
                        bonus += v4_win[sid] * s_sc
                    elif sid in JUNGE_V3_ECON_STRATS and cleared_r14:
                        bonus += 2.0 * s_sc
                    elif sid == "band_sarkazb":
                        bonus -= 5.0 * s_sc
                    elif sid == "band_amedic":
                        bonus -= 1.0 * s_sc
                elif is_v3:
                    if sid in JUNGE_V3_GREED_STRATS:
                        _, win_b, dmg_b = JUNGE_V3_GREED_STRATS[sid]
                        bonus += (win_b if cleared_r14 else r14_dmg * dmg_b) * s_sc
                    elif sid in JUNGE_V3_ECON_STRATS and cleared_r14:
                        bonus += 2.0 * s_sc
                    elif sid in JUNGE_V3_DISLIKED_STRATS:
                        bonus += JUNGE_V3_DISLIKED_STRATS[sid][1] * s_sc
                else:
                    if sid in JUNGE_GREED_STRATS:
                        win_b = JUNGE_GREED_STRATS[sid][1]
                        bonus += (win_b if cleared_r14 else r14_dmg * 1.5) * s_sc
                    elif sid in JUNGE_ECON_STRATS and cleared_r14:
                        bonus += 1.2 * s_sc
                    elif sid in JUNGE_DISLIKED_STRATS:
                        bonus += JUNGE_DISLIKED_STRATS[sid][1] * s_sc

                # 终局高本结果门控大奖 + 4 本龟缩轻罚
                if self.level >= 6:
                    bonus += (18.0 if is_v4 else (14.0 if is_v3 else 3.6)) * eq_gate * l_sc
                elif self.level == 5:
                    bonus += (6.0 if is_v4 else (5.0 if is_v3 else 1.4)) * eq_gate * l_sc
                elif cfg.get("lv4_clear_penalty", 0.0) > 0.0:
                    bonus -= cfg["lv4_clear_penalty"] * l_sc

                # 终局总资金周转门控奖 + 投资人通关奖
                spend_th = 130 if is_v3 else 140
                if self._jg_total_spent > spend_th:
                    spend_cap = 4.0 if is_v4 else (4.5 if is_v3 else 2.2)
                    spend_b = min(spend_cap, ((self._jg_total_spent - spend_th) / 10.0) * (0.28 if is_v3 else 0.18))
                    bonus += spend_b * eq_gate * e_sc
                if is_v4 and cleared_r14 and self._jg_inv_active:
                    bonus += 3.0 * e_sc

                # 终局高叠层爆发门控奖
                lay_b = 0.0
                if core_layers >= 420:
                    lay_b = 3.0 if is_v4 else 2.6
                elif core_layers >= 300:
                    lay_b = 2.0 if is_v4 else 1.6
                elif core_layers >= 220:
                    lay_b = 1.0 if is_v4 else 0.8
                if lay_b > 0.0:
                    bonus += lay_b * eq_gate * cfg["layer_scale"]

                # 军哥偏爱非垄断阵营通关加成
                if cleared_r14 and top_core in JUNGE_FACTION_CLEAR_BONUS:
                    v4_fac = {"莱塔尼亚": 5.0, "谢拉格": 3.0, "叙拉古": 3.0, "炎": 3.0}
                    if is_v4:
                        bonus += v4_fac[top_core]
                    else:
                        bonus += JUNGE_FACTION_CLEAR_BONUS[top_core] * cfg["faction_div_scale"]

            info["junge_peak_gold"] = int(self._jg_peak_gold)
            info["junge_total_spent"] = int(self._jg_total_spent)
            info["junge_sells"] = int(self._jg_total_sells)
            info["junge_free_refreshes"] = int(self._jg_free_refreshes_used)
            info["junge_min_hp"] = int(self._jg_min_hp if self._jg_min_hp < 999 else self.hp)
            info["junge_inv_active"] = bool(self._jg_inv_active)
            info["junge_fs_active"] = bool(self._jg_fs_active)
            info["junge_mir_active"] = bool(self._jg_mir_active)
            info["junge_max_inv"] = int(self._jg_max_inv)
            info["junge_max_fs"] = int(self._jg_max_fs)
            info["junge_max_mir"] = int(self._jg_max_mir)
            info["junge_top_core"] = str(top_core)
            info["junge_core_layers"] = int(core_layers)
            info["junge_lv5"] = bool(self.level >= 5)
            info["junge_lv6"] = bool(self.level >= 6)
            info["junge_lv5_round"] = int(self._jg_lv5_round)
            info["junge_lv6_round"] = int(self._jg_lv6_round)

        return obs, float(base_reward + bonus), done, truncated, info
