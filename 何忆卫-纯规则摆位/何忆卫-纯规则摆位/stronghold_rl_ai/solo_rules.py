"""Pure-rule solo player and standalone board planner (no neural runtime)."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from combat_sim import FACINGS, MapData, PlacedUnit, TacticalPlacer, compute_attack_cells
from env import (
    ACT_END_BALANCED, ACT_PICK_STRAT_START, ACT_UPGRADE, BOARD_COLS, BOARD_ROWS, EquipInst,
    MAX_DEPLOY_CAP, MAX_EQUIPS_PER_UNIT, NON_ELITE_EQUIPS, STRAT_META,
    StrongholdRLEnv, UnitInst,
)
from rule_placement import DEFAULT_TRIALS, Cell, RulePlan, plan_placement
from rule_policy import StrongholdRulePolicy


# A standard match bans five of the ten factions. Six preferences suffice.
_FACTIONS = ("维多利亚", "谢拉格", "炎", "叙拉古", "乌萨斯", "伊比利亚")
_STRATEGIES = (
    "band_ioleta", "band_weakness", "band_amedic", "band_amiya", "band_siracusa",
    "band_pith", "band_smith", "band_sarkazb", "band_victoria", "band_bonus",
    "band_cannot", "band_kjerag", "band_mlynar", "band_lmlee", "band_sargon",
)


class SoloRulePolicy(StrongholdRulePolicy):
    """Use the existing legal shop actions, with a solo-specific upgrade tempo."""

    def __init__(self, *, trials: int = DEFAULT_TRIALS):
        super().__init__()
        self.trials = trials
        self.last_plan: RulePlan | None = None

    def reset_episode_state(self) -> None:
        super().reset_episode_state()
        self.last_plan = None

    @staticmethod
    def _solo_target(env: StrongholdRLEnv) -> str | None:
        # Never override a manual focus or guess a faction from an incomplete
        # live ban screen. The base policy can instead follow cards in hand.
        if env.difficulty_mode != "mode_single_20" or env.focus_faction or len(env.banned_core) != 5:
            return None
        return next((f for f in _FACTIONS if f not in env.banned_core), None)

    def _resolve_primary_faction(self, env: StrongholdRLEnv) -> str:
        target = self._solo_target(env)
        if not target:
            return super()._resolve_primary_faction(env)
        self._locked_faction = target
        return target

    def _pick_strategy(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        target = self._solo_target(env)
        if not target:
            return super()._pick_strategy(env, mask)
        priority = {
            "维多利亚": ("band_amedic", "band_victoria", "band_weakness", "band_pith",
                       "band_ioleta", "band_siracusa", "band_sarkazb"),
            "谢拉格": ("band_kjerag", "band_amedic"),
            "叙拉古": ("band_amiya", "band_ioleta", "band_siracusa"),
        }.get(target, ()) + _STRATEGIES
        for sid in priority:
            if sid in env.strategy_candidates:
                action = ACT_PICK_STRAT_START + env.strategy_candidates.index(sid)
                if action < len(mask) and mask[action]:
                    return action
        return super()._pick_strategy(env, mask)

    def _plan_rest(self, env, mask, primary, reserve):
        # Unlock T2/T3/T4 in time for their operators to stack. Promotions
        # remain a way to draw T5 while spending on pairs at level four.
        deadlines = (2, 4, 7)
        if (self._solo_target(env) and 1 <= env.level <= len(deadlines)
                and env.round_num >= deadlines[env.level - 1] and mask[ACT_UPGRADE]
                and not env.equip_bag):
            return ACT_UPGRADE, f"提升调度等级，提前解锁{primary}的{env.level + 1}阶干员"
        return super()._plan_rest(env, mask, primary, reserve)

    def _should_upgrade_now(self, env, mask, primary, reserve, scored_buys):
        if self._solo_target(env) and env.level >= 4 and primary not in ("谢拉格", "伊比利亚"):
            return False
        return super()._should_upgrade_now(env, mask, primary, reserve, scored_buys)

    def _pick_posture(self, env, mask):
        if env.enable_tile_placement and self._solo_target(env) and mask[ACT_END_BALANCED]:
            # The following phase chooses each tile. No posture is committed here.
            return ACT_END_BALANCED
        return super()._pick_posture(env, mask)

    def _build_v7_joint_plan(self, env: StrongholdRLEnv) -> dict[int, tuple[int, int]]:
        self.last_plan = plan_placement(
            env.map_data, env._pending_place_units, env.current_preview, env.round_num,
            catalog=env.catalog.waves, combat_kwargs=env.build_combat_kwargs() if self.trials else {},
            hp=env.hp, trials=self.trials,
        )
        return {i: (p.col, p.row) for i, p in enumerate(self.last_plan.placed)}


def make_env() -> StrongholdRLEnv:
    """Use the same solo-20 settings as the project's V8.4 evaluation."""
    return StrongholdRLEnv(
        difficulty_mode="mode_single_20", enable_v8_obs=True,
        stage2_focus_weight=0.60, upgrade_elite_gate=True, smooth_boss_reward=True,
        r14_primary_clear=True, stack_boss_reward=False, boss_hp_scale=1.0,
    )


def format_board(placed: Sequence[PlacedUnit], board: MapData, *,
                 locked: int = 0, reserved: set[Cell] | None = None) -> str:
    arrows = {"right": "→", "left": "←", "up": "↑", "down": "↓"}
    grid = [[" × " for _ in range(BOARD_COLS)] for _ in range(BOARD_ROWS)]
    for (col, row), tile in board.tiles.items():
        grid[row][col] = " H " if tile.is_high else " S " if tile.is_sealed_ground else " · "
    for col, row in reserved or ():
        grid[row][col] = " ? "
    legend = []
    for i, p in enumerate(placed, 1):
        label = f"{i:2d}{arrows[p.facing]}"
        grid[p.row][p.col] = label
        note = " [锁定]" if i <= locked else ""
        legend.append(f"{label} {p.unit.name}{'★' if p.unit.elite else ''} ({p.col},{p.row}){note}")
    return "\n".join(["     " + "   ".join(map(str, range(BOARD_COLS)))]
                     + [f"{i}  " + " ".join(line) for i, line in enumerate(grid)]
                     + ["  ".join(legend)])


def _unit(env: StrongholdRLEnv, token: str) -> UnitInst:
    name, *items = token.split("+")
    elite = name.endswith(("*", "★"))
    name = name.rstrip("*★")
    spec = env.catalog.operators.get(name)
    if not spec:
        raise ValueError(f"未找到干员 {name}")
    unit = UnitInst(spec=spec, elite=elite)
    if len(items) > MAX_EQUIPS_PER_UNIT:
        raise ValueError(f"{name} 最多装备 {MAX_EQUIPS_PER_UNIT} 件物品")
    for item in items:
        eq = env.catalog.equipments.get(item.rstrip("*★"))
        if not eq:
            raise ValueError(f"未找到装备 {item}")
        enhanced = item.endswith(("*", "★"))
        if enhanced and eq.name in NON_ELITE_EQUIPS:
            raise ValueError(f"{eq.name} 没有精锐版本")
        if eq.is_coin or eq.is_id_card or eq.name in {
            "人事部文档", "精打细算玩偶", "见钱眼开玩偶", "驮兽储蓄罐",
            "简易通讯机", "寻呼模块", "人事部记录", "拟态物质",
        }:
            raise ValueError(f"{eq.name} 是消耗品，不能作为穿戴装备")
        unit.equips.append(EquipInst(eq, elite=enhanced))
    return unit


def _manual_positions(env: StrongholdRLEnv, locks: list[str], occupied: list[str]):
    """Resolve one-based input indexes before sorting, including duplicate operators."""
    board = env.map_data
    units = env._build_buffed_combat_units()
    reserved: set[Cell] = set()
    fixed: list[PlacedUnit] = []
    used: set[int] = set()
    translations = {"上": "up", "下": "down", "左": "left", "右": "right"}

    def parse_cell(raw: str) -> Cell:
        col, _, row = raw.partition(",")
        if not (col.isdecimal() and row.isdecimal()):
            raise ValueError(f"坐标应写成 列,行，收到 {raw}")
        cell = (int(col), int(row))
        if cell not in board.tiles or cell in reserved:
            raise ValueError(f"格位 {raw} 不可用或重复")
        return cell

    for raw in occupied:
        reserved.add(parse_cell(raw))
    for entry in locks:
        index, _, position = entry.partition("=")
        pos, _, facing = position.rpartition(",")
        facing = translations.get(facing, facing)
        if not index.isdecimal() or not 1 <= int(index) <= len(env.board) or facing not in FACINGS:
            raise ValueError(f"锁位应写成 干员序号=列,行,方向，例如 1=2,3,上，收到 {entry}")
        i = int(index) - 1
        if i in used:
            raise ValueError(f"干员 {index} 不能重复锁定")
        cell = parse_cell(pos)
        unit = units[i]
        placed = TacticalPlacer.place_unit_at_cell(board, unit, *cell, fixed)
        if placed is None:
            raise ValueError(f"{unit.name} 不能部署在 {pos}")
        fixed.append(replace(
            placed, facing=facing,
            attack_cells=compute_attack_cells(*cell, unit.range_offsets, facing),
            skill_attack_cells=compute_attack_cells(*cell, unit.skill_range_offsets or unit.range_offsets, facing),
        ))
        used.add(i)
    remaining = TacticalPlacer.sort_units_for_placement([u for i, u in enumerate(units) if i not in used])
    return remaining, tuple(fixed), reserved


def main() -> None:
    parser = argparse.ArgumentParser(description="卫戍协议单人 20 难纯规则脚本。默认演示一局，提供 --units 可只计算站位。")
    parser.add_argument("--seed", type=int, default=42, help="演示对局种子")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS, help="每波试摆上限，0 表示只用地形评分")
    parser.add_argument("--list", choices=["maps", "units", "equipment", "strategies", "enemies"],
                        help="查询地图、干员、装备、策略或指定回合的敌人编号")
    parser.add_argument("--units", nargs="+", help="干员名，* 表示精锐，+ 连接装备")
    parser.add_argument("--map", dest="map_id", help="指定阵容的地图，如 m05")
    parser.add_argument("--round", dest="wave", type=int, choices=range(1, 16), help="指定阵容的回合，默认 14")
    parser.add_argument("--hp", type=int, help="指定阵容剩余生命，默认 26")
    parser.add_argument("--strategy", choices=sorted(STRAT_META), help="已选的开局策略 ID")
    parser.add_argument("--enemy", help="已知敌人 ID，留空则按回合预估")
    parser.add_argument("--lock", nargs="+", default=[], help="按输入顺序锁定干员，如 1=2,3,上 2=1,0,right")
    parser.add_argument("--occupied", nargs="+", default=[], help="避开未知占位，如 2,1 3,0")
    parser.add_argument("--layers", nargs="+", default=[], help="指定阵容的盟约层数，如 维多利亚=150")
    args = parser.parse_args()
    if args.trials < 0:
        parser.error("--trials 不能为负数")
    manual = any((args.map_id, args.wave, args.enemy, args.layers, args.hp is not None,
                  args.strategy, args.lock, args.occupied))
    if not args.list and not args.units and manual:
        parser.error("这些参数用于指定阵容，请同时提供 --units 和 --map")
    env = make_env()
    env.reset(seed=args.seed)
    args.wave = args.wave or 14
    if args.list:
        if args.list == "maps":
            for mid, m in sorted(env.catalog.maps.items()):
                print(mid, m.name)
        elif args.list == "strategies":
            for sid, meta in STRAT_META.items():
                print(sid, meta[1])
        elif args.list == "enemies":
            waves = env.catalog.waves
            for _, actions, boss in waves.groups_by_round[args.wave]:
                spawns, _ = waves._build_wave(args.wave, actions, boss, 1.)
                print("  ".join(dict.fromkeys(f"{s.enemy.key} {s.enemy.name}" for s in spawns)))
        else:
            items = env.catalog.operators if args.list == "units" else env.catalog.equipments
            print("  ".join(sorted(items)))
        return
    if args.units:
        if len(args.units) > MAX_DEPLOY_CAP:
            parser.error(f"单局最多部署 {MAX_DEPLOY_CAP} 人")
        if args.hp is not None:
            if args.hp < 1:
                parser.error("--hp 需为正数")
            env.hp = args.hp
        if args.strategy:
            env.strategy_id = args.strategy
        if args.enemy and not any(
            a["enemy"] == args.enemy
            for _, actions, _ in env.catalog.waves.groups_by_round[args.wave] for a in actions
        ):
            parser.error(f"未在第 {args.wave} 回合找到敌人 ID {args.enemy}")
        if args.map_id not in env.catalog.maps:
            parser.error("请用 --map 指定地图，可选 " + " ".join(sorted(env.catalog.maps)))
        env.map_data = env.catalog.maps[args.map_id]
        env.round_num = args.wave
        env.in_strategy_pick = False
        env.banned_core.clear()
        env.banned_add.clear()
        try:
            env.board = [_unit(env, t) for t in args.units]
            for pair in args.layers:
                key, _, value = pair.partition("=")
                if key not in env.layers or not value.isdecimal() or int(value) > 999:
                    raise ValueError(f"无效盟约层数 {pair}")
                env.layers[key] = int(value)
        except ValueError as exc:
            parser.error(str(exc))
        _, env.current_preview = env.catalog.waves.forecast_wave(args.wave, args.enemy)
        try:
            units, fixed, reserved = _manual_positions(env, args.lock, args.occupied)
        except ValueError as exc:
            parser.error(str(exc))
        plan = plan_placement(
            env.map_data, units, env.current_preview, args.wave,
            catalog=env.catalog.waves, combat_kwargs=env.build_combat_kwargs(),
            hp=env.hp, trials=args.trials, uncertain=not args.enemy, fixed=fixed, reserved=reserved,
        )
        if len(plan.placed) < len(units) + len(fixed):
            parser.error("当前地图没有足够的合法格位，请减少对应类型干员")
        print(f"{args.map_id} {env.map_data.name} R{args.wave} {plan.reason}，试摆 {plan.trials} 次")
        print(format_board(plan.placed, env.map_data, locked=len(fixed), reserved=reserved))
        return

    player = SoloRulePolicy(trials=args.trials)
    print(f"单人 20 难  种子 {args.seed}  {env.map_data.map_id} {env.map_data.name}")
    while not env.done:
        rnd = env.round_num
        action = player.select_action(env)
        _, _, _, _, info = env.step(action)
        if info["round_ended"]:
            print(f"\nR{rnd}  剩余生命 {env.hp}  漏怪 {env.last_combat.leaks}  主要阵营 {info['best_core_faction']}")
            print(format_board(env.last_placement.placed, env.map_data))
    r14 = "通关" if env.real_r14_cleared else ("未通关" if env.round_num >= 14 else "未到达")
    r15 = "击杀" if env.r15_boss_cleared else ("未击杀" if env.round_num >= 15 else "未到达")
    print(f"R14 {r14}  R15 隐藏首领{r15}")


if __name__ == "__main__":
    main()
