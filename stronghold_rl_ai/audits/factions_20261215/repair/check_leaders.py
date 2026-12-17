"""Run both six-unit teams against every leader twice with identical combat seeds."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

RL = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RL))

from test_regulation_fixes import DATA, SIRACUSA, VICTORIA, new_game
import combat_sim as cs
import env


def exercise():
    modes = ["mode_single_20", *json.loads((DATA / "garrison_spawns.json").read_bytes())["buffs"]]
    counts = Counter()
    for mode in modes:
        for team, faction, special in ((VICTORIA, "维多利亚", "band_victoria"),
                                       (SIRACUSA, "叙拉古", "band_siracusa")):
            for strategy in ("band_amiya", special):
                game = new_game(team, range(6), difficulty_mode=mode)
                game.hp = 12
                game.strategy_id = strategy
                if faction == "维多利亚":
                    for unit in game.board[:3]:
                        unit.equips = [env.EquipInst(game.catalog.equipments["维式重锤"])]
                if dict(game._active_covenants(game._covenant_counts())).get(faction) != 2:
                    raise RuntimeError(f"Incomplete roster: {team}")
                for rnd in (14, 15):
                    game.round_num = rnd
                    catalog = game.catalog.waves
                    for index, (_, actions, boss) in enumerate(catalog.groups_by_round[rnd]):
                        wave, preview = catalog._build_wave(rnd, actions, boss, 1.)
                        key, = (s.enemy.key for s in wave if s.enemy.is_boss)
                        arena = game.map_data.for_wave(wave)
                        game.map_data = arena
                        game.current_spawns, game.current_preview = wave, preview
                        units = game._build_buffed_combat_units()
                        plan = cs.TacticalPlacer.place(arena, units, posture="boss_push", has_flying=preview.has_flying)
                        kw = dict(game.build_combat_kwargs(), rng_seed=1000 * rnd + index)
                        one = cs.simulate_wave_combat(arena, plan.placed, wave, **kw)
                        two = cs.simulate_wave_combat(arena, plan.placed, wave, **kw)
                        won = one.boss_kill_sec is not None
                        if not (len(plan.placed) == len(team) and one == two
                                and 0 <= one.killed <= one.total_enemies
                                and one.boss_total == 1 and not one.boss_leaks
                                and one.boss_killed == int(won) and (one.hp_damage < game.hp) == won
                                and one.duration_sec <= 120 + game.hp
                                and one.overtime_damage == max(0, math.floor(one.duration_sec - 120))
                                and (not won or one.boss_kill_sec == one.duration_sec)
                                and 0. <= one.boss_hp_remaining <= one.boss_hp_total
                                and (one.boss_hp_remaining == 0.) == won):
                            raise ValueError((mode, faction, strategy, rnd, key, one, two))
                        counts[mode] += 1
        print(mode, counts[mode], "paired checks", flush=True)
    if any(counts[mode] != 64 for mode in modes) or len(modes) != 5:
        raise ValueError(f"Unexpected leader coverage {counts}")
    print(sum(counts.values()), "deterministic pairs passed")


if __name__ == "__main__":
    exercise()
