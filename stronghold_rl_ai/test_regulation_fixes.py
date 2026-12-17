"""Regressions for the V3_1_1 single-board combat and settlement rules."""
from collections import Counter
from dataclasses import replace
from itertools import cycle
from pathlib import Path
import unittest
from unittest.mock import patch

import combat_sim as cs
import env

DATA = Path(__file__).resolve().parent / "data"
CELLS = frozenset((x, y) for x in range(-1, 8) for y in range(4))
VICTORIA = ("维娜·维多利亚", "涤火杰西卡", "水灯心", "慕斯", "凯瑟琳", "白铁")
SIRACUSA = ("伺夜", "安洁莉娜", "铃兰", "斥罪", "复奏", "拉普兰德")
FOE = cs.EnemyTemplate("dummy", "靶", 1e7, 0., 0., 0., 0., 1., 0., False, 1, True)
UNIT = cs.CombatUnitSpec(
    name="测试", tier=3, elite=False, is_melee=False, is_healer=False, is_arts=False,
    atk=100., hp=5000., defense=0., res=0., interval=1., aspd=100., block=1, skill_factor=1.,
    regen_flat=0., no_heal=False, range_id="test", range_offsets=((1, 0),),
    priority_score=1., anti_air=True,
)


def placed(unit=UNIT, x=1, y=0, facing="right", cells=CELLS):
    return cs.PlacedUnit(unit, x, y, facing, False, cells, skill_attack_cells=cells)


def spawn(enemy=FOE, start=0., rnd=0, gate="upper"):
    return cs.EnemySpawn(start, gate, enemy, rnd)


def new_game(names, elites=(), **kw):
    kw.setdefault("difficulty_mode", "mode_single_20")
    e = env.StrongholdRLEnv(seed=7, **kw)
    e.reset(seed=7)
    e.in_strategy_pick = False
    e.strategy_id = "band_amiya"
    e.banned_core.clear()
    e.banned_add.clear()
    e.level = 6
    e.board = [env.UnitInst(e.catalog.operators[n], i in elites) for i, n in enumerate(names)]
    e.bench = []
    e.layers["叙拉古"] = e.layers["维多利亚"] = 100
    e.map_data = e.catalog.maps["m02"]
    return e


def settle(e, positions, **counts):
    e._pre_combat_ctx = e._prepare_pre_combat_ctx()
    formation = cs.TacticalPlacer.summarize_placements(e.map_data, positions)
    empty = cs.simulate_wave_combat(e.map_data, formation.placed, ())
    with patch.object(env, "simulate_wave_combat", return_value=replace(empty, **counts)):
        e._finalize_round_after_placement(formation)
    return e.layers["叙拉古"], e.layers.get("精准", 0)


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = cs.load_maps(DATA)["m02"]
        cls.waves = cs.WaveCatalog(DATA, "mode_single_20")

    def sim(self, units=(placed(),), spawns=(spawn(),), **kw):
        return cs.simulate_wave_combat(self.m, tuple(units), tuple(spawns), rng_seed=41, **kw)

    def hit(self, unit, *, active=True, **kw):
        u = replace(unit, periodic_skill_init_cd=0. if active else 50.)
        result = self.sim((placed(u),), max_time=0., **kw)
        self.assertEqual(result.unit_skill_casts, (int(active),))
        return result.boss_hp_total - result.boss_hp_remaining

    def test_ordinary_times_filter_preview_and_settlement(self):
        limits = (45, 45, 55, 55, 55, 70, 85, 85, 95, 95, 115, 115, 115)
        foe = replace(FOE, is_boss=False)
        for rnd, limit in enumerate(limits, 1):
            with self.subTest(rnd=rnd):
                group = [dict(enemy="enemy_1007_slime", count=2, pre=limit, interval=1)]
                spawns, preview = self.waves._build_wave(rnd, group, False, 1.)
                self.assertEqual(len(spawns), 1)
                self.assertEqual(preview.enemy_count, 1)
                self.assertEqual(preview.total_hp, spawns[0].enemy.hp)
                wave = [spawn(foe, t, rnd) for t in (0., limit, limit + .5)]
                r = self.sim((), wave)
                self.assertEqual((r.leaks, r.hp_damage, r.total_enemies, r.duration_sec), (2, 2, 2, limit))
                self.assertEqual(self.sim((), wave, max_time=10.).leaks, 1)

    def test_leader_routes_and_immunities(self):
        cnt = Counter()
        kinds = Counter()
        for rnd in (14, 15):
            for _, acts, is_boss in self.waves.groups_by_round[rnd]:
                wave, _ = self.waves._build_wave(rnd, acts, is_boss, 1.)
                lead, = (s for s in wave if s.enemy.is_boss)
                if rnd == 14:
                    cnt.update(lead.enemy.immune)
                kinds[len(lead.enemy.leader_route)] += 1
                for dt in (.5, .25):
                    result = self.sim((), (lead,), target_hp=5, dt=dt)
                    self.assertEqual((result.duration_sec, result.overtime_damage, result.hp_damage), (125., 5, 5))
                    self.assertEqual((result.leaks, result.boss_leaks, result.boss_killed), (0, 0, 0))
                    self.assertEqual(result.boss_hp_remaining, lead.enemy.hp)
                    self.assertIsNone(result.boss_kill_sec)
        self.assertEqual(kinds, {1: 11, 3: 5})
        self.assertEqual([cnt[k] for k in ("feared", "stun", "frozen", "palsy", "disarmedCombat")],
                         [10, 8, 8, 4, 5])

    def test_overtime_at_kill_or_lethal_tick(self):
        for rnd in (14, 15):
            for kill_at in (119., 120., 120.5, 121., 122.5, 123.):
                with self.subTest(rnd=rnd, kill_at=kill_at):
                    # Two attacks with a long cooldown. Late adds must not extend overtime.
                    u = replace(UNIT, interval=kill_at)
                    wave = (spawn(replace(FOE, hp=150), rnd=rnd), spawn(replace(FOE, is_boss=False), 125., rnd))
                    r = self.sim((placed(u),), wave, target_hp=3)
                    self.assertEqual(r.hp_damage, max(0, int(kill_at - 120)))
                    self.assertEqual(r.overtime_damage, r.hp_damage)
                    self.assertEqual(r.boss_kill_sec, kill_at if kill_at < 123 else None)
                    self.assertEqual(r.boss_killed, int(kill_at < 123))
                    self.assertEqual((r.leaks, r.total_enemies), (0, 1))
                    self.assertEqual(r.duration_sec, kill_at)

    def test_leaks_count_against_overtime_budget(self):
        wave = (spawn(rnd=14), spawn(replace(FOE, is_boss=False, speed=9., life_points=2), 3., 14))
        result = self.sim((), wave, target_hp=4)
        self.assertEqual((result.leaks, result.overtime_damage, result.hp_damage, result.duration_sec), (1, 2, 4, 122.))

    def test_clock_reaches_lethal_tick_even_between_steps(self):
        for dt in (.1, .3, .7, 1.2):
            r = self.sim((), (spawn(rnd=14),), target_hp=4, dt=dt)
            self.assertEqual((r.duration_sec, r.overtime_damage, r.hp_damage), (124., 4, 4))
        for bad in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.sim(dt=bad)

    def test_solo20_round_hp_is_not_abyss_hp(self):
        solo = self.waves
        abyss = cs.WaveCatalog(DATA, "mode_multi_abyss")
        self.assertEqual([x[1] for x in solo.round_buffs], [
            1.2, 1.44, 1.44, 1.728, 2.0736, 2.48832, 2.985984, 2.985984,
            3.73248, 4.6656, 5.59872, 6.718464, 7.726234, 8.885169, 9.595982,
        ])
        for rnd in (1, 3, 8, 13, 14, 15):
            unit = solo._build_enemy("enemy_1000_gopro_2", rnd, rnd >= 14)
            other = abyss._build_enemy("enemy_1000_gopro_2", rnd, rnd >= 14)
            self.assertAlmostEqual(unit.hp, 1700 * solo.round_buffs[rnd - 1][1])
            self.assertEqual((unit.atk, unit.speed), (other.atk, other.speed))
        self.assertAlmostEqual(other.hp, 1700 * 11.192754)
        self.assertEqual(solo._build_enemy("enemy_9013_acstmk", 14, True).hp, 4334000.)
        self.assertEqual(abyss._build_enemy("enemy_9013_acstmk", 14, True).hp, 6501000.)

    def test_solo20_enemies_excluded_from_specific_hp_buffs(self):
        solo = self.waves
        other = cs.WaveCatalog(DATA, "mode_multi_abyss")
        self.assertAlmostEqual(solo._build_enemy("enemy_1196_msfyin", 5, False).hp, 2 * 1.728)
        self.assertAlmostEqual(solo._build_enemy("enemy_1196_msfyin", 8, False).hp, 2 * 2.48832)
        self.assertAlmostEqual(solo._build_enemy("enemy_9023_acdums", 14, True).hp, 10 * 3.948964)
        self.assertAlmostEqual(solo._build_enemy("enemy_9023_acdums", 15, True, 100.).hp, 100 * 3.948964)
        self.assertAlmostEqual(other._build_enemy("enemy_9023_acdums", 15, True).hp, 10 * 11.192754)

    def test_normal_packs_and_overrides(self):
        for rnd in range(1, 14):
            packs = self.waves.groups_by_round[rnd]
            self.assertEqual(len(packs), 35 if rnd <= 7 else 56)
            keys = {g["key"] for g in self.waves.rounds_raw[str(rnd)]}
            self.assertEqual("enemy_1431_lrmzrd" in keys, rnd > 7)
            for _, acts, boss in packs:
                self.assertFalse(boss)
                self.assertTrue(all(a["enemy"] in self.waves.enemies_raw for a in acts))
        self.assertTrue(any(a["enemy"] == "enemy_1401_pogpro_2"
                            for _, acts, _ in self.waves.groups_by_round[13] for a in acts))
        self.assertEqual(self.waves.enemies_raw["enemy_10067_ftsjc"]["atk"], 400)

    def test_base_attack_times_damage_types_and_inactive_attacks(self):
        for key, interval in {"enemy_1270_nhstlk": 1.8, "enemy_1270_nhstlk_2": 1.8,
                              "enemy_1272_nhtank": 4.5, "enemy_1272_nhtank_2": 4.5,
                              "enemy_1275_dwlock_2": 4., "enemy_1283_sgkill": 3.}.items():
            unit = self.waves._build_enemy(key, 8, False)
            self.assertEqual((unit.interval, unit.attack_speed), (interval, 100.))
        self.assertTrue(self.waves._build_enemy("enemy_1041_lazerd", 8, False).arts)
        self.assertFalse(self.waves._build_enemy("enemy_1270_nhstlk", 8, False).arts)
        self.assertFalse(self.waves._build_enemy("enemy_1046_agent", 8, False).arts)
        self.assertEqual(self.waves._build_enemy("enemy_1042_frostd", 8, False).atk, 0.)

    def test_leader_stage_panels_and_independent_hp(self):
        for mode in ("mode_single_20", "mode_multi_abyss"):
            c = cs.WaveCatalog(DATA, mode)
            for key, atk, defense, res in (("enemy_1521_dslily", 480, 500, 40),
                                            ("enemy_9033_acdeer", 650, 500, 35),
                                            ("enemy_2124_dyjsfg", 655, 1000, 10)):
                leader = c._build_enemy(key, 14, True)
                self.assertAlmostEqual(leader.atk, atk * c.round_buffs[13][0])
                self.assertEqual((leader.defense, leader.res), (defense, res))
            self.assertTrue(c._build_enemy("enemy_9013_acstmk", 14, True).arts)
            self.assertEqual(c._build_enemy("enemy_9021_acduml", 14, True).attack_speed, 0.)
            self.assertEqual(c._build_enemy("enemy_9035_acspider", 14, True).hp,
                             4150000. if mode == "mode_single_20" else 6225000.)

    def leader(self, key, **kw):
        real = self.waves._build_enemy(key, 15 if key.endswith("_2") else 14, True)
        return replace(real, **(dict(atk=0., defense=0., res=0., hp=1e7) | kw))

    def test_spider_targets_current_hp_per_side_and_excludes_stealth(self):
        roster = [placed(replace(UNIT, hp=hp), x) for x, hp in enumerate((900., 800., 700., 150.))]
        for suffix, rnd, n in (("", 14, 2), ("_2", 15, 3)):
            enemy = self.leader("enemy_9035_acspider" + suffix, atk=800.)
            self.assertEqual(enemy.attack_range, 0.)
            self.assertTrue(enemy.can_target_at_range)
            wave = (spawn(enemy, rnd=rnd),)
            self.assertEqual(self.sim(roster, wave, max_time=0.).operator_deaths, n)
            hidden = [replace(p, unit=replace(p.unit, is_siracusa=True)) for p in roster]
            self.assertEqual(self.sim(hidden, wave, max_time=0., siracusa_stage=2).operator_deaths, 0)
            self.assertEqual(self.sim(hidden, wave, max_time=0., siracusa_stage=2,
                                      band_siracusa_6=True).operator_deaths, n)

    def test_focus_ramps_and_resets_on_new_target(self):
        enemy = self.leader("enemy_9017_achunt", atk=150., leader_route=((3.5, .5),))
        self.assertEqual((enemy.attack_speed, enemy.interval), (0., 4.5))
        units = (placed(replace(UNIT, hp=150., defense=50.), 1), placed(replace(UNIT, hp=200.), 3))
        # First victim at 0 and 5.625 seconds. Second victim at 8.5, then 14.125.
        for stop, expected in ((5.5, 0), (5.625, 1), (11.5, 1), (14.125, 2)):
            r = self.sim(units, (spawn(enemy, rnd=14),), dt=.125, max_time=stop)
            self.assertEqual(r.operator_deaths, expected, stop)

    def test_global_chord_defense_and_chain_targets(self):
        units = [placed(replace(UNIT, hp=290., defense=500.), x) for x in (6, 5, 1)]
        chord = self.leader("enemy_9021_acduml", atk=100.)
        self.assertEqual(self.sim(units, (spawn(chord, rnd=14),), max_time=0.).operator_deaths, 2)
        units = [placed(replace(UNIT, hp=150., defense=defense), x)
                 for x, defense in enumerate((60., 80., 0., 0.))]
        quintus = self.leader("enemy_1521_dslily", atk=200.)
        self.assertEqual(self.sim(units, (spawn(quintus, rnd=14),), max_time=0.).operator_deaths, 0)
        units = [placed(replace(UNIT, hp=800.), x) for x in range(4)]
        for suffix, expected in (("", 1), ("_2", 2)):
            chain = self.leader("enemy_9029_acfnc" + suffix, atk=1000.)
            self.assertEqual(self.sim(units, (spawn(chain, rnd=14),), max_time=0.).operator_deaths, expected)

    def test_columns_and_phase_changes(self):
        units = [placed(replace(UNIT, hp=100.), x, y) for x, y in ((6, 2), (6, 0), (0, 0))]
        deer = self.leader("enemy_9033_acdeer", atk=200.)
        self.assertEqual(self.sim(units, (spawn(deer, rnd=14),), max_time=0.).operator_deaths, 2)
        # The regulation stage overrides the regular enemy's damage reduction to 30%.
        deer = replace(deer, hp=190., atk=0.)
        self.assertAlmostEqual(self.sim((placed(),), (spawn(deer, rnd=14),), max_time=1.).boss_hp_remaining, 20.)
        armor = self.leader("enemy_9032_aclionk", hp=140., defense=25.)
        self.assertAlmostEqual(self.sim((placed(),), (spawn(armor, rnd=14),), max_time=1.).boss_hp_remaining, 15.)
        caster = placed(replace(UNIT, is_arts=True))
        wave = (spawn(replace(armor, hp=190.), rnd=14),)
        self.assertAlmostEqual(self.sim((caster,), wave, max_time=1.).boss_hp_remaining, 35.)

    def test_dodge_window_does_not_reduce_true_damage(self):
        enemy = self.leader("enemy_9035_acspider", hp=300.)
        wave = (spawn(enemy, rnd=14),)
        with patch.object(cs.random.Random, "random", return_value=0.):
            self.assertEqual(self.sim((placed(),), wave, max_time=2.).boss_hp_remaining, 200.)
            slow = placed(replace(UNIT, interval=16.))
            self.assertEqual(self.sim((slow,), wave, max_time=16.).boss_hp_remaining, 100.)
            v = replace(UNIT, periodic_skill_iv=60., periodic_skill_init_cd=0.,
                        periodic_skill_dur=20., skill_true_dmg=True)
            self.assertEqual(self.sim((placed(v),), wave, max_time=2.).boss_hp_remaining, 0.)

    def test_eel_shield_and_first_blocked_hit(self):
        for suffix, expected, hp in (("", 60., 150.), ("_2", 30., 175.)):
            eel = self.leader("enemy_9037_aceel" + suffix, atk=100., speed=.001,
                              leader_route=((2.5, .5), (6.5, .5), (.5, .5)))
            wave = (spawn(eel, rnd=14),)
            free = self.sim((placed(),), wave, max_time=0.)
            self.assertAlmostEqual(eel.hp - free.boss_hp_remaining, expected)
            held = self.sim((placed(replace(UNIT, hp=hp), 2),), wave, max_time=0.)
            self.assertAlmostEqual(eel.hp - held.boss_hp_remaining, 100.)
            self.assertEqual(held.operator_deaths, 1)

    def test_trample_cost_periodic_and_block_damage(self):
        self.assertAlmostEqual(self.waves._build_enemy("enemy_2124_dyjsfg", 14, True).speed, .15)
        enemy = self.leader("enemy_2124_dyjsfg", atk=100., speed=.001,
                            leader_route=((2.5, .5), (6.5, .5), (.5, .5)))
        self.assertEqual((enemy.block_cost(enemy.hp), enemy.block_cost(.4 * enemy.hp)), (3, 4))
        wave = (spawn(enemy, rnd=14),)
        for block, stop, deaths in ((2, 2., 0), (2, 2.5, 1), (3, 0., 1)):
            units = [placed(replace(UNIT, hp=100., block=block), 2)]
            self.assertEqual(self.sim(units, wave, max_time=stop).operator_deaths, deaths, (block, stop))
        for block, dealt in ((2, 50.), (3, 80.)):
            unit = placed(replace(UNIT, block=block), 2)
            self.assertAlmostEqual(self.sim((unit,), wave, max_time=0.).boss_hp_remaining, enemy.hp - dealt)

    def test_mode_specific_fixed_followers(self):
        for solo in (True, False):
            catalog = self.waves if solo else cs.WaveCatalog(DATA, "mode_multi_abyss")
            groups = {}
            for _, acts, boss in catalog.groups_by_round[14]:
                wave, _ = catalog._build_wave(14, acts, boss, 1.)
                leader, = (s.enemy for s in wave if s.enemy.is_boss)
                groups[leader.key] = Counter(s.enemy.key for s in wave if not s.enemy.is_boss)
                for s in wave:
                    if s.enemy.key == "enemy_1430_lrrook":
                        self.assertAlmostEqual(s.enemy.hp, 60000 * catalog.round_buffs[13][1])
            self.assertEqual(groups["enemy_9013_acstmk"], {"enemy_1006_shield_2": 9 if solo else 14})
            self.assertEqual(groups["enemy_9029_acfnc"], {"enemy_1111_ucommd_2": 3 if solo else 6})
            self.assertEqual(sum(g["enemy_1438_dspred"] for g in groups.values()), 5 if solo else 10)

    def test_leader_cancels_only_individual_hits_over_300k(self):
        for atk, expected in ((300000., 450000.), (300002., 150001.)):
            u = replace(UNIT, atk=atk, extra_true_ratio=.5)
            r = self.sim((placed(u),), (spawn(rnd=14),), max_time=0.)
            self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, expected)
        follower = replace(FOE, hp=300001., is_boss=False)
        u = replace(UNIT, atk=300002., max_targets=2)
        r = self.sim((placed(u),), (spawn(rnd=14), spawn(follower, rnd=14)), max_time=0.)
        self.assertEqual((r.boss_hp_remaining, r.killed), (FOE.hp, 1))

    def test_cooldowns_keep_fractional_time_without_banking_idle_attacks(self):
        for dt in (.1, .25, .3, .5):
            for interval, count in ((.15, 41), (.2, 31), (.25, 25), (.3, 21), (.4, 16),
                                    (.6, 11), (.78, 8), (1.9, 4), (2., 4)):
                u = replace(UNIT, interval=interval)
                r = self.sim((placed(u),), dt=dt, max_time=6.)
                self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, 100 * count)
            u = replace(UNIT, interval=.15)
            r = self.sim((placed(u),), (spawn(start=6.),), dt=dt, max_time=6.)
            self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, 100.)

    def test_enemies_also_keep_fractional_cooldowns(self):
        enemy = replace(FOE, atk=100., interval=.4, attack_range=20.)
        u = replace(UNIT, hp=1600.)
        for dt in (.1, .25, .3, .5):
            for stop, deaths in ((5.9, 0), (6., 1)):
                r = self.sim((placed(u),), (spawn(enemy),), max_time=stop, dt=dt)
                self.assertEqual(r.operator_deaths, deaths)

    def test_band_cooldown_applies_to_individual_fast_attacks(self):
        u = replace(UNIT, is_siracusa=True, interval=.15)
        for dt in (.1, .3, .5):
            with patch.object(cs.random.Random, "random", return_value=0.), \
                 patch.object(cs.random.Random, "choice", return_value="cold") as rolls:
                r = self.sim((placed(u),), max_time=1.5, dt=dt, siracusa_stage=2, band_siracusa_6=True)
                self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, 1100.)
                self.assertEqual(rolls.call_count, 6)

    def test_locked_training_does_not_create_real_clear(self):
        for locked in (False, True):
            e = new_game((), stack_boss_reward=locked, negative_hp_penalty=locked, r14_primary_clear=True)
            e.round_num, e.virtual_hp, e.hp = 14, 3, 3
            e.current_spawns = (spawn(rnd=14),)
            opts = e.build_combat_kwargs()
            self.assertEqual((opts["round_num"], opts["target_hp"]), (14, 3))
            e._settle_round_and_advance("balanced")
            self.assertEqual(e.last_combat.overtime_damage, 3)
            self.assertEqual((e.hp, e.virtual_hp), (int(locked), 0))
            self.assertTrue(e.died_by_r14)
            self.assertFalse(e.real_r14_cleared or e.r14_boss_cleared)

    def test_fixed_leader_facing_and_reset(self):
        boss = replace(self.waves._build_enemy("enemy_9013_acstmk", 14, True), defense=0.)
        wave = (spawn(boss, rnd=14),)
        arena = self.m.for_wave(wave)
        self.assertIn((5, 1), arena.leader_cells)
        self.assertNotIn((4, 1), arena.leader_cells)
        self.assertFalse(self.m.leader_cells)
        self.assertFalse(arena.for_wave((spawn(),)).leader_cells)
        target = cs.TacticalPlacer.place_unit_at_cell(arena, UNIT, 4, 1, [])
        self.assertEqual((target.col, target.row, target.facing), (4, 1, "right"))
        r = self.sim((target,), wave, max_time=0.)
        self.assertAlmostEqual(r.boss_hp_total - r.boss_hp_remaining, UNIT.atk)

    def test_victoria_atk_and_final_damage(self):
        for elite, added in ((True, 1.60), (False, 1.45)):
            game = new_game(VICTORIA, [0] if elite else [])
            game.board[0].equips = [env.EquipInst(game.catalog.equipments["维式重锤"])]
            u = game._build_buffed_combat_units()[0]
            self.assertEqual((u.skill_atk_add, u.skill_interval_add), (added, -0.25))
            self.assertAlmostEqual(u.dmg_deal_mult, 2.05)
            self.assertAlmostEqual(self.hit(u, active=False), u.kaz_base_atk * 1.55 * 2.05)
            self.assertAlmostEqual(self.hit(u), u.kaz_base_atk * (1.55 + added) * 2.05)
            self.assertAlmostEqual(self.hit(u, team_atk_mult=1.2), u.kaz_base_atk * (1.55 + added) * 2.05 * 1.2)
            game.board[0].equips[0].elite = True
            up = game._build_buffed_combat_units()[0]
            self.assertAlmostEqual(up.atk / up.kaz_base_atk, 1.8 + game.board[0].equips[0].spec.e_atk)
            game.strategy_id = "band_victoria"
            shared = game._build_buffed_combat_units()[0]
            self.assertAlmostEqual(up.atk - shared.atk, 0.80 * u.kaz_base_atk)
            self.assertEqual(shared.victoria_share_dur, 40.)
            self.assertAlmostEqual(shared.dmg_deal_mult, 2.05)

    def test_shadow_equipment_same_source_does_not_extend(self):
        # Skill is cast at 0, 2, 4 ... A three-second grant expires for the hit at t=3.
        source = replace(UNIT, periodic_skill_iv=2., periodic_skill_init_cd=0., periodic_skill_dur=1.,
                         skill_charges_during_dur=True, victoria_share_dur=3., victoria_share_atk_pct=.5)
        def damage(stop, second=False):
            team = [placed(source, 0, cells=frozenset())]
            if second:
                team.append(placed(replace(source, name="第二来源"), 2, cells=frozenset()))
            team.append(placed())
            r = self.sim(team, max_time=stop)
            return r.boss_hp_total - r.boss_hp_remaining
        self.assertEqual(damage(2), 450.)
        self.assertEqual(damage(3), 550.)
        self.assertEqual(damage(4), 700.)
        self.assertEqual(damage(2, second=True), 600.)

    def test_ammo_is_consumed_per_attack_not_per_second(self):
        jess = new_game(VICTORIA, [1])._build_buffed_combat_units()[1]
        self.assertEqual((jess.skill_ammo, jess.skill_interval_add, jess.skill_atk_add), (20, .6, 2.7))
        self.assertEqual(jess.skill_attack_stun_prob, 0.)
        u = replace(UNIT, periodic_skill_iv=60., periodic_skill_init_cd=0., periodic_skill_dur=999.,
                    skill_ammo=2, skill_atk_add=1., skill_interval_add=1., skill_targets_override=2)
        # 30 seconds without a target, two shots at two targets, then one unbuffed shot.
        result = self.sim((placed(u),), (spawn(start=30.), spawn(start=30.)), max_time=34.)
        self.assertEqual(result.unit_skill_casts, (1,))
        self.assertAlmostEqual(result.boss_hp_total - result.boss_hp_remaining, 900.)

    def test_paused_attacks_and_skill_scaling(self):
        ag, suz, pen = new_game(SIRACUSA)._build_buffed_combat_units()[1:4]
        self.assertEqual((ag.periodic_skill_dur, ag.skill_targets_override), (14., 4))
        self.assertEqual(self.hit(ag, active=False), 0.)
        self.assertGreater(self.hit(ag), 0.)
        for u in (suz, pen, new_game(("Miss.Christine",))._build_buffed_combat_units()[0]):
            self.assertEqual(self.hit(u), 0.)
            self.assertGreater(self.hit(u, active=False), 0.)
        bell = new_game(("贝洛内",))._build_buffed_combat_units()[0]
        self.assertEqual((bell.skill_atk_add, bell.skill_atk_mult), (0., 1.55))

    def test_penance_pulses_ignore_attack_speed_and_air(self):
        unit = replace(UNIT, is_siracusa=True, periodic_skill_iv=30., periodic_skill_init_cd=0.,
                       periodic_skill_dur=4., skill_stops_attacks=True, skill_pulse_arts=1.1)
        for aspd in (50., 400.):
            for dt in (.25, .5):
                r = self.sim((placed(replace(unit, aspd=aspd)),),
                             (spawn(), spawn(replace(FOE, flying=True)), spawn(replace(FOE, invisible=True))),
                             dt=dt, max_time=3., siracusa_stage=2, band_siracusa_6=True)
                self.assertAlmostEqual(r.boss_hp_total - r.boss_hp_remaining, 330.)
                self.assertEqual(r.siracusa_true_aoe_dmg, 0.)

    def test_personal_vs_party_kill_settlement(self):
        def gain(direct, *, elite_vigil=False, elite_lap=False, faction=0):
            names = ("伺夜", "荒芜拉普兰德", "斥罪", "灰喉", "空弦")
            elites = [i for i, val in enumerate((elite_vigil, elite_lap)) if val]
            e = new_game(names, elites)
            units = e._build_buffed_combat_units()
            positions = [placed(u, x) for x, u in enumerate(units)]
            return settle(e, positions, unit_kill_witness=(9, 9, 9, 9, 9),
                          unit_direct_kills=direct, siracusa_kills=faction)
        base = gain(())
        self.assertEqual(gain((0, 0, 3), faction=3), base)
        self.assertEqual(gain((1, 2), faction=3), (base[0] + 6, base[1] + 2))
        self.assertEqual(gain((10, 15), faction=25), (base[0] + 28, base[1] + 8))
        self.assertEqual(gain((10, 0), elite_vigil=True, faction=10), (base[0] + 16, base[1] + 16))
        self.assertEqual(gain((), elite_lap=True), base)
        self.assertEqual(gain((0, 0, 3), elite_lap=True, faction=3), (base[0] + 12, base[1]))

    def test_suzuran_uses_two_actual_cells_not_highest_tier(self):
        def gain(elite, facing="up", skip=()):
            e = new_game(("铃兰", "拉普兰德", "忍冬", "忍冬"), [3, 0] if elite else [3])
            units = e._build_buffed_combat_units()
            # Reverse placement order and deliberately use two different versions of one unit.
            locations = ((3, 2), (3, 1), (3, 0), (2, 2))
            poses = [placed(units[i], *locations[i], facing) for i in range(3, -1, -1) if i not in skip]
            return settle(e, poses)[0]
        self.assertEqual(gain(False), 103)
        self.assertEqual(gain(True), 109)
        self.assertEqual(gain(True, "left"), 112)
        self.assertEqual(gain(True, "right"), 100)
        self.assertEqual(gain(True, skip=(1,)), 106)
        self.assertEqual(gain(True, skip=(0,)), 100)

    def test_band_checks_distinct_live_statuses_every_second(self):
        boss = self.waves._build_enemy("enemy_9013_acstmk", 14, True)
        armored = replace(FOE, immune=boss.immune)
        u = replace(UNIT, interval=10., is_siracusa=True, decel_slow_dur=8.)
        def check(types, enemy=armored, stop=1.):
            with patch.object(cs.random.Random, "random", return_value=0.), \
                 patch.object(cs.random.Random, "choice", side_effect=cycle(types)):
                units = [placed(u, i) for i in range(len(types))]
                r = self.sim(units, (spawn(enemy),), max_time=stop, siracusa_stage=2,
                             siracusa_layers=100, band_siracusa_6=True)
                return r.siracusa_true_aoe_dmg
        for second in ("cold", "stun", "feared", "attract", "groundBound"):
            self.assertEqual(check(("cold", second)), 0., second)
        self.assertEqual(check(("cold", "palsy"), stop=.5), 0.)
        self.assertEqual(check(("cold", "palsy")), 2600.)
        self.assertEqual(check(("cold", "palsy"), stop=3.), 2600.)  # 寒冷已到期
        self.assertEqual(check(("stun", "cold", "cold"), FOE), 2600.)  # 冻结和寒冷同类
        self.assertEqual(check(("cold", "cold"), FOE), 0.)
        self.assertEqual(check(("cold", "groundBound"), replace(FOE, flying=True)), 2600.)
        self.assertEqual(check(("cold", "groundBound"), replace(FOE, flying=True, weight=4)), 0.)
        self.assertEqual(check(("cold", "palsy"), replace(FOE, immune=frozenset({"palsy"}))), 0.)

    def test_band_splash_has_no_killer_and_does_not_recurse(self):
        u = replace(UNIT, interval=10., is_siracusa=True, witness_kill_in_range=True)
        foe = replace(FOE, hp=1000.)
        with patch.object(cs.random.Random, "random", return_value=0.), \
             patch.object(cs.random.Random, "choice", side_effect=["palsy", "cold"]):
            r = self.sim((placed(u), placed(u, 2)), (spawn(foe), spawn(foe), spawn(foe, gate="lower")),
                         max_time=1., siracusa_stage=2, band_siracusa_6=True)
        self.assertEqual((r.killed, r.siracusa_true_aoe_dmg), (2, 2800.))
        self.assertEqual(r.unit_direct_kills, (0, 0))
        self.assertEqual(r.siracusa_kills, 0)
        self.assertEqual(r.unit_kill_witness, (2, 2))

    def test_band_cooldown_and_skill_cast_exclusion(self):
        u = replace(UNIT, is_siracusa=True, max_targets=3, periodic_skill_iv=40.,
                    periodic_skill_init_cd=0., periodic_skill_mult=1., periodic_skill_targets=3)
        with patch.object(cs.random.Random, "random", return_value=0.), \
             patch.object(cs.random.Random, "choice", return_value="cold") as rolls:
            r = self.sim((placed(u),), (spawn(),) * 3, max_time=0., siracusa_stage=2, band_siracusa_6=True)
            self.assertEqual(r.unit_skill_casts, (1,))
            self.assertEqual(rolls.call_count, 1)
            self.assertEqual(r.siracusa_true_aoe_dmg, 0.)

    def test_shared_pity_resets_and_fear_immunity_keeps_true_damage(self):
        u = replace(UNIT, is_siracusa=True, interval=2.)
        allies = (placed(u), placed(u, 2))
        for immune in (frozenset(), frozenset({"feared"})):
            # .002 fails the first roll, succeeds on the other operator, then fails again.
            with patch.object(cs.random.Random, "random", return_value=.002):
                r = self.sim(allies, (spawn(replace(FOE, immune=immune)),), max_time=1.,
                             siracusa_stage=2, siracusa_layers=100)
            self.assertEqual(r.siracusa_true_aoe_dmg, 20000.)
            self.assertEqual(r.unit_stun_witness, (0, 0))
        with patch.object(cs.random.Random, "random", return_value=.002):
            r = self.sim(allies, (spawn(replace(FOE, hp=1000., immune=frozenset({"feared"}))),),
                         max_time=0., siracusa_stage=2)
        self.assertEqual((r.siracusa_kills, r.unit_direct_kills), (1, (0, 1)))

    def test_siracusa_conversion_and_three_hits_use_defense_per_hit(self):
        for elite in (False, True):
            e = new_game(("拉普兰德", "伺夜"), (0, 1) if elite else ())
            lap, vigil = e._build_buffed_combat_units()
            self.assertEqual(lap.skill_extra_arts_ratio, 0.)
            self.assertEqual(lap.periodic_skill_dur, 17. if elite else 15.)
            self.assertEqual((vigil.skill_hits, vigil.skill_factor, vigil.skill_extra_arts_ratio), (3, 1., 0.))
            shield = replace(FOE, defense=200., res=50.)
            for unit, expected in (
                (lap, .5 * (lap.atk + lap.kaz_base_atk * (.90 if elite else .75))),
                (vigil, 3 * max(vigil.atk - 200., vigil.atk * .5)),
            ):
                r = self.sim((placed(replace(unit, periodic_skill_init_cd=0.)),), (spawn(shield),), max_time=0.)
                self.assertAlmostEqual(r.boss_hp_total - r.boss_hp_remaining, expected)
        fragile = replace(FOE, hp=50.)
        u = replace(vigil, periodic_skill_init_cd=0.)
        r = self.sim((placed(u),), (spawn(fragile), spawn(fragile)), max_time=0.)
        self.assertEqual((r.killed, r.unit_direct_kills), (1, (1,)))

    def test_arts_dots_and_binds_do_not_stun(self):
        for elite in (False, True):
            game = new_game(("复奏", "奥斯塔"), (0, 1) if elite else ())
            caster, sniper = game._build_buffed_combat_units()
            self.assertEqual(sniper.skill_interval_add, sniper.interval / 2)
            self.assertEqual(sniper.skill_bind_sec, 1.2 if elite else 1.)
            self.assertEqual((sniper.decel_slow_dur, sniper.skill_attack_stun_prob), (0., 0.))
            panel = sniper.atk + sniper.kaz_base_atk * (.50 if elite else .35)
            for u, expected in ((caster, caster.atk * (1. + (1.60 + 6 * .30 if elite else 1.30 + 6 * .15))),
                                (sniper, panel * (1 + 6 * (.18 if elite else .12)))):
                active = replace(u, interval=99., periodic_skill_init_cd=0., witness_stun_8adj=True)
                r = self.sim((placed(active, 6),), max_time=7.)
                self.assertAlmostEqual(r.boss_hp_total - r.boss_hp_remaining, expected)
                self.assertEqual(r.unit_stun_witness, (0,))

    def test_delayed_stun_and_armor_break_require_real_hits(self):
        source = replace(UNIT, interval=90., decel_slow_dur=2.)
        opener = replace(UNIT, interval=90., periodic_skill_iv=30., periodic_skill_init_cd=0.,
                         periodic_skill_mult=2., periodic_skill_targets=1, skill_stun_on_slow=4.,
                         witness_stun_8adj=True)
        self.assertEqual(self.sim((placed(opener, 6),), max_time=0.).unit_stun_witness, (0,))
        self.assertEqual(self.sim((placed(source), placed(opener, 6)), max_time=0.).unit_stun_witness, (0, 1))
        breaker = replace(UNIT, bellone_talent=True, interval=90.)
        foe = replace(FOE, defense=80.)
        r = self.sim((placed(breaker), placed(UNIT, 2)), (spawn(foe),), max_time=10.)
        self.assertAlmostEqual(r.boss_hp_total - r.boss_hp_remaining, 20. + 10 * 25.6 + 20.)

    def test_lappland_initial_sp_and_drones_independent_of_body_range(self):
        for elite in (False, True):
            vigil = new_game(("伺夜", "荒芜拉普兰德"), (1,) if elite else ())._build_buffed_combat_units()[0]
            self.assertEqual(vigil.periodic_skill_init_cd, 31.)
        u = replace(UNIT, is_arts=True, periodic_skill_iv=90., periodic_skill_dur=40.,
                    periodic_skill_init_cd=0., skill_drone_slow=.4, skill_pulse_arts=1.)
        for dt in (.25, .5):
            for stop in (0., 1., 2., 6.):
                result = self.sim((placed(u, cells=frozenset()),), max_time=stop, dt=dt)
                loss = result.boss_hp_total - result.boss_hp_remaining
                if stop < 3.:
                    self.assertEqual(loss, 0.)
                else:
                    self.assertGreater(loss, 0.)

    def test_raid_redeploy_during_active_drone_skill(self):
        unit = replace(UNIT, is_arts=True, is_raid_unit=True, periodic_skill_iv=90.,
                       periodic_skill_dur=40., periodic_skill_init_cd=0.,
                       skill_drone_slow=.4, skill_pulse_arts=1.)
        for dt in (.25, .5):
            for raid in (False, True):
                with self.subTest(dt=dt, raid=raid):
                    result = self.sim((placed(unit, cells=frozenset()),), max_time=23.,
                                      dt=dt, raid_active=raid)
                    self.assertEqual(result.unit_redeploys, (2 if raid else 0,))
                    self.assertLess(result.boss_hp_remaining, result.boss_hp_total)

    def test_mousse_next_attack_only_and_support_skills(self):
        for elite in (False, True):
            e = new_game(("慕斯", "凯瑟琳", "哈洛德"), (0, 1, 2) if elite else ())
            cat, engineer, medic = e._build_buffed_combat_units()
            self.assertAlmostEqual(self.hit(cat), cat.atk + cat.kaz_base_atk * (.60 if elite else .45))
            self.assertEqual(cat.skill_ammo, 1)
            self.assertEqual(self.hit(engineer), 0.)
            self.assertEqual(medic.skill_aspd_add, 80. if elite else 55.)

    def test_burning_ground_one_pulse_per_cell_not_per_target(self):
        u = replace(UNIT, periodic_skill_iv=20., periodic_skill_init_cd=0., periodic_skill_dur=5.,
                    interval=20., burning_ground=True, max_targets=2)
        wave = (spawn(), spawn(), spawn(replace(FOE, flying=True)))
        r = self.sim((placed(u),), wave, max_time=3.)
        self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, 2 * 100. + 3 * 2 * 35.)
        self.assertEqual(r.yan_elem_bursts, 0)

    def test_neural_units_no_longer_invent_burn_or_deceleration(self):
        for elite in (False, True):
            e = new_game(("酒神", "Miss.Christine"), [0, 1] if elite else ())
            wine, christine = e._build_buffed_combat_units()
            self.assertTrue(wine.neural_talent)
            self.assertEqual(wine.decel_slow_dur, 0.)
            self.assertEqual((wine.elem_buildup_ratio, christine.elem_buildup_ratio), (0., 0.))
            self.assertEqual(christine.palsy_interrupt_scale, 1.2 if elite else .8)

    def test_neural_burst_grants_three_interrupts_without_stun(self):
        source = replace(UNIT, interval=99., atk=7000., neural_talent=True)
        follow = replace(UNIT, interval=99., palsy_interrupt_scale=.8, witness_stun_8adj=True)
        for immune, atk, sec, extra in (((), 0., 2., 0.), (("palsy",), 1., 2., 0.),
                                        ((), 1., 0., 80.), ((), 1., .5, 160.), ((), 1., 2., 240.)):
            foe = replace(FOE, atk=atk, attack_range=9., immune=frozenset(immune))
            r = self.sim((placed(source), placed(follow, 6)), (spawn(foe),), max_time=sec)
            self.assertEqual(r.yan_elem_bursts, 1)
            self.assertEqual(r.unit_stun_witness, (0, 0))
            self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, 7100 + 6000 + extra)
        victim = replace(FOE, hp=13150., atk=1., attack_range=9.)
        r = self.sim((placed(source), placed(follow, 6)), (spawn(victim),), max_time=0.)
        self.assertEqual((r.killed, r.unit_direct_kills), (1, (0, 1)))

    def test_neural_marks_accumulate_separately_on_targets_until_burst(self):
        # 4000 ATK builds 1200 on the primary boss and 800 on its neighbour,
        # then 400 per second, reaching 2000 at 2s and 3s respectively.
        u = replace(UNIT, atk=4000., interval=99., neural_talent=True, periodic_skill_iv=50.,
                    periodic_skill_init_cd=0., periodic_skill_dur=30.)
        for dt in (.25, .5):
            for deadline, bursts in ((1.5, 0), (2., 1), (3., 2), (15., 2)):
                wave = (spawn(), spawn(), spawn(gate="lower"))
                r = self.sim((placed(u),), wave, dt=dt, max_time=deadline)
                self.assertEqual(r.yan_elem_bursts, bursts)
                self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, 4000 + 6000 * bursts)

    def test_neural_cooldown_and_christine_spirit_extra_damage(self):
        source = replace(UNIT, interval=99., atk=7000., neural_talent=True)
        spirit = replace(UNIT, periodic_skill_iv=30., periodic_skill_init_cd=0., periodic_skill_dur=20.,
                         skill_stops_attacks=True, skill_pulse_arts=.75, skill_pulse_radius=1.5,
                         skill_pulse_neural=.60)
        for active, pulses in ((False, 8), (True, 7)):
            caster = replace(source, periodic_skill_iv=50., periodic_skill_init_cd=0. if active else 40.,
                             periodic_skill_dur=30.)
            r = self.sim((placed(caster), placed(spirit, 2)), max_time=8.)
            self.assertEqual(r.boss_hp_total - r.boss_hp_remaining, 13000 + 8 * 75 + pulses * 60)

    def test_paralysis_consumes_layers_only_on_attack_and_respects_immunity(self):
        control = cs._EnemyControl()
        for _ in range(5):
            control.add_palsy(FOE)
        self.assertEqual(control.palsy, 3)
        u = replace(UNIT, interval=50., victoria_elec_prob=1., hp=100.)
        foe = replace(FOE, atk=1000., attack_range=10.)
        def deaths(stop, immune=()):
            return self.sim((placed(u),), (spawn(replace(foe, immune=frozenset(immune))),),
                            max_time=stop).operator_deaths
        self.assertEqual(deaths(0.), 0)
        self.assertEqual(deaths(.5), 1)
        self.assertEqual(deaths(0., ["palsy"]), 1)

    def test_frozen_and_stun_immunities_apply_outside_siracusa(self):
        u = replace(UNIT, chill_on_hit_prob=1., chill_on_hit_dur=4., periodic_skill_iv=50.,
                    periodic_skill_init_cd=0., periodic_skill_dur=5., skill_attack_stun_prob=1.,
                    skill_attack_stun_dur=2., witness_stun_8adj=True)
        def fight(immune):
            return self.sim((placed(u, 6),), (spawn(replace(FOE, immune=frozenset(immune))),), max_time=1.)
        plain, protected = fight(()), fight(("stun", "frozen"))
        self.assertEqual((plain.total_freezes, plain.unit_stun_witness), (1, (1,)))
        self.assertEqual((protected.total_freezes, protected.unit_stun_witness), (0, (0,)))


if __name__ == "__main__":
    unittest.main()
