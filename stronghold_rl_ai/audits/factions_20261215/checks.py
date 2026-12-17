"""Isolated probes of the checked-in simulator and the audit-only interventions."""
from dataclasses import replace
from itertools import cycle
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluate import LIMITS, env, settings
from variants import (COMMON, SIR, VIC, IMMUNE, REF, Distinct, can_apply, cs, direct_only,
                      front_targets, replay, restrict_suzuran, simulator)
from replay import summary14
from cutoff import skip_future

V = ("维娜·维多利亚", "涤火杰西卡", "水灯心", "慕斯", "凯瑟琳", "白铁")
S = ("伺夜", "安洁莉娜", "铃兰", "斥罪", "复奏", "拉普兰德")
CELLS = frozenset((x, y) for x in range(-6, 16) for y in range(-6, 16))


def placed(unit, x=1, y=0, facing="right"):
    return cs.PlacedUnit(unit, x, y, facing, False, CELLS, skill_attack_cells=CELLS)


class Rules(unittest.TestCase):
    def setUp(self):
        self.g = env.StrongholdRLEnv(seed=7, **settings("victoria", "seven"))
        self.g.reset(seed=7)
        self.g.strategy_id = "band_amiya"
        self.target = replace(self.g.current_spawns[0].enemy, is_boss=True, hp=1e6, atk=0.,
                              key=next(iter(IMMUNE)), speed=0., defense=0., res=0.)
        self.spawn = cs.EnemySpawn(0., "upper", self.target)

    def board(self, names, elite_at=()):
        self.g.board = [env.UnitInst(self.g.catalog.operators[k], i in elite_at)
                        for i, k in enumerate(names)]
        self.g.layers["维多利亚"] = self.g.layers["叙拉古"] = 100

    def hit(self, unit, active, flags=(), **kw):
        u = replace(unit, periodic_skill_init_cd=0. if active else 50.)
        r = replay(flags, (self.g.map_data, (placed(u),), (self.spawn,)),
                   dict(max_time=0., rng_seed=1, **kw))
        self.assertEqual(r.unit_skill_casts[0], int(active))
        return r.boss_hp_total - r.boss_hp_remaining

    def test_limits(self):
        self.assertEqual(tuple(REF["limits"]), LIMITS)
        self.assertEqual({b["max_time"] for b in REF["bosses"].values()}, {120})
        self.assertEqual(len(IMMUNE), 10)
        self.assertTrue(all("feared" in s for s in IMMUNE.values()))
        self.assertEqual(sum("stun" in s for s in IMMUNE.values()), 8)
        self.assertFalse(can_apply(self.target, "feared"))
        self.assertTrue(can_apply(replace(self.target, key="unlisted"), "feared"))

    def test_victoria_gates(self):
        for n, equip, gold, share, attack, damage, timer in (
            (2, True, False, False, 1.15, 1., 0.),
            (3, True, False, False, 1.15, 2.05, 0.),
            (6, False, False, False, 1., 1., 0.),
            (6, True, False, False, 1.55, 2.05, 0.),
            (6, True, True, False, 2.05, 2.05, 0.),
            (6, True, False, True, 1.15, 2.05, 40.),
            (6, True, True, True, 1.25, 2.05, 40.),
        ):
            with self.subTest(n=n, equip=equip, gold=gold, share=share):
                self.board(V[:n], [0])
                self.g.strategy_id = "band_victoria" if share else "band_amiya"
                if equip:
                    self.g.board[0].equips = [env.EquipInst(self.g.catalog.equipments["维式重锤"], gold)]
                u = self.g._build_buffed_combat_units()[0]
                self.assertAlmostEqual(u.atk / u.kaz_base_atk, attack)
                self.assertAlmostEqual(u.dmg_deal_mult, damage)
                self.assertAlmostEqual(u.victoria_share_dur, timer)

    def test_one_vina_hit(self):
        self.board(V, [0])
        self.g.board[0].equips = [env.EquipInst(self.g.catalog.equipments["维式重锤"])]
        u = self.g._build_buffed_combat_units()[0]
        self.assertEqual(u.skill_factor, 1.)
        self.assertAlmostEqual(self.hit(u, False), u.kaz_base_atk * 1.55 * 2.05)
        self.assertAlmostEqual(self.hit(u, True), u.kaz_base_atk * 1.55 * 2.60 * 2.05)
        self.assertAlmostEqual(self.hit(u, True, ("add",)), u.kaz_base_atk * 3.15 * 2.05)

    def test_stop_attack(self):
        self.board(S)
        units = self.g._build_buffed_combat_units()
        for u, pause in ((units[1], False), (units[2], True)):
            self.assertGreater(self.hit(u, pause), 0.)
            self.assertEqual(self.hit(u, pause, ("stop",)), 0.)
            self.assertAlmostEqual(self.hit(u, not pause), self.hit(u, not pause, ("stop",)))

    def test_witness_is_not_killer(self):
        self.board(S)
        units = self.g._build_buffed_combat_units()
        pos = (placed(units[-1]), placed(units[0], 2))
        wave = (replace(self.spawn, enemy=replace(self.target, hp=1.)),)
        r = cs.simulate_wave_combat(self.g.map_data, pos, wave, max_time=0., rng_seed=2)
        self.assertEqual(r.unit_direct_kills, (1, 0))
        self.assertEqual(r.unit_kill_witness[1], 1)
        corrected = direct_only(pos, r)
        self.assertEqual(corrected.unit_kill_witness[1], 0)
        self.assertEqual(corrected.boss_killed, 1)
        self.assertEqual(corrected.unit_kill_witness[0], r.unit_kill_witness[0])
        lap = placed(replace(units[0], name="荒芜拉普兰德", elite=True))
        self.assertEqual(direct_only((pos[0], lap), r), r)

    def test_fox_position(self):
        self.board(("铃兰", "拉普兰德", "忍冬", "哈洛德"), [0])
        units = self.g._build_buffed_combat_units()
        positions = [placed(u, col, row, "up") for u, (col, row)
                     in zip(units, [(3, 2), (3, 1), (3, 0), (2, 2)])]
        group = cs.PlacementSummary(tuple(positions), 0., 0, 0, 0)
        fox, lap, vul, har = self.g.board
        self.assertEqual(front_targets(group, fox, [har, vul, lap], self.g.board), [lap, vul])
        self.assertEqual(front_targets(group, fox, [har], self.g.board), [])
        self.assertTrue(callable(restrict_suzuran()))

    def test_distinct(self):
        en = [self.target] + [0.] * 39
        d = Distinct(4)
        d.rng = SimpleNamespace(choice=lambda _: "cold")
        d.apply(en, 0., 1.5)
        d.apply(en, 0.5, 1.5)
        self.assertEqual(d.count(en, 1.), 1)
        d.rng = SimpleNamespace(choice=lambda _: "feared")
        d.apply(en, 1., 1.5)
        self.assertEqual(d.count(en, 1.), 1)
        self.assertEqual(d.count(en, 2.), 0)
        en[0] = replace(self.target, key="unlisted")
        d.apply(en, 2., 1.5)
        en[20] = 1.
        self.assertEqual(d.count(en, 2.5), 2)
        self.assertEqual(d.count(en, 4.), 1)

    def test_overtime_on_kill_tick(self):
        self.board(V)
        pos = (placed(self.g._build_buffed_combat_units()[0]),)
        wave = (replace(self.spawn, enemy=replace(self.target, hp=1.)),)
        r = cs.simulate_wave_combat(self.g.map_data, pos, wave, max_time=0., rng_seed=3)
        r = replace(r, hp_damage=2, duration_sec=165.5)
        for t in (118., 120., 120.5, 121., 134., 149.):
            s = summary14(16, r, dict(time=t, peak=0.))
            self.assertTrue(s["clear"])
            self.assertEqual(s["overtime"], 14 > math.floor(max(0., t-120.)))
        self.assertFalse(summary14(2, r, dict(time=119., peak=0.))["clear"])

    def test_siracusa_stat_changes(self):
        self.board(("伺夜","拉普兰德","斥罪","复奏","安洁莉娜","贝洛内","空弦","灰喉"), [0,1,2,3])
        self.g.strategy_id="band_ioleta"
        self.g.layers["叙拉古"]=150
        low=self.g._build_buffed_combat_units()
        self.g.layers["叙拉古"]=174
        high=self.g._build_buffed_combat_units()
        for a,b in zip(low,high):
            expected={"斥罪":.16,"贝洛内":.12}.get(a.name,0.)
            self.assertAlmostEqual((b.atk-a.atk)/a.kaz_base_atk, expected)

    def test_fear_immunity_keeps_damage(self):
        self.board(S)
        u=replace(self.g._build_buffed_combat_units()[0],periodic_skill_init_cd=50.)
        args=self.g.map_data,(placed(u),),(self.spawn,)
        kw=dict(max_time=3.,rng_seed=31,siracusa_layers=100,siracusa_stage=2,band_siracusa_6=False)
        for flags in ((),("fear",)):
            self.assertEqual(replay(flags,args,kw).siracusa_true_aoe_dmg, 5000+50*100)

    def test_status_gate_same_rolls(self):
        self.board(S)
        u=replace(self.g._build_buffed_combat_units()[0],periodic_skill_init_cd=50.)
        target=replace(self.target,key="enemy_9013_acstmk",flying=False)
        args=self.g.map_data,(placed(u),),(replace(self.spawn,enemy=target),)
        kw=dict(max_time=3.,rng_seed=31,siracusa_layers=100,siracusa_stage=2,band_siracusa_6=True)
        self.assertEqual(replay((),args,kw).siracusa_true_aoe_dmg,6500.)
        fn=simulator(("types",))
        for name in ("cold","feared","attract","groundBound","palsy"):
            def fixed(seed):
                d=Distinct(seed)
                stream=cycle(("cold",name))
                d.rng=SimpleNamespace(choice=lambda _:next(stream))
                return d
            with self.subTest(name=name), patch.dict(fn.__globals__,Distinct=fixed):
                # This target is grounded and immune to both attraction and fear.
                expected=3*(1400+12*100) if name=="palsy" else 0.
                self.assertEqual(fn(*args,**kw).siracusa_true_aoe_dmg,expected)

    def test_spawn_at_cutoff_vs_after(self):
        enemy=replace(self.target,is_boss=False,life_points=1,speed=0.)
        wave=tuple(cs.EnemySpawn(t,"upper",enemy) for t in (45.,45.5))
        for fn,n in ((env.simulate_wave_combat,2),(skip_future,1)):
            result=fn(self.g.map_data,(),wave,max_time=45.,rng_seed=52)
            self.assertEqual((result.leaks,result.hp_damage,result.total_enemies),(n,n,n))
            self.assertEqual(result.duration_sec,45.5)

    def test_all_variants_compile(self):
        for variants in (COMMON, VIC, SIR):
            for switches in variants.values():
                self.assertTrue(callable(simulator(switches)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
