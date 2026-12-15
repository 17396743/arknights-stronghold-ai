"""Contracts shared by the standalone player and the paired evaluator."""
import contextlib
import io
import random
import sys
import unittest
from unittest.mock import patch

from combat_sim import TacticalPlacer, can_place_unit_on_tile, simulate_wave_combat
from env import ACT_PLACE_START, BOARD_COLS
from eval_rule_placement import _episode, _execute_plan, _paired_wins, summarize
from rule_placement import plan_placement
from solo_rules import SoloRulePolicy, _manual_positions, _unit, main, make_env


class TestPlacement(unittest.TestCase):
    def setUp(self):
        self.env = make_env()
        self.env.reset(seed=75142)
        self.env.board = [
            _unit(self.env, token)
            for token in ("慕斯*", "凯瑟琳", "水灯心*+维式重锤", "涤火杰西卡*", "白铁", "Miss.Christine")
        ]
        self.env.layers["维多利亚"] = 150
        self.units = TacticalPlacer.sort_units_for_placement(self.env._build_buffed_combat_units())
        self.waves = self.env.catalog.waves

    def plan(self, rnd=14, trials=4, **kw):
        return plan_placement(
            self.env.map_data, self.units, self.waves.forecast_wave(rnd)[1], rnd,
            catalog=self.waves, combat_kwargs=self.env.build_combat_kwargs(),
            hp=self.env.hp, trials=trials, **kw,
        )

    def test_all_maps_and_phases(self):
        for board in self.env.catalog.maps.values():
            self.env.map_data = board
            for rnd in (1, 7, 13, 14, 15):
                with self.subTest(map=board.map_id, rnd=rnd):
                    placed = self.plan(rnd, trials=0).placed
                    self.assertEqual(list(self.units), [p.unit for p in placed])
                    self.assertEqual(len(placed), len({(p.col, p.row) for p in placed}))
                    for i, p in enumerate(placed):
                        self.assertTrue(can_place_unit_on_tile(p.unit, board.tiles[p.col, p.row]))
                        actual = TacticalPlacer.sanitize_and_place_unit(
                            board, p.unit, p.col, p.row, placed[:i],
                            posture="boss_push" if rnd >= 14 else "blue_turtle",
                            has_flying=self.waves.forecast_wave(rnd)[1].has_flying,
                            has_healer=any(u.is_healer for u in self.units),
                        )
                        self.assertEqual(p, actual)

    def test_simulation_budget_and_replay(self):
        global_state = random.getstate()
        for cap in (0, 1, 2, 9):
            with patch("rule_placement.simulate_wave_combat", wraps=simulate_wave_combat) as sim:
                plan = self.plan(trials=cap)
                self.assertEqual(sim.call_count, plan.trials)
                self.assertLessEqual(plan.trials, cap)
                self.assertEqual(plan.trials > 0, cap > 0)
            self.assertEqual(plan, self.plan(trials=cap))
        self.assertEqual(global_state, random.getstate())

    def test_unspecified_enemy_uses_common_scenarios_within_budget(self):
        for rnd in (1, 8, 14, 15):
            with self.subTest(rnd=rnd), patch(
                "rule_placement.simulate_wave_combat", wraps=simulate_wave_combat
            ) as sim:
                plan = self.plan(rnd, trials=7, uncertain=True)
                self.assertLessEqual(plan.trials, 7)
                self.assertEqual(plan.trials, sim.call_count)
                self.assertGreater(len({call.args[2] for call in sim.call_args_list}), 1)
                self.assertEqual(plan, self.plan(rnd, trials=7, uncertain=True))

    def test_unknown_and_fixed_cells_are_preserved(self):
        original = self.plan().placed
        fixed = original[:1]
        reserved = {(original[1].col, original[1].row)}
        self.units = self.units[1:]
        plan = self.plan(fixed=fixed, reserved=reserved)
        self.assertIs(plan.placed[0], fixed[0])
        self.assertEqual(1 + len(self.units), len(plan.placed))
        self.assertFalse(reserved.intersection((p.col, p.row) for p in plan.placed))
        blocked = self.plan(fixed=fixed, reserved=set(self.env.map_data.tiles))
        self.assertEqual(blocked.placed, fixed)
        self.assertEqual(blocked.trials, 0)
        self.units = []
        self.assertEqual(self.plan(fixed=fixed).trials, 0)
        self.assertEqual(self.plan(fixed=fixed).placed, fixed)

    def test_matches_do_not_share_randomness_with_search(self):
        env = self.env
        env._pending_place_units = self.units
        player = SoloRulePolicy(trials=6)
        rngs = [env.rng, env._episode_rng, env._wave_rng, env._combat_rng, env._equipment_rng]
        states = [rng.getstate() for rng in rngs]
        tiles = player._build_v7_joint_plan(env)
        env.current_spawns = None  # the real wave must never be required by the planner
        self.assertEqual(tiles, player._build_v7_joint_plan(env))
        self.assertEqual(states, [rng.getstate() for rng in rngs])

    def test_manual_focus_and_incomplete_bans(self):
        env = self.env
        self.assertNotIn(SoloRulePolicy._solo_target(env), env.banned_core)
        env.focus_faction = "炎"
        self.assertIsNone(SoloRulePolicy._solo_target(env))
        env.focus_faction = None
        env.banned_core.clear()
        self.assertIsNone(SoloRulePolicy._solo_target(env))

    def test_cli_rejects_invalid_roster(self):
        for args in (["--map", "m05"], ["--units", "不存在"], ["--units", "慕斯", "--enemy", "xxx"],
                     ["--units", "慕斯+维式重锤+维式重锤+维式重锤"], ["--units", "慕斯", "--hp", "0"],
                     ["--units", "慕斯", "--layers", "维多利亚=1000"], ["--units", *(["慕斯"] * 10)]):
            with self.subTest(args=args), patch.object(sys, "argv", ["solo", "--map", "m05", *args]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)

    def test_manual_locks_keep_duplicate_identity_and_facing(self):
        env = self.env
        env.map_data = env.catalog.maps["m05"]
        env.board = [_unit(env, t) for t in ("慕斯", "慕斯*", "白铁")]
        free, fixed, reserved = _manual_positions(env, ["2=2,3,上", "3=2,1,left"], ["1,1"])
        self.assertEqual([u.name for u in free], ["慕斯"])
        self.assertFalse(free[0].elite)
        self.assertTrue(fixed[0].unit.elite)
        self.assertEqual([(u.col, u.row, u.facing) for u in fixed], [(2, 3, "up"), (2, 1, "left")])
        self.assertEqual(reserved, {(1, 1)})
        for entries in (["1=2,3,上", "2=2,3,左"], ["1=2,3,上", "1=2,1,下"], ["1=1,1,上"],
                        ["1=0,0,右"], ["1=1,2,上"], ["4=2,3,右"], ["1=2,3,中"]):
            with self.subTest(locks=entries), self.assertRaises(ValueError):
                _manual_positions(env, entries, ["1,1"])

    def test_cli_prints_manual_roster(self):
        output = io.StringIO()
        args = ["solo", "--map", "m05", "--units", "白铁", "慕斯*", "慕斯", "--trials", "0"]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(output):
            main()
        self.assertIn("R14", output.getvalue())
        self.assertEqual(output.getvalue().count("慕斯"), 2)
        self.assertIn("慕斯★", output.getvalue())


class TestSoloEvaluation(unittest.TestCase):
    def test_full_game_legal_actions_match_benchmark(self):
        env = make_env()
        _, info = env.reset(seed=351007)
        policy = SoloRulePolicy(trials=4)
        pre_boss_damage = 0
        while not env.done:
            rnd = env.round_num
            act = policy.select_action(env)
            self.assertTrue(info["action_mask"][act])
            if env.in_placement_phase:
                p = policy.last_plan.placed[len(env._placed_this_wave)]
                self.assertEqual(act, ACT_PLACE_START + p.row * BOARD_COLS + p.col)
            _, _, _, _, info = env.step(act)
            if info["round_ended"] and rnd < 14:
                pre_boss_damage = env.total_hp_damage_taken
        report = _episode(make_env(), 351007, "rule", 4)
        self.assertEqual(report["pre_boss_damage"], pre_boss_damage)
        self.assertEqual(report["r14"], env.real_r14_cleared)
        self.assertEqual(report["r15"], env.r15_boss_cleared)
        self.assertEqual(report["round"], env.round_num)
        self.assertEqual(report["faction"], info["best_core_faction"])
        self.assertEqual(summarize([report])["rule"]["episodes"], 1)

    def test_equal_decisions_have_identical_paired_outcomes(self):
        env = make_env()
        player = SoloRulePolicy(trials=2)
        with patch("eval_rule_placement._model_action", side_effect=lambda *_: player.select_action(env)):
            game = _episode(env, 351002, "model", 2)
        self.assertTrue(game["paired"])
        for wave in game["paired"]:
            self.assertEqual(wave["model"], wave["rule"])
            self.assertEqual(len(wave["roster"]), len(wave["model"]["tiles"]))
        comparison = summarize([game])["r14_vs_model"]["same_board"]
        self.assertEqual((comparison["improved"], comparison["regressed"]), (0, 0))
        self.assertEqual(_paired_wins([(True, False)] * 4)["p_two_sided"], 0.125)

    def test_no_preview_evaluation(self):
        env = make_env()
        env.reset(seed=351008)
        rule = SoloRulePolicy(trials=1)
        while not env.in_placement_phase and not env.done:
            env.step(rule.select_action(env))
        self.assertTrue(env.in_placement_phase)
        _, _, _, info = _execute_plan(env, trials=2, forecast_only=True)
        self.assertTrue(info["round_ended"])


if __name__ == "__main__":
    unittest.main()
