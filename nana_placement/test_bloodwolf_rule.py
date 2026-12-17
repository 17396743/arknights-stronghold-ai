"""
血狼破军·要钱不要命纯规则脚本（BloodwolfGreedPolicy）单元测试与零作弊静态审计。
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_WORKSPACE = _PKG_DIR.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for p in (_WORKSPACE, _RL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from env import ACT_PICK_STRAT_START, StrongholdRLEnv  # noqa: E402
from nana_placement.bloodwolf_rule_agent import BloodwolfGreedPolicy  # noqa: E402


class TestBloodwolfGreedPolicy(unittest.TestCase):
    def test_ast_zero_cheating_and_isolation_audit(self) -> None:
        """静态 AST 审计：零 ML 导入、零第三方脚本耦合、零 random、零隐藏状态作弊。"""
        src_path = _PKG_DIR / "bloodwolf_rule_agent.py"
        code = src_path.read_text(encoding="utf-8")
        tree = ast.parse(code, filename=str(src_path))

        forbidden_imports = {
            "torch", "onnx", "onnxruntime", "tensorflow", "sklearn",
            "astra_rules", "astra_placement", "teacher", "rule_policy", "model",
            "random",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden_imports, f"禁止导入: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, forbidden_imports, f"禁止导入: {node.module}")

        forbidden_attrs = {
            "current_spawns",
            "rng",
            "_equipment_rng",
            "_pool_rng",
            "simulate_wave_combat",
            "search_lookahead_placement",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_attrs, f"禁止访问隐藏/作弊属性: {node.attr}")
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden_attrs, f"禁止引用隐藏/作弊符号: {node.id}")

    def test_determinism_and_multi_seed_legality(self) -> None:
        """100% 确定性校验 + 8 个连续种子完整对局全合法无死循环。"""
        data_dir = _RL_DIR / "data"
        traces: list[list[int]] = []
        for _ in range(2):
            env = StrongholdRLEnv(
                data_dir=data_dir,
                seed=90000,
                difficulty_mode="mode_single_20",
                enable_tile_placement=True,
                pure_outcome_reward=True,
            )
            env.reset(seed=90000)
            policy = BloodwolfGreedPolicy(placement_variant="fast")
            acts: list[int] = []
            steps = 0
            while not env.done and steps < 2500:
                mask = env.action_mask()
                act = policy.select_action(env)
                self.assertTrue(0 <= act < len(mask) and bool(mask[act]), f"非法动作 {act}")
                acts.append(act)
                env.step(act)
                steps += 1
            self.assertTrue(env.done, "对局未在 2500 步内正常结束")
            traces.append(acts)
        self.assertEqual(traces[0], traces[1], "纯规则引擎必须是 100% 确定性的")

        # 连续 8 个种子全合法跑通
        for seed in range(90001, 90008):
            env = StrongholdRLEnv(
                data_dir=data_dir,
                seed=seed,
                difficulty_mode="mode_single_20",
                enable_tile_placement=True,
                pure_outcome_reward=True,
            )
            env.reset(seed=seed)
            policy = BloodwolfGreedPolicy(placement_variant="fast")
            steps = 0
            while not env.done and steps < 2500:
                mask = env.action_mask()
                act = policy.select_action(env)
                self.assertTrue(0 <= act < len(mask) and bool(mask[act]), f"seed={seed} 非法动作 {act}")
                env.step(act)
                steps += 1
            self.assertTrue(env.done, f"seed={seed} 未在 2500 步内结束")

    def test_bloodwolf_greed_identity_and_focus_faction(self) -> None:
        """验证血狼策略偏好（复奏/坎诺特/老鲤压倒歌利亚乌龟策）与专精阵营锁定。"""
        data_dir = _RL_DIR / "data"
        env = StrongholdRLEnv(
            data_dir=data_dir,
            seed=90002,
            difficulty_mode="mode_single_20",
            enable_tile_placement=True,
        )
        env.reset(seed=90002)
        policy = BloodwolfGreedPolicy(placement_variant="fast")

        # 模拟候选策略对比：复奏 vs 歌利亚 vs 老鲤
        env.strategy_candidates = ["band_sarkazb", "band_lmlee", "band_bonus"]
        act = policy.select_action(env)
        self.assertEqual(act, ACT_PICK_STRAT_START + 2, "应优先选择复奏(band_bonus)")

        # 坎诺特 vs 歌利亚 vs Touch
        env.strategy_candidates = ["band_sarkazb", "band_cannot", "band_amedic"]
        act2 = policy.select_action(env)
        self.assertEqual(act2, ACT_PICK_STRAT_START + 1, "应优先选择坎诺特(band_cannot)")

        # 老鲤 vs 歌利亚 vs Pith
        env.strategy_candidates = ["band_sarkazb", "band_pith", "band_lmlee"]
        act3 = policy.select_action(env)
        self.assertEqual(act3, ACT_PICK_STRAT_START + 2, "应优先选择老鲤(band_lmlee)")

        # 显式 focus_faction 生效
        open_fac = next(c for c in env.catalog.core_covenants if c not in env.banned_core)
        pol_focus = BloodwolfGreedPolicy(placement_variant="fast", focus_faction=open_fac)
        if env.in_strategy_pick:
            env.step(pol_focus.select_action(env))
        self.assertEqual(pol_focus._resolve_target_faction(env), open_fac)


if __name__ == "__main__":
    unittest.main(verbosity=2)
