"""
军哥 AI 环境封装（JungeStrongholdEnv）与最终交付 ONNX/自主朝向副网络集成单测。
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_WS = _HERE.parent.parent
_RL = _WS / "stronghold_rl_ai"
_MAA = _WS / "stronghold_maa"
for _p in (_WS, _RL, _MAA, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from env import ACT_PICK_STRAT_START, StrongholdRLEnv, V8_NUM_ACTIONS, V8_OBS_DIM  # noqa: E402
from junge_env import JungeStrongholdEnv  # noqa: E402


class TestJungeAI(unittest.TestCase):
    def test_env_physics_parity_with_base(self) -> None:
        """JungeStrongholdEnv 与原生 StrongholdRLEnv 同种子同动作序列下观测/掩码/胜负 100% 一致。"""
        data_dir = _RL / "data"
        kw = dict(
            data_dir=data_dir,
            difficulty_mode="mode_single_20",
            enable_v8_obs=True,
            enable_tile_placement=True,
            r14_primary_clear=True,
            smooth_boss_reward=True,
            pure_outcome_reward=False,
        )
        e_base = StrongholdRLEnv(**kw)
        e_jg = JungeStrongholdEnv(**kw, junge_preset="v1", shaping_enabled=True)

        o1, i1 = e_base.reset(seed=90000)
        o2, i2 = e_jg.reset(seed=90000)
        self.assertEqual(o1.shape, (V8_OBS_DIM,))
        self.assertTrue(np.array_equal(o1, o2))
        self.assertTrue(np.array_equal(i1["action_mask"], i2["action_mask"]))

        steps = 0
        while not e_base.done and steps < 2000:
            m = i1["action_mask"]
            # 确定性选第一个合法动作
            act = int(np.flatnonzero(m)[0])
            o1, r1, d1, t1, i1 = e_base.step(act)
            o2, r2, d2, t2, i2 = e_jg.step(act)
            self.assertEqual(d1, d2)
            self.assertEqual(t1, t2)
            self.assertTrue(math.isfinite(r2), f"非有限奖励: {r2}")
            self.assertTrue(np.array_equal(o1, o2))
            self.assertTrue(np.array_equal(i1["action_mask"], i2["action_mask"]))
            steps += 1
        self.assertTrue(e_base.done)
        self.assertEqual(e_base.hp, e_jg.hp)
        self.assertEqual(e_base.level, e_jg.level)
        self.assertIn("junge_peak_gold", i2)
        self.assertIn("junge_total_spent", i2)

    def test_strategy_preference_reward_direction(self) -> None:
        """选复奏/坎诺特/老鲤严格加分，选 40 血乌龟歌利亚严格扣分。"""
        data_dir = _RL / "data"
        kw = dict(
            data_dir=data_dir,
            difficulty_mode="mode_single_20",
            enable_v8_obs=True,
            enable_tile_placement=True,
            r14_primary_clear=True,
            pure_outcome_reward=True,
        )
        e_bonus = JungeStrongholdEnv(**kw, shaping_enabled=True)
        e_bonus.reset(seed=90001)
        e_bonus.strategy_candidates = ["band_sarkazb", "band_bonus", "band_cannot"]
        _, r_bonus, _, _, _ = e_bonus.step(ACT_PICK_STRAT_START + 1)

        e_turtle = JungeStrongholdEnv(**kw, shaping_enabled=True)
        e_turtle.reset(seed=90001)
        e_turtle.strategy_candidates = ["band_sarkazb", "band_bonus", "band_cannot"]
        _, r_turtle, _, _, _ = e_turtle.step(ACT_PICK_STRAT_START + 0)

        self.assertGreater(r_bonus, 0.5)
        self.assertLess(r_turtle, -1.0)
        self.assertGreater(r_bonus - r_turtle, 2.0)

    def test_delivered_onnx_and_facing_if_present(self) -> None:
        """若已交付 solo20_junge_tiny3.onnx，验证 2119/56 维度及实机 OnnxStrongholdBrain 原生加载与推理。"""
        onnx_p = _MAA / "models" / "solo20_junge_tiny3.onnx"
        if not onnx_p.is_file():
            self.skipTest("solo20_junge_tiny3.onnx 尚未交付，训练完成后自动启用此验收")
        from agent.onnx_brain import OnnxStrongholdBrain
        from facing_policy import FacingPolicy

        brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=str(onnx_p))
        self.assertIsNotNone(brain.session)
        self.assertEqual(brain.obs_dim, V8_OBS_DIM)
        self.assertEqual(brain.num_actions, V8_NUM_ACTIONS)

        sidecar = onnx_p.with_suffix(".facing.npz")
        if sidecar.is_file():
            fp = FacingPolicy.load(sidecar, base_path=onnx_p)
            self.assertIsNotNone(fp)
            self.assertIsNotNone(getattr(brain, "_facing_policy", None))

        sid, _ = brain.predict_opening_strategy(["band_sarkazb", "band_bonus", "band_amiya"])
        self.assertIn(sid, ("band_sarkazb", "band_bonus", "band_amiya"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
