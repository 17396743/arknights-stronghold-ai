"""V8 前馈层回归压缩和 checkpoint 兼容性。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from checkpoint_config import load_model, model_kwargs
from env import V8_NUM_ACTIONS, V8_OBS_DIM

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from compact_prune import _Moments, prune
    from model import StrongholdActorCritic


class TestCompactConfig(unittest.TestCase):
    def test_optional_widths(self):
        old = dict(obs_dim=V8_OBS_DIM, num_actions=V8_NUM_ACTIONS)
        self.assertIsNone(model_kwargs(old)["ffn_dim"])
        self.assertIsNone(model_kwargs(old)["fusion_ffn_dim"])
        new = dict(old, meta=dict(ffn_dim=1024, fusion_ffn_dim=384), ffn_dim=896)
        self.assertEqual(model_kwargs(new)["ffn_dim"], 896)
        self.assertEqual(model_kwargs(new)["fusion_ffn_dim"], 384)


@unittest.skipIf(torch is None, "需要 PyTorch")
class TestCompactPrune(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.config = dict(
            obs_dim=V8_OBS_DIM, num_actions=V8_NUM_ACTIONS, hidden_dim=16, num_blocks=2,
            use_hl_gauss_value=True, use_simba_norm=True, use_aux_heads=True,
        )
        self.teacher = StrongholdActorCritic(**self.config).eval()

    def test_fit_restores_correlated_channels_and_mean(self):
        # 两份带偏移的相关特征。选取任意一份后都能回归出另一份的输出。
        x = torch.randn(7, 3, 4)
        x = torch.cat((x, 0.5 * x + 2), -1)
        fc2 = torch.nn.Linear(8, 4)
        with torch.no_grad():
            fc2.weight.copy_(torch.eye(4).repeat(1, 2))
            stats = _Moments(fc2)
            for batch in x.split(3):
                stats.collect(fc2, (batch,))
            keep, w, b = stats.fit(fc2, 4, ridge=1e-4)
            torch.testing.assert_close(stats.mean, x.mean((0, 1)))
            fitted = torch.nn.functional.linear(x[..., keep], w, b)
            torch.testing.assert_close(fitted, fc2(x), rtol=0, atol=5e-4)

    def test_model_calibration_reload_and_gradients(self):
        obs = torch.rand(19, V8_OBS_DIM)
        mask = torch.rand(19, V8_NUM_ACTIONS) > 0.5
        before = {k: v.clone() for k, v in self.teacher.state_dict().items()}
        original = load_model(dict(self.config, model_state=before), "cpu")
        self.assertEqual((original.ffn_dim, original.fusion_ffn_dim), (64, 32))
        with torch.inference_mode():
            student = prune(self.teacher, obs, batch_size=7)
        self.assertFalse(student.training or student.use_aux_heads)
        self.assertEqual((student.ffn_dim, student.fusion_ffn_dim), (32, 12))
        self.assertLess(student.param_count(), self.teacher.param_count())
        self.assertNotEqual(student.type_emb.data_ptr(), self.teacher.type_emb.data_ptr())
        for k, value in self.teacher.state_dict().items():
            torch.testing.assert_close(value, before[k], rtol=0, atol=0)
        torch.testing.assert_close(student.layers[1].qkv.weight, self.teacher.layers[1].qkv.weight)
        ckpt = dict(self.config, model_state=student.state_dict(), use_aux_heads=False,
                    ffn_dim=student.ffn_dim, fusion_ffn_dim=student.fusion_ffn_dim)
        restored = load_model(ckpt, "cpu")
        logits, values = student(obs, mask)
        torch.testing.assert_close((logits, values), restored(obs, mask))
        self.assertTrue((logits[~mask] < -1e6).all())
        (logits[mask].mean() + values.mean()).backward()
        for block in [*student.layers, *student.fusion_blocks]:
            self.assertTrue(torch.isfinite(block.fc2.weight.grad).all())

    def test_single_observation_and_unchanged_width(self):
        obs = torch.zeros(1, V8_OBS_DIM)
        student = prune(self.teacher, obs)
        self.assertTrue(torch.isfinite(student(obs)[0]).all())
        same = prune(self.teacher, obs, ffn_dim=64, fusion_ffn_dim=32)
        torch.testing.assert_close(same(obs), self.teacher(obs), rtol=0, atol=0)

    def test_input_validation(self):
        obs = torch.zeros(4, V8_OBS_DIM)
        for invalid in (obs[:0], obs[:, :-1], obs.double()):
            with self.assertRaises(ValueError):
                prune(self.teacher, invalid)
        for kwargs in (dict(batch_size=0), dict(ridge=0), dict(ffn_dim=65), dict(fusion_ffn_dim=0)):
            with self.assertRaises(ValueError):
                prune(self.teacher, obs, **kwargs)
        with self.assertRaises(ValueError):
            prune(self.teacher.train(), obs)
