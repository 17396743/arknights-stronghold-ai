"""Small CPU regression checks for the training and deployment paths."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compact_rollout import SETTINGS
from env import ACT_PLACE_START, V8_NUM_ACTIONS, V8_OBS_DIM

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from checkpoint_config import load_model
    from compact_distill import data_split, init_student, policy_loss, save
    from model import StrongholdActorCritic
    from train import save_checkpoint


@unittest.skipIf(torch is None, "Requires torch")
class TestCompactDistill(unittest.TestCase):
    def test_student_budgets_and_interface(self):
        with torch.device("meta"):
            for kind, count in (("tiny", 3_133_213), ("mid8", 7_964_957)):
                net = init_student(kind)
                self.assertEqual(net.param_count(), count)
                self.assertEqual((net.obs_dim, net.num_actions), (V8_OBS_DIM, V8_NUM_ACTIONS))
                self.assertEqual((net.total_tokens, net.num_blocks), (96, 4))
                self.assertTrue(net.use_hl_gauss_value and net.has_tile_head)
                self.assertFalse(net.use_aux_heads)

    def test_legal_only(self):
        logits = torch.zeros(2, V8_NUM_ACTIONS, requires_grad=True)
        teacher = torch.full_like(logits, 1e5)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[0, 0] = True
        mask[1, ACT_PLACE_START:ACT_PLACE_START + 2] = True
        teacher[1, ACT_PLACE_START:ACT_PLACE_START + 2] = torch.tensor([5.0, -1.0])
        v = torch.zeros(2)
        loss = policy_loss(logits, v, teacher, v, mask, 0.15)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[~mask] == 0).all())
        self.assertTrue((logits.grad[0] == 0).all())
        self.assertLess(logits.grad[1, ACT_PLACE_START].item(), 0.0)

    def test_split_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "data.npz"
            seeds = np.array([20, 21, 20, 21, 21])
            mask = np.ones((5, V8_NUM_ACTIONS), bool)
            np.savez(file, seed=seeds, obs=np.zeros((5, V8_OBS_DIM), np.float16),
                     mask=mask, logits=np.zeros_like(mask, dtype=np.float32), value=seeds.astype(np.float32))
            file.with_suffix(".json").write_text(json.dumps(dict(teacher_sha256="abc", settings=SETTINGS)))
            train, val = data_split([file], "abc", "cpu")
            self.assertEqual(train[-1].tolist(), [21, 21, 21])
            self.assertEqual(val[-1].tolist(), [20, 20])
            with self.assertRaises(ValueError):
                data_split([file, file], "abc", "cpu")
            with self.assertRaises(ValueError):
                data_split([file], "other", "cpu")

    def test_both_checkpoint_writers_preserve_custom_dims(self):
        net = StrongholdActorCritic(V8_OBS_DIM, V8_NUM_ACTIONS, 16, 1,
                                    ffn_dim=28, fusion_ffn_dim=12, use_hl_gauss_value=True).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "student.pt"
            for writer in (lambda: save(net, path, {}), lambda: save_checkpoint(net, None, path, {})):
                writer()
                net2 = load_model(torch.load(path, map_location="cpu", weights_only=True), "cpu")
                self.assertEqual((net2.ffn_dim, net2.fusion_ffn_dim), (28, 12))
                for a, b in zip(net.parameters(), net2.parameters(), strict=True):
                    torch.testing.assert_close(a, b)
