"""CPU-only checks for the independent ONNX evaluator, without model files."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compact_ort_eval as evaluation


class CompactOrtTests(unittest.TestCase):
    def test_model_bytes_read_only_the_champion(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.onnx"
            path.write_bytes(b"model")
            package = path.with_suffix(".zip")
            with zipfile.ZipFile(package, "w") as bundle:
                bundle.writestr("unused.onnx", b"other")
                bundle.writestr(evaluation.CHAMPION, path.read_bytes())
            self.assertEqual(evaluation.model_bytes(package), evaluation.model_bytes(path))
            self.assertEqual(list(Path(td).glob("*.onnx")), [path])

    def test_invalid_logits_and_masks(self):
        obs = np.zeros((1, 2), dtype=np.float32)
        mask = np.array([[False, True]])
        session = Mock()
        for logits in ([[1, 0]], [[1, np.nan]]):
            session.run.return_value = np.array(logits), np.zeros(1)
            with self.assertRaises(ValueError):
                evaluation.predict(session, obs, mask)
        with self.assertRaises(ValueError):
            evaluation.predict(session, obs, np.zeros_like(mask))

    def test_batch_finishes_different_seeds_independently(self):
        obs = np.zeros(evaluation.V8_OBS_DIM, dtype=np.float32)
        info = dict(action_mask=np.ones(evaluation.V8_NUM_ACTIONS, dtype=bool))
        games = [Mock(), Mock()]
        for game in games:
            game.reset.return_value = (obs, info)
        win = dict(round=15, cleared=True, r15_boss_cleared=False)
        loss = dict(round=14, cleared=False, r15_boss_cleared=False)
        games[0].step.side_effect = [(obs, 1.5, False, False, info), (obs, 3.5, True, False, win)]
        games[1].step.return_value = (obs, -1, True, False, loss)
        session = Mock()
        session.run.side_effect = [(np.zeros((n, evaluation.V8_NUM_ACTIONS)), np.zeros(n)) for n in [2, 1]]
        with patch.object(evaluation, "new_env", side_effect=games):
            rows = evaluation.play_batch(session, [111, 222])
        self.assertEqual([(r["seed"], r["steps"], r["cleared"], r["r15"]) for r in rows],
                         [(222, 1, False, False), (111, 2, True, False)])
        self.assertEqual([r["episode_return"] for r in rows], [-1.0, 5.0])


if __name__ == "__main__":
    unittest.main()
