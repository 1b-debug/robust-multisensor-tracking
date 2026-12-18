"""CPU unit tests. Run python -m unittest point_quality.test_quality."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import PointQuality, sample
from .prepare import partition
from .train import Reliability, augment, metrics


class PointChecks(unittest.TestCase):
    def test_binary_metrics(self):
        self.assertIsNone(metrics(np.zeros(2), np.ones(2))["ap"])
        self.assertIsNone(metrics(np.array([]), np.array([]))["brier"])
        a = metrics(np.array([1, 0, 1]), np.array([0.8, 0.8, 0.4]))
        self.assertAlmostEqual(a["ap"], 0.5 * 0.5 + 0.5 * 2 / 3)
        self.assertEqual([a["tp"], a["fp"], a["fn"]], [1, 1, 1])
        self.assertAlmostEqual(a["brier"], (0.04 + 0.64 + 0.36) / 3)
        with self.assertRaises(ValueError):
            metrics(np.array([1]), np.array([np.nan]))

    def test_partition(self):
        for seq in ("0010", "0014", "0020", "000", "-1"):
            with self.assertRaises(ValueError):
                partition(seq)
        self.assertEqual(partition("0000")["split"], "development")
        self.assertEqual(partition("0009")["split"], "train")

    def test_pointsets(self):
        rng = np.random.default_rng(17)
        groups = [rng.normal(size=(n, 3)) for n in (1, 5, 63, 64, 65, 900)]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            net = Reliability()
        x = torch.from_numpy(np.stack([sample(g) for g in groups]))
        shuffled = [rng.permutation(g) for g in groups]
        np.testing.assert_array_equal(
            x.numpy(), np.stack([sample(g) for g in shuffled])
        )
        with torch.no_grad():
            # FP32 kernels may round differently across row positions. Allow
            # about one unit-scale epsilon near zero and 8 eps otherwise.
            torch.testing.assert_close(net(x), net(x.flip(1)), rtol=1e-6, atol=1e-7)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "weights.npz"
                net.export(path)
                scorer = PointQuality(path)
                np.testing.assert_allclose(
                    scorer(groups), net(x).sigmoid().numpy(), rtol=2e-6, atol=2e-6
                )
                self.assertEqual(scorer([]).size, 0)
                self.assertEqual(scorer([np.empty((0, 3))])[0], 0)
                self.assertTrue(np.all(scorer(shuffled) == scorer(groups)))
                np.savez(path, version=2)
                with self.assertRaises(ValueError):
                    PointQuality(path)
        with self.assertRaises(ValueError):
            sample(np.full((1, 3), np.inf))
        with self.assertRaises(ValueError):
            sample(np.empty((3, 4)))

    def test_rng(self):
        x = torch.arange(384).reshape(2, 64, 3).float()
        a, b, c = [augment(x, torch.Generator().manual_seed(i)) for i in (1, 1, 2)]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(torch.equal(a, c))
        torch.testing.assert_close(
            a.norm(dim=-1).sort().values, x.norm(dim=-1).sort().values
        )


if __name__ == "__main__":
    torch.set_num_threads(3)
    unittest.main()
