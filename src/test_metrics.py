"""Regression checks for threshold selection; run with unittest discovery."""
import unittest

import numpy as np
from sklearn.metrics import f1_score

from train import best_f1


class ThresholdTests(unittest.TestCase):
    def test_ties_cannot_split_a_run(self):
        y = np.array([1, 0, 0, 0])
        p = np.full(4, 0.5)
        score, threshold = best_f1(y, p)
        self.assertAlmostEqual(score, 0.4)
        self.assertAlmostEqual(score, f1_score(y, p >= threshold))

    def test_matches_exhaustive_threshold_search(self):
        rng = np.random.default_rng(31)
        for _ in range(20):
            y = rng.integers(0, 2, 200)
            p = rng.integers(0, 15, 200) / 15
            score, threshold = best_f1(y, p)
            expected = max(f1_score(y, p >= t) for t in np.unique(p))
            self.assertAlmostEqual(score, expected)
            self.assertAlmostEqual(score, f1_score(y, p >= threshold))

    def test_degenerate_labels_and_invalid_input(self):
        self.assertEqual(best_f1(np.zeros(3), np.arange(3))[0], 0)
        self.assertEqual(best_f1(np.ones(3), np.arange(3))[0], 1)
        with self.assertRaises(ValueError):
            best_f1(np.ones(2), np.array([0.1, np.nan]))


if __name__ == "__main__":
    unittest.main()
