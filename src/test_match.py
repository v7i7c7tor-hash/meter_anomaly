import unittest

import numpy as np

from match_features import MatchEncoder, NAMES


class MatchEncoderTest(unittest.TestCase):
    def make(self):
        enc = object.__new__(MatchEncoder)
        enc.n_tr, enc.n_te = 4, 2
        # train targets 0..3; run 0 matches runs 1 (jac>=.9) and 2 (>=.8); run 3 matches run 0
        enc.pairs = {"train": (np.array([0, 0, 3]), np.array([1, 2, 0]), np.array([True, False, True])),
                     "test": (np.array([0, 0]), np.array([1, 3]), np.array([True, True]))}
        return enc

    def test_only_fit_runs_contribute_labels(self):
        enc = self.make()
        y = np.array([1., 1., 0., 1.])
        fit = np.array([True, False, True, True])           # run 1 is a validation run
        a, b, names = enc.transform(y, fit)
        self.assertEqual(names, NAMES)
        self.assertTrue(np.isnan(a[0, 0]))                  # its only >=.9 match is not allowed to give a label
        self.assertEqual(a[0, 1], 0)
        self.assertEqual(a[0, 2], 0.0)                      # >=.8 pool: only run 2 (label 0)
        self.assertEqual(a[0, 3], 1)
        self.assertEqual(a[0, 4], 1)                        # label-free count still sees the match
        self.assertEqual(b[0, 0], 1.0)                      # test run: run 3 only
        self.assertEqual(b[0, 1], 1)
        self.assertTrue(np.isnan(b[1, 0]))

    def test_changing_validation_labels_changes_nothing(self):
        enc = self.make()
        fit = np.array([True, False, True, True])
        a1, b1, _ = enc.transform(np.array([1., 1., 0., 1.]), fit)
        a2, b2, _ = enc.transform(np.array([1., 0., 0., 1.]), fit)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(b1, b2)


if __name__ == "__main__":
    unittest.main()
