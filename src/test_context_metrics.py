import unittest

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

from compare_context import counts, f1_counts
from compare_context_splits import soft_ap


class AggregationTests(unittest.TestCase):
    def test_group_counts_match_direct_f1(self):
        y = np.array([1, 0, 1, 0, 1, 1])
        pred = np.array([1, 1, 0, 0, 1, 0], bool)
        b = np.array([0, 0, 1, 1, 2, 2])
        c = counts(y, pred, b)
        self.assertAlmostEqual(float(f1_counts(c.sum(axis=1))), f1_score(y, pred))
        self.assertAlmostEqual(float(f1_counts(c[:, [0, 0, 2]].sum(axis=1))),
                               f1_score(y[[0, 1, 0, 1, 4, 5]], pred[[0, 1, 0, 1, 4, 5]]))

    def test_soft_ap_matches_expanded_labels_including_ties(self):
        y = np.array([.5, 1., 0., .25])
        w = np.array([4, 3, 2, 4])
        p = np.array([.7, .7, .2, .1])
        labels = np.concatenate([np.r_[np.ones(int(a * b)), np.zeros(int((1-a)*b))] for a,b in zip(y,w)])
        self.assertAlmostEqual(soft_ap(y, w, p), average_precision_score(labels, np.repeat(p, w)))


if __name__ == "__main__":
    unittest.main()
