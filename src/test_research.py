import unittest

import numpy as np

from research_runs import structural_encoding, weighted_best
from peer_features import PeerEncoder
from train import best_f1


class ResearchTests(unittest.TestCase):
    def test_peer_labels_exclude_validation_and_query_building(self):
        peer = PeerEncoder.__new__(PeerEncoder)
        peer.x = np.array([[0., 0.], [1., 1.], [2., 2.]])
        peer.buildings = np.array([10, 11, 12])
        peer.meters = np.ones(3)
        peer.tr = np.array([0, 0, 1, 2])
        peer.te = np.array([2])
        y = np.array([1., 0., 0., 1.])
        fit = np.array([True, True, True, False])
        def encode(labels):
            return peer.transform(labels, np.ones(4), np.ones(4), fit)
        a, b, _ = encode(y)
        changed = y.copy()
        changed[3] = 0
        a2, b2, _ = encode(changed)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)
        changed[:2] = 0
        a3, _, _ = encode(changed)
        np.testing.assert_array_equal(a[:2], a3[:2])
        self.assertTrue(np.isfinite(a).all())
        self.assertNotEqual(a[2, 6], a3[2, 6])

    def test_group_encoding_excludes_validation_and_own_building(self):
        names = ["meter", "site_id", "is_zero", "run_len", "s_zero"]
        x = np.tile([1, 0, 1, 24, .5], (5, 1))
        bids = np.array([10, 10, 11, 12, 13])
        fit = np.array([True, True, True, False, False])
        y = np.array([1., 0., 0., 1., 1.])
        def encode(labels):
            return structural_encoding(x, x[:1], names, bids, bids[:1], labels, np.ones(5), fit)
        a, b, _ = encode(y)
        changed = y.copy()
        changed[~fit] = 0
        a2, b2, _ = encode(changed)
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(b, b2)
        changed[:2] = 0
        a3, _, _ = encode(changed)
        np.testing.assert_array_equal(a[:2], a3[:2])
        self.assertNotEqual(a[2, 0], a3[2, 0])

    def test_weighted_soft_labels_equal_expanded_rows(self):
        y = np.array([.5, 1., 0.])
        w = np.array([2, 3, 2])
        p = np.array([.7, .7, .1])
        actual = weighted_best(y, w, p)
        expected = best_f1(np.array([1, 0, 1, 1, 1, 0, 0]), np.repeat(p, w))
        np.testing.assert_allclose(actual, expected)


if __name__ == "__main__":
    unittest.main()
