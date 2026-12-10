import unittest

import numpy as np
import polars as pl

import subrun_rules as SR


def tab(rows):
    return pl.DataFrame(rows, schema=["pos", "building_id", "site_id", "series", "run_id", "stuck", "first"], orient="row")


def runs(site, n_series, first_label, per=4, length=3):
    rows, y = [], []
    for s in range(n_series):
        for r in range(per):
            for i in range(length):
                rows.append((0, s, site, s * 10, r, True, i == 0))
                y.append(first_label if i == 0 else 1)
    return rows, y


class SubrunTest(unittest.TestCase):
    def test_site_convention(self):
        a, ya = runs(1, 3, 0)          # labels start at the second row
        b, yb = runs(2, 3, 1)          # labels start at the first row
        c, yc = runs(3, 2, 0)          # too few series
        t, y = tab(a + b + c), np.array(ya + yb + yc)
        self.assertEqual(SR.skip_sites(t, y, np.ones(len(y), bool)), [1])
        m = SR.first_rows(t, [1])
        self.assertEqual(int(m.sum()), 12)
        self.assertTrue((y[m] == 0).all())

    def test_labels_of_excluded_rows_are_not_used(self):
        a, ya = runs(1, 3, 0)
        self.assertEqual(SR.skip_sites(tab(a), np.array(ya), np.zeros(len(ya), bool)), [])

    def test_apply_order(self):
        p = np.array([.9, .1, .9, .2])
        q = SR.apply(p, np.array([1, 0, 1, 0], bool), np.array([0, 1, 0, 0], bool), np.array([0, 0, 1, 0], bool))
        self.assertEqual(q.tolist(), [0, 1, 1, .2])


if __name__ == "__main__":
    unittest.main()
