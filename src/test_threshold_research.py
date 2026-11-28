import unittest
import numpy as np

from threshold_research import GRID, group_curves


class CurvesTests(unittest.TestCase):
    def test_group_curve_matches_direct_soft_weighted_f1_with_ties(self):
        y = np.array([0., .5, 1., 1., 0.])
        p = np.array([.05, .25, .25, .5, .8])
        w = np.array([2, 4, 3, 5, 1])
        g = np.array([0, 0, 1, 1, 1])
        num, den = group_curves(y,p,w,g)
        for i,t in enumerate(GRID):
            for b in (0,1):
                m = g==b
                self.assertAlmostEqual(num[b,i], 2*np.sum(w[m]*y[m]*(p[m]>=t)))
                self.assertAlmostEqual(den[b,i], np.sum(w[m]*(y[m]+(p[m]>=t))))


if __name__ == '__main__':
    unittest.main()
