import unittest

import numpy as np
import polars as pl

from rule_features import add_rule


def series(building, meter, zero_ranges, n=8784):
    v = np.ones(n)
    for a, b in zero_ranges:
        v[a:b + 1] = 0
    return pl.DataFrame({"building_id": building, "meter": meter, "h": np.arange(n, dtype=np.int32), "meter_reading": v})


def flagged(d):
    x = add_rule(d).sort("h")
    return set(x.filter(pl.col("ra"))["h"].to_list())


class RuleATest(unittest.TestCase):
    def test_electricity_every_zero(self):
        self.assertEqual(flagged(series(1, 0, [(10, 10), (4000, 4002)])), {10, 4000, 4001, 4002})

    def test_min_run_48(self):
        self.assertEqual(flagged(series(1, 1, [(100, 146)])), set())            # 47 rows
        self.assertEqual(flagged(series(1, 1, [(100, 147)])), set(range(100, 148)))

    def test_chilled_water_wrap_needs_both_ends(self):
        self.assertEqual(flagged(series(1, 1, [(0, 600), (8200, 8783)])), set())
        self.assertEqual(flagged(series(1, 1, [(0, 600)])), set(range(0, 601)))
        self.assertEqual(flagged(series(1, 1, [(0, 499), (8200, 8783)])),
                         set(range(0, 500)) | set(range(8200, 8784)))

    def test_a2_wrap_needs_autumn_start(self):
        d = series(1, 1, [(0, 1425), (2791, 8783)])
        self.assertEqual(flagged(d), set())
        self.assertEqual(add_rule(d, wrap_dec=4833).filter(pl.col("ra")).height, 1426 + 5993)
        x = add_rule(series(1, 1, [(0, 1425), (6876, 8783)]), wrap_dec=4833)
        self.assertEqual(x.filter(pl.col("ra")).height, 0)

    def test_heating_summer_window(self):
        for meter in (2, 3):
            self.assertEqual(flagged(series(1, meter, [(3000, 7500)])), set())
            self.assertEqual(flagged(series(1, meter, [(2999, 3100)])), set(range(2999, 3101)))
            self.assertEqual(flagged(series(1, meter, [(7400, 7501)])), set(range(7400, 7502)))

    def test_rows_not_hours_define_runs(self):
        d = series(1, 2, [(100, 160)]).filter((pl.col("h") < 120) | (pl.col("h") > 130))   # 50 rows left
        self.assertEqual(len(flagged(d)), 50)


if __name__ == "__main__":
    unittest.main()
