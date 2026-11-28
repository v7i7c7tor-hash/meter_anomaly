import unittest
import tempfile
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from context_features import NAMES, series_features, build_context


class ContextTests(unittest.TestCase):
    def test_excludes_long_target_and_handles_series_edges(self):
        v = np.r_[[1, 3, 2], np.repeat(0., 1000), [4, 2, 5]]
        x = series_features(v, np.arange(len(v)), np.array([3]), np.array([1002]))
        self.assertGreater(x[0, NAMES.index("cx_24_pre_std")], 0)
        self.assertGreater(x[0, NAMES.index("cx_24_post_std")], 0)
        self.assertAlmostEqual(x[0, NAMES.index("cx_24_pre_change")], 1.)
        x = series_features(np.zeros(10), np.arange(10), np.array([0]), np.array([9]))
        self.assertTrue(np.isnan(x[0, NAMES.index("cx_24_pre_std")]))
        self.assertTrue(np.isnan(x[0, NAMES.index("cx_24_post_std")]))
        self.assertFalse(np.isinf(x).any())

    def test_recurrence_and_missing_hour_coverage(self):
        v = np.array([2, 2, 4, 2, 2, 2, 5, 8])
        h = np.array([0, 1, 5, 6, 7, 8, 9, 10])
        x = series_features(v, h, np.array([0, 3]), np.array([1, 5]))
        self.assertAlmostEqual(x[0, NAMES.index("cx_run_value_share")], .4)
        self.assertAlmostEqual(x[1, NAMES.index("cx_run_value_share")], .6)
        self.assertAlmostEqual(x[1, NAMES.index("cx_value_previous_gap")], np.log1p(4), places=6)
        self.assertAlmostEqual(x[1, NAMES.index("cx_24_pre_coverage")], .5)

    def test_row_order_and_other_building_do_not_affect_features(self):
        frame = pl.DataFrame({"building_id": [2] * 5 + [4] * 5, "meter": [0] * 10,
                              "timestamp": [datetime(2016, 1, 1) + timedelta(hours=i) for i in range(5)] * 2,
                              "meter_reading": [1., 1., 2., 4., 4., 3., 3., 9., 5., 5.],
                              "run_id": [1, 1, 2, 3, 3] * 2, "anomaly": [0] * 10})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feat_train.parquet"
            frame.write_parquet(path)
            a = build_context(tmp, "train", np.array([0, 2, 3, 5]))
            frame.reverse().with_columns(anomaly=pl.lit(1)).write_parquet(path)
            b = build_context(tmp, "train", np.array([0, 2, 3, 5]))
            np.testing.assert_array_equal(a, b)
            frame.with_columns(pl.when(pl.col("building_id") == 4).then(pl.col("meter_reading") * 100)
                               .otherwise(pl.col("meter_reading")).alias("meter_reading")).write_parquet(path)
            c = build_context(tmp, "train", np.array([0, 2, 3, 5]))
            np.testing.assert_array_equal(a[:2], c[:2])


if __name__ == "__main__":
    unittest.main()
