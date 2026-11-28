import unittest
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from episode_features import NAMES, build_episodes, series_episodes


class EpisodeTests(unittest.TestCase):
    def test_interrupted_plateau_and_no_merging_unrelated_value(self):
        v = np.array([2., 2., 9., 2., 2., 2., 5., 5.])
        x = series_episodes(v, np.arange(8), np.array([0, 3, 6]), np.array([1, 5, 7]))
        self.assertAlmostEqual(x[0, NAMES.index("ep1_purity")], 5/6, places=6)
        self.assertAlmostEqual(x[1, NAMES.index("ep1_run_share")], 3/5, places=6)
        self.assertAlmostEqual(x[2, NAMES.index("ep1_purity")], 1.)
        self.assertAlmostEqual(x[2, NAMES.index("ep1_log_parts")], np.log(2), places=6)

    def test_missing_hours_break_nearflat_and_are_visible_in_coverage(self):
        v = np.array([1., 1., 1., 1.])
        h = np.array([0, 1, 100, 101])
        x = series_episodes(v, h, np.array([0]), np.array([3]))
        self.assertAlmostEqual(x[0, NAMES.index("ep1_coverage")], 4/102, places=6)
        self.assertAlmostEqual(x[0, NAMES.index("nf1_log_length")], np.log(3), places=6)
        self.assertAlmostEqual(x[0, NAMES.index("nf1_run_share")], 2.)

    def test_nearflat_distinguishes_slow_ramp(self):
        v = np.array([10., 10., 10.02, 10.04, 10.04, 20.])
        x = series_episodes(v, np.arange(6), np.array([0, 3]), np.array([1, 4]))
        self.assertGreater(x[0, NAMES.index("nf10_log_length")], x[0, NAMES.index("nf1_log_length")])
        self.assertGreater(x[0, NAMES.index("nf10_log_range")], 0)

    def test_input_order_and_other_buildings_are_isolated(self):
        f = pl.DataFrame({"building_id": [2]*5+[4]*5, "meter": [0]*10,
                          "run_id": [1,1,2,3,3]*2, "meter_reading": [1.,1.,9.,1.,1.,3.,3.,5.,7.,7.],
                          "timestamp": [datetime(2016,1,1)+timedelta(hours=i) for i in range(5)]*2,
                          "anomaly": [0]*10})
        sel = np.array([0,2,3,5])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feat_train.parquet"
            f.write_parquet(path)
            a = build_episodes(tmp,"train",sel)
            f.reverse().with_columns(anomaly=pl.lit(1)).write_parquet(path)
            b = build_episodes(tmp,"train",sel)
            np.testing.assert_array_equal(a,b)
            f.with_columns(pl.when(pl.col('building_id')==4).then(pl.col('meter_reading')*100)
                           .otherwise(pl.col('meter_reading')).alias('meter_reading')).write_parquet(path)
            c = build_episodes(tmp,"train",sel)
            np.testing.assert_array_equal(a[:2],c[:2])


if __name__ == "__main__":
    unittest.main()
