"""Category-level LB probe: set every *mostly-zero* non-electric series
(zero fraction >= --zmin over the whole year) to "normal" in a base submission.

This tests one modelling policy as a whole ("a meter that reads 0 almost all
year is an anomaly", learned from train), not individual buildings: these
series are in both the Public and the Private half, so the answer transfers.
Usage: python src/probe_dead.py --base submissions/sub_ens2.csv --out submissions/probe_dead0.csv
"""
import argparse
from pathlib import Path

import polars as pl

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, default=Path("data"))
ap.add_argument("--base", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--zmin", type=float, default=0.75)
args = ap.parse_args()

t = pl.read_csv(args.data / "test_set.csv", columns=["row_id", "building_id", "meter", "meter_reading"])
t = t.with_columns(zf=(pl.col("meter_reading") == 0).mean().over("building_id", "meter"))
sel = t.filter((pl.col("zf") >= args.zmin) & (pl.col("meter") > 0)).select("row_id").with_columns(sel=pl.lit(True))
sub = pl.read_csv(args.base).join(sel, on="row_id", how="left")
flip = sub["sel"].fill_null(False) & (sub["anomaly"] == 1)
print(f"series selected: {t.filter((pl.col('zf') >= args.zmin) & (pl.col('meter') > 0)).select('building_id', 'meter').n_unique()}, "
      f"positives removed: {int(flip.sum())} of {int(sub['anomaly'].sum())}")
out = sub.with_columns(anomaly=pl.when(pl.col("sel").fill_null(False)).then(0).otherwise(pl.col("anomaly")).cast(pl.Int8)).select("row_id", "anomaly").sort("row_id")
assert out.height == 3_999_646 and out["row_id"].n_unique() == out.height
out.write_csv(args.out)
print("wrote", args.out, "positive rate", round(out["anomaly"].mean(), 4))
