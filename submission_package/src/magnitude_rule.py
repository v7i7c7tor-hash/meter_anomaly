"""Population-magnitude rule: force readings far above every OTHER series of the meter type to 1.

A test reading is flagged when it exceeds `factor` x the largest reading found in any
other (building, meter) series of the same meter type (train + test, readings only).
No training series has such readings, so the rule cannot be scored on OOF. The
factor-10 version was confirmed on the Public leaderboard (0.92863 -> 0.94016 on top
of sub_rules2); smaller factors / single meter types are probes.

Only files from the Competition Data page are used; nothing identifies a building.

    python src/magnitude_rule.py --base submissions/sub_rules2.csv --out submissions/x.csv
        [--factor 10] [--meters 2 3] [--cache cache]
"""
import argparse

import polars as pl

COLS = ["building_id", "meter", "meter_reading"]


def flagged_rows(cache, factor=10.0, meters=None):
    """Test rows (row_id, building_id, meter) whose reading exceeds factor x the other-series maximum."""
    te = pl.read_parquet(f"{cache}/test.parquet", columns=["row_id"] + COLS)
    tr = pl.read_parquet(f"{cache}/train.parquet", columns=COLS)
    mx = pl.concat([tr, te.select(COLS)]).group_by(["building_id", "meter"]).agg(mx=pl.col("meter_reading").max())
    mx = mx.with_columns(top=pl.col("mx").max().over("meter"),
                         second=pl.col("mx").sort(descending=True).slice(1, 1).first().over("meter"))
    mx = mx.with_columns(other=pl.when(pl.col("mx") == pl.col("top")).then(pl.col("second")).otherwise(pl.col("top")))
    te = te.join(mx.select(["building_id", "meter", "other"]), on=["building_id", "meter"])
    flag = te.filter(pl.col("meter_reading") > factor * pl.col("other"))
    if meters is not None:
        flag = flag.filter(pl.col("meter").is_in(meters))
    return flag.select(["row_id", "building_id", "meter"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--factor", type=float, default=10.0)
    ap.add_argument("--meters", type=int, nargs="*", default=None)
    a = ap.parse_args()
    flag = flagged_rows(a.cache, a.factor, a.meters)
    sub = pl.read_csv(a.base)
    before = int(sub["anomaly"].sum())
    sub = sub.with_columns(anomaly=pl.when(pl.col("row_id").is_in(flag["row_id"].implode())).then(1)
                           .otherwise(pl.col("anomaly")).cast(pl.Int8))
    assert sub.height == 3999646 and sub["row_id"].n_unique() == sub.height
    assert sub["anomaly"].is_in([0, 1]).all()
    sub.write_csv(a.out)
    per = flag.group_by(["building_id", "meter"]).agg(n=pl.len()).sort("n", descending=True)
    print(f"{a.out}: factor {a.factor}, flagged {flag.height} rows in {per.height} series {per.rows()}; "
          f"positives {before} -> {int(sub['anomaly'].sum())}")


if __name__ == "__main__":
    main()
