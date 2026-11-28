"""Dead-series rule: in a (building, meter) series whose zero share >= `zmin`, every zero row is anomalous.

Training evidence is thin: the only training series above 0.95 (99.9% zeros) is labelled
anomalous on all rows, including the seasonal zero runs that rule A exempts; the next one
(0.902) is NOT (27% of its zeros are labelled), so the cut-off lies in (0.902, 0.999].
Prints the OOF effect on the given OOF file and writes a probe submission on top of `--base`.

    python src/dead_rule.py --base submissions/sub_reg_mag.csv --zmin 0.95 --out submissions/x.csv
        [--oof outputs/episode_candidate/sub_regularized.oof.npy --threshold 0.2737]

Only files from the Competition Data page are used.
"""
import argparse

import numpy as np
import polars as pl


def dead_zero_mask(frame, zmin):
    """Boolean Series aligned with `frame` (needs building_id, meter, meter_reading)."""
    k = ["building_id", "meter"]
    z = pl.col("meter_reading") == 0
    return frame.select((z & (z.mean().over(k) >= zmin)).alias("m"))["m"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--zmin", type=float, default=0.95)
    ap.add_argument("--oof", default="outputs/episode_candidate/sub_regularized.oof.npy")
    ap.add_argument("--threshold", type=float, default=0.2737125098705292)
    a = ap.parse_args()

    tr = pl.read_parquet(f"{a.cache}/feat_train.parquet", columns=["building_id", "meter", "meter_reading", "anomaly"])
    y = tr["anomaly"].to_numpy()
    pred = np.load(a.oof) > a.threshold
    m = dead_zero_mask(tr, a.zmin).to_numpy()
    f1 = lambda p: 2 * (p & (y == 1)).sum() / (p.sum() + y.sum())
    print(f"train: rule rows {m.sum()}, label rate {y[m].mean() if m.any() else float('nan'):.4f}; "
          f"OOF F1 {f1(pred):.5f} -> {f1(pred | m):.5f}")

    te = pl.read_parquet(f"{a.cache}/test.parquet", columns=["row_id", "building_id", "meter", "meter_reading"])
    rows = te.filter(dead_zero_mask(te, a.zmin))["row_id"]
    sub = pl.read_csv(a.base)
    before = int(sub["anomaly"].sum())
    sub = sub.with_columns(anomaly=pl.when(pl.col("row_id").is_in(rows.implode())).then(1)
                           .otherwise(pl.col("anomaly")).cast(pl.Int8))
    assert sub.height == 3999646 and sub["row_id"].n_unique() == sub.height
    sub.write_csv(a.out)
    per = te.filter(dead_zero_mask(te, a.zmin)).group_by(["building_id", "meter"]).agg(n=pl.len()).rows()
    print(f"{a.out}: zmin {a.zmin}, series {per}; positives {before} -> {int(sub['anomaly'].sum())}")


if __name__ == "__main__":
    main()
