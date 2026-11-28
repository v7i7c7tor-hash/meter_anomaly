"""Category probe: sub_rules + "absurd magnitude" readings forced to 1.

A reading is flagged when it exceeds 10x the largest reading of every OTHER series
(train + test) of the same meter type. No training series has such readings, so
this cannot be validated on OOF; it is a Public-LB probe, not part of sub_rules.
"""
import sys

import numpy as np
import polars as pl

cache, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
cols = ["building_id", "meter", "meter_reading"]
te = pl.read_parquet(f"{cache}/test.parquet", columns=["row_id"] + cols)
tr = pl.read_parquet(f"{cache}/train.parquet", columns=cols)
mx = pl.concat([tr, te.select(cols)]).group_by(["building_id", "meter"]).agg(mx=pl.col("meter_reading").max())
mx = mx.with_columns(top=pl.col("mx").max().over("meter"),
                     second=pl.col("mx").sort(descending=True).slice(1, 1).first().over("meter"))
# largest reading among the other series of the meter type
mx = mx.with_columns(other=pl.when(pl.col("mx") == pl.col("top")).then(pl.col("second")).otherwise(pl.col("top")))
te = te.join(mx.select(["building_id", "meter", "other"]), on=["building_id", "meter"])
flag = te.filter(pl.col("meter_reading") > 10 * pl.col("other"))
sub = pl.read_csv(base)
before = int(sub["anomaly"].sum())
sub = sub.with_columns(anomaly=pl.when(pl.col("row_id").is_in(flag["row_id"].implode())).then(1)
                       .otherwise(pl.col("anomaly")).cast(pl.Int8))
assert sub.height == 3999646 and sub["row_id"].n_unique() == sub.height
sub.write_csv(out)
print(f"flagged rows {flag.height} in {flag.select(['building_id', 'meter']).unique().height} series; "
      f"positives {before} -> {int(sub['anomaly'].sum())}")
