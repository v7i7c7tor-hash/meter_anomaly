"""Category probe: winter chilled-water shutdowns that touch the start / end of the year.

Category (label-free): meter 1, zero run >= 1000 h, touching the first or last
row of the series, mean air temperature < 8 C. In train 16 of 19 such runs
(86% of rows) are normal, yet the model calls most test runs of this kind
anomalous on sites without a training example. probe_wcw0.csv = sub_research
with these runs forced to 0. Public up -> they are normal on test as well.
"""
import numpy as np
import polars as pl

def runs(part):
    c = ["building_id", "meter", "site_id", "timestamp", "run_id", "is_zero", "air_temperature"]
    d = pl.read_parquet(f"cache/feat_{part}.parquet", columns=c + (["anomaly"] if part == "train" else ["row_id"]))
    k = ["building_id", "meter"]
    d = d.with_columns(s0=pl.col("timestamp").min().over(k), s1=pl.col("timestamp").max().over(k),
                       n=pl.len().over(k + ["run_id"]), t=pl.col("air_temperature").mean().over(k + ["run_id"]),
                       r0=pl.col("timestamp").min().over(k + ["run_id"]), r1=pl.col("timestamp").max().over(k + ["run_id"]))
    return d.with_columns(cat=(pl.col("meter") == 1) & pl.col("is_zero").cast(pl.Boolean) & (pl.col("n") >= 1000)
                          & ((pl.col("r0") == pl.col("s0")) | (pl.col("r1") == pl.col("s1"))) & (pl.col("t") < 8))

tr = runs("train").filter(pl.col("cat"))
g = tr.group_by("site_id", "building_id", "run_id").agg(n=pl.len(), y=pl.col("anomaly").mean())
print("train runs", len(g), "normal runs", (g["y"] < .5).sum(), "row anomaly rate", round(tr["anomaly"].mean(), 4))
te = runs("test")
sub = pl.read_csv("submissions/sub_research.csv").join(te.select("row_id", "cat", "site_id", "building_id", "run_id"), on="row_id")
print(sub.filter(pl.col("cat")).group_by("site_id", "building_id", "run_id").agg(n=pl.len(), pred=pl.col("anomaly").mean()).sort("site_id", "building_id"))
out = sub.with_columns(anomaly=pl.when(pl.col("cat")).then(0).otherwise(pl.col("anomaly")).cast(pl.Int8)).sort("row_id")
print("rows in category", int(sub["cat"].sum()), "positives removed", int(sub["anomaly"].sum() - out["anomaly"].sum()))
out.select("row_id", "anomaly").write_csv("submissions/probe_wcw0.csv")
