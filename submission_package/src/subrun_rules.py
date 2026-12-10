"""Sub-run corrections (critique round 7): the two label patterns one probability per run cannot express.

Rule B (event_rule.py): site x hour events -> row = 1.
Rule C: the first row of a non-zero stuck run is the last true reading. Some sites label the run from its second row,
others from its first. For each site the first-row label rate is estimated on labelled stuck runs (non-zero, >= MIN_LEN
identical rows, majority label 1) of the estimation buildings only; where it is below 0.5 with at least MIN_RUNS runs
from MIN_SERIES series, the first row of a stuck run is set to 0.

apply(p, ...) changes probabilities only; order: C (first rows -> 0), then B (event rows -> 1), then rule A (already 1).
Competition data only.
"""
import numpy as np
import polars as pl

from event_rule import event_rows
from rule_features import rule_rows

MIN_LEN, MIN_RUNS, MIN_SERIES = 12, 8, 3


def stuck_table(cache, part):
    """Row-level frame in feat_<part> order: site, series, run key, position in the run, non-zero stuck flag."""
    f = pl.read_parquet(f"{cache}/feat_{part}.parquet",
                        columns=["building_id", "meter", "site_id", "timestamp", "meter_reading", "run_id", "run_len"])
    f = f.with_columns(pos=pl.int_range(pl.len()), stuck=(pl.col("meter_reading") > 0) & (pl.col("run_len") >= MIN_LEN),
                       series=pl.col("building_id") * 10 + pl.col("meter"))
    f = f.with_columns(first=pl.col("timestamp") == pl.col("timestamp").min().over(["building_id", "meter", "run_id"]))
    return f.select("pos", "building_id", "site_id", "series", "run_id", "stuck", "first")


def site_first_rate(tab, y, use):
    t = tab.with_columns(y=pl.Series(y).cast(pl.Float64), use=pl.Series(use)).filter(pl.col("stuck") & pl.col("use"))
    r = t.group_by(["site_id", "series", "run_id"]).agg(m=pl.col("y").mean(), f=pl.col("y").filter(pl.col("first")).first())
    r = r.filter(pl.col("m") >= .5)
    return r.group_by("site_id").agg(runs=pl.len(), series=pl.col("series").n_unique(), rate=pl.col("f").mean()).sort("site_id")


def skip_sites(tab, y, use):
    g = site_first_rate(tab, y, use)
    return g.filter((pl.col("runs") >= MIN_RUNS) & (pl.col("series") >= MIN_SERIES) & (pl.col("rate") < .5))["site_id"].to_list()


def first_rows(tab, sites):
    return (tab["stuck"] & tab["first"] & tab["site_id"].is_in(sites)).to_numpy()


def masks_train(cache, y, fold):
    """Out-of-fold (C first-row mask, B event mask) for the training rows."""
    tab, c = stuck_table(cache, "train"), np.zeros(len(y), bool)
    for k in np.unique(fold):
        c |= first_rows(tab, skip_sites(tab, y, fold != k)) & (fold == k)
    return c, event_rows(cache, "train", y, fold)


def masks_test(cache, y):
    tr, te = stuck_table(cache, "train"), stuck_table(cache, "test")
    return first_rows(te, skip_sites(tr, y, np.ones(len(y), bool))), event_rows(cache, "test", y)


def apply(p, c, b, rule):
    q = p.copy()
    q[c] = 0
    q[b | rule] = 1
    return q
