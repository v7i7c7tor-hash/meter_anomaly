"""Deterministic "bad zero" rule (rule A) and run-level features derived from it.

Rule A (label-free; every constant is checked against the training labels in
`python src/rule_features.py --cache cache --verify`, where it has precision 1.0):

  * electricity (meter 0): every zero reading;
  * chilled water (meter 1): zero runs of >= 48 rows, except the pair of runs that
    covers hours [0, 500] and [8283, 8783] when BOTH exist (winter shutdown that
    wraps around the year);
  * steam / hot water (meters 2, 3): zero runs of >= 48 rows that are not fully
    inside hours [3000, 7500] (summer shutdown).

A "zero run" is a maximal block of consecutive ROWS of a (building, meter) series
with reading == 0 (missing hours do not break a run). Hours count from 2016-01-01.

The rule is induced from the competition's training labels only (zero-run length,
start / end hour and meter type; conditions kept only at training precision 1.0).
Only files from the Competition Data page are used.

Run features (one row per run of identical readings, dense run rank as in
train_runs.prepare): the rule itself, its ingredients, how the run sits relative to
rule-A runs of the same series, and how many peers on the same site are inside a
rule-A run / share exactly the same run boundaries at the same time.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

MIN_RUN, SUMMER0, SUMMER1, JAN_END, DEC_START, LAST = 48, 3000, 7500, 500, 8283, 8783
# rule A2: midpoint between 2791 (1022/m1, all positive) and 6876 (earliest exempt series, negative)
WRAP_DEC = 4833
NAMES = ["ra", "zr_len", "zr_h0", "zr_h1", "zr_summer_in", "zr_out_frac", "zr_jan", "zr_dec", "zr_wrap",
         "ra_prev_gap", "ra_next_gap", "ra_between", "s_ra_frac", "s_ra_runs",
         "peer_ra", "peer_ra_site", "peer_ra_min", "peer_ra_max", "peer_n",
         "sync_same", "sync_start", "sync_end", "sync_site_frac"]


def _load(cache, part):
    d = pl.read_parquet(Path(cache) / f"feat_{part}.parquet",
                        columns=["building_id", "meter", "site_id", "timestamp", "meter_reading", "run_id"])
    return d.with_columns(
        part=pl.lit(part), pos=pl.int_range(pl.len()),
        h=((pl.col("timestamp") - pl.datetime(2016, 1, 1)).dt.total_hours()).cast(pl.Int32),
        rk=(pl.struct(["building_id", "meter", "run_id"]).rank("dense").cast(pl.Int64) - 1))


def add_rule(d, min_run=MIN_RUN, s0=SUMMER0, s1=SUMMER1, wrap_dec=None):
    """Adds zero-run columns and the boolean `ra` to a frame with building_id, meter, h, meter_reading.

    wrap_dec (rule A2): the chilled-water wrap exemption also needs the year-end run to START at hour >=
    wrap_dec. None = rule A, as used by every file up to sub_r900c_mag."""
    k = ["building_id", "meter"]
    x = d.sort(k + ["h"]).with_columns(z=pl.col("meter_reading") == 0)
    x = x.with_columns(zid=(pl.col("z") != pl.col("z").shift(1).over(k)).fill_null(True).cum_sum().over(k))
    g = k + ["zid"]
    x = x.with_columns(zn=pl.len().over(g), zh0=pl.col("h").min().over(g), zh1=pl.col("h").max().over(g))
    x = x.with_columns(jan=pl.col("z") & (pl.col("zh0") <= 0) & (pl.col("zh1") >= JAN_END),
                       dec=pl.col("z") & (pl.col("zh0") <= DEC_START) & (pl.col("zh1") >= LAST)
                       & (pl.col("zh0") >= (wrap_dec or 0)))
    x = x.with_columns(wrap=pl.col("jan").any().over(k) & pl.col("dec").any().over(k))
    m, long = pl.col("meter"), pl.col("z") & (pl.col("zn") >= min_run)
    return x.with_columns(ra=pl.when(m == 0).then(pl.col("z"))
                          .when(m == 1).then(long & ~(pl.col("wrap") & (pl.col("jan") | pl.col("dec"))))
                          .otherwise(long & ((pl.col("zh0") < s0) | (pl.col("zh1") > s1))))


def rule_rows(cache, part, wrap_dec=None):
    """Boolean rule-A mask in the row order of feat_<part>.parquet."""
    x = add_rule(_load(cache, part), wrap_dec=wrap_dec)
    out = np.zeros(x.height, bool)
    out[x["pos"].to_numpy()] = x["ra"].to_numpy()
    return out


def run_rule_features(cache, wrap_dec=None):
    """{part: float32 [n_runs, len(NAMES)]} indexed by the dense run rank; peers = train + test, self excluded."""
    x = add_rule(pl.concat([_load(cache, "train"), _load(cache, "test")]), wrap_dec=wrap_dec)
    k = ["building_id", "meter"]
    x = x.with_columns(i=pl.int_range(pl.len()).over(k), raf=pl.col("ra").cast(pl.Float64))
    # position of the closest rule-A row before / after (in rows of the series)
    x = x.with_columns(lastA=pl.when(pl.col("ra")).then(pl.col("i")).forward_fill().over(k),
                       nextA=pl.when(pl.col("ra")).then(pl.col("i")).backward_fill().over(k))
    x = x.with_columns(ra_prev_gap=(pl.col("i") - pl.col("lastA")).cast(pl.Float64),
                       ra_next_gap=(pl.col("nextA") - pl.col("i")).cast(pl.Float64),
                       s_ra_frac=pl.col("raf").mean().over(k),
                       s_ra_runs=(pl.col("ra") & (pl.col("zid") != pl.col("zid").shift(1).over(k)).fill_null(True))
                       .sum().over(k).cast(pl.Float64))
    # peers inside a rule-A run at the same hour
    sm, st = ["site_id", "meter", "h"], ["site_id", "h"]
    x = x.with_columns(a=pl.col("raf").sum().over(sm), n=pl.len().over(sm).cast(pl.Float64),
                       a2=pl.col("raf").sum().over(st), n2=pl.len().over(st).cast(pl.Float64))
    x = x.with_columns(peer_ra=pl.when(pl.col("n") > 1).then((pl.col("a") - pl.col("raf")) / (pl.col("n") - 1)),
                       peer_ra_site=pl.when(pl.col("n2") > 1).then((pl.col("a2") - pl.col("raf")) / (pl.col("n2") - 1)),
                       peer_n=pl.col("n") - 1)
    # runs of identical readings that start / end at exactly the same hour as runs of other series on the site
    g = ["part", "rk"]
    x = x.with_columns(rn=pl.len().over(g), rh0=pl.col("h").min().over(g), rh1=pl.col("h").max().over(g))
    runs = x.filter(pl.col("rn") >= 6).group_by(g).agg(
        pl.col("site_id").first(), pl.col("rh0").first(), pl.col("rh1").first())
    series_site = x.group_by("site_id").agg(ns=pl.struct(k).n_unique().cast(pl.Float64))
    runs = runs.with_columns(sync_same=(pl.len().over(["site_id", "rh0", "rh1"]) - 1).cast(pl.Float64),
                             sync_start=(pl.len().over(["site_id", "rh0"]) - 1).cast(pl.Float64),
                             sync_end=(pl.len().over(["site_id", "rh1"]) - 1).cast(pl.Float64)).join(series_site, on="site_id")
    runs = runs.with_columns(sync_site_frac=pl.col("sync_same") / (pl.col("ns") - 1).clip(1))
    agg = x.group_by(g).agg(
        ra=pl.col("raf").max(), z=pl.col("z").first(), zr_len=pl.col("zn").first().cast(pl.Float64),
        zr_h0=pl.col("zh0").first().cast(pl.Float64), zr_h1=pl.col("zh1").first().cast(pl.Float64),
        zr_jan=pl.col("jan").first().cast(pl.Float64), zr_dec=pl.col("dec").first().cast(pl.Float64),
        zr_wrap=pl.col("wrap").first().cast(pl.Float64),
        zr_out_frac=((pl.col("h") < SUMMER0) | (pl.col("h") > SUMMER1)).mean(),
        ra_prev_gap=pl.col("ra_prev_gap").min(), ra_next_gap=pl.col("ra_next_gap").min(),
        s_ra_frac=pl.col("s_ra_frac").first(), s_ra_runs=pl.col("s_ra_runs").first(),
        peer_ra=pl.col("peer_ra").mean(), peer_ra_site=pl.col("peer_ra_site").mean(),
        peer_ra_min=pl.col("peer_ra").min(), peer_ra_max=pl.col("peer_ra").max(), peer_n=pl.col("peer_n").mean(),
    ).join(runs.select(g + ["sync_same", "sync_start", "sync_end", "sync_site_frac"]), on=g, how="left")
    zero_only = ["zr_len", "zr_h0", "zr_h1", "zr_jan", "zr_dec", "zr_out_frac"]
    agg = agg.with_columns(
        [pl.when(pl.col("z")).then(pl.col(c)) for c in zero_only] +
        [pl.when(pl.col("z")).then(((pl.col("zr_h0") >= SUMMER0) & (pl.col("zr_h1") <= SUMMER1)).cast(pl.Float64))
         .alias("zr_summer_in"),
         (pl.col("ra_prev_gap").is_not_null() & pl.col("ra_next_gap").is_not_null()).cast(pl.Float64).alias("ra_between")])
    out = {}
    for part in ("train", "test"):
        a = agg.filter(pl.col("part") == part).sort("rk")
        assert np.array_equal(a["rk"].to_numpy(), np.arange(a.height))
        out[part] = a.select(NAMES).to_numpy().astype(np.float32)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    y = pl.read_parquet(args.cache / "feat_train.parquet", columns=["anomaly"])["anomaly"].to_numpy()
    ra = rule_rows(args.cache, "train")
    print(f"train: rule-A rows {ra.sum()}, precision {y[ra].mean():.6f}, recall {y[ra].sum() / y.sum():.4f}")
    rt = rule_rows(args.cache, "test")
    print(f"test: rule-A rows {rt.sum()} ({rt.mean():.4%})")
