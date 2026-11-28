"""Matched-run target encoding: labels of training runs that coincide with a run.

For every run of identical readings with >= MIN_LEN rows, the "matches" are runs of OTHER
buildings on the same site, of the same kind (zero / non-zero), whose hour span overlaps
with Jaccard >= 0.9 (or >= 0.8). Site-wide events and shared shutdowns give many matches.
The features are the mean soft label and the number of matched runs that belong to the
buildings allowed to contribute labels (training fold only; a run never sees its own
building, validation / test runs never contribute labels).

This sharpens the hourly (site, meter, timestamp) target encoding: an hourly rate mixes
every building that happens to read zero at that hour, a matched run only counts peers
that went off and came back together with this run.
"""
from pathlib import Path

import numpy as np
import polars as pl

MIN_LEN = 12
NAMES = ["mt90_y", "mt90_n", "mt80_y", "mt80_n", "mt90_all"]


def _runs(cache, part):
    d = pl.read_parquet(Path(cache) / f"feat_{part}.parquet",
                        columns=["building_id", "meter", "site_id", "timestamp", "meter_reading", "run_id"])
    d = d.with_columns(h=((pl.col("timestamp") - pl.datetime(2016, 1, 1)).dt.total_hours()).cast(pl.Int32),
                       rk=(pl.struct(["building_id", "meter", "run_id"]).rank("dense").cast(pl.Int64) - 1))
    return (d.group_by("rk").agg(b=pl.col("building_id").first(), site=pl.col("site_id").first(), n=pl.len(),
                                 h0=pl.col("h").min(), h1=pl.col("h").max(),
                                 z=(pl.col("meter_reading").first() == 0))
            .filter(pl.col("n") >= MIN_LEN).with_columns(test=pl.lit(part == "test")))


class MatchEncoder:
    def __init__(self, cache, sel_tr, sel_te):
        r = pl.concat([_runs(cache, "train"), _runs(cache, "test")])
        src = r.filter(~pl.col("test")).select(["rk", "b", "site", "h0", "h1", "z"])
        j = r.join(src, on=["site", "z"], suffix="_s").filter(
            (pl.col("b") != pl.col("b_s")) & (pl.col("h0") <= pl.col("h1_s")) & (pl.col("h0_s") <= pl.col("h1")))
        j = j.with_columns(jac=(pl.min_horizontal("h1", "h1_s") - pl.max_horizontal("h0", "h0_s") + 1) /
                               (pl.max_horizontal("h1", "h1_s") - pl.min_horizontal("h0", "h0_s") + 1)
                           ).filter(pl.col("jac") >= .8)
        pos_tr = np.full(int(sel_tr.max()) + 1, -1, np.int64); pos_tr[sel_tr] = np.arange(len(sel_tr))
        pos_te = np.full(int(sel_te.max()) + 1, -1, np.int64); pos_te[sel_te] = np.arange(len(sel_te))
        self.n_tr, self.n_te = len(sel_tr), len(sel_te)
        self.pairs = {}
        for name, flag, pos in (("train", False, pos_tr), ("test", True, pos_te)):
            p = j.filter(pl.col("test") == flag)
            self.pairs[name] = (pos[p["rk"].to_numpy()], pos_tr[p["rk_s"].to_numpy()], p["jac"].to_numpy() >= .9)

    def _agg(self, tgt, src, j90, y, ok, n):
        out = np.full((n, len(NAMES)), np.nan, np.float32)
        out[:, [1, 3, 4]] = 0
        out[:, 4] = np.bincount(tgt[j90], minlength=n)             # label-free: matches incl. non-contributing runs
        use = ok[src]
        for col, m in ((0, use & j90), (2, use)):
            c = np.bincount(tgt[m], minlength=n)
            s = np.bincount(tgt[m], weights=y[src[m]], minlength=n)
            out[:, col] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
            out[:, col + 1] = c
        return out

    def transform(self, y, fit):
        """y: soft labels of the selected training runs; fit: runs whose labels may be used."""
        a = self._agg(*self.pairs["train"], y, fit, self.n_tr)
        b = self._agg(*self.pairs["test"], y, fit, self.n_te)
        return a, b, list(NAMES)
