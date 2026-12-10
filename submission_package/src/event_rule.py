"""Rule B (critique round 7): site-wide event hours.

Some labels are events of a SITE x TIME WINDOW whose edges differ from the runs of identical readings (66 series of one
site are labelled from hour 4734 to 4810; in longer zero runs only those 77 rows are labelled). The run model gives one
probability per run, so it cannot express this. Rule B: a row is positive when, among the non-rule-A rows of OTHER training
buildings at the same (site, hour), there are at least MIN_N rows and a share >= RATE of them is positive.
`event_rate(part)` returns (rate, n) per row: leave-own-building-out for training rows (optionally only buildings of the
other folds), all training buildings for test rows. Competition data only.
"""
import numpy as np
import polars as pl

from rule_features import rule_rows

MIN_N, RATE = 4, .8


def keys(cache, part):
    return pl.read_parquet(f"{cache}/feat_{part}.parquet", columns=["building_id", "site_id", "timestamp"]) \
        .with_columns(h=((pl.col("timestamp") - pl.datetime(2016, 1, 1)).dt.total_hours()).cast(pl.Int32))


def event_rate(cache, part, y, fold=None):
    k = keys(cache, "train")
    b, g = k["building_id"].to_numpy(), k["site_id"].to_numpy().astype(np.int64) * 10000 + k["h"].to_numpy()
    use = ~rule_rows(cache, "train")
    G = int(g.max()) + 10001
    if part == "test":
        n = np.bincount(g[use], minlength=G)
        s = np.bincount(g[use], weights=y[use], minlength=G)
        kt = keys(cache, "test")
        gt = kt["site_id"].to_numpy().astype(np.int64) * 10000 + kt["h"].to_numpy()
        n, s = n[gt].astype(float), s[gt]
    elif fold is None:
        N, S = np.bincount(g[use], minlength=G), np.bincount(g[use], weights=y[use], minlength=G)
        u, gi = np.unique(b.astype(np.int64) * 1000000 + g, return_inverse=True)
        nb = np.bincount(gi, weights=use.astype(float), minlength=len(u))
        sb = np.bincount(gi, weights=use * y, minlength=len(u))
        n, s = N[g] - nb[gi], S[g] - sb[gi]
    else:
        n, s = np.zeros(len(g)), np.zeros(len(g))
        for f in np.unique(fold):
            m = use & (fold != f)
            q = fold == f
            n[q] = np.bincount(g[m], minlength=G)[g[q]]
            s[q] = np.bincount(g[m], weights=y[m], minlength=G)[g[q]]
    return np.divide(s, n, out=np.zeros(len(n)), where=n > 0), n


def event_rows(cache, part, y, fold=None, min_n=MIN_N, rate=RATE):
    r, n = event_rate(cache, part, y, fold)
    return (n >= min_n) & (r >= rate)
