"""Label-free run context and recurrence features, using competition readings only.

Context windows exclude the entire target run (including for very long runs).
Windows count observations; coverage features explicitly expose missing timestamps.
All operations stay inside a building-meter series. No anomaly labels are read.
"""
from pathlib import Path

import numpy as np
import polars as pl

REC_NAMES = ["cx_value_runs", "cx_value_longest_share", "cx_run_value_share",
             "cx_value_previous_gap", "cx_value_next_gap", "cx_value_entropy",
             "cx_series_change_rate", "cx_series_diff_scale"]
NAMES = REC_NAMES + [f"cx_{w}_{n}" for w in (24, 168, 720) for n in
                    ("pre_std", "post_std", "std_min", "std_asymmetry",
                     "pre_change", "post_change", "level_shift", "contrast",
                     "pre_coverage", "post_coverage")]


def series_features(values, hours, starts, ends):
    """Inclusive start/end observation indices; output has one row per requested run."""
    values = np.asarray(values, dtype=float)
    v = np.log1p(values)
    n = len(v)
    boundary = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    finish = np.r_[boundary[1:] - 1, n - 1]
    lengths = finish - boundary + 1
    _, vi = np.unique(values[boundary], return_inverse=True)
    total = np.bincount(vi, weights=lengths)
    count = np.bincount(vi)
    longest = np.zeros(len(total))
    np.maximum.at(longest, vi, lengths)
    before, after = np.full(len(vi), np.nan), np.full(len(vi), np.nan)
    last = {}
    for i, key in enumerate(vi):
        if key in last:
            j = last[key]
            gap = hours[boundary[i]] - hours[finish[j]] - 1
            before[i], after[j] = gap, gap
        last[key] = i
    ix = np.searchsorted(boundary, starts)
    if not np.array_equal(boundary[ix], starts) or not np.array_equal(finish[ix], ends):
        raise ValueError("Run boundaries do not match readings")
    frac = total / n
    entropy = -np.sum(frac * np.log(frac))
    changes = np.r_[0., values[1:] != values[:-1]]
    positive_diff = np.abs(np.diff(v))
    positive_diff = positive_diff[positive_diff > 0]
    scale = np.median(positive_diff) if len(positive_diff) else 0.
    denom = max(scale, .01)
    out = [np.log1p(count[vi[ix]]), longest[vi[ix]] / total[vi[ix]],
           lengths[ix] / total[vi[ix]], np.log1p(before[ix]), np.log1p(after[ix]),
           np.full(len(ix), entropy), np.full(len(ix), changes.mean()), np.full(len(ix), scale)]
    sums = np.r_[0., np.cumsum(v)]
    squares = np.r_[0., np.cumsum(v * v)]
    change_sums = np.r_[0., np.cumsum(changes)]

    def stats(lo, hi):
        size = hi - lo
        safe = np.maximum(size, 1)
        mean = (sums[hi] - sums[lo]) / safe
        std = np.sqrt(np.maximum(0, (squares[hi] - squares[lo]) / safe - mean**2))
        # Exclude the transition INTO the context; only compare its internal observations.
        change = (change_sums[hi] - change_sums[np.minimum(lo + 1, hi)]) / np.maximum(size - 1, 1)
        coverage = size / np.maximum(hours[np.maximum(hi - 1, 0)] - hours[np.minimum(lo, n - 1)] + 1, 1)
        return [np.where(size > 0, a, np.nan) for a in (mean, std, change, coverage)]

    for w in (24, 168, 720):
        pm, ps, pc, pg = stats(np.maximum(starts - w, 0), starts)
        nm, ns, nc, ng = stats(ends + 1, np.minimum(ends + 1 + w, n))
        out += [np.log1p(ps / denom), np.log1p(ns / denom),
                np.log1p(np.minimum(ps, ns) / denom), np.log((ps + .01) / (ns + .01)),
                pc, nc, (nm - pm) / denom,
                (v[starts] - (pm + nm) / 2) / (np.sqrt((ps**2 + ns**2) / 2) + .01), pg, ng]
    return np.asarray(out, dtype=np.float32).T


def build_context(cache, part, selected):
    k = ["building_id", "meter"]
    f = pl.read_parquet(Path(cache) / f"feat_{part}.parquet",
                        columns=k + ["timestamp", "meter_reading", "run_id"])
    f = f.with_columns(rk=(pl.struct(k + ["run_id"]).rank("dense").cast(pl.Int64) - 1),
                       h=pl.col("timestamp").dt.epoch("s") // 3600).sort(k + ["timestamp"])
    out = np.full((len(selected), len(NAMES)), np.nan, np.float32)
    seen = np.zeros(len(selected), bool)
    for g in f.partition_by(k, maintain_order=True):
        rk = g["rk"].to_numpy()
        starts = np.r_[0, np.flatnonzero(rk[1:] != rk[:-1]) + 1]
        ends = np.r_[starts[1:] - 1, len(rk) - 1]
        keep = ends > starts
        starts, ends = starts[keep], ends[keep]
        if not len(starts):
            continue
        pos = np.searchsorted(selected, rk[starts])
        if not np.array_equal(selected[pos], rk[starts]):
            raise ValueError("Selected run alignment mismatch")
        out[pos] = series_features(g["meter_reading"].to_numpy(), g["h"].to_numpy(), starts, ends)
        seen[pos] = True
    assert seen.all() and not np.isinf(out).any()
    return out
