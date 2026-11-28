"""Label-free interrupted plateaus and near-flat episodes, competition readings only.

Episode construction is confined to one building-meter series. Exact same-value
runs can join across <=1/6/24 intervening observations. Time gaps are exposed
separately; a month of missing data is never silently described as a month of
observed constancy. Near-flat blocks use fixed log1p tolerances, not labels.
"""
from pathlib import Path

import numpy as np
import polars as pl

EP_NAMES = [f"ep{gap}_{name}" for gap in (1, 6, 24) for name in
            ("log_span", "log_mass", "purity", "log_parts", "run_share", "position", "coverage")]
NF_NAMES = [f"nf{int(tol*1000)}_{name}" for tol in (.001, .01, .05) for name in
            ("log_length", "run_share", "position", "log_span", "log_range")]
NAMES = EP_NAMES + NF_NAMES


def series_episodes(values, hours, starts, ends):
    values, hours = np.asarray(values), np.asarray(hours)
    n = len(values)
    change = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    finish = np.r_[change[1:] - 1, n - 1]
    lengths = finish - change + 1
    ix = np.searchsorted(change, starts)
    if not np.array_equal(change[ix], starts) or not np.array_equal(finish[ix], ends):
        raise ValueError("Run boundaries disagree with values")
    _, vi = np.unique(values[change], return_inverse=True)
    out = []
    for gap in (1, 6, 24):
        # Two runs join only when this SAME value returns within the allowed gap.
        last, group = {}, np.empty(len(change), np.int64)
        groups = 0
        for i, key in enumerate(vi):
            j = last.get(key)
            if j is not None and change[i] - finish[j] - 1 <= gap:
                group[i] = group[j]
            else:
                group[i] = groups
                groups += 1
            last[key] = i
        first, final = np.full(groups, n), np.zeros(groups, np.int64)
        np.minimum.at(first, group, change)
        np.maximum.at(final, group, finish)
        mass = np.bincount(group, weights=lengths)
        parts = np.bincount(group)
        g = group[ix]
        span = final[g] - first[g] + 1
        out.extend([np.log1p(span), np.log1p(mass[g]), mass[g] / span,
                    np.log1p(parts[g]), lengths[ix] / mass[g], (starts - first[g]) / span,
                    span / np.maximum(hours[final[g]] - hours[first[g]] + 1, 1)])
    v = np.log1p(values.astype(float))
    for tol in (.001, .01, .05):
        # A timestamp discontinuity breaks a near-flat block; small jumps alone
        # do not. Log range distinguishes gradual ramps from true plateaus.
        cuts = np.r_[0, np.flatnonzero((np.abs(np.diff(v)) > tol) | (np.diff(hours) != 1)) + 1]
        final = np.r_[cuts[1:] - 1, n - 1]
        group = np.searchsorted(cuts, np.arange(n), side="right") - 1
        # A repeated-value run may span missing hours, so describe the continuous
        # near-flat block at its midpoint and expose its share of the whole run.
        mid = (starts + ends) // 2
        g = group[mid]
        size = final[g] - cuts[g] + 1
        low = np.minimum.reduceat(v, cuts)
        high = np.maximum.reduceat(v, cuts)
        out.extend([np.log1p(size), (ends - starts + 1) / size,
                    (mid - cuts[g]) / size,
                    np.log1p(hours[final[g]] - hours[cuts[g]] + 1), np.log1p((high[g] - low[g]) / tol)])
    result = np.asarray(out, np.float32).T
    assert result.shape == (len(starts), len(NAMES)) and np.isfinite(result).all()
    return result


def build_episodes(cache, part, selected):
    key = ["building_id", "meter"]
    f = pl.read_parquet(Path(cache) / f"feat_{part}.parquet",
                        columns=key + ["run_id", "meter_reading", "timestamp"])
    f = f.with_columns(rk=(pl.struct(key + ["run_id"]).rank("dense").cast(pl.Int64) - 1),
                       h=pl.col("timestamp").dt.epoch("s") // 3600).sort(key + ["timestamp"])
    result = np.full((len(selected), len(NAMES)), np.nan, np.float32)
    seen = np.zeros(len(selected), bool)
    for g in f.partition_by(key, maintain_order=True):
        rk = g["rk"].to_numpy()
        starts = np.r_[0, np.flatnonzero(rk[1:] != rk[:-1]) + 1]
        ends = np.r_[starts[1:] - 1, len(rk) - 1]
        use = ends > starts
        starts, ends = starts[use], ends[use]
        if not len(starts):
            continue
        pos = np.searchsorted(selected, rk[starts])
        assert np.array_equal(selected[pos], rk[starts])
        result[pos] = series_episodes(g["meter_reading"].to_numpy(), g["h"].to_numpy(), starts, ends)
        seen[pos] = True
    assert seen.all() and np.isfinite(result).all()
    return result
