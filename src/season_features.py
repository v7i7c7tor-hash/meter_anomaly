"""Run-level "peer off-season" features (label-free, train + test peers together).

Motivation (2026-11-16 error audit): whether a long zero run of a chilled-water /
steam / hot-water meter is anomalous depends on whether it OUTLASTS the seasonal
shutdown of the other buildings on the same site and meter type. Run means of the
hourly peer-zero share dilute exactly that signal, so here every run gets
order statistics of the peer shutdown share inside the run, the hours it spends
"alone" (peers running), its edges, and a comparison with the peers' own long runs.

Peers = other buildings with the same (site, meter), from train and test, always
excluding the building itself. No labels are read.
"""
from pathlib import Path

import numpy as np
import polars as pl

T = 8784
LONG = 48      # zero runs longer than this are "shutdown-like" (label rate jumps at 48 h)
BIG = 720      # runs compared one-to-one with peer runs
NAMES = ["ps_n", "ps_mean", "ps_min", "ps_q10", "ps_q25", "ps_max", "ps_alone_h", "ps_alone_frac", "ps_shared_h",
         "ps_first72", "ps_last72", "ps_before168", "ps_after168", "pz_min", "pz_q10", "run_tmin", "run_tmax",
         "run_tq10", "run_tq90", "pr_n", "pr_len_ratio", "pr_start_diff", "pr_end_diff", "pr_len_rank",
         "pr_cover", "ser_long_ratio"]


def _load(cache, part):
    d = pl.read_parquet(Path(cache) / f"feat_{part}.parquet",
                        columns=["building_id", "meter", "site_id", "timestamp", "run_id", "is_zero", "run_len",
                                 "air_temperature"])
    return d.with_columns(part=pl.lit(part == "test"), row=pl.int_range(pl.len()))


def season_features(cache):
    """Returns {part: array [n_runs_of_part, len(NAMES)]} indexed by the dense run rank of train_runs.prepare."""
    d = pl.concat([_load(cache, "train"), _load(cache, "test")])
    d = d.with_columns(
        h=((pl.col("timestamp") - pl.datetime(2016, 1, 1)).dt.total_hours()).cast(pl.Int32),
        rk=(pl.struct(["building_id", "meter", "run_id"]).rank("dense").over("part").cast(pl.Int64) - 1),
    ).sort(["part", "building_id", "meter", "timestamp"])
    part = d["part"].to_numpy()
    bid, met, site = d["building_id"].to_numpy(), d["meter"].to_numpy(), d["site_id"].to_numpy()
    h, rk = d["h"].to_numpy(), d["rk"].to_numpy()
    zero = d["is_zero"].to_numpy().astype(bool)
    off = zero & (d["run_len"].to_numpy() > LONG)
    temp = d["air_temperature"].to_numpy().astype(np.float64)
    n = len(d)
    # series index (building, meter); buildings are disjoint between train and test
    _, ser = np.unique(bid * 10 + met, return_inverse=True)
    S = ser.max() + 1
    ser_site = np.zeros(S, np.int64); ser_site[ser] = site
    ser_met = np.zeros(S, np.int64); ser_met[ser] = met
    P = np.zeros((S, T), np.float32); P[ser, h] = 1
    O = np.zeros((S, T), np.float32); O[ser, h] = off
    Z = np.zeros((S, T), np.float32); Z[ser, h] = zero
    grp = ser_site * 4 + ser_met
    ps = np.full(n, np.nan); pz = np.full(n, np.nan); pn = np.zeros(n)
    # before/after need the peer share on the full hourly grid of the row's series
    PS = np.full((S, T), np.nan, np.float32)
    for g in np.unique(grp):
        m = np.where(grp == g)[0]
        if len(m) < 2:
            continue
        cnt = P[m].sum(0)[None] - P[m]
        with np.errstate(invalid="ignore", divide="ignore"):
            PS[m] = np.where(cnt > 0, (O[m].sum(0)[None] - O[m]) / cnt, np.nan)
            pzg = np.where(cnt > 0, (Z[m].sum(0)[None] - Z[m]) / cnt, np.nan)
        loc = np.searchsorted(m, ser)
        ok = (loc < len(m)) & (m[np.minimum(loc, len(m) - 1)] == ser)
        pz[ok] = pzg[loc[ok], h[ok]]
        pn[ok] = cnt[loc[ok], h[ok]]
    ps = PS[ser, h].astype(np.float64)
    # run boundaries in the sorted row order (runs are contiguous there)
    key = part.astype(np.int64) * (rk.max() + 1) + rk
    start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    end = np.r_[start[1:], n]
    R = len(start)
    L = end - start
    out = np.full((R, len(NAMES)), np.nan, np.float32)
    ci = {c: i for i, c in enumerate(NAMES)}

    def red(fn, x, fill):
        return fn.reduceat(np.where(np.isnan(x), fill, x), start)

    okc = np.add.reduceat((~np.isnan(ps)).astype(float), start)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, ci["ps_n"]] = np.add.reduceat(pn, start) / L
        out[:, ci["ps_mean"]] = np.where(okc > 0, red(np.add, ps, 0.) / okc, np.nan)
        out[:, ci["ps_min"]] = np.where(okc > 0, red(np.minimum, ps, 2.), np.nan)
        out[:, ci["ps_max"]] = np.where(okc > 0, red(np.maximum, ps, -1.), np.nan)
        out[:, ci["ps_alone_h"]] = np.where(okc > 0, np.add.reduceat((ps < .1).astype(float), start), np.nan)
        out[:, ci["ps_alone_frac"]] = out[:, ci["ps_alone_h"]] / L
        out[:, ci["ps_shared_h"]] = np.where(okc > 0, np.add.reduceat((ps >= .5).astype(float), start), np.nan)
        out[:, ci["pz_min"]] = red(np.minimum, pz, 2.)
        out[out[:, ci["pz_min"]] > 1, ci["pz_min"]] = np.nan
        out[:, ci["run_tmin"]] = red(np.minimum, temp, 99.)
        out[:, ci["run_tmax"]] = red(np.maximum, temp, -99.)
    out[out[:, ci["run_tmin"]] > 90, ci["run_tmin"]] = np.nan
    out[out[:, ci["run_tmax"]] < -90, ci["run_tmax"]] = np.nan
    # order statistics / edges: exact for runs >= 12 rows, run mean otherwise (cheap and sufficient)
    for c, src in (("ps_q10", "ps_mean"), ("ps_q25", "ps_mean"), ("ps_first72", "ps_mean"), ("ps_last72", "ps_mean"),
                   ("pz_q10", "pz_min"), ("run_tq10", "run_tmin"), ("run_tq90", "run_tmax")):
        out[:, ci[c]] = out[:, ci[src]]
    with np.errstate(all="ignore"):
        for r in np.flatnonzero(L >= 12):
            a, b = start[r], end[r]
            x = ps[a:b]
            if not np.all(np.isnan(x)):
                out[r, ci["ps_q10"]], out[r, ci["ps_q25"]] = np.nanquantile(x, [.1, .25])
                out[r, ci["ps_first72"]] = np.nanmean(x[:72])
                out[r, ci["ps_last72"]] = np.nanmean(x[-72:])
            x = pz[a:b]
            if not np.all(np.isnan(x)):
                out[r, ci["pz_q10"]] = np.nanquantile(x, .1)
            x = temp[a:b]
            if not np.all(np.isnan(x)):
                out[r, ci["run_tq10"]], out[r, ci["run_tq90"]] = np.nanquantile(x, [.1, .9])
            s, h0, h1 = ser[a], h[a], h[b - 1]
            if h0 > 0:
                out[r, ci["ps_before168"]] = np.nanmean(PS[s, max(0, h0 - 168):h0])
            if h1 < T - 1:
                out[r, ci["ps_after168"]] = np.nanmean(PS[s, h1 + 1:h1 + 169])
    # one-to-one comparison of big zero runs with the peers' big zero runs
    rs, rh0, rh1, rzero = ser[start], h[start], h[end - 1], zero[start]
    big = np.flatnonzero(rzero & (L >= BIG))
    longest = np.zeros(S)
    np.maximum.at(longest, rs[rzero], L[rzero])
    for g in np.unique(grp):
        m = np.where(grp == g)[0]
        gb = big[np.isin(rs[big], m)]
        for r in gb:
            peers = gb[rs[gb] != rs[r]]
            out[r, ci["pr_n"]] = 0
            if len(peers):
                out[r, ci["pr_len_rank"]] = np.mean(L[peers] < L[r])
                ov = np.minimum(rh1[peers], rh1[r]) - np.maximum(rh0[peers], rh0[r]) + 1
                hit = peers[ov > .5 * np.minimum(L[peers], L[r])]
                out[r, ci["pr_n"]] = len(hit)
                if len(hit):
                    out[r, ci["pr_len_ratio"]] = L[r] / np.median(L[hit])
                    out[r, ci["pr_start_diff"]] = rh0[r] - np.median(rh0[hit])
                    out[r, ci["pr_end_diff"]] = rh1[r] - np.median(rh1[hit])
                    cover = np.zeros(T, bool)
                    for q in hit:
                        cover[rh0[q]:rh1[q] + 1] = True
                    out[r, ci["pr_cover"]] = cover[rh0[r]:rh1[r] + 1].mean()
        other = np.array([np.median(np.delete(longest[m], i)) if len(m) > 1 else np.nan for i in range(len(m))])
        ratio = dict(zip(m, longest[m] / (other + 24.)))
        idx = np.flatnonzero(np.isin(rs, m) & rzero)
        out[idx, ci["ser_long_ratio"]] = [ratio[s] for s in rs[idx]]
    run_part, run_rank = part[start], rk[start]
    res = {}
    for name, flag in (("train", False), ("test", True)):
        m = run_part == flag
        arr = np.full((int(run_rank[m].max()) + 1, len(NAMES)), np.nan, np.float32)
        arr[run_rank[m]] = out[m]
        res[name] = arr
    return res


if __name__ == "__main__":
    import sys
    f = season_features(Path(sys.argv[1] if len(sys.argv) > 1 else "cache"))
    for k, v in f.items():
        print(k, v.shape, "nan share per column:", np.round(np.isnan(v).mean(0), 2))
