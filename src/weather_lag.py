"""Weather / meter clock alignment, estimated from the competition data only.

Diagnostic (docs/research_20261118_critique.md): in most sites the mean air temperature peaks at
hours 19-23 and bottoms out at 10-13 of the weather timestamps, while electricity load peaks at 11-15;
three sites peak at 14. The weather time axis is therefore shifted against the meter time axis, so the
per-series "expected reading" model (features.add_expected) pairs each reading with weather from
several hours away.

This script
  1. estimates a per-site lag WITHOUT labels: for each candidate lag in [-12, 12] h, fit a small
     LightGBM (temperature, dew point, hour, weekday -> log reading) on even weeks of up to 12 series
     (chilled water first, electricity only if a site has < 4 chilled-water series; train + test;
     non-zero rows that differ from the previous reading) and score R^2 on odd weeks; keep the best lag
     only if it beats lag 0 by >= MIN_GAIN and reaches R^2 >= MIN_R2, else 0. (A first version with 8
     random series and no R^2 floor accepted implausible lags for two sites whose fit was ~0; its
     result is kept in outputs/weatherlag42_v1.)
  2. rebuilds every weather-dependent feature of features.py stage 3 with the shifted weather
     (same code path, replicated here so the main cache stays untouched);
  3. swaps those columns into the run-level matrices of cache/runs_min2_f5_s42.npz (in memory) and
     trains the frozen "regularized" run model with the protocol of rounds_study.py (fixed rounds,
     fold-average test), so the result is directly comparable to outputs/rounds42.

Only files from the Competition Data page are used. The lag is a clock alignment, nothing else.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from compare_context import Evaluator, f1_counts
from explore_robust import Data
from features import F32, KEY, add_expected, weather_table
from rounds_study import ROUNDS, train_seed
from train_runs import log

MIN_GAIN, MIN_R2, MAX_SERIES = 0.01, 0.25, 12
WEATHER_COLS = ["air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr", "sea_level_pressure",
                "wind_speed", "t_day", "t_168", "t_720", "t_720_rel", "t_168_rel"]
DERIVED = ["run_temp", "run_temp_rel", "tprof_lr", "tprof_zero", "tprof_n", "s_tcorr", "s_warm_cold", "s_zero_warm",
           "s_zero_cold", "dev_tprof", "tprof_lr_n", "run_tprof_zero", "run_tprof_lr_n", "lseg_temp_rel", "lseg_temp",
           "exp_lr", "exp_n", "exp_pk", "res_exp", "res_exp168", "run_exp_n", "run_exp_pk", "run_res_exp",
           "lseg_exp_n", "lseg_exp_pk"]


def shifted_site(site: pl.DataFrame, lags: dict) -> pl.DataFrame:
    """Weather recorded at t + lag is moved to timestamp t (lag per site, hours)."""
    lag = pl.col("site_id").replace_strict(list(map(int, lags)), list(lags.values()), default=0)
    return site.with_columns(timestamp=pl.col("timestamp") - pl.duration(hours=lag))


def estimate_lags(cache: Path, seed=0) -> dict:
    site = pl.read_parquet(cache / "site.parquet").sort(["site_id", "timestamp"])
    site = site.with_columns([pl.col(c).interpolate().forward_fill().backward_fill().over("site_id")
                              for c in ("air_temperature", "dew_temperature")])
    bld = pl.read_parquet(cache / "building.parquet").select(["building_id", "site_id"])
    cols = ["building_id", "meter", "timestamp", "meter_reading"]
    rows = pl.concat([pl.read_parquet(cache / f"{p}.parquet", columns=cols) for p in ("train", "test")])
    rows = rows.filter(pl.col("meter").is_in([0, 1])).sort(["building_id", "meter", "timestamp"])
    # label-free cleaning: drop zeros and repeated readings (stuck values carry no weather signal)
    rows = rows.filter((pl.col("meter_reading") > 0) &
                       (pl.col("meter_reading") != pl.col("meter_reading").shift(1).over(["building_id", "meter"]))
                       .fill_null(True)).join(bld, on="building_id")
    rng, lags, detail = np.random.default_rng(seed), {}, {}
    for s in sorted(rows["site_id"].unique().to_list()):
        ws = site.filter(pl.col("site_id") == s)
        sub = rows.filter(pl.col("site_id") == s)
        big = sub.group_by(["building_id", "meter"]).len().filter(pl.col("len") > 6000)
        if ws.height < 8000 or big.height == 0:
            lags[s], detail[s] = 0, "insufficient data"
            continue
        # chilled water first (strongest weather response), electricity only to fill up
        cw = big.filter(pl.col("meter") == 1)
        pool = cw if cw.height >= 4 else big
        pick = pool.sample(min(MAX_SERIES, pool.height), seed=int(rng.integers(1 << 30)))
        r2 = np.zeros(25)
        for b, m, _ in pick.iter_rows():
            ser = sub.filter((pl.col("building_id") == b) & (pl.col("meter") == m)).sort("timestamp")
            ser = ser.with_columns(hod=pl.col("timestamp").dt.hour(), dow=pl.col("timestamp").dt.weekday(),
                                   wk=((pl.col("timestamp") - pl.datetime(2016, 1, 1)).dt.total_hours() // 168) % 2)
            y, odd = np.log1p(ser["meter_reading"].to_numpy()), ser["wk"].to_numpy() == 1
            for j, lag in enumerate(range(-12, 13)):
                x = ser.join(shifted_site(ws, {s: lag}).select(["timestamp", "air_temperature", "dew_temperature"]),
                             on="timestamp", how="left")
                X = x.select(["air_temperature", "dew_temperature", "hod", "dow"]).to_numpy().astype(np.float32)
                mdl = lgb.LGBMRegressor(n_estimators=120, learning_rate=.06, num_leaves=15, min_child_samples=50,
                                        verbose=-1, n_jobs=4, random_state=0)
                mdl.fit(X[~odd], y[~odd])
                r2[j] += 1 - np.mean((y[odd] - mdl.predict(X[odd])) ** 2) / np.var(y[odd])
        r2 /= pick.height
        best = int(np.argmax(r2)) - 12
        lags[s] = best if (r2.max() - r2[12] >= MIN_GAIN and r2.max() >= MIN_R2) else 0
        tpk = int(ws.group_by(pl.col("timestamp").dt.hour().alias("h")).agg(pl.col("air_temperature").mean())
                  .sort("air_temperature")["h"][-1])
        detail[s] = dict(best=best, r2_lag0=float(r2[12]), r2_best=float(r2.max()), series=pick.height,
                         meters=sorted(set(pick["meter"].to_list())), temperature_peak_hour=tpk,
                         r2_curve=np.round(r2, 4).tolist())
        log(f"site {s}: best lag {best} (R2 {r2[12]:.3f} -> {r2.max():.3f}), used {lags[s]}")
    return dict(lags=lags, detail=detail)


def weather_features(cache: Path, part: str, wth: pl.DataFrame) -> pl.DataFrame:
    """features.py stage-3 weather block on the existing feature rows (same row order as feat_<part>)."""
    need = KEY + ["timestamp", "site_id", "lr", "is_zero", "glow", "run_len", "s_nz_med", "run_id", "lseg_id",
                  "hour", "dow"]
    f = pl.read_parquet(cache / f"feat_{part}.parquet", columns=need).with_row_index("_pos")
    f = f.join(wth, on=["site_id", "timestamp"], how="left")
    rk = KEY + ["run_id"]
    f = f.with_columns(run_temp=pl.col("t_day").mean().over(rk), run_temp_rel=pl.col("t_720_rel").mean().over(rk),
                       tbin=(pl.col("t_day") / 3).floor().cast(pl.Int16))
    zf, warm = pl.col("is_zero").cast(F32), pl.col("t_720_rel") > 0
    f = f.with_columns(
        tprof_lr=pl.col("lr").median().over(KEY + ["tbin"]), tprof_zero=zf.mean().over(KEY + ["tbin"]),
        tprof_n=pl.len().over(KEY + ["tbin"]).cast(pl.Int32), s_tcorr=pl.corr(pl.col("lr"), pl.col("t_day")).over(KEY),
        s_warm_cold=(pl.col("lr").filter(warm).mean() - pl.col("lr").filter(~warm).mean()).over(KEY),
        s_zero_warm=zf.filter(warm).mean().over(KEY), s_zero_cold=zf.filter(~warm).mean().over(KEY),
    ).with_columns(dev_tprof=pl.col("lr") - pl.col("tprof_lr"),
                   tprof_lr_n=pl.col("tprof_lr") - pl.col("s_nz_med")).drop("tbin")
    lk = KEY + ["lseg_id"]
    f = f.with_columns(run_tprof_zero=pl.col("tprof_zero").mean().over(rk),
                       run_tprof_lr_n=pl.col("tprof_lr_n").mean().over(rk),
                       lseg_temp_rel=pl.when(pl.col("glow")).then(pl.col("t_720_rel").mean().over(lk)),
                       lseg_temp=pl.when(pl.col("glow")).then(pl.col("t_day").mean().over(lk)))
    f = add_expected(f).sort("_pos")
    return f.select(WEATHER_COLS + DERIVED)


def patch_runs(D, cache: Path, wth: pl.DataFrame):
    names = list(D.d["feat_names"])
    for part, suffix in (("train", "tr"), ("test", "te")):
        f = weather_features(cache, part, wth)
        rk, sel = D.d[f"run_{suffix}"], D.d[f"sel_{suffix}"]
        X = D.d[f"Xb_{suffix}"]
        changed = 0
        for c in f.columns:
            if c not in names:
                continue
            v = f[c].cast(pl.Float64).fill_nan(None).to_numpy()
            ok = ~np.isnan(v)
            s = np.bincount(rk, weights=np.where(ok, v, 0.0))[sel]
            n = np.bincount(rk, weights=ok.astype(np.float64))[sel]
            with np.errstate(invalid="ignore", divide="ignore"):
                new = np.where(n > 0, s / n, np.nan).astype(np.float32)
            j = names.index(c)
            changed += int(np.sum(~np.isclose(new, X[:, j], equal_nan=True)))
            X[:, j] = new
        log(f"{part}: patched {len([c for c in f.columns if c in names])} columns, {changed} changed run values")
        del f
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/weatherlag42"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--identity", action="store_true", help="lag 0 everywhere (pipeline self-check)")
    ap.add_argument("--check-only", action="store_true", help="stop after patching (use with --identity)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lag_path = args.out / "lags.json"
    if args.identity:
        est = dict(lags={}, detail="identity self-check")
    elif lag_path.exists():
        est = json.loads(lag_path.read_text())
        est["lags"] = {int(k): v for k, v in est["lags"].items()}
    else:
        est = estimate_lags(args.cache)
        lag_path.write_text(json.dumps(est, indent=2, default=str))
    log(f"lags {est['lags']}")
    site = pl.read_parquet(args.cache / "site.parquet")
    wth = weather_table(shifted_site(site, est["lags"]) if est["lags"] else site)
    D = Data(args.cache, 42)
    patch_runs(D, args.cache, wth)
    if args.check_only:
        return
    Xt = D.X_test()
    tag = args.out / ("identity" if args.identity else "shifted")
    tag.mkdir(exist_ok=True)
    for seed in args.seeds:
        if not all((tag / f"test_r{r}_ms{seed}.npy").exists() for r in ROUNDS):
            train_seed(D, Xt, seed, args.threads, tag)
    ev = Evaluator(args.cache, Path("outputs/row42"))
    report = {}
    for r in ROUNDS:
        base = ev.expand(np.mean([np.load(f"outputs/rounds42/oof_r{r}_ms{s}.npy") for s in args.seeds], axis=0).astype(float))
        new = ev.expand(np.mean([np.load(tag / f"oof_r{r}_ms{s}.npy") for s in args.seeds], axis=0).astype(float))
        mb, cb, ccb = ev.metrics(base)
        mn, cn, ccn = ev.metrics(new)
        dg = f1_counts(cn[:, ev.draws].sum(axis=2)) - f1_counts(cb[:, ev.draws].sum(axis=2))
        dc = f1_counts(ccn[:, ev.draws].sum(axis=2)) - f1_counts(ccb[:, ev.draws].sum(axis=2))
        report[r] = dict(base=mb, new=mn, global_delta_95=np.quantile(dg, [.025, .5, .975]).tolist(),
                         cross_delta_95=np.quantile(dc, [.025, .5, .975]).tolist())
        print(f"rounds {r:5d}: F1 {mb['f1']:.5f} -> {mn['f1']:.5f}  cross {mb['cross_threshold_f1']:.5f} -> "
              f"{mn['cross_threshold_f1']:.5f}  resAP {mb['residual_ap']:.5f} -> {mn['residual_ap']:.5f}  "
              f"dG {np.round(report[r]['global_delta_95'], 4).tolist()} dC {np.round(report[r]['cross_delta_95'], 4).tolist()}",
              flush=True)
    (tag / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
