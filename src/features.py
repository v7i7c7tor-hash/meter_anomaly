"""Label-free feature engineering for building meter anomaly detection.

Usage:  python src/features.py <cache_dir>

Reads  <cache_dir>/{train,test,building,site}.parquet   (written by convert.py)
Writes <cache_dir>/feat_train.parquet, <cache_dir>/feat_test.parquet

Everything here is unsupervised (no labels).  Label-based (target-encoding)
features are computed fold-by-fold inside train.py so that CV stays honest.

Feature groups
  1. per-series   : log level, series-normalised level, runs of identical
                    values (length / position / what surrounds the run),
                    centred + one-sided rolling stats, hour/week profiles
  2. cross-meter  : what the other meters of the same building do at t
  3. cross-site   : what the other buildings of the same site do at t
                    (train + test buildings together, leave-self-out)
  4. weather + building metadata + calendar
"""
import gc
import sys
import time
from pathlib import Path

import polars as pl

KEY = ["building_id", "meter"]
F32 = pl.Float32


def _log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


def per_series(df: pl.DataFrame) -> pl.DataFrame:
    """df holds complete series (all meters of a set of buildings)."""
    df = df.sort(KEY + ["timestamp"])
    r, ts = pl.col("meter_reading"), pl.col("timestamp")
    df = df.with_columns(
        lr=r.log1p().cast(F32),
        is_zero=(r == 0),
        hour=ts.dt.hour().cast(pl.Int8),
        dow=ts.dt.weekday().cast(pl.Int8),
        month=ts.dt.month().cast(pl.Int8),
        doy=ts.dt.ordinal_day().cast(pl.Int16),
    ).with_columns(is_we=pl.col("dow") >= 6)
    lr, zf = pl.col("lr"), pl.col("is_zero").cast(F32)

    # ---- runs of identical consecutive values --------------------------------
    df = df.with_columns(chg=(r != r.shift(1)).over(KEY).fill_null(True))
    df = df.with_columns(run_id=pl.col("chg").cum_sum().over(KEY), flat=~pl.col("chg"))
    rk = KEY + ["run_id"]
    df = df.with_columns(
        run_len=pl.len().over(rk).cast(pl.Int32),
        run_pos=pl.int_range(pl.len()).over(rk).cast(pl.Int32),
    ).with_columns(
        run_rpos=(pl.col("run_len") - 1 - pl.col("run_pos")).cast(pl.Int32),
        run_frac=(pl.col("run_pos") / pl.col("run_len")).cast(F32),
        long24=pl.col("run_len") >= 24,
        long6=pl.col("run_len") >= 6,
    )

    # ---- series-level statistics ---------------------------------------------
    nz = ~pl.col("is_zero")
    df = df.with_columns(
        s_n=pl.len().over(KEY).cast(pl.Int32),
        s_zero=zf.mean().over(KEY),
        s_flat=pl.col("flat").cast(F32).mean().over(KEY),
        s_long24=pl.col("long24").cast(F32).mean().over(KEY),
        s_lr_mean=lr.mean().over(KEY),
        s_lr_std=lr.std().over(KEY),
        s_lr_q05=lr.quantile(0.05).over(KEY),
        s_lr_q25=lr.quantile(0.25).over(KEY),
        s_lr_q50=lr.quantile(0.50).over(KEY),
        s_lr_q75=lr.quantile(0.75).over(KEY),
        s_lr_q95=lr.quantile(0.95).over(KEY),
        s_lr_max=lr.max().over(KEY),
        s_nz_med=lr.filter(nz).median().over(KEY),
        s_nz_q10=lr.filter(nz).quantile(0.10).over(KEY),
        s_nz_q90=lr.filter(nz).quantile(0.90).over(KEY),
        s_nuniq=(r.n_unique().over(KEY) / pl.len().over(KEY)).cast(F32),
        s_t0=(ts.min().over(KEY) - pl.datetime(2016, 1, 1)).dt.total_hours().cast(pl.Int32),
        s_t1=(pl.datetime(2016, 12, 31, 23) - ts.max().over(KEY)).dt.total_hours().cast(pl.Int32),
        val_cnt=(pl.len().over(KEY + ["meter_reading"])).cast(pl.Int32),
    )
    df = df.with_columns(
        lr_norm=(lr - pl.col("s_nz_med")).cast(F32),
        lr_rz=((lr - pl.col("s_lr_q50")) / (pl.col("s_lr_q75") - pl.col("s_lr_q25") + 0.05)).cast(F32),
        lr_q=((lr - pl.col("s_nz_q10")) / (pl.col("s_nz_q90") - pl.col("s_nz_q10") + 0.05)).cast(F32),
        val_out=((pl.col("val_cnt") - pl.col("run_len")) / pl.col("s_n")).cast(F32),
        t_from_start=(ts - ts.min().over(KEY)).dt.total_hours().cast(pl.Int32),
        t_to_end=(ts.max().over(KEY) - ts).dt.total_hours().cast(pl.Int32),
        gap_p=(ts - ts.shift(1)).over(KEY).dt.total_hours().cast(pl.Int32),
        gap_n=(ts.shift(-1) - ts).over(KEY).dt.total_hours().cast(pl.Int32),
    )

    # ---- neighbours / spikes -------------------------------------------------
    df = df.with_columns(
        lr_p1=lr.shift(1).over(KEY), lr_n1=lr.shift(-1).over(KEY),
        lr_p24=lr.shift(24).over(KEY), lr_n24=lr.shift(-24).over(KEY),
        lr_p168=lr.shift(168).over(KEY), lr_n168=lr.shift(-168).over(KEY),
        absd=(lr - lr.shift(1)).abs().over(KEY),
    )
    df = df.with_columns(
        s_absd_med=pl.col("absd").filter(pl.col("absd") > 0).median().over(KEY),
        d_p1=lr - pl.col("lr_p1"), d_n1=lr - pl.col("lr_n1"),
        d_p24=lr - pl.col("lr_p24"), d_n24=lr - pl.col("lr_n24"),
        d_p168=lr - pl.col("lr_p168"), d_n168=lr - pl.col("lr_n168"),
        spike_up=lr - pl.max_horizontal("lr_p1", "lr_n1"),
        spike_dn=pl.min_horizontal("lr_p1", "lr_n1") - lr,
    ).with_columns(
        spike_up_n=(pl.col("spike_up") / (pl.col("s_absd_med") + 1e-3)).cast(F32),
        spike_dn_n=(pl.col("spike_dn") / (pl.col("s_absd_med") + 1e-3)).cast(F32),
    )

    # ---- what surrounds each run --------------------------------------------
    cols = []
    for W in (24, 168, 720):
        cols += [
            lr.shift(1).rolling_mean(W, min_samples=1).over(KEY).alias(f"_bw{W}"),
            lr.reverse().shift(1).rolling_mean(W, min_samples=1).reverse().over(KEY).alias(f"_fw{W}"),
            zf.shift(1).rolling_mean(W, min_samples=1).over(KEY).alias(f"_bwz{W}"),
            zf.reverse().shift(1).rolling_mean(W, min_samples=1).reverse().over(KEY).alias(f"_fwz{W}"),
        ]
    df = df.with_columns(cols)
    ctx = [pl.col("lr_p1").first().over(rk).alias("run_before"),
           pl.col("lr_n1").last().over(rk).alias("run_after")]
    for W in (24, 168, 720):
        ctx += [
            pl.col(f"_bw{W}").first().over(rk).alias(f"run_bw{W}"),
            pl.col(f"_fw{W}").last().over(rk).alias(f"run_fw{W}"),
            pl.col(f"_bwz{W}").first().over(rk).alias(f"run_bwz{W}"),
            pl.col(f"_fwz{W}").last().over(rk).alias(f"run_fwz{W}"),
        ]
    ctx += [pl.col("doy").first().over(rk).alias("run_doy0"),
            pl.col("doy").last().over(rk).alias("run_doy1")]
    df = df.with_columns(ctx)

    # ---- "low" segments robust to tiny blips ----------------------------------
    # low  = zero or below 2% of the series' typical non-zero reading.
    # glow = low, plus non-low stretches of <= 5 rows sandwiched between lows.
    thr = (pl.col("s_nz_med").exp() - 1.0) * 0.02
    df = df.with_columns(
        low=pl.col("is_zero") | (r <= thr).fill_null(False),
        idx=pl.int_range(pl.len()).over(KEY).cast(pl.Int32),
    )
    li = pl.when(pl.col("low")).then(pl.col("idx"))
    df = df.with_columns(
        _last_low=li.forward_fill().over(KEY),
        _next_low=li.backward_fill().over(KEY),
    ).with_columns(
        glow=(pl.col("low") | ((pl.col("_next_low") - pl.col("_last_low")) <= 6)).fill_null(False),
    )
    df = df.with_columns(
        lseg_id=((pl.col("glow") != pl.col("glow").shift(1)).fill_null(True)).cum_sum().over(KEY))
    lk = KEY + ["lseg_id"]
    g = pl.col("glow")
    df = df.with_columns(
        lseg_len=pl.when(g).then(pl.len().over(lk)).otherwise(0).cast(pl.Int32),
        lseg_pos=pl.when(g).then(pl.int_range(pl.len()).over(lk)).cast(pl.Int32),
        lseg_blip=pl.when(g).then((~pl.col("low")).cast(F32).mean().over(lk)),
        lseg_bw168=pl.when(g).then(pl.col("_bw168").first().over(lk)),
        lseg_fw168=pl.when(g).then(pl.col("_fw168").last().over(lk)),
        lseg_bw720=pl.when(g).then(pl.col("_bw720").first().over(lk)),
        lseg_fw720=pl.when(g).then(pl.col("_fw720").last().over(lk)),
        lseg_fwz720=pl.when(g).then(pl.col("_fwz720").last().over(lk)),
        lseg_bwz720=pl.when(g).then(pl.col("_bwz720").first().over(lk)),
        lseg_doy0=pl.when(g).then(pl.col("doy").first().over(lk)),
        lseg_doy1=pl.when(g).then(pl.col("doy").last().over(lk)),
        bwz720=pl.col("_bwz720"), fwz720=pl.col("_fwz720"),
        bwz168=pl.col("_bwz168"), fwz168=pl.col("_fwz168"),
    )
    # how much of the series before / after t is low (dead-meter detection)
    lc = pl.col("low").cast(pl.Int32)
    df = df.with_columns(_lcum=lc.cum_sum().over(KEY), _ltot=lc.sum().over(KEY))
    n_after = (pl.len().over(KEY) - pl.col("idx") - 1)
    df = df.with_columns(
        z_from_start=(pl.col("_lcum") / (pl.col("idx") + 1)).cast(F32),
        z_to_end=((pl.col("_ltot") - pl.col("_lcum") + lc) / (pl.len().over(KEY) - pl.col("idx"))).cast(F32),
        nl_after=(n_after - (pl.col("_ltot") - pl.col("_lcum"))).cast(pl.Int32),
        nl_before=(pl.col("idx") + 1 - pl.col("_lcum") - (1 - lc)).cast(pl.Int32),
        s_low=lc.cast(F32).mean().over(KEY),
    ).with_columns(
        lseg_end_gap=pl.when(g).then(pl.col("t_to_end").last().over(lk)),
        lseg_start_gap=pl.when(g).then(pl.col("t_from_start").first().over(lk)),
        lseg_nl_after=pl.when(g).then(pl.col("nl_after").last().over(lk)),
        lseg_nl_before=pl.when(g).then(pl.col("nl_before").first().over(lk)),
        lseg_lvl=pl.when(g).then(pl.mean_horizontal("lseg_bw720", "lseg_fw720") - pl.col("s_nz_med")),
    )
    df = df.with_columns(
        run_bw_max=pl.max_horizontal("run_bw24", "run_bw168", "run_bw720"),
        run_fw_max=pl.max_horizontal("run_fw24", "run_fw168", "run_fw720"),
        run_ctx_lvl=pl.mean_horizontal("run_bw168", "run_fw168") - pl.col("s_nz_med"),
        run_ctx_lvl720=pl.mean_horizontal("run_bw720", "run_fw720") - pl.col("s_nz_med"),
        run_jump_b=lr - pl.col("run_before"),
        run_jump_a=lr - pl.col("run_after"),
        bw24=pl.col("_bw24") - lr, fw24=pl.col("_fw24") - lr,
        bw168=pl.col("_bw168") - lr, fw168=pl.col("_fw168") - lr,
        bw720_n=pl.col("_bw720") - pl.col("s_nz_med"), fw720_n=pl.col("_fw720") - pl.col("s_nz_med"),
    ).drop([c for c in df.columns if c.startswith("_")])

    # ---- centred rolling statistics -----------------------------------------
    cols = []
    for W in (5, 25, 169, 721):
        cols += [
            lr.rolling_mean(W, center=True, min_samples=1).over(KEY).alias(f"rm{W}"),
            lr.rolling_std(W, center=True, min_samples=2).over(KEY).alias(f"rs{W}"),
            zf.rolling_mean(W, center=True, min_samples=1).over(KEY).alias(f"rz{W}"),
            pl.col("flat").cast(F32).rolling_mean(W, center=True, min_samples=1).over(KEY).alias(f"rf{W}"),
        ]
    cols += [
        lr.rolling_median(25, center=True, min_samples=1).over(KEY).alias("rmed25"),
        lr.rolling_median(169, center=True, min_samples=1).over(KEY).alias("rmed169"),
        pl.col("long24").cast(F32).rolling_mean(169, center=True, min_samples=1).over(KEY).alias("rl169"),
        pl.col("long24").cast(F32).rolling_mean(721, center=True, min_samples=1).over(KEY).alias("rl721"),
    ]
    df = df.with_columns(cols)
    df = df.with_columns(
        # level relative to the series' highest weekly / monthly level (level shifts)
        pk169=pl.col("rm169") - pl.col("rm169").max().over(KEY),
        pk721=pl.col("rm721") - pl.col("rm721").max().over(KEY),
        q721=(pl.col("rm721").rank("average").over(KEY) / pl.len().over(KEY)).cast(F32),
        dev_med25=lr - pl.col("rmed25"),
        dev_med169=lr - pl.col("rmed169"),
        z25=(lr - pl.col("rm25")) / (pl.col("rs25") + 0.01),
        z169=(lr - pl.col("rm169")) / (pl.col("rs169") + 0.01),
        z721=(lr - pl.col("rm721")) / (pl.col("rs721") + 0.01),
        rm721_n=pl.col("rm721") - pl.col("s_nz_med"),
        rm169_n=pl.col("rm169") - pl.col("s_nz_med"),
    )

    # ---- daily / weekly profiles ---------------------------------------------
    df = df.with_columns(
        prof_h=lr.median().over(KEY + ["hour"]),
        prof_wh=lr.median().over(KEY + ["is_we", "hour"]),
        m_mean=lr.mean().over(KEY + ["month"]),
        m_zero=zf.mean().over(KEY + ["month"]),
        m_flat=pl.col("flat").cast(F32).mean().over(KEY + ["month"]),
        m_nz_mean=lr.filter(nz).mean().over(KEY + ["month"]),
    ).with_columns(
        dev_prof_h=lr - pl.col("prof_h"),
        dev_prof_wh=lr - pl.col("prof_wh"),
        dev_m=lr - pl.col("m_mean"),
        m_mean_n=pl.col("m_mean") - pl.col("s_nz_med"),
        m_nz_mean_n=pl.col("m_nz_mean") - pl.col("s_nz_med"),
    )

    # ---- cross-meter (same building, same timestamp) ------------------------
    bt = ["building_id", "timestamp"]
    df = df.with_columns(
        b_nm=pl.len().over(bt).cast(pl.Int8),
        b_ozero=(pl.col("is_zero").cast(pl.Int8).sum().over(bt) - pl.col("is_zero").cast(pl.Int8)),
        b_olong=(pl.col("long24").cast(pl.Int8).sum().over(bt) - pl.col("long24").cast(pl.Int8)),
        b_oflat=(pl.col("flat").cast(pl.Int8).sum().over(bt) - pl.col("flat").cast(pl.Int8)),
        b_s_nm=pl.col("meter").n_unique().over("building_id").cast(pl.Int8),
    )
    elec = df.filter(pl.col("meter") == 0).select(
        bt + [pl.col("is_zero").alias("e_zero"), pl.col("lr_norm").alias("e_lrn"),
              pl.col("run_len").alias("e_runlen"), pl.col("dev_med25").alias("e_dev25"),
              pl.col("rz169").alias("e_rz169")])
    df = df.join(elec, on=bt, how="left")
    df = df.with_columns(b_has_e=pl.col("building_id").is_in(elec["building_id"].unique().implode()))

    drop = ["chg", "absd", "lr_p24", "lr_n24", "lr_p168", "lr_n168"]
    df = df.drop(drop)
    fl = [c for c, t in df.schema.items() if t == pl.Float64]
    return df.with_columns([pl.col(c).cast(F32) for c in fl])


def cross_site(all_rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Aggregates over buildings of the same site at the same timestamp
    (sum & count, so callers can compute leave-self-out means)."""
    smt = all_rows.group_by(["site_id", "meter", "timestamp"]).agg(
        smt_n=pl.len().cast(pl.Int32),
        smt_zero_s=pl.col("is_zero").cast(F32).sum(),
        smt_long_s=pl.col("long24").cast(F32).sum(),
        smt_flat_s=pl.col("flat").cast(F32).sum(),
        smt_dev_s=pl.col("dev_med25").sum(),
        smt_dev169_s=pl.col("dev_med169").sum(),
        smt_spk_s=pl.col("spike_up").clip(0, None).sum(),
        smt_lrn_s=pl.col("lr_norm").sum(),
    )
    st = all_rows.group_by(["site_id", "timestamp"]).agg(
        st_n=pl.len().cast(pl.Int32),
        st_zero_s=pl.col("is_zero").cast(F32).sum(),
        st_long_s=pl.col("long24").cast(F32).sum(),
        st_flat_s=pl.col("flat").cast(F32).sum(),
        st_dev_s=pl.col("dev_med25").sum(),
        st_spk_s=pl.col("spike_up").clip(0, None).sum(),
    )
    return smt, st


def add_cross_site(df, smt, st):
    df = df.join(smt, on=["site_id", "meter", "timestamp"], how="left")
    df = df.join(st, on=["site_id", "timestamp"], how="left")
    n1 = (pl.col("smt_n") - 1).cast(F32)
    m1 = (pl.col("st_n") - 1).cast(F32)
    loo = lambda s, own, n: ((pl.col(s) - own) / n).cast(F32)  # noqa: E731
    df = df.with_columns(
        smt_zero=loo("smt_zero_s", pl.col("is_zero").cast(F32), n1),
        smt_long=loo("smt_long_s", pl.col("long24").cast(F32), n1),
        smt_flat=loo("smt_flat_s", pl.col("flat").cast(F32), n1),
        smt_dev=loo("smt_dev_s", pl.col("dev_med25"), n1),
        smt_dev169=loo("smt_dev169_s", pl.col("dev_med169"), n1),
        smt_spk=loo("smt_spk_s", pl.col("spike_up").clip(0, None), n1),
        smt_lrn=loo("smt_lrn_s", pl.col("lr_norm"), n1),
        st_zero=loo("st_zero_s", pl.col("is_zero").cast(F32), m1),
        st_long=loo("st_long_s", pl.col("long24").cast(F32), m1),
        st_flat=loo("st_flat_s", pl.col("flat").cast(F32), m1),
        st_dev=loo("st_dev_s", pl.col("dev_med25"), m1),
        st_spk=loo("st_spk_s", pl.col("spike_up").clip(0, None), m1),
    )
    return df.drop([c for c in df.columns if c.endswith("_s") and (c.startswith("smt_") or c.startswith("st_"))])


EXP_X = ["air_temperature", "dew_temperature", "t_day", "t_168", "hour", "dow"]


def add_expected(f: pl.DataFrame) -> pl.DataFrame:
    """Per series: expected log-reading from weather + hour + weekday, fitted
    only on 'active' rows (not low, not in a repeated-value run).  No calendar
    date is used, so the model cannot simply interpolate across an outage."""
    import lightgbm as lgb
    import numpy as np
    f = f.sort(KEY + ["timestamp"])
    exp = np.full(f.height, np.nan)
    keys = f.select(KEY).to_numpy()
    starts = np.r_[0, np.where((keys[1:] != keys[:-1]).any(axis=1))[0] + 1, f.height]
    Xall = f.select(EXP_X).to_numpy().astype(np.float32)
    lr = f["lr"].to_numpy()
    ok = (~f["glow"].to_numpy()) & (f["run_len"].to_numpy() < 6)
    for a, b in zip(starts[:-1], starts[1:]):
        m = ok[a:b]
        if m.sum() < 500:
            continue
        mdl = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                                subsample=0.8, subsample_freq=1, random_state=0, verbose=-1, n_jobs=8)
        mdl.fit(Xall[a:b][m], lr[a:b][m])
        exp[a:b] = mdl.predict(Xall[a:b])
    rk, lk = KEY + ["run_id"], KEY + ["lseg_id"]
    f = f.with_columns(exp_lr=pl.Series(exp, dtype=pl.Float32).fill_nan(None))
    f = f.with_columns(
        exp_n=pl.col("exp_lr") - pl.col("s_nz_med"),
        exp_pk=pl.col("exp_lr") - pl.col("exp_lr").max().over(KEY),
        res_exp=pl.col("lr") - pl.col("exp_lr"),
    ).with_columns(
        res_exp168=pl.col("res_exp").rolling_mean(169, center=True, min_samples=1).over(KEY),
        run_exp_n=pl.col("exp_n").mean().over(rk),
        run_exp_pk=pl.col("exp_pk").mean().over(rk),
        run_res_exp=pl.col("res_exp").mean().over(rk),
        lseg_exp_n=pl.when(pl.col("glow")).then(pl.col("exp_n").mean().over(lk)),
        lseg_exp_pk=pl.when(pl.col("glow")).then(pl.col("exp_pk").mean().over(lk)),
    )
    return f


def weather_table(site: pl.DataFrame) -> pl.DataFrame:
    w = site.sort(["site_id", "timestamp"])
    wc = ["air_temperature", "dew_temperature", "sea_level_pressure", "wind_speed", "cloud_coverage"]
    w = w.with_columns([pl.col(c).interpolate().forward_fill().backward_fill().over("site_id") for c in wc])
    w = w.with_columns(
        date=pl.col("timestamp").dt.date(),
    ).with_columns(
        t_day=pl.col("air_temperature").mean().over(["site_id", "date"]),
        t_168=pl.col("air_temperature").rolling_mean(168, center=True, min_samples=1).over("site_id"),
        t_720=pl.col("air_temperature").rolling_mean(720, center=True, min_samples=1).over("site_id"),
    ).with_columns(
        t_site_mean=pl.col("air_temperature").mean().over("site_id"),
    ).with_columns(
        t_720_rel=pl.col("t_720") - pl.col("t_site_mean"),
        t_168_rel=pl.col("t_168") - pl.col("t_site_mean"),
    ).drop(["date", "t_site_mean", "wind_direction"])
    fl = [c for c, t in w.schema.items() if t == pl.Float64]
    return w.with_columns([pl.col(c).cast(F32) for c in fl])


def building_table(b: pl.DataFrame) -> pl.DataFrame:
    uses = sorted(b["primary_use"].unique().to_list())
    return b.with_columns(
        use_id=pl.col("primary_use").replace_strict(uses, list(range(len(uses)))).cast(pl.Int8),
        log_sqft=pl.col("square_feet").log().cast(F32),
        year_built=pl.col("year_built").cast(F32),
        floor_count=pl.col("floor_count").cast(F32),
    ).drop(["primary_use", "square_feet"])


def main(cache: Path, n_chunks: int = 4):
    bld = building_table(pl.read_parquet(cache / "building.parquet"))
    wth = weather_table(pl.read_parquet(cache / "site.parquet"))

    # stage 1: per-series + cross-meter, chunked by building
    for part in ("train", "test"):
        raw = pl.read_parquet(cache / f"{part}.parquet")
        bids = sorted(raw["building_id"].unique().to_list())
        for k in range(n_chunks):
            sub = raw.filter(pl.col("building_id").is_in(bids[k::n_chunks]))
            f = per_series(sub)
            f.write_parquet(cache / f"_s1_{part}_{k}.parquet")
            _log(f"stage1 {part} chunk {k}: {f.shape}")
            del f, sub
            gc.collect()
        del raw
        gc.collect()

    # stage 2: cross-site aggregates over train+test
    need = ["building_id", "meter", "timestamp", "is_zero", "long24", "flat",
            "dev_med25", "dev_med169", "spike_up", "lr_norm"]
    parts = [pl.read_parquet(p, columns=need) for p in sorted(cache.glob("_s1_*.parquet"))]
    allr = pl.concat(parts).join(bld.select(["building_id", "site_id"]), on="building_id")
    smt, st = cross_site(allr)
    del parts, allr
    gc.collect()
    _log(f"stage2 smt {smt.shape} st {st.shape}")

    # stage 3: join everything, write final feature files
    for part in ("train", "test"):
        out = []
        for k in range(n_chunks):
            f = pl.read_parquet(cache / f"_s1_{part}_{k}.parquet")
            f = f.join(bld, on="building_id", how="left")
            f = add_cross_site(f, smt, st)
            f = f.join(wth, on=["site_id", "timestamp"], how="left")
            # weather while the run lasts (seasonal context for long flat/zero runs)
            rk = KEY + ["run_id"]
            f = f.with_columns(
                run_temp=pl.col("t_day").mean().over(rk),
                run_temp_rel=pl.col("t_720_rel").mean().over(rk),
                tbin=(pl.col("t_day") / 3).floor().cast(pl.Int16),
            )
            # how does this series usually behave at this outdoor temperature?
            zf = pl.col("is_zero").cast(F32)
            warm = pl.col("t_720_rel") > 0
            f = f.with_columns(
                tprof_lr=pl.col("lr").median().over(KEY + ["tbin"]),
                tprof_zero=zf.mean().over(KEY + ["tbin"]),
                tprof_n=pl.len().over(KEY + ["tbin"]).cast(pl.Int32),
                s_tcorr=pl.corr(pl.col("lr"), pl.col("t_day")).over(KEY),
                s_warm_cold=(pl.col("lr").filter(warm).mean() - pl.col("lr").filter(~warm).mean()).over(KEY),
                s_zero_warm=zf.filter(warm).mean().over(KEY),
                s_zero_cold=zf.filter(~warm).mean().over(KEY),
            ).with_columns(
                dev_tprof=pl.col("lr") - pl.col("tprof_lr"),
                tprof_lr_n=pl.col("tprof_lr") - pl.col("s_nz_med"),
            ).drop("tbin")
            lk = KEY + ["lseg_id"]
            f = f.with_columns(run_tprof_zero=pl.col("tprof_zero").mean().over(rk),
                               run_tprof_lr_n=pl.col("tprof_lr_n").mean().over(rk),
                               lseg_temp_rel=pl.when(pl.col("glow")).then(pl.col("t_720_rel").mean().over(lk)),
                               lseg_temp=pl.when(pl.col("glow")).then(pl.col("t_day").mean().over(lk)),
                               lseg_smt_zero=pl.when(pl.col("glow")).then(pl.col("smt_zero").mean().over(lk)),
                               run_smt_zero=pl.col("smt_zero").mean().over(rk),
                               run_st_zero=pl.col("st_zero").mean().over(rk))
            f = add_expected(f)
            fl = [c for c, t in f.schema.items() if t == pl.Float64]
            f = f.with_columns([pl.col(c).cast(F32) for c in fl])
            out.append(f)
            _log(f"stage3 {part} chunk {k}: {f.shape}")
        f = pl.concat(out, how="vertical_relaxed").sort(KEY + ["timestamp"])
        del out
        f.write_parquet(cache / f"feat_{part}.parquet")
        _log(f"wrote feat_{part}: {f.shape}, {f.estimated_size('mb'):.0f} MB")
        del f
        gc.collect()
    for p in cache.glob("_s1_*.parquet"):
        p.unlink()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
