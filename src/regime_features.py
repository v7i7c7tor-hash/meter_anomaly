"""Row-level "regime" features: how unusual the local behaviour is RELATIVE to the series' own normal.

Motivation (2026-11-17 error audit): missed anomalies outside constant runs sit in long
non-constant segments where the meter (a) hovers at a tiny fraction of its usual level,
(b) barely moves compared with its usual hour-to-hour variation, or (c) keeps re-emitting
a handful of quantised values. Existing rolling statistics are absolute (log units); trees
cannot form the ratio to the series' typical value by themselves.

All features are label-free and computed per (building, meter) in timestamp order.
"""
import polars as pl

KEY = ["building_id", "meter"]
NAMES = ["rg_rep25", "rg_rep169", "rg_rep721", "rg_absd25", "rg_absd169", "rg_absd721",
         "rg_std169", "rg_std721", "rg_lvl169", "rg_lvl721", "rg_uniq_local"]


def regime_features(f: pl.DataFrame) -> pl.DataFrame:
    """f: building_id, meter, timestamp, meter_reading (any order). Returns f's rows (same order) with NAMES."""
    x = f.with_row_index("_pos").sort(KEY + ["timestamp"])
    lr = pl.col("meter_reading").log1p()
    x = x.with_columns(_lr=lr)
    lrc = pl.col("_lr")
    # value seen again within the previous 2..6 rows (but not a plain repeat of the previous row)
    rep = pl.any_horizontal([lrc == lrc.shift(i).over(KEY) for i in range(2, 7)]) & (lrc != lrc.shift(1).over(KEY))
    x = x.with_columns(_rep=rep.fill_null(False).cast(pl.Float32),
                       _ad=(lrc - lrc.shift(1).over(KEY)).abs().cast(pl.Float32))
    x = x.with_columns(
        [pl.col("_rep").rolling_mean(W, center=True, min_samples=1).over(KEY).alias(f"rg_rep{W}") for W in (25, 169, 721)] +
        [pl.col("_ad").rolling_median(W, center=True, min_samples=1).over(KEY).alias(f"_ad{W}") for W in (25, 169, 721)] +
        [lrc.rolling_std(W, center=True, min_samples=2).over(KEY).cast(pl.Float32).alias(f"_sd{W}") for W in (169, 721)] +
        [lrc.rolling_median(W, center=True, min_samples=1).over(KEY).cast(pl.Float32).alias(f"_md{W}") for W in (169, 721)])
    nz = pl.col("meter_reading") > 0
    x = x.with_columns(_s_ad=pl.col("_ad").filter(nz).median().over(KEY), _s_md=lrc.filter(nz).median().over(KEY),
                       _s_sd169=pl.col("_sd169").median().over(KEY), _s_sd721=pl.col("_sd721").median().over(KEY))
    eps = 1e-3
    x = x.with_columns(
        [((pl.col(f"_ad{W}") + eps) / (pl.col("_s_ad") + eps)).log().cast(pl.Float32).alias(f"rg_absd{W}") for W in (25, 169, 721)] +
        [((pl.col(f"_sd{W}") + eps) / (pl.col(f"_s_sd{W}") + eps)).log().cast(pl.Float32).alias(f"rg_std{W}") for W in (169, 721)] +
        [(pl.col(f"_md{W}") - pl.col("_s_md")).cast(pl.Float32).alias(f"rg_lvl{W}") for W in (169, 721)])
    # share of the 169-row window whose value occurs >= 3 times in the series' 721-row neighbourhood is costly;
    # cheap proxy: local repeat share relative to the series-wide repeat share
    x = x.with_columns(rg_uniq_local=(pl.col("rg_rep169") - pl.col("_rep").mean().over(KEY)).cast(pl.Float32))
    return x.sort("_pos").select(NAMES)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    cache = Path(sys.argv[1])
    for part in ("train", "test"):
        f = pl.read_parquet(cache / f"feat_{part}.parquet", columns=KEY + ["timestamp", "meter_reading"])
        regime_features(f).write_parquet(cache / f"regime_{part}.parquet")
        print(part, "done", flush=True)
