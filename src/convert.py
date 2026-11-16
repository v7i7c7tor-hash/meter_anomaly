"""Convert competition CSVs to parquet for fast reloads."""
import sys
from pathlib import Path

import polars as pl

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA.parent / "cache"
OUT.mkdir(parents=True, exist_ok=True)

ts = pl.col("timestamp").str.strptime(pl.Datetime("us"), "%Y-%m-%d %H:%M:%S")

train = pl.read_csv(DATA / "training_set.csv").with_columns(ts)
test = pl.read_csv(DATA / "test_set.csv").with_columns(ts)
bld = pl.read_csv(DATA / "building_data.csv")
site = pl.read_csv(DATA / "site_data.csv").with_columns(ts)

for name, df in [("train", train), ("test", test), ("building", bld), ("site", site)]:
    df.write_parquet(OUT / f"{name}.parquet")
    print(name, df.shape, df.schema)
