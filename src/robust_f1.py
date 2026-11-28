"""Robust OOF comparison: F1 is dominated by a few huge runs that sit near the threshold
(e.g. one 5,984-row chilled-water run). Reports, for each candidate OOF vector,
  * global-threshold F1,
  * F1 with the K series that carry the most label mass near the threshold removed,
  * median and 5% quantile of the half-building bootstrap F1 (threshold re-optimised per draw).
Usage: python src/robust_f1.py cache a.oof.npy b.oof.npy ...
"""
import sys

import numpy as np
import polars as pl

from train import best_f1

cache, files = sys.argv[1], sys.argv[2:]
k = pl.read_parquet(f"{cache}/feat_train.parquet", columns=["building_id", "meter", "anomaly"])
y = k["anomaly"].to_numpy()
_, ser = np.unique(k["building_id"].to_numpy() * 10 + k["meter"].to_numpy(), return_inverse=True)
_, bld = np.unique(k["building_id"].to_numpy(), return_inverse=True)
P = [np.load(f).astype(np.float64) for f in files]
# series whose rows sit in the ambiguous band [0.1, 0.5] in ANY candidate, ranked by row count
amb = np.zeros(ser.max() + 1)
for p in P:
    amb = np.maximum(amb, np.bincount(ser, weights=((p > .1) & (p < .5)).astype(float), minlength=len(amb)))
drop = np.argsort(-amb)[:3]
keep = ~np.isin(ser, drop)
rng = np.random.default_rng(0)
draws = [rng.random(bld.max() + 1) < .5 for _ in range(200)]
print(f"dropped series (ambiguous rows): {[(int(s), int(amb[s])) for s in drop]}")
for f, p in zip(files, P):
    f1, th = best_f1(y, p)
    f1k, _ = best_f1(y[keep], p[keep])
    bs = []
    for d in draws:
        m = d[bld]
        bs.append(best_f1(y[m], p[m])[0])
    print(f"{f}: F1 {f1:.5f} @ {th:.3f} | without top-3 ambiguous series {f1k:.5f} | "
          f"half-bootstrap median {np.median(bs):.5f} q05 {np.quantile(bs, .05):.5f}")
