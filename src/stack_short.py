"""Stage-2 specialist for singleton rows and short runs (< 12 rows, not rule A).

These rows are scored by the older row model (singletons) or carry little weight in the run
model. Stage 2 sees the candidate's final row probability p1 and its temporal context
(p1 of neighbouring rows, centred rolling mean / max, distance to rule-A rows) plus a few raw
descriptors, and is trained on the same building folds. Easy negatives (p1 < 0.02) are
down-sampled to 10% with weight 10.

Caveat (as in stack.py): stage-1 inputs are ordinary OOF predictions, so the stage-2 CV score is
optimistic compared with a fully nested run; treat a small gain as no gain.
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from rule_features import rule_rows
from train import best_f1

K = ["building_id", "meter"]
RAW = ["meter", "site_id", "is_zero", "run_len", "hour", "lr_norm", "dev_med25", "z25", "z169", "spike_up",
       "spike_dn", "gap_p", "gap_n", "s_zero", "rz25", "rz169", "smt_zero", "smt_spk", "smt_dev"]


def frame(part, p, cache):
    f = pl.read_parquet(cache / f"feat_{part}.parquet", columns=K + ["timestamp"] + [c for c in RAW if c != "meter"])
    f = f.with_columns(p1=pl.Series(p.astype(np.float32)), rule=pl.Series(rule_rows(cache, part)),
                       i=pl.int_range(pl.len()).over(K))
    c = pl.col("p1")
    f = f.with_columns(
        [c.shift(s).over(K).alias(f"p1_s{s}") for s in (-3, -2, -1, 1, 2, 3)]
        + [c.rolling_mean(w, center=True, min_samples=1).over(K).alias(f"p1_m{w}") for w in (5, 13, 49, 169)]
        + [c.rolling_max(w, center=True, min_samples=1).over(K).alias(f"p1_x{w}") for w in (5, 13, 49)]
        + [(pl.col("i") - pl.when(pl.col("rule")).then(pl.col("i")).forward_fill().over(K)).alias("ra_left"),
           (pl.when(pl.col("rule")).then(pl.col("i")).backward_fill().over(K) - pl.col("i")).alias("ra_right")])
    feats = ["p1"] + [n for n in f.columns if n.startswith("p1_") or n.startswith("ra_")] + RAW
    return f, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("outputs/episode_candidate/sub_regularized"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--max-len", type=int, default=11)
    args = ap.parse_args()
    d = np.load(args.cache / "runs_min2_f5_s42.npz", allow_pickle=True)
    y, fold = d["y"], d["fold_row"]
    p = np.load(str(args.base) + ".oof.npy").astype(float)
    f, feats = frame("train", p, args.cache)
    target = ((f["run_len"] <= args.max_len) & ~f["rule"]).to_numpy()
    rng = np.random.default_rng(0)
    keep = target & ((p >= .02) | (y == 1) | (rng.random(len(y)) < .1))
    w = np.where((p < .02) & (y == 0), 10., 1.)
    X = f.select(feats).to_numpy().astype(np.float32)
    print(f"target rows {target.sum()}, training rows {keep.sum()}, positives {y[target].sum()}", flush=True)
    params = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=100, lambda_l2=20,
                  feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, verbosity=-1, num_threads=12, seed=0)
    q = p.copy()
    for k in range(5):
        tr, va = keep & (fold != k), target & (fold == k)
        ds = lgb.Dataset(X[tr], label=y[tr], weight=w[tr], feature_name=feats, categorical_feature=["meter", "site_id"])
        bst = lgb.train(params, ds, num_boost_round=300)
        q[va] = bst.predict(X[va])
        print(f"fold {k} done", flush=True)
    bld = f["building_id"].to_numpy()
    _, bi = np.unique(bld, return_inverse=True)
    draws = np.random.default_rng(20261117).integers(0, bi.max() + 1, (3000, bi.max() + 1))
    cs = {}
    for name, v in (("base", p), ("stage2", q), ("blend50", .5 * p + .5 * q)):
        f1, th = best_f1(y, v)
        pred = np.zeros(len(y), bool)
        for k in range(5):
            pred[fold == k] = v[fold == k] >= best_f1(y[fold != k], v[fold != k])[1]
        c = np.array([np.bincount(bi, weights=pred & (y == 1)), np.bincount(bi, weights=pred), np.bincount(bi, weights=y)])
        cs[name] = 2 * c[0][draws].sum(1) / (c[1][draws].sum(1) + c[2][draws].sum(1))
        fn, fp = int((~pred & (y == 1) & target).sum()), int((pred & (y == 0) & target).sum())
        print(f"{name}: F1 {f1:.5f} @ {th:.3f}  cross-threshold F1 {2 * c[0].sum() / (c[1].sum() + c[2].sum()):.5f}  "
              f"short-row FN {fn} FP {fp}  paired delta 95% {np.round(np.quantile(cs[name] - cs['base'], [.025, .5, .975]), 5).tolist()}",
              flush=True)
    np.save("outputs/stack_short_oof.npy", q.astype(np.float32))


if __name__ == "__main__":
    main()
