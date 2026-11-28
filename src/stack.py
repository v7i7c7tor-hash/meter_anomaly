"""Second-stage (stacking) model on top of first-stage predictions.

Labels of neighbouring segments are correlated (a dead meter's zero runs and
the tiny blips between them are labelled together, ...).  Stage 2 sees the
first-stage prediction p1 of each row together with its temporal context
(rolling means / maxima of p1, p1 of the previous / next run, mean p1 over the
blip-tolerant low segment, series-level mean) plus a few raw features, and is
trained at run level (one sample per run, all runs incl. singletons).

Stage-1 inputs must be out-of-fold for train (same building folds) and come
from final models for test.

CAUTION: Ordinary stage-1 OOF inputs are insufficient for an unbiased outer
stage-2 score: stage-2 training features can come from stage-1 models that
saw the outer validation labels. Proper evaluation requires regenerating
stage-1 predictions inside every outer training fold. The current script
is exploratory and its CV score must not be reported as nested validation.

Usage:
  python src/stack.py --cache <dir> --out <dir> --tag s1 --inputs <dir>,<tag>[,w] ...
"""
import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import f1_score

from train import best_f1

T0 = time.time()
KEY = ["building_id", "meter"]
RAW = ["meter", "site_id", "is_zero", "run_len", "glow", "lseg_len", "lseg_blip", "z_to_end", "s_zero",
       "rz169", "lr_norm", "run_temp_rel", "lseg_temp_rel", "s_low"]


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def load_p1(inputs, part):
    p, wsum = None, 0.0
    for spec in inputs:
        parts = spec.split(",")
        d, tag, w = Path(parts[0]), parts[1], float(parts[2]) if len(parts) > 2 else 1.0
        a = np.load(d / f"{tag}_{'oof' if part == 'train' else 'test'}.npy").astype(np.float64)
        p = w * a if p is None else p + w * a
        wsum += w
    return p / wsum


def stage2_frame(path: Path, p1: np.ndarray, label: bool) -> pl.DataFrame:
    cols = KEY + ["timestamp", "run_id", "lseg_id"] + [c for c in RAW if c != "meter"] + (["anomaly"] if label else [])
    f = pl.read_parquet(path, columns=cols).with_columns(p1=pl.Series(p1.astype(np.float32)))
    # (feature files are sorted by building, meter, timestamp)
    p = pl.col("p1")
    f = f.with_columns(
        [p.rolling_mean(w, center=True, min_samples=1).over(KEY).alias(f"p1_r{w}") for w in (3, 25, 169, 721)]
        + [p.rolling_max(w, center=True, min_samples=1).over(KEY).alias(f"p1_mx{w}") for w in (25, 169)]
        + [p.shift(1).rolling_mean(w, min_samples=1).over(KEY).alias(f"p1_bw{w}") for w in (24, 168)]
        + [p.reverse().shift(1).rolling_mean(w, min_samples=1).reverse().over(KEY).alias(f"p1_fw{w}")
           for w in (24, 168)]
        + [p.mean().over(KEY).alias("p1_series"),
           (p > 0.5).cast(pl.Float32).mean().over(KEY).alias("p1_series_pos"),
           pl.when(pl.col("glow")).then(p.mean().over(KEY + ["lseg_id"])).alias("p1_lseg")]
    )
    # previous / next run's mean p1 and length
    runs = (f.group_by(KEY + ["run_id"], maintain_order=True)
             .agg(rp=p.mean(), rl=pl.len())
             .with_columns(p1_prev_run=pl.col("rp").shift(1).over(KEY),
                           p1_next_run=pl.col("rp").shift(-1).over(KEY),
                           len_prev_run=pl.col("rl").shift(1).over(KEY),
                           len_next_run=pl.col("rl").shift(-1).over(KEY))
             .with_columns(p1_prev2=pl.col("rp").shift(2).over(KEY), p1_next2=pl.col("rp").shift(-2).over(KEY))
             .drop(["rp", "rl"]))
    f = f.join(runs, on=KEY + ["run_id"], how="left")
    return f


def to_runs(f: pl.DataFrame, feats, label: bool):
    aggs = [pl.col(c).cast(pl.Float32).mean() for c in feats] + [pl.len().alias("L")]
    if label:
        aggs.append(pl.col("anomaly").mean().alias("ysoft"))
    g = f.with_columns(rk=pl.struct(KEY + ["run_id"]).rank("dense").cast(pl.Int64) - 1)
    rk = g["rk"].to_numpy()
    r = g.group_by("rk").agg(aggs).sort("rk")
    return r, rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="<dir>,<tag>[,w] stage-1 runs (oof + test)")
    ap.add_argument("--fold-from", type=Path, required=True, help="dir with fold.npy / y.npy / row_id.npy")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min-leaf", type=int, default=50)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5000)
    ap.add_argument("--patience", type=int, default=300)
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--tag", type=str, default="stack")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    y = np.load(args.fold_from / "y.npy")
    fold_row = np.load(args.fold_from / "fold.npy")
    p1_tr = load_p1(args.inputs, "train")
    f1_in, th_in = best_f1(y, p1_tr)
    log(f"stage-1 blend OOF F1 {f1_in:.5f}@{th_in:.3f}")

    ftr = stage2_frame(args.cache / "feat_train.parquet", p1_tr, label=True)
    feats = [c for c in ftr.columns if c.startswith("p1")] + [c for c in RAW if c in ftr.columns]
    feats = list(dict.fromkeys(feats))
    rtr, rk_tr = to_runs(ftr, feats, label=True)
    del ftr
    gc.collect()
    X = rtr.select(feats).to_numpy().astype(np.float32)
    L = rtr["L"].to_numpy().astype(np.float64)
    ysoft = rtr["ysoft"].to_numpy()
    w = L ** args.alpha
    fold_run = np.zeros(len(rtr), np.int8)
    fold_run[rk_tr] = fold_row
    log(f"stage-2 run matrix {X.shape}, features: {feats}")

    cat_idx = [feats.index(c) for c in ("meter", "site_id") if c in feats]
    params = dict(objective="cross_entropy", learning_rate=args.lr, num_leaves=args.leaves,
                  min_data_in_leaf=args.min_leaf, min_sum_hessian_in_leaf=1e-3, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, num_threads=16, verbose=-1)
    oof_run = np.zeros(len(rtr))
    iters = []
    for k in np.unique(fold_row):
        tr, va = np.where(fold_run != k)[0], np.where(fold_run == k)[0]
        for s in range(args.n_seeds):
            dtr = lgb.Dataset(X[tr], label=ysoft[tr], weight=w[tr], feature_name=feats, categorical_feature=cat_idx)
            dva = lgb.Dataset(X[va], label=ysoft[va], weight=L[va], reference=dtr)
            bst = lgb.train({**params, "seed": s}, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(args.patience, verbose=False), lgb.log_evaluation(0)])
            oof_run[va] += bst.predict(X[va], num_iteration=bst.best_iteration) / args.n_seeds
            iters.append(bst.best_iteration)
    oof = oof_run[rk_tr]
    f1, th = best_f1(y, oof)
    log(f"[{args.tag}] stage-2 OOF F1 {f1:.5f}@{th:.3f} (stage-1 {f1_in:.5f}) iters {iters}")
    log("   folds " + " ".join(f"{f1_score(y[fold_row == k], oof[fold_row == k] >= th):.4f}"
                             for k in np.unique(fold_row)))
    for b in (0.25, 0.5, 0.75):
        log(f"   blend {b} stage2 + {1 - b} stage1: F1 {best_f1(y, b * oof + (1 - b) * p1_tr)[0]:.5f}")
    np.save(args.out / f"{args.tag}_oof.npy", oof)
    for n in ("y", "fold", "run_tr"):
        if (args.fold_from / f"{n}.npy").exists():
            np.save(args.out / f"{n}.npy", np.load(args.fold_from / f"{n}.npy"))
    (args.out / f"{args.tag}_cv.json").write_text(json.dumps(
        dict(tag=args.tag, f1_smooth=f1, th_smooth=th, iters=iters, inputs=args.inputs, alpha=args.alpha,
             params=params), indent=1))
    if args.no_test:
        return

    p1_te = load_p1(args.inputs, "test")
    fte = stage2_frame(args.cache / "feat_test.parquet", p1_te, label=False)
    rte, rk_te = to_runs(fte, feats, label=False)
    Xt = rte.select(feats).to_numpy().astype(np.float32)
    n_round = int(np.mean(iters) * 1.1)
    pt_run = np.zeros(len(rte))
    for s in range(args.n_seeds):
        dtr = lgb.Dataset(X, label=ysoft, weight=w, feature_name=feats, categorical_feature=cat_idx)
        bst = lgb.train({**params, "seed": s}, dtr, num_boost_round=n_round)
        pt_run += bst.predict(Xt) / args.n_seeds
    pt = pt_run[rk_te]
    np.save(args.out / f"{args.tag}_test.npy", pt)
    for n in ("run_te", "row_id"):
        if (args.fold_from / f"{n}.npy").exists():
            np.save(args.out / f"{n}.npy", np.load(args.fold_from / f"{n}.npy"))
    log(f"[{args.tag}] test positive rate at th {(pt >= th).mean():.4f}")


if __name__ == "__main__":
    main()
