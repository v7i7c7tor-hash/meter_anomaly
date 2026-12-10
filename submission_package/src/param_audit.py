"""Critique round 8 (docs/research_20261122_params.md): are the parameter choices supported on more than one split?

  features  run-level rule / context / regime features -> outputs/context42/features.npz (needed on a fresh machine)
  te      fold-local TE (train + fold-consistent test) for extra building splits -> outputs/param8/te_s{split}.npz
          (all other run features do not depend on the split; split 42 / 137 caches are reused)
  repeat  the submitted run model (900 rounds, seeds 17 / 1) on every split of SPLITS: repeated grouped CV.
          OOF of one split = ONE model per run; the submitted test prediction = mean of five. The mean over
          splits is the OOF counterpart of an averaged test prediction.
  sweep   one-at-a-time LightGBM parameters at fixed 900 rounds, seed 17, splits 42 and 137 (or --splits)
  seeds   the base model with model seeds 2-5 (never used for any choice) on splits 42 and 137

Every fold model is saved under outputs/param8/parts/ (resumable). Reporting is in param_report.py.
Run from the project root with PYTHONPATH=src. Competition data only; nothing is uploaded.
"""
import argparse
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from explore_robust import Data, params_for
from train import TargetEncoder, make_folds
from train_runs import log, te_to_runs

CACHE, OUT = Path("cache"), Path("outputs/param8")
SPLITS, NEW, SEEDS, ROUNDS, THREADS = (42, 137, 7, 2024, 99), (7, 2024, 99), (17, 1), 900, 12
FRESH_SEEDS = (2, 3, 4, 5)
KEYS = ["building_id", "meter", "site_id", "timestamp", "is_zero"]
# one-at-a-time changes; `rounds` keeps learning_rate * rounds constant where the learning rate moves
SWEEP = dict(leaves15=dict(num_leaves=15), leaves63=dict(num_leaves=63), leaf40=dict(min_data_in_leaf=40),
             leaf160=dict(min_data_in_leaf=160), l2_5=dict(lambda_l2=5), l2_100=dict(lambda_l2=100),
             smooth0=dict(path_smooth=0), smooth50=dict(path_smooth=50), ff30=dict(feature_fraction=.3),
             ff100=dict(feature_fraction=1.), bag50=dict(bagging_fraction=.5), lr02=dict(learning_rate=.02, rounds=1800),
             lr08=dict(learning_rate=.08, rounds=450), bin63=dict(max_bin=63), cat4=dict(max_cat_to_onehot=4),
             bynode=dict(feature_fraction_bynode=.3), hess=dict(min_sum_hessian_in_leaf=1.),
             depth6=dict(max_depth=6))


def part_features(_):
    """Run-level rule / context / regime features (outputs/context42/features.npz); split independent."""
    from explore_context import feature_matrices
    out = Path("outputs/context42")
    out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(CACHE / "runs_min2_f5_s42.npz", allow_pickle=True))
    feature_matrices(CACHE, out, d)
    log("run features ready")


def part_te(a):
    keys = {p: pl.read_parquet(CACHE / f"feat_{p}.parquet", columns=KEYS) for p in ("train", "test")}
    enc, n_te = TargetEncoder(keys["train"], keys["test"]), keys["test"].height
    names = [n for n in enc.names() if not n.startswith("r")]
    bs = keys["train"].select(["building_id", "site_id"]).unique()
    bld = keys["train"]["building_id"].to_numpy()
    del keys
    d = np.load(CACHE / "runs_min2_f5_s42.npz", allow_pickle=True)
    y, run_tr, run_te, sel_tr, sel_te = (d[k] for k in ("y", "run_tr", "run_te", "sel_tr", "sel_te"))
    R_tr, R_te = len(d["len_tr"]), len(d["len_te"])
    ref_fold, ref_te = d["fold_row"], d["te_folds"]
    last = np.zeros(R_tr, np.int64)
    last[run_tr] = np.arange(len(run_tr))
    for split in a.splits:
        path = OUT / f"te_s{split}.npz"
        if path.exists():
            continue
        fo = make_folds(bs, 5, split)
        fold_row = np.array([fo[int(b)] for b in bld], dtype=np.int8)
        fold_sel = fold_row[last[sel_tr]]
        if split == 42:
            assert np.array_equal(fold_row, ref_fold) and np.array_equal(fold_sel, d["fold_sel"])
        tr = np.full((5, len(sel_tr), len(names)), np.nan, np.float32)
        te = np.full((5, len(sel_te), len(names)), np.nan, np.float32)
        for k in range(5):
            fit = fold_row != k
            ra, rb = np.where(fit)[0], np.where(~fit)[0]
            loo, full = enc.transform(y, fit, rows_loo=ra, rows_full=rb)
            te_to_runs(loo, names, ra, run_tr, R_tr, sel_tr, tr[k])
            te_to_runs(full, names, rb, run_tr, R_tr, sel_tr, tr[k])
            del loo, full
            rows = np.arange(n_te)
            _, full = enc.transform(y, fit, rows_loo=None, rows_full=rows, te_rows=True)
            te_to_runs(full, names, rows, run_te, R_te, sel_te, te[k])
            del full
            gc.collect()
        if split == 42:
            log(f"split 42 check: max abs diff {np.abs(np.nan_to_num(tr, nan=-9) - np.nan_to_num(ref_te, nan=-9)).max()}")
        np.savez(path, train=tr, test=te, fold_row=fold_row, fold_sel=fold_sel)
        log(f"TE split {split} done")


def split_data(split):
    """Data object with the TE / folds of `split`, and the fold-consistent test TE (None for 137)."""
    D = Data(CACHE, 42)
    if split == 42:
        if (OUT / "te_s42.npz").exists():           # run_final.ps1: built by `te`, equal to the file below
            return D, np.load(OUT / "te_s42.npz")["test"]
        return D, np.load("outputs/consistency42/te_test_folds.npy")
    z = np.load(OUT / f"te_s{split}.npz")
    D.d["te_folds"], D.fold = z["train"], z["fold_sel"]
    return D, z["test"]


def x_test(D, te):
    f = D.feat
    return np.c_[D.d["Xb_te"], te, f["rule_te"], f["context_te"], f["regime_te"]]


def fit_folds(D, te_test, tag, seed, change, want_test):
    change = dict(change)
    rounds = change.pop("rounds", ROUNDS)
    for k in range(5):
        path = OUT / "parts" / f"{tag}_ms{seed}_k{k}.npz"
        if path.exists():
            continue
        X = D.X(D.d["te_folds"][k])
        tr, va = np.where(D.fold != k)[0], np.where(D.fold == k)[0]
        p = {**params_for(seed, THREADS), **change}
        dt = lgb.Dataset(X[tr], label=D.y[tr], weight=D.w[tr], feature_name=D.names, categorical_feature=D.cat,
                         free_raw_data=True, params={k_: p[k_] for k_ in ("max_bin",) if k_ in p})
        bst = lgb.train(p, dt, num_boost_round=rounds)
        oof = bst.predict(X[va]).astype(np.float32)
        del X, dt
        test = bst.predict(x_test(D, te_test[k])).astype(np.float32) if want_test else np.zeros(0, np.float32)
        np.savez(path, oof=oof, test=test)
        del bst
        gc.collect()
        log(f"{path.stem} done")


def part_repeat(a):
    for split in a.splits:
        D, te = split_data(split)
        for seed in SEEDS:
            fit_folds(D, te, f"base_s{split}", seed, {}, True)
        del D, te
        gc.collect()


def part_sweep(a):
    for split in a.splits or (42, 137):
        D, te = split_data(split)
        for name in a.configs or SWEEP:
            fit_folds(D, te, f"{name}_s{split}", a.seed, SWEEP[name], False)
        del D, te
        gc.collect()


def part_seeds(a):
    """Seeds that never took part in any selection: is seed 17 / 1 lucky on the tuned splits?"""
    for split in a.splits or (42, 137):
        D, te = split_data(split)
        for seed in FRESH_SEEDS:
            fit_folds(D, te, f"base_s{split}", seed, {}, False)
        del D, te
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["features", "te", "repeat", "sweep", "seeds"])
    ap.add_argument("--splits", nargs="+", type=int, default=None)
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    if a.part == "te":
        a.splits = a.splits or (137,) + NEW
    if a.part == "repeat":
        a.splits = a.splits or SPLITS
    {"features": part_features, "te": part_te, "repeat": part_repeat, "sweep": part_sweep, "seeds": part_seeds}[a.part](a)
