"""Run-level model: one sample per run of identical consecutive readings.

Labels are (almost exactly) constant inside such runs, and a single long run
contributes thousands of identical rows to a row-level model, which lets the
trees memorise individual runs.  Here every run of length >= --min-run is one
sample (features averaged over the run, soft label = share of anomalous rows,
weight = run_len ** alpha), so `min_data_in_leaf` counts runs, not rows.

Usage:
  python src/train_runs.py --cache <dir> --out <dir> --row-oof <dir>,<tag> [--alpha 0.5] [--no-test]

--row-oof points to a row-level run (train.py) whose predictions are used for
rows in shorter runs (and blended in with weight 1 - --mix inside runs).
Prepared run-level matrices are cached in <cache>/runs_min<k>.npz.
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

from train import NON_FEATURES, CATEGORICAL, TargetEncoder, best_f1, make_folds, run_smooth

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def run_means(path: Path, cols, run_key, n_runs, sel, out):
    """out[i, j] = mean of column j over the rows of run sel[i] (NaN-aware)."""
    for j, c in enumerate(cols):
        v = pl.read_parquet(path, columns=[c])[c].cast(pl.Float64).fill_nan(None).to_numpy()
        ok = ~np.isnan(v)
        s = np.bincount(run_key, weights=np.where(ok, v, 0.0), minlength=n_runs)[sel]
        n = np.bincount(run_key, weights=ok.astype(np.float64), minlength=n_runs)[sel]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, j] = np.where(n > 0, s / n, np.nan)


def te_to_runs(res: dict, names, rows, run_key, n_runs, sel, out):
    """Average row-level TE values (given for `rows`) over runs; fills out[i]
    for every selected run that has rows in `rows`."""
    rk = run_key[rows]
    touched = (np.bincount(rk, minlength=n_runs) > 0)[sel]
    for j, n in enumerate(names):
        v = res[n].astype(np.float64)
        ok = ~np.isnan(v)
        s = np.bincount(rk, weights=np.where(ok, v, 0.0), minlength=n_runs)[sel]
        c = np.bincount(rk, weights=ok.astype(np.float64), minlength=n_runs)[sel]
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(c > 0, s / c, np.nan)
        out[touched, j] = m[touched]


def fit_predict(model, params, X_tr, y_tr, w_tr, X_va, y_va, w_va, X_pred_list, rounds, patience,
                names, cat_idx, seed, n_round=None):
    """Train one model (early stopping on (X_va, y_va) unless n_round is given)
    and return (predictions for each matrix in X_pred_list, iterations used)."""
    if model == "lgb":
        dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, feature_name=names, categorical_feature=cat_idx,
                          free_raw_data=False)
        if n_round is None:
            dva = lgb.Dataset(X_va, label=y_va, weight=w_va, reference=dtr)
            bst = lgb.train({**params, "seed": seed}, dtr, num_boost_round=rounds, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(0)])
            n_round = bst.best_iteration
        else:
            bst = lgb.train({**params, "seed": seed}, dtr, num_boost_round=n_round)
        return [bst.predict(x, num_iteration=n_round) for x in X_pred_list], n_round, bst
    if model == "xgb":
        import xgboost as xgb
        p = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cuda",
                 learning_rate=params["learning_rate"], max_depth=6, min_child_weight=2.0, subsample=0.8,
                 colsample_bytree=params["feature_fraction"], reg_lambda=params["lambda_l2"], seed=seed)
        dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
        if n_round is None:
            dva = xgb.DMatrix(X_va, label=y_va, weight=w_va)
            bst = xgb.train(p, dtr, num_boost_round=rounds, evals=[(dva, "va")],
                            early_stopping_rounds=patience, verbose_eval=False)
            n_round = bst.best_iteration + 1
        else:
            bst = xgb.train(p, dtr, num_boost_round=n_round)
        return [bst.predict(xgb.DMatrix(x), iteration_range=(0, n_round)) for x in X_pred_list], n_round, bst
    from catboost import CatBoostRegressor, Pool  # noqa: F401
    from catboost import CatBoost
    p = dict(loss_function="CrossEntropy", learning_rate=params["learning_rate"] * 2, depth=6,
             l2_leaf_reg=params["lambda_l2"], rsm=params["feature_fraction"], random_seed=seed,
             thread_count=16, verbose=False, allow_writing_files=False)
    tr_pool = Pool(X_tr, label=y_tr, weight=w_tr)
    if n_round is None:
        va_pool = Pool(X_va, label=y_va, weight=w_va)
        bst = CatBoost({**p, "iterations": rounds, "od_type": "Iter", "od_wait": patience})
        bst.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        n_round = bst.get_best_iteration() + 1
    else:
        bst = CatBoost({**p, "iterations": n_round})
        bst.fit(tr_pool)
    return [bst.predict(x, prediction_type="Probability")[:, 1] for x in X_pred_list], n_round, bst


def prepare(cache: Path, min_run: int, n_folds: int, seed: int) -> dict:
    path = cache / f"runs_min{min_run}_f{n_folds}_s{seed}.npz"
    manifest = path.with_suffix(".json")
    sources = [cache / "feat_train.parquet", cache / "feat_test.parquet", Path(__file__),
               Path(__file__).with_name("train.py")]
    signature = {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in sources}
    if path.exists() and manifest.exists() and json.loads(manifest.read_text()) == signature:
        d = dict(np.load(path, allow_pickle=True))
        log(f"loaded prepared run data {path.name}")
        return d
    ftr, fte = cache / "feat_train.parquet", cache / "feat_test.parquet"
    base_cols = [c for c in pl.read_parquet_schema(ftr) if c not in NON_FEATURES]
    keys = ["building_id", "meter", "site_id", "timestamp", "is_zero", "run_id"]
    k_tr = pl.read_parquet(ftr, columns=keys + ["anomaly"])
    k_te = pl.read_parquet(fte, columns=keys + ["row_id"])
    y = k_tr["anomaly"].to_numpy().astype(np.int8)
    rk_expr = pl.struct(["building_id", "meter", "run_id"]).rank("dense").cast(pl.Int64) - 1
    run_tr = k_tr.select(rk_expr).to_series().to_numpy()
    run_te = k_te.select(rk_expr).to_series().to_numpy()
    R_tr, R_te = int(run_tr.max()) + 1, int(run_te.max()) + 1
    len_tr, len_te = np.bincount(run_tr, minlength=R_tr), np.bincount(run_te, minlength=R_te)
    sel_tr, sel_te = np.where(len_tr >= min_run)[0], np.where(len_te >= min_run)[0]

    Xb_tr = np.empty((len(sel_tr), len(base_cols)), np.float32)
    run_means(ftr, base_cols, run_tr, R_tr, sel_tr, Xb_tr)
    Xb_te = np.empty((len(sel_te), len(base_cols)), np.float32)
    run_means(fte, base_cols, run_te, R_te, sel_te, Xb_te)
    log(f"run matrices train {Xb_tr.shape} test {Xb_te.shape}")

    te_enc = TargetEncoder(k_tr.drop("anomaly"), k_te.drop("row_id"))
    te_names = [n for n in te_enc.names() if not n.startswith("r")]
    fold_of = make_folds(k_tr.select(["building_id", "site_id"]).unique(), n_folds, seed)
    fold_row = np.array([fold_of[int(b)] for b in k_tr["building_id"].to_numpy()], dtype=np.int8)
    te_folds = np.full((n_folds, len(sel_tr), len(te_names)), np.nan, np.float32)
    for k in range(n_folds):
        trm, va = fold_row != k, fold_row == k
        loo, full = te_enc.transform(y, trm, rows_loo=np.where(trm)[0], rows_full=np.where(va)[0])
        te_to_runs(loo, te_names, np.where(trm)[0], run_tr, R_tr, sel_tr, te_folds[k])
        te_to_runs(full, te_names, np.where(va)[0], run_tr, R_tr, sel_tr, te_folds[k])
    allr = np.ones(len(y), bool)
    loo, _ = te_enc.transform(y, allr, rows_loo=np.arange(len(y)), rows_full=None)
    te_final = np.full((len(sel_tr), len(te_names)), np.nan, np.float32)
    te_to_runs(loo, te_names, np.arange(len(y)), run_tr, R_tr, sel_tr, te_final)
    _, full = te_enc.transform(y, allr, rows_loo=None, rows_full=np.arange(k_te.height), te_rows=True)
    te_test = np.full((len(sel_te), len(te_names)), np.nan, np.float32)
    te_to_runs(full, te_names, np.arange(k_te.height), run_te, R_te, sel_te, te_test)
    fold_run = np.zeros(R_tr, np.int8)
    fold_run[run_tr] = fold_row
    d = dict(Xb_tr=Xb_tr, Xb_te=Xb_te, te_folds=te_folds, te_final=te_final, te_test=te_test,
             sel_tr=sel_tr, sel_te=sel_te, len_tr=len_tr, len_te=len_te, run_tr=run_tr, run_te=run_te,
             ysoft=(np.bincount(run_tr, weights=y, minlength=R_tr) / len_tr)[sel_tr],
             fold_sel=fold_run[sel_tr], fold_row=fold_row, y=y, row_id=k_te["row_id"].to_numpy(),
             feat_names=np.array(base_cols + te_names))
    np.savez(path, **d)
    manifest.write_text(json.dumps(signature, indent=2))
    log(f"saved {path.name}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--row-oof", type=str, required=True, help="<dir>,<tag> of a row-level run")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42, help="fold seed (must match the row-level run)")
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=1, help="average this many model seeds")
    ap.add_argument("--model", choices=["lgb", "xgb", "cat"], default="lgb")
    ap.add_argument("--min-run", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.5, help="weight = run_len ** alpha")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min-leaf", type=int, default=30)
    ap.add_argument("--ff", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=5.0)
    ap.add_argument("--rounds", type=int, default=5000)
    ap.add_argument("--patience", type=int, default=300)
    ap.add_argument("--mix", type=float, default=1.0, help="weight of run model inside runs")
    ap.add_argument("--hard", action="store_true", help="binary majority labels instead of soft")
    ap.add_argument("--drop", type=str, default="")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--tag", type=str, default="run")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    d = prepare(args.cache, args.min_run, args.folds, args.seed)
    feat_names = list(d["feat_names"])
    nb = d["Xb_tr"].shape[1]
    drop = set(filter(None, args.drop.split(",")))
    keep_cols = np.array([i for i, c in enumerate(feat_names) if c not in drop])
    names = [feat_names[i] for i in keep_cols]
    cat_idx = [names.index(c) for c in CATEGORICAL if c in names]
    y, run_tr, len_tr, sel = d["y"], d["run_tr"], d["len_tr"], d["sel_tr"]
    ysoft = d["ysoft"]
    ylab = (ysoft >= 0.5).astype(np.float64) if args.hard else ysoft
    L = len_tr[sel].astype(np.float64)
    w_fit = L ** args.alpha
    fold_sel, fold_row = d["fold_sel"], d["fold_row"]

    params = dict(objective="cross_entropy", learning_rate=args.lr, num_leaves=args.leaves,
                  min_data_in_leaf=args.min_leaf, min_sum_hessian_in_leaf=1e-3, feature_fraction=args.ff,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=args.l2, max_bin=255, num_threads=16,
                  verbose=-1, seed=args.model_seed, cat_smooth=10, max_cat_to_onehot=32)
    oof_sel = np.full(len(sel), np.nan)
    iters = []
    for k in range(args.folds):
        X = np.concatenate([d["Xb_tr"], d["te_folds"][k]], axis=1)[:, keep_cols]
        tr, va = np.where(fold_sel != k)[0], np.where(fold_sel == k)[0]
        pk = np.zeros(len(va))
        for s in range(args.n_seeds):
            # validation weight = run length: early stopping on the row-weighted loss (what F1 counts)
            (pv,), n_it, bst = fit_predict(args.model, params, X[tr], ylab[tr], w_fit[tr], X[va], ylab[va], L[va],
                                           [X[va]], args.rounds, args.patience, names, cat_idx,
                                           args.model_seed + s)
            pk += pv / args.n_seeds
            iters.append(n_it)
            if k == 0 and s == 0 and args.model == "lgb":
                imp = sorted(zip(names, bst.feature_importance("gain")), key=lambda t: -t[1])
                (args.out / f"{args.tag}_importance.json").write_text(
                    json.dumps([(a, float(b)) for a, b in imp], indent=0))
            del bst
        oof_sel[va] = pk
        del X
        gc.collect()

    R_tr = len(len_tr)
    p_run = np.full(R_tr, np.nan)
    p_run[sel] = oof_sel
    rdir, rtag = args.row_oof.split(",")
    rdir = Path(rdir)
    row_s = run_smooth(np.load(rdir / f"{rtag}_oof.npy").astype(np.float64), run_tr)
    in_run = len_tr[run_tr] >= args.min_run
    oof = np.where(in_run, args.mix * p_run[run_tr] + (1 - args.mix) * row_s, row_s)
    f1, th = best_f1(y, oof)
    log(f"[{args.tag}] alpha {args.alpha} leaves {args.leaves} minleaf {args.min_leaf} lr {args.lr} "
        f"iters {iters}")
    log(f"[{args.tag}] in-run rows F1 run-model {best_f1(y[in_run], p_run[run_tr][in_run])[0]:.5f} | "
        f"COMBINED OOF F1 {f1:.5f}@{th:.3f} | folds " +
        " ".join(f"{f1_score(y[fold_row == k], oof[fold_row == k] >= th):.4f}" for k in range(args.folds)))
    np.save(args.out / f"{args.tag}_oof_run.npy", p_run)
    np.save(args.out / f"{args.tag}_oof.npy", oof)
    np.save(args.out / "y.npy", y)
    np.save(args.out / "fold.npy", fold_row)
    np.save(args.out / "run_tr.npy", run_tr)
    summary = dict(tag=args.tag, f1_smooth=f1, th_smooth=th, iters=iters, params=params, alpha=args.alpha,
                   min_run=args.min_run, mix=args.mix, row_oof=args.row_oof, hard=args.hard, drop=args.drop)
    (args.out / f"{args.tag}_cv.json").write_text(json.dumps(summary, indent=1))
    if args.no_test:
        return

    # ---- final model on all training runs, predict test runs
    X = np.concatenate([d["Xb_tr"], d["te_final"]], axis=1)[:, keep_cols]
    n_round = int(np.mean(iters) * 1.1)
    Xt = np.concatenate([d["Xb_te"], d["te_test"]], axis=1)[:, keep_cols]
    run_te, len_te, sel_te = d["run_te"], d["len_te"], d["sel_te"]
    p_run_te = np.full(len(len_te), np.nan)
    p_run_te[sel_te] = 0.0
    for s in range(args.n_seeds):
        (pt_s,), _, bst = fit_predict(args.model, params, X, ylab, w_fit, None, None, None, [Xt], args.rounds,
                                      args.patience, names, cat_idx, args.model_seed + s, n_round=n_round)
        bst.save_model(str(args.out / f"{args.tag}_final_s{s}.{'txt' if args.model == 'lgb' else 'model'}"))
        p_run_te[sel_te] += pt_s / args.n_seeds
    row_te_s = run_smooth(np.load(rdir / f"{rtag}_test.npy").astype(np.float64), run_te)
    in_run_te = len_te[run_te] >= args.min_run
    pt = np.where(in_run_te, args.mix * p_run_te[run_te] + (1 - args.mix) * row_te_s, row_te_s)
    np.save(args.out / f"{args.tag}_test.npy", pt)
    np.save(args.out / "run_te.npy", run_te)
    np.save(args.out / "row_id.npy", d["row_id"])
    log(f"[{args.tag}] final run model {n_round} rounds; test positive rate at th: {(pt >= th).mean():.4f}")


if __name__ == "__main__":
    main()
