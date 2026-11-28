"""Grouped-CV training + test inference for meter anomaly detection.

Usage:
  python src/train.py --cache <cache_dir> --out <out_dir> [--folds 5] [--seed 42]

* Folds are grouped by building (test buildings are unseen) and balanced per
  site (every fold gets buildings from every site).
* Target-encoding (TE) features = anomaly rate of *other* training buildings
  at the same (site, meter, timestamp) etc.  They are rebuilt inside every
  fold from the training-fold labels only; training rows use
  leave-own-building-out values so their distribution matches unseen buildings.
* Easy negatives (non-zero, not part of a repeated-value run, not a
  site-synchronous event) are subsampled for training and re-weighted.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

KEY = ["building_id", "meter"]
NON_FEATURES = {"building_id", "timestamp", "anomaly", "row_id", "run_id", "lseg_id", "meter_reading"}
CATEGORICAL = ["site_id", "meter", "use_id"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- data
def load_matrix(path: Path, cols: list[str], out: np.ndarray) -> None:
    """Fill out[:, :len(cols)] column by column (no full-size temporary)."""
    for j, c in enumerate(cols):
        s = pl.read_parquet(path, columns=[c])[c]
        out[:, j] = s.cast(pl.Float32).fill_nan(None).to_numpy(allow_copy=True)


def group_ids(tr_keys: pl.DataFrame, te_keys: pl.DataFrame, by: list[str]):
    """Dense ids of the `by` combination, shared between train and test rows."""
    allk = pl.concat([tr_keys.select(by), te_keys.select(by)])
    ids = allk.select(pl.struct(by).rank("dense").cast(pl.Int32) - 1).to_series().to_numpy()
    return ids[: tr_keys.height], ids[tr_keys.height:], int(ids.max()) + 1


class TargetEncoder:
    """TE features: mean label of *other* buildings in a group.

    For each grouping we know, per row, the group id `g` and the id of the
    (building, group) cell `gb` so we can remove a building's own rows.
    """

    def __init__(self, tr_keys, te_keys):
        k_tr = tr_keys.with_columns(date=pl.col("timestamp").dt.date(), month=pl.col("timestamp").dt.month())
        k_te = te_keys.with_columns(date=pl.col("timestamp").dt.date(), month=pl.col("timestamp").dt.month())
        self.specs = {
            "te_smt": ["site_id", "meter", "timestamp"],
            "te_smtz": ["site_id", "meter", "timestamp", "is_zero"],
            "te_st": ["site_id", "timestamp"],
            "te_smd": ["site_id", "meter", "date"],
            "te_smdz": ["site_id", "meter", "date", "is_zero"],
            "te_sd": ["site_id", "date"],
            "te_smmz": ["site_id", "meter", "month", "is_zero"],
        }
        self.g = {}
        for name, by in self.specs.items():
            g_tr, g_te, G = group_ids(k_tr, k_te, by)
            gb_tr, gb_te, GB = group_ids(k_tr, k_te, ["building_id"] + by)
            self.g[name] = (g_tr, g_te, G, gb_tr, gb_te, GB)

    RUN_MEAN = ("te_smt", "te_smtz", "te_smdz", "te_st")

    def names(self):
        out = []
        for n in self.specs:
            out += [n, n + "_n"]
        return out + ["r" + n for n in self.RUN_MEAN]

    @classmethod
    def add_run_means(cls, res: dict, run_key: np.ndarray):
        """Mean of selected TE features over each run of identical values
        (`run_key` = run id of each row in `res`, all rows of a run present)."""
        if not res:
            return res
        for n in cls.RUN_MEAN:
            v = res[n].astype(np.float64)
            ok = ~np.isnan(v)
            s = np.bincount(run_key, weights=np.where(ok, v, 0.0))
            c = np.bincount(run_key, weights=ok.astype(np.float64))
            with np.errstate(invalid="ignore", divide="ignore"):
                res["r" + n] = np.where(c[run_key] > 0, s[run_key] / c[run_key], np.nan).astype(np.float32)
        return res

    def transform(self, y, fit_mask, rows_loo, rows_full, te_rows=False):
        """Return dict name -> values for rows_loo (leave-own-building-out)
        and rows_full (all fit rows), both computed from rows in fit_mask."""
        res_loo, res_full = {}, {}
        yf = y[fit_mask].astype(np.float64)
        for name, (g_tr, g_te, G, gb_tr, gb_te, GB) in self.g.items():
            s = np.bincount(g_tr[fit_mask], weights=yf, minlength=G)
            c = np.bincount(g_tr[fit_mask], minlength=G).astype(np.float64)
            sb = np.bincount(gb_tr[fit_mask], weights=yf, minlength=GB)
            cb = np.bincount(gb_tr[fit_mask], minlength=GB).astype(np.float64)
            if rows_loo is not None:
                g, gb = g_tr[rows_loo], gb_tr[rows_loo]
                num, den = s[g] - sb[gb], c[g] - cb[gb]
                with np.errstate(invalid="ignore", divide="ignore"):
                    res_loo[name] = np.where(den > 0, num / den, np.nan).astype(np.float32)
                res_loo[name + "_n"] = den.astype(np.float32)
            if rows_full is not None:
                g = (g_te if te_rows else g_tr)[rows_full]
                with np.errstate(invalid="ignore", divide="ignore"):
                    res_full[name] = np.where(c[g] > 0, s[g] / c[g], np.nan).astype(np.float32)
                res_full[name + "_n"] = c[g].astype(np.float32)
        return res_loo, res_full


def make_folds(bld_site: pl.DataFrame, n_folds: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    fold_of = {}
    offset = 0
    for s in sorted(bld_site["site_id"].unique().to_list()):
        b = np.array(sorted(bld_site.filter(pl.col("site_id") == s)["building_id"].to_list()))
        rng.shuffle(b)
        for i, bid in enumerate(b):
            fold_of[int(bid)] = (i + offset) % n_folds
        offset += len(b)
    return fold_of


# --------------------------------------------------------------------------- models
def train_model(model, params, X_tr, y_tr, w_tr, X_va=None, y_va=None, w_va=None, rounds=1000, patience=200,
                feat_names=None, cat_idx=None):
    """Train LightGBM (CPU) or XGBoost (CUDA). With a validation set, early
    stopping is used; returns (booster, number_of_iterations_to_use)."""
    if model == "lgb":
        dtr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, feature_name=feat_names,
                          categorical_feature=cat_idx, free_raw_data=True)
        if X_va is None:
            return lgb.train(params, dtr, num_boost_round=rounds), rounds
        dva = lgb.Dataset(X_va, label=y_va, weight=w_va, reference=dtr, free_raw_data=True)
        bst = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(0)])
        return bst, bst.best_iteration
    import xgboost as xgb
    dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=w_tr, max_bin=256)
    if X_va is None:
        return xgb.train(params, dtr, num_boost_round=rounds), rounds
    dva = xgb.QuantileDMatrix(X_va, label=y_va, weight=w_va, ref=dtr)
    bst = xgb.train(params, dtr, num_boost_round=rounds, evals=[(dva, "va")],
                    early_stopping_rounds=patience, verbose_eval=False)
    return bst, bst.best_iteration + 1


def predict(model, bst, X, n_iter, rows=None, chunk=400_000):
    """Predict X[rows] (all rows if None) in chunks to bound memory."""
    n = len(X) if rows is None else len(rows)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk):
        xb = X[s:s + chunk] if rows is None else X[rows[s:s + chunk]]
        if model == "lgb":
            out[s:s + chunk] = bst.predict(xb, num_iteration=n_iter)
        else:
            out[s:s + chunk] = bst.inplace_predict(xb, iteration_range=(0, n_iter))
    return out


def model_params(args):
    if args.model == "lgb":
        return dict(
            objective="binary", learning_rate=args.lr, num_leaves=args.leaves,
            min_data_in_leaf=args.min_leaf, feature_fraction=args.ff, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=args.l2, max_bin=255, num_threads=16, verbose=-1, seed=args.seed,
            cat_smooth=10, max_cat_to_onehot=32, metric=args.metric,
        )
    return dict(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cuda",
        learning_rate=args.lr, max_depth=args.depth, min_child_weight=args.mcw, subsample=0.8,
        colsample_bytree=args.ff, reg_lambda=args.l2, max_bin=256, seed=args.seed,
    )


# --------------------------------------------------------------------------- post-processing
def run_smooth(p: np.ndarray, run_key: np.ndarray, min_len: int = 2) -> np.ndarray:
    """Average predictions over each run of identical values (labels are
    almost exactly constant within such runs)."""
    s = np.bincount(run_key, weights=p)
    c = np.bincount(run_key)
    m = s / np.maximum(c, 1)
    out = m[run_key]
    return np.where(c[run_key] >= min_len, out, p)


def best_f1(y, p):
    """Return an attainable F1 and threshold (equal scores move together)."""
    y, p = np.asarray(y), np.asarray(p)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("y and p must be nonempty, equally sized 1-D arrays")
    if not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite predictions and binary labels")
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    f1 = 2 * tp / (k + ys.sum())
    ends = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    i = ends[np.argmax(f1[ends])]
    return float(f1[i]), float(ps[i])


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=127)
    ap.add_argument("--rounds", type=int, default=4000)
    ap.add_argument("--model", choices=["lgb", "xgb"], default="lgb")
    ap.add_argument("--depth", type=int, default=8, help="xgb max_depth")
    ap.add_argument("--mcw", type=float, default=20.0, help="xgb min_child_weight")
    ap.add_argument("--min-leaf", type=int, default=200)
    ap.add_argument("--ff", type=float, default=0.6, help="feature_fraction")
    ap.add_argument("--l2", type=float, default=10.0)
    ap.add_argument("--metric", type=str, default="binary_logloss")
    ap.add_argument("--patience", type=int, default=200)
    ap.add_argument("--neg-keep", type=float, default=0.3, help="fraction of easy negatives kept")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--drop", type=str, default="", help="comma-separated features to drop")
    ap.add_argument("--tag", type=str, default="lgb")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ftr, fte = args.cache / "feat_train.parquet", args.cache / "feat_test.parquet"
    schema = pl.read_parquet_schema(ftr)
    drop = set(filter(None, args.drop.split(",")))
    base_cols = [c for c in schema if c not in NON_FEATURES and c not in drop]
    keys = ["building_id", "meter", "site_id", "timestamp", "is_zero", "run_id"]
    k_tr = pl.read_parquet(ftr, columns=keys + ["anomaly"])
    k_te = pl.read_parquet(fte, columns=keys + ["row_id"])
    y = k_tr["anomaly"].to_numpy().astype(np.int8)
    log(f"train rows {len(y)}, pos rate {y.mean():.4f}, base features {len(base_cols)}")

    te_enc = TargetEncoder(k_tr.drop("anomaly"), k_te.drop("row_id"))
    te_names = [n for n in te_enc.names() if n not in drop]
    feat_names = base_cols + te_names
    nb = len(base_cols)

    X = np.empty((k_tr.height, len(feat_names)), dtype=np.float32)
    load_matrix(ftr, base_cols, X)
    gc.collect()
    log(f"loaded train matrix {X.shape} ({X.nbytes / 1e9:.2f} GB)")

    # run key (unique per series-run) for smoothing
    run_tr = k_tr.select(pl.struct(["building_id", "meter", "run_id"]).rank("dense") - 1).to_series().to_numpy()

    # easy negatives: non-zero, singleton runs, nothing unusual at site level
    ci = {c: j for j, c in enumerate(feat_names)}
    easy = (X[:, ci["is_zero"]] == 0) & (X[:, ci["run_len"]] == 1)
    log(f"easy rows {easy.mean():.3f}, pos rate among easy {y[easy].mean():.5f}")
    rng = np.random.default_rng(args.seed)
    keep = (~easy) | (y == 1) | (rng.random(len(y)) < args.neg_keep)
    w_all = np.where(easy & (y == 0), 1.0 / args.neg_keep, 1.0).astype(np.float32)

    bids = k_tr["building_id"].to_numpy()
    bld_site = k_tr.select(["building_id", "site_id"]).unique()
    fold_of = make_folds(bld_site, args.folds, args.seed)
    fold = np.array([fold_of[int(b)] for b in bids], dtype=np.int8)

    params = model_params(args)
    cat_idx = [ci[c] for c in CATEGORICAL if c in ci]

    oof = np.zeros(len(y), dtype=np.float32)
    best_iters = []
    for k in range(args.folds):
        va = fold == k
        trm = ~va
        loo, full = te_enc.transform(y, trm, rows_loo=np.where(trm)[0], rows_full=np.where(va)[0])
        TargetEncoder.add_run_means(loo, run_tr[trm])
        TargetEncoder.add_run_means(full, run_tr[va])
        for n in te_names:
            X[trm, ci[n]] = loo[n]
            X[va, ci[n]] = full[n]
        del loo, full
        tr_idx = np.where(trm & keep)[0]
        va_idx = np.where(va)[0]
        es_idx = np.where(va & keep)[0]  # early-stopping set: same subsampling as training
        bst, n_it = train_model(args.model, params, X[tr_idx], y[tr_idx], w_all[tr_idx],
                                X[es_idx], y[es_idx], w_va=w_all[es_idx],
                                rounds=args.rounds, patience=args.patience, feat_names=feat_names, cat_idx=cat_idx)
        oof[va_idx] = predict(args.model, bst, X, n_it, rows=va_idx)
        best_iters.append(n_it)
        f1k, thk = best_f1(y[va_idx], oof[va_idx])
        log(f"fold {k}: n_tr {len(tr_idx)} n_va {len(va_idx)} iters {n_it} "
            f"AUC {roc_auc_score(y[va_idx], oof[va_idx]):.5f} bestF1 {f1k:.5f}@{thk:.3f}")
        if k == 0 and args.model == "lgb":
            imp = sorted(zip(feat_names, bst.feature_importance("gain")), key=lambda t: -t[1])
            (args.out / f"{args.tag}_importance.json").write_text(json.dumps([(a, float(b)) for a, b in imp], indent=0))
        del bst
        gc.collect()

    f1_raw, th_raw = best_f1(y, oof)
    oof_s = run_smooth(oof, run_tr)
    f1_s, th_s = best_f1(y, oof_s)
    log(f"OOF AUC {roc_auc_score(y, oof):.5f} AP {average_precision_score(y, oof):.5f}")
    log(f"OOF best F1 raw {f1_raw:.5f}@{th_raw:.3f} | run-smoothed {f1_s:.5f}@{th_s:.3f}")
    for k in range(args.folds):
        m = fold == k
        log(f"   fold {k} F1@global-th (smoothed) {f1_score(y[m], oof_s[m] >= th_s):.5f}")
    np.save(args.out / f"{args.tag}_oof.npy", oof)
    np.save(args.out / "y.npy", y)
    np.save(args.out / "fold.npy", fold)
    np.save(args.out / "run_tr.npy", run_tr)
    summary = dict(tag=args.tag, f1_raw=f1_raw, th_raw=th_raw, f1_smooth=f1_s, th_smooth=th_s,
                   best_iters=best_iters, params=params, neg_keep=args.neg_keep, n_features=len(feat_names))
    (args.out / f"{args.tag}_cv.json").write_text(json.dumps(summary, indent=1))

    if args.no_test:
        return
    # ---------------- final model on all training buildings
    loo, _ = te_enc.transform(y, np.ones(len(y), bool), rows_loo=np.arange(len(y)), rows_full=None)
    TargetEncoder.add_run_means(loo, run_tr)
    for n in te_names:
        X[:, ci[n]] = loo[n]
    del loo
    n_round = int(np.mean(best_iters) * 1.1)
    tr_idx = np.where(keep)[0]
    bst, _ = train_model(args.model, params, X[tr_idx], y[tr_idx], w_all[tr_idx], rounds=n_round,
                         feat_names=feat_names, cat_idx=cat_idx)
    bst.save_model(str(args.out / f"{args.tag}_final.{'txt' if args.model == 'lgb' else 'json'}"))
    del X
    gc.collect()
    log(f"final model trained ({n_round} rounds)")

    Xt = np.empty((k_te.height, len(feat_names)), dtype=np.float32)
    load_matrix(fte, base_cols, Xt)
    _, full = te_enc.transform(y, np.ones(len(y), bool), rows_loo=None,
                               rows_full=np.arange(k_te.height), te_rows=True)
    run_te = k_te.select(pl.struct(["building_id", "meter", "run_id"]).rank("dense") - 1).to_series().to_numpy()
    TargetEncoder.add_run_means(full, run_te)
    for n in te_names:
        Xt[:, ci[n]] = full[n]
    pt = predict(args.model, bst, Xt, n_round)
    np.save(args.out / f"{args.tag}_test.npy", pt)
    np.save(args.out / "run_te.npy", run_te)
    np.save(args.out / "row_id.npy", k_te["row_id"].to_numpy())
    pt_s = run_smooth(pt, run_te)
    sub = pl.DataFrame({"row_id": k_te["row_id"], "anomaly": (pt_s >= th_s).astype(np.int8)}).sort("row_id")
    sub.write_csv(args.out / f"submission_{args.tag}.csv")
    log(f"test positive rate {sub['anomaly'].mean():.4f} (train rate {y.mean():.4f}); wrote submission")


if __name__ == "__main__":
    main()
