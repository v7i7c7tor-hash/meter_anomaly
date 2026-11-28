"""Self-training (pseudo-label) experiment on the run-level model.

Stage 1 is the `control` research model. Stage 2 refits after adding the
unlabeled runs with stage-1 predictions as targets:
  * CV fold k: the unlabeled pool is the validation fold's own runs (transductive,
    as at test time). Test runs are NOT used inside CV because their target
    encodings were built with all training labels, including fold k's.
  * Final model: the unlabeled pool is the test runs.
Validation labels never enter training. Outputs follow research_runs naming, so
evaluate_research.py can blend them.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from research_runs import weighted_best
from train import CATEGORICAL
from train_runs import prepare, log

VARIANTS = {
    "pseudo_soft": dict(lam=1.0, mode="soft"),
    "pseudo_half": dict(lam=0.5, mode="soft"),
    "pseudo_conf": dict(lam=1.0, mode="confident", lo=.1, hi=.9),
}


def fit(params, X, y, w, rounds, Xv=None, yv=None, wv=None, patience=150, names=None):
    cat = [names.index(c) for c in CATEGORICAL if c in names]
    dt = lgb.Dataset(X, label=y, weight=w, feature_name=names, categorical_feature=cat)
    if Xv is None:
        return lgb.train(params, dt, num_boost_round=rounds), rounds
    dv = lgb.Dataset(Xv, label=yv, weight=wv, reference=dt)
    bst = lgb.train(params, dt, num_boost_round=rounds, valid_sets=[dv],
                    callbacks=[lgb.early_stopping(patience, verbose=False)])
    return bst, bst.best_iteration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/research42"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=1800)
    args = ap.parse_args()
    d = prepare(args.cache, 2, 5, 42)
    L, y, fold = d["len_tr"][d["sel_tr"]].astype(float), d["ysoft"], d["fold_sel"]
    w = np.sqrt(L)
    Lt = d["len_te"][d["sel_te"]].astype(float)
    wt = np.sqrt(Lt)
    names = list(d["feat_names"])
    params = dict(objective="cross_entropy", metric="cross_entropy", learning_rate=.04, num_leaves=31,
                  min_data_in_leaf=30, feature_fraction=.65, bagging_fraction=.8, bagging_freq=1,
                  lambda_l2=5, num_threads=args.threads, verbosity=-1, seed=17, max_cat_to_onehot=32)
    Xt = np.concatenate([d["Xb_te"], d["te_test"]], axis=1)
    # Stage 1 per fold (shared by all variants).
    stage1, iters1 = {}, []
    for k in range(5):
        tr, va = fold != k, fold == k
        X = np.concatenate([d["Xb_tr"], d["te_folds"][k]], axis=1)
        bst, ni = fit(params, X[tr], y[tr], w[tr], args.rounds, X[va], y[va], L[va], names=names)
        stage1[k] = bst.predict(X[va], num_iteration=ni)
        iters1.append(ni)
        log(f"stage1 fold {k}: rounds={ni}")
        del X, bst
        gc.collect()
    Xf = np.concatenate([d["Xb_tr"], d["te_final"]], axis=1)
    bst, _ = fit(params, Xf, y, w, int(np.median(iters1) * 1.1), names=names)
    pt1 = bst.predict(Xt)
    del bst
    for tag in args.variants:
        cfg = VARIANTS[tag]
        oof, iters = np.zeros(len(L)), []

        def pool(p, ww):
            if cfg["mode"] == "soft":
                return np.ones(len(p), bool), p, ww * cfg["lam"]
            keep = (p <= cfg["lo"]) | (p >= cfg["hi"])
            return keep, (p >= .5).astype(float), ww * cfg["lam"]

        for k in range(5):
            tr, va = fold != k, fold == k
            X = np.concatenate([d["Xb_tr"], d["te_folds"][k]], axis=1)
            keep, py, pw = pool(stage1[k], w[va])
            Xa = np.concatenate([X[tr], X[va][keep]])
            ya = np.concatenate([y[tr], py[keep]])
            wa = np.concatenate([w[tr], pw[keep]])
            # Early stopping still uses true validation labels, exactly as stage 1 / research_runs.
            bst, ni = fit(params, Xa, ya, wa, args.rounds, X[va], y[va], L[va], names=names)
            oof[va] = bst.predict(X[va], num_iteration=ni)
            iters.append(ni)
            log(f"{tag} fold {k}: rounds={ni}, pseudo runs={keep.sum()}")
            del X, Xa, bst
            gc.collect()
        keep, py, pw = pool(pt1, wt)
        bst, _ = fit(params, np.concatenate([Xf, Xt[keep]]), np.concatenate([y, py[keep]]),
                     np.concatenate([w, pw[keep]]), int(np.median(iters) * 1.1), names=names)
        np.save(args.out / f"{tag}_test_run.npy", bst.predict(Xt).astype(np.float32))
        np.save(args.out / f"{tag}_oof_run.npy", oof.astype(np.float32))
        f1, th = weighted_best(y, L, oof)
        (args.out / f"{tag}_cv.json").write_text(json.dumps(dict(
            config=cfg, params=params, fold_seed=42, f1_repeated=f1, threshold=th, iters=iters,
            stage1_iters=iters1, note="Self-training; pseudo pool = validation runs (CV) / test runs (final)"), indent=2))
        log(f"DONE {tag}: repeated-run F1={f1:.5f} th={th:.4f}")
    np.save(args.out / "pseudo_stage1_oof.npy",np.concatenate([stage1[k] for k in range(5)])[
        np.argsort(np.concatenate([np.where(fold == k)[0] for k in range(5)]))].astype(np.float32))


if __name__ == "__main__":
    main()
