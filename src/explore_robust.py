"""Robust-training ablations on the frozen "regularized" run model.

Tests three Kaggle-style ideas against label conventions that differ by building:

* groupbag  - bagging over BUILDINGS (cluster bootstrap): every bag trains on a random
              80% of the training buildings; bags are averaged.
* seedbag   - the matched control: the same number of models on all buildings with
              different seeds (separates "more models" from "building resampling").
* prune / downweight - confident-learning style label cleaning: runs whose label
              disagrees strongly with an inner, building-grouped out-of-fold prediction
              are removed from (or down-weighted in) training. The inner OOF is computed
              inside every outer training split, so outer validation labels are never used
              to choose which runs are removed.

Features and LightGBM parameters equal the "regularized" config of explore_episodes.py.
Reads only competition-derived caches; never uploads anything.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from context_features import NAMES as CONTEXT_NAMES
from regime_features import NAMES as REGIME_NAMES
from rule_features import NAMES as RULE_NAMES
from research_runs import weighted_best
from train import CATEGORICAL
from train_runs import log

CONFIGS = dict(groupbag=dict(bags=4, frac=.8), seedbag=dict(bags=4, frac=1.),
               prune=dict(prune=.6, keep=0.), downweight=dict(prune=.6, keep=.25),
               prune5=dict(prune=.5, keep=0.))


def params_for(seed, threads):
    return dict(objective="cross_entropy", metric="cross_entropy", learning_rate=.04, num_leaves=31,
                min_data_in_leaf=80, feature_fraction=.65, bagging_fraction=.8, bagging_freq=1, lambda_l2=30,
                path_smooth=10, num_threads=threads, verbosity=-1, seed=seed, max_cat_to_onehot=32)


class Data:
    def __init__(self, cache, fold_seed):
        self.d = d = dict(np.load(cache / f"runs_min2_f5_s{fold_seed}.npz", allow_pickle=True))
        self.feat = dict(np.load(Path(f"outputs/context{fold_seed}") / "features.npz"))
        self.names = list(d["feat_names"]) + list(RULE_NAMES) + CONTEXT_NAMES + list(REGIME_NAMES)
        self.y, self.L, self.fold = d["ysoft"], d["len_tr"][d["sel_tr"]].astype(float), d["fold_sel"]
        self.w = np.sqrt(self.L)
        rows = pl.read_parquet(cache / "feat_train.parquet", columns=["building_id", "meter", "run_id"])
        runs = rows.unique().sort(["building_id", "meter", "run_id"])
        self.building = runs["building_id"].to_numpy()[d["sel_tr"]]
        self.ra = self.feat["rule_tr"][:, 0] > 0
        self.cat = [self.names.index(n) for n in CATEGORICAL]

    def X(self, te):
        f, d = self.feat, self.d
        return np.c_[d["Xb_tr"], te, f["rule_tr"], f["context_tr"], f["regime_tr"]]

    def X_test(self):
        f, d = self.feat, self.d
        return np.c_[d["Xb_te"], d["te_test"], f["rule_te"], f["context_te"], f["regime_te"]]


def fit(D, X, fit_idx, w, params, valid_idx=None, rounds=1800, patience=150):
    dt = lgb.Dataset(X[fit_idx], label=D.y[fit_idx], weight=w[fit_idx], feature_name=D.names,
                     categorical_feature=D.cat, free_raw_data=True)
    if valid_idx is None:
        return lgb.train(params, dt, num_boost_round=rounds)
    dv = lgb.Dataset(X[valid_idx], label=D.y[valid_idx], weight=D.L[valid_idx], reference=dt)
    return lgb.train(params, dt, num_boost_round=rounds, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(patience, verbose=False)])


def noisy_runs(D, X, train_mask, seed, threads, margin):
    """Inner building-grouped OOF on the outer training split -> mask of label-contradicting runs."""
    inner = np.full(len(D.y), np.nan)
    for j in np.unique(D.fold[train_mask]):
        fit_idx = np.where(train_mask & (D.fold != j))[0]
        val_idx = np.where(train_mask & (D.fold == j))[0]
        bst = fit(D, X, fit_idx, D.w, params_for(seed + 1000, threads), val_idx)
        inner[val_idx] = bst.predict(X[val_idx], num_iteration=bst.best_iteration)
    return train_mask & ~D.ra & (np.abs(D.y - inner) > margin), inner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/robust42"))
    ap.add_argument("--fold-seed", type=int, default=42)
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    D = Data(args.cache, args.fold_seed)
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    Xt = D.X_test()
    for config in args.configs:
        cfg = CONFIGS[config]
        for seed in args.seeds:
            tag = f"{config}_ms{seed}"
            path = args.out / f"{tag}_cv.json"
            sig = dict(code=code, config=cfg, seed=seed, fold_seed=args.fold_seed)
            if path.exists() and json.loads(path.read_text()).get("signature") == sig:
                log(f"skip {tag}")
                continue
            rng = np.random.default_rng(seed)
            oof, test, iters, removed = np.zeros(len(D.y)), np.zeros(len(Xt)), [], []
            for k in range(6):
                final = k == 5
                X = D.X(D.d["te_final"] if final else D.d["te_folds"][k])
                train_mask = np.ones(len(D.y), bool) if final else D.fold != k
                w = D.w.copy()
                if "prune" in cfg:
                    if final:
                        # full-data noise flags: the plain 5-fold OOF of the same model family
                        base = np.mean([np.load(f"outputs/episodes{args.fold_seed}/regularized_ms{s}_oof_run.npy")
                                        for s in (17, 1)], axis=0)
                        noisy = ~D.ra & (np.abs(D.y - base) > cfg["prune"])
                    else:
                        noisy, _ = noisy_runs(D, X, train_mask, seed, args.threads, cfg["prune"])
                    w[noisy] *= cfg["keep"]
                    removed.append(dict(fold=k, runs=int(noisy.sum()), rows=int(D.L[noisy].sum())))
                    log(f"{tag} fold {k}: {int(noisy.sum())} noisy runs ({int(D.L[noisy].sum())} rows)")
                bags = cfg.get("bags", 1)
                pv = np.zeros(len(Xt) if final else int((~train_mask).sum()))
                for b in range(bags):
                    p = params_for(seed + 100 * b, args.threads)
                    idx = np.where(train_mask & (w > 0))[0]
                    if cfg.get("frac", 1.) < 1:
                        blds = np.unique(D.building[idx])
                        keep = rng.choice(blds, int(round(len(blds) * cfg["frac"])), replace=False)
                        idx = idx[np.isin(D.building[idx], keep)]
                    if final:
                        bst = fit(D, X, idx, w, p, rounds=max(1, int(np.median(iters) * 1.1)))
                        pv += bst.predict(Xt) / bags
                    else:
                        bst = fit(D, X, idx, w, p, np.where(~train_mask)[0])
                        pv += bst.predict(X[~train_mask], num_iteration=bst.best_iteration) / bags
                        iters.append(bst.best_iteration)
                    del bst
                if final:
                    test = pv
                else:
                    oof[~train_mask] = pv
                    log(f"{tag} fold {k} done")
                del X
                gc.collect()
            f1, th = weighted_best(D.y, D.L, oof)
            np.save(args.out / f"{tag}_oof_run.npy", oof.astype(np.float32))
            np.save(args.out / f"{tag}_test_run.npy", test.astype(np.float32))
            path.write_text(json.dumps(dict(signature=sig, f1_repeated=f1, threshold=th, iters=iters,
                                            removed=removed), indent=2))
            log(f"DONE {tag}: F1={f1:.6f}")


if __name__ == "__main__":
    main()
