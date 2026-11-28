"""Learner-family diversity on the frozen "regularized" run-level feature set.

Question: after seed bagging, bagging by building, label cleaning and greedy selection all failed
(docs/research_20261117_robust.md), is the remaining error just LightGBM's inductive bias?
Winning Kaggle solutions routinely blend GBDTs with structurally different learners
(Extremely Randomised Trees, Geurts et al. 2006; LightGBM extra_trees). Averaging, wide
randomised splits and big leaves are less prone to memorising a building's labelling convention.

  lgb_xt  - LightGBM, same params as "regularized" + extra_trees (random split thresholds)
  et      - sklearn ExtraTreesRegressor on the soft run label, sample weight len^0.5
  et_leaf - same, min_samples_leaf larger (smoother)

Same features / folds / weights as explore_robust.py (fold seed 42). Reads only competition-derived
caches; nothing is uploaded.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from explore_robust import Data, fit, params_for
from research_runs import weighted_best
from train_runs import log

CONFIGS = dict(lgb_xt=dict(kind="lgb", extra=True),
               et=dict(kind="et", leaf=20, mf=.3),
               et_leaf=dict(kind="et", leaf=60, mf=.3),
               et_wide=dict(kind="et", leaf=20, mf=.6))


def fit_et(cfg, X, y, w, seed, threads):
    # ExtraTrees is NaN-aware in sklearn >= 1.6; categoricals are small ints already.
    m = ExtraTreesRegressor(n_estimators=cfg.get("n", 250), min_samples_leaf=cfg["leaf"], max_features=cfg["mf"],
                            n_jobs=threads, random_state=seed, max_samples=.7, bootstrap=True)
    m.fit(X, y, sample_weight=w)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/diverse42"))
    ap.add_argument("--fold-seed", type=int, default=42)
    ap.add_argument("--seeds", nargs="+", type=int, default=[17])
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
            oof, test, iters = np.zeros(len(D.y)), np.zeros(len(Xt)), []
            for k in range(6):
                final = k == 5
                X = D.X(D.d["te_final"] if final else D.d["te_folds"][k])
                train_mask = np.ones(len(D.y), bool) if final else D.fold != k
                idx = np.where(train_mask)[0]
                if cfg["kind"] == "lgb":
                    p = params_for(seed, args.threads)
                    p["extra_trees"] = True
                    if final:
                        bst = fit(D, X, idx, D.w, p, rounds=max(1, int(np.median(iters) * 1.1)))
                        test = bst.predict(Xt)
                    else:
                        bst = fit(D, X, idx, D.w, p, np.where(~train_mask)[0])
                        oof[~train_mask] = bst.predict(X[~train_mask], num_iteration=bst.best_iteration)
                        iters.append(bst.best_iteration)
                else:
                    m = fit_et(cfg, X[idx], D.y[idx], D.w[idx], seed, args.threads)
                    if final:
                        test = m.predict(Xt)
                    else:
                        oof[~train_mask] = m.predict(X[~train_mask])
                    del m
                log(f"{tag} fold {k} done")
                del X
                gc.collect()
            f1, th = weighted_best(D.y, D.L, oof)
            np.save(args.out / f"{tag}_oof_run.npy", oof.astype(np.float32))
            np.save(args.out / f"{tag}_test_run.npy", test.astype(np.float32))
            path.write_text(json.dumps(dict(signature=sig, f1_repeated=f1, threshold=th, iters=iters), indent=2))
            log(f"DONE {tag}: F1={f1:.6f}")


if __name__ == "__main__":
    main()
