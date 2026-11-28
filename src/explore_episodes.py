"""Frozen-context ablations: interrupted episodes, training weights, regularization.

Reads only competition-derived caches. Existing folds and fold-local target
encodings are reused. Does not modify or overwrite previous context experiments.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from context_features import NAMES as CONTEXT_NAMES
from episode_features import NAMES, EP_NAMES, build_episodes
from regime_features import NAMES as REGIME_NAMES
from rule_features import NAMES as RULE_NAMES
from research_runs import weighted_best
from train import CATEGORICAL
from train_runs import log

CONFIGS = dict(episode=dict(extra="episode"), nearflat=dict(extra="nearflat"),
               all=dict(extra="all"), regularized=dict(leaf=80, l2=30, smooth=10),
               length075=dict(alpha=.75), residual_stop=dict(residual_stop=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/episodes42"))
    ap.add_argument("--fold-seed", type=int, default=42)
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=1800)
    ap.add_argument("--patience", type=int, default=150)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepared = args.cache / f"runs_min2_f5_s{args.fold_seed}.npz"
    d = dict(np.load(prepared, allow_pickle=True))
    previous = Path(f"outputs/context{args.fold_seed}")
    feat = dict(np.load(previous / "features.npz"))
    sources = [Path(__file__), Path(__file__).with_name("episode_features.py")]
    signature = dict(code=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest(),
                     inputs={str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in
                             [prepared, previous / "features.npz", *[args.cache / f"feat_{p}.parquet" for p in ("train", "test")]]})
    ep_path, ep_manifest = args.out / "features.npz", args.out / "features.json"
    if ep_manifest.exists() and ep_path.exists() and json.loads(ep_manifest.read_text()) == signature:
        ep = dict(np.load(ep_path))
    else:
        ep = {}
        for part, suffix in (("train", "tr"), ("test", "te")):
            ep[suffix] = build_episodes(args.cache, part, d[f"sel_{suffix}"])
            log(f"{part} episode features ready")
        np.savez(ep_path, **ep)
        ep_manifest.write_text(json.dumps(signature, indent=2))
    base_names = list(d["feat_names"]) + list(RULE_NAMES) + CONTEXT_NAMES + list(REGIME_NAMES)
    y, L, fold = d["ysoft"], d["len_tr"][d["sel_tr"]].astype(float), d["fold_sel"]
    for config in args.configs:
        cfg = CONFIGS[config]
        extra = cfg.get("extra")
        idx = list(range(len(EP_NAMES))) if extra == "episode" else list(range(len(EP_NAMES), len(NAMES))) if extra == "nearflat" else list(range(len(NAMES))) if extra == "all" else []
        names = base_names + [NAMES[i] for i in idx]
        weight = L ** cfg.get("alpha", .5)
        weight *= np.sqrt(L).mean() / weight.mean()
        for seed in args.seeds:
            tag = f"{config}_ms{seed}"
            path = args.out / f"{tag}_cv.json"
            run_signature = dict(**signature, config=cfg, fold_seed=args.fold_seed, seed=seed,
                                 threads=args.threads, rounds=args.rounds, patience=args.patience)
            if path.exists() and json.loads(path.read_text()).get("signature") == run_signature:
                log(f"skip {tag}")
                continue
            params = dict(objective="cross_entropy", metric="cross_entropy", learning_rate=.04,
                          num_leaves=31, min_data_in_leaf=cfg.get("leaf", 30), feature_fraction=.65,
                          bagging_fraction=.8, bagging_freq=1, lambda_l2=cfg.get("l2", 5),
                          path_smooth=cfg.get("smooth", 0), num_threads=args.threads,
                          verbosity=-1, seed=seed, max_cat_to_onehot=32)
            iters, gains, oof = [], [], np.zeros(len(y))
            for k in range(6):
                final = k == 5
                fit = np.ones(len(y), bool) if final else fold != k
                valid = ~fit
                if cfg.get("residual_stop"):
                    valid = valid & (feat["rule_tr"][:, 0] == 0)
                X = np.c_[d["Xb_tr"], d["te_final"] if final else d["te_folds"][k],
                          feat["rule_tr"], feat["context_tr"], feat["regime_tr"], ep["tr"][:, idx]]
                xp = np.c_[d["Xb_te"], d["te_test"], feat["rule_te"], feat["context_te"],
                           feat["regime_te"], ep["te"][:, idx]] if final else X[~fit]
                assert X.shape[1] == len(names) and not np.isinf(X).any()
                dt = lgb.Dataset(X[fit], label=y[fit], weight=weight[fit], feature_name=names,
                                 categorical_feature=[names.index(n) for n in CATEGORICAL])
                dv = None if final else lgb.Dataset(X[valid], label=y[valid], weight=L[valid], reference=dt)
                rounds = max(1, int(np.median(iters) * 1.1)) if final else args.rounds
                bst = lgb.train(params, dt, num_boost_round=rounds, valid_sets=[] if final else [dv],
                                callbacks=[] if final else [lgb.early_stopping(args.patience, verbose=False)])
                pv = bst.predict(xp)
                if final:
                    np.save(args.out / f"{tag}_test_run.npy", pv.astype(np.float32))
                    bst.save_model(str(args.out / f"{tag}_final.txt"))
                else:
                    oof[~fit] = pv
                    iters.append(bst.best_iteration)
                    gains.append(bst.feature_importance("gain"))
                    log(f"{tag} split {args.fold_seed} fold {k}: iterations={bst.best_iteration}")
                del X, xp, dt, dv, bst
                gc.collect()
            f1, threshold = weighted_best(y, L, oof)
            np.save(args.out / f"{tag}_oof_run.npy", oof.astype(np.float32))
            report = dict(signature=run_signature, config=cfg, fold_seed=args.fold_seed, model_seed=seed,
                          f1_repeated=f1, threshold=threshold, iters=iters, features=names,
                          params=params, feature_gain=dict(zip(names, np.mean(gains, axis=0).tolist())))
            path.write_text(json.dumps(report, indent=2))
            log(f"DONE {tag}: F1={f1:.6f}")


if __name__ == "__main__":
    main()
