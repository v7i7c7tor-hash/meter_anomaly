"""Controlled building-exclusive ablations of context and regime features.

Uses the established rule-feature model as control. New feature families never
consume labels. Existing fold-local target encodings are reused without changes.
Artifacts are isolated from earlier experiments; no submission/network actions.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from context_features import NAMES as CONTEXT_NAMES, build_context
from research_runs import weighted_best
from rule_features import NAMES as RULE_NAMES, run_rule_features
from regime_features import NAMES as REGIME_NAMES, regime_features
from train import CATEGORICAL
from train_runs import log


def feature_matrices(cache, out, d):
    inputs = [cache / f"feat_{p}.parquet" for p in ("train", "test")]
    sources = [Path(__file__).with_name(s + ".py") for s in ("context_features", "regime_features", "rule_features")]
    signature = dict(inputs={str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in inputs},
                     code=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest())
    path, manifest = out / "features.npz", out / "features.json"
    if path.exists() and manifest.exists() and json.loads(manifest.read_text()) == signature:
        return dict(np.load(path))
    features = {}
    rule = run_rule_features(cache)
    for part, suffix in (("train", "tr"), ("test", "te")):
        features[f"rule_{suffix}"] = rule[part][d[f"sel_{suffix}"]]
    del rule
    gc.collect()
    for part, suffix in (("train", "tr"), ("test", "te")):
        sel, rk = d[f"sel_{suffix}"], d[f"run_{suffix}"]
        features[f"context_{suffix}"] = build_context(cache, part, sel)
        log(f"{part} context ready")
        f = pl.read_parquet(cache / f"feat_{part}.parquet",
                            columns=["building_id", "meter", "timestamp", "meter_reading"])
        rg = regime_features(f).to_numpy()
        agg = np.empty((len(sel), len(REGIME_NAMES)), np.float32)
        for j in range(len(REGIME_NAMES)):
            ok = np.isfinite(rg[:, j])
            count = np.bincount(rk, weights=ok)[sel]
            total = np.bincount(rk, weights=np.where(ok, rg[:, j], 0))[sel]
            agg[:, j] = np.divide(total, count, out=np.full(len(sel), np.nan), where=count > 0)
        features[f"regime_{suffix}"] = agg
        log(f"{part} regime ready")
    np.savez(path, **features)
    manifest.write_text(json.dumps(signature, indent=2))
    return features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/context42"))
    ap.add_argument("--configs", nargs="+", default=["control", "context", "regime", "both"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--rounds", type=int, default=1800)
    ap.add_argument("--patience", type=int, default=150)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fold-seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    prepared = args.cache / f"runs_min2_f5_s{args.fold_seed}.npz"
    d = dict(np.load(prepared, allow_pickle=True))
    feat = feature_matrices(args.cache, args.out, d)
    y, fold, L = d["ysoft"], d["fold_sel"], d["len_tr"][d["sel_tr"]].astype(float)
    bases = dict(control=[], context=["context"], regime=["regime"], both=["context", "regime"],
                 recurrence=["recurrence"])
    extra_names = dict(context=CONTEXT_NAMES, regime=REGIME_NAMES, recurrence=CONTEXT_NAMES[:8])
    for suffix in ("tr", "te"):
        feat[f"recurrence_{suffix}"] = feat[f"context_{suffix}"][:, :8]
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for config in args.configs:
        names = list(d["feat_names"]) + list(RULE_NAMES)
        groups = bases[config]
        for group in groups:
            names += extra_names[group]
        for seed in args.seeds:
            tag = f"{config}_ms{seed}"
            signature = dict(code=source_hash, features=json.loads((args.out / "features.json").read_text()),
                             config=config, seed=seed, rounds=args.rounds, patience=args.patience,
                             threads=args.threads, fold_seed=args.fold_seed,
                             prepared=[prepared.stat().st_size, prepared.stat().st_mtime_ns])
            report_path = args.out / f"{tag}_cv.json"
            if report_path.exists() and json.loads(report_path.read_text()).get("signature") == signature:
                log(f"skip {tag}")
                continue
            params = dict(objective="cross_entropy", metric="cross_entropy", learning_rate=.04,
                          num_leaves=31, min_data_in_leaf=30, feature_fraction=.65,
                          bagging_fraction=.8, bagging_freq=1, lambda_l2=5,
                          num_threads=args.threads, verbosity=-1, seed=seed, max_cat_to_onehot=32)
            oof, iters, gains = np.zeros(len(y)), [], []
            for k in range(6):
                final = k == 5
                fit = np.ones(len(y), bool) if final else fold != k
                X = np.c_[d["Xb_tr"], d["te_final"] if final else d["te_folds"][k],
                          feat["rule_tr"], *[feat[g + "_tr"] for g in groups]]
                xp = np.c_[d["Xb_te"], d["te_test"], feat["rule_te"],
                           *[feat[g + "_te"] for g in groups]] if final else X[~fit]
                assert X.shape[1] == len(names) and not np.isinf(X).any()
                dt = lgb.Dataset(X[fit], label=y[fit], weight=np.sqrt(L[fit]), feature_name=names,
                                 categorical_feature=[names.index(n) for n in CATEGORICAL])
                dv = None if final else lgb.Dataset(X[~fit], label=y[~fit], weight=L[~fit], reference=dt)
                rounds = max(1, int(np.median(iters) * 1.1)) if final else args.rounds
                bst = lgb.train(params, dt, num_boost_round=rounds, valid_sets=[] if final else [dv],
                                callbacks=[] if final else [lgb.early_stopping(args.patience, verbose=False)])
                p = bst.predict(xp)
                if final:
                    np.save(args.out / f"{tag}_test_run.npy", p.astype(np.float32))
                    bst.save_model(str(args.out / f"{tag}_final.txt"))
                else:
                    oof[~fit] = p
                    iters.append(bst.best_iteration)
                    gains.append(bst.feature_importance("gain"))
                    log(f"{tag} fold {k}: iterations={bst.best_iteration}")
                del X, xp, dt, dv, bst
                gc.collect()
            f1, th = weighted_best(y, L, oof)
            np.save(args.out / f"{tag}_oof_run.npy", oof.astype(np.float32))
            report = dict(signature=signature, fold_seed=args.fold_seed, config=config, model_seed=seed,
                          f1_repeated=f1, threshold=th, iters=iters, features=names,
                          feature_gain=dict(zip(names, np.mean(gains, axis=0).tolist())))
            report_path.write_text(json.dumps(report, indent=2))
            log(f"DONE {tag}: repeated F1={f1:.6f}")


if __name__ == "__main__":
    main()
