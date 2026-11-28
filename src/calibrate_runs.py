"""Row-weighted recalibration of a candidate's probabilities by run type (nested by building folds).

The run model is trained with weight L^0.5 and singletons come from a separate row model, so a
single global threshold treats differently-calibrated groups alike. A small monotone LightGBM maps
(p, log run length, is_zero, meter) -> P(anomaly), fitted with weight = sqrt(run length). Rule-A rows stay at 1.
Result (2026-11-17): hurts. Cross-threshold F1 0.9653 -> 0.9535 (weight L: 0.9417). Kept as a
recorded negative experiment; do not use for submissions. For fold k the calibrator only sees the other folds' OOF;
the test calibrator is fitted on all OOF rows.

  python src/calibrate_runs.py --base outputs/episode_candidate/sub_regularized [--export out.csv]
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from rule_features import rule_rows
from train import best_f1

FEATS = ["p", "logL", "is_zero", "meter"]


def run_table(part, p, cache):
    f = pl.read_parquet(cache / f"feat_{part}.parquet",
                        columns=["building_id", "meter", "run_id", "is_zero"] + (["anomaly"] if part == "train" else []))
    f = f.with_columns(p=pl.Series(p), rule=pl.Series(rule_rows(cache, part)), pos=pl.int_range(pl.len()))
    f = f.with_columns(rk=pl.struct(["building_id", "meter", "run_id"]).rank("dense") - 1)
    agg = [pl.col("p").mean(), pl.len().alias("L"), pl.col("is_zero").first().cast(pl.Int8),
           pl.col("meter").first(), pl.col("rule").max()]
    if part == "train":
        agg.append(pl.col("anomaly").mean().alias("y"))
    r = f.group_by("rk").agg(agg).sort("rk").with_columns(logL=pl.col("L").cast(pl.Float64).log())
    return r, f["rk"].to_numpy()


def fit(r, mask, seed=0):
    params = dict(objective="cross_entropy", learning_rate=.05, num_leaves=8, min_data_in_leaf=200,
                  min_sum_hessian_in_leaf=20, monotone_constraints=[1, 0, 0, 0], lambda_l2=10,
                  feature_fraction=1., verbosity=-1, seed=seed, num_threads=8)
    X = r.select(FEATS).to_numpy().astype(np.float64)
    ds = lgb.Dataset(X[mask], label=r["y"].to_numpy()[mask], weight=np.sqrt(r["L"].to_numpy()[mask].astype(float)),
                     feature_name=FEATS, categorical_feature=["meter"])
    return lgb.train(params, ds, num_boost_round=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="prefix of <base>.oof.npy / <base>.test.npy")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--export", type=Path)
    args = ap.parse_args()
    d = np.load(args.cache / "runs_min2_f5_s42.npz", allow_pickle=True)
    y, fold = d["y"], d["fold_row"]
    p = np.load(str(args.base) + ".oof.npy").astype(float)
    r, rk = run_table("train", p, args.cache)
    fold_run = np.zeros(r.height, np.int8)
    fold_run[rk] = fold
    free = ~r["rule"].to_numpy()
    X = r.select(FEATS).to_numpy().astype(np.float64)
    cal = r["p"].to_numpy().copy()
    for k in range(5):
        bst = fit(r, free & (fold_run != k))
        m = free & (fold_run == k)
        cal[m] = bst.predict(X[m])
    q = cal[rk]

    def report(name, v):
        f1, th = best_f1(y, v)
        pred = np.zeros(len(y), bool)
        for k in range(5):
            _, t = best_f1(y[fold != k], v[fold != k])
            pred[fold == k] = v[fold == k] >= t
        cross = 2 * (pred & (y == 1)).sum() / (pred.sum() + y.sum())
        bld = pl.read_parquet(args.cache / "feat_train.parquet", columns=["building_id"])["building_id"].to_numpy()
        _, bi = np.unique(bld, return_inverse=True)
        c = np.array([np.bincount(bi, weights=pred & (y == 1)), np.bincount(bi, weights=pred), np.bincount(bi, weights=y)])
        print(f"{name}: F1 {f1:.5f} @ {th:.4f}  cross-threshold F1 {cross:.5f}", flush=True)
        return dict(f1=f1, threshold=th, cross=cross), c

    base, cb = report("base      ", p)
    new, cn = report("calibrated", q)
    draws = np.random.default_rng(20261117).integers(0, cb.shape[1], (3000, cb.shape[1]))
    g = lambda c: 2 * c[0][draws].sum(1) / (c[1][draws].sum(1) + c[2][draws].sum(1))
    delta = np.quantile(g(cn) - g(cb), [.025, .5, .975]).tolist()
    print("paired building bootstrap delta (cross-threshold preds) 95%:", np.round(delta, 5).tolist())
    out = dict(base=base, calibrated=new, paired_delta_95=delta)
    if args.export:
        bst = fit(r, free)
        pt = np.load(str(args.base) + ".test.npy").astype(float)
        rt, rkt = run_table("test", pt, args.cache)
        ct = rt["p"].to_numpy().copy()
        mt = ~rt["rule"].to_numpy()
        ct[mt] = bst.predict(rt.select(FEATS).to_numpy().astype(np.float64)[mt])
        test = ct[rkt]
        sub = pl.DataFrame({"row_id": d["row_id"], "anomaly": (test >= new["threshold"]).astype(np.int8)}).sort("row_id")
        sample = pl.read_csv("data/sample_submission.csv").sort("row_id")
        assert np.array_equal(sub["row_id"].to_numpy(), sample["row_id"].to_numpy())
        sub.write_csv(args.export)
        np.save(args.export.with_suffix(".oof.npy"), q)
        np.save(args.export.with_suffix(".test.npy"), test)
        out.update(positive_rows=int(sub["anomaly"].sum()),
                   flips_vs_base=int(((test >= new["threshold"]) != (pt >= base["threshold"])).sum()))
        args.export.with_suffix(".json").write_text(json.dumps(out, indent=2))
        print("exported", args.export, out["positive_rows"], "positives;", out["flips_vs_base"], "rows differ from base")
    return out


if __name__ == "__main__":
    main()
