"""Boosting rounds of the "regularized" run model: early stopping vs fixed rounds chosen on full-row F1.

Finding that motivated this script (2026-11-17, docs/research_20261118_critique.md):
  * explore_robust.fit() / explore_episodes early-stop every fold on THAT fold's validation runs,
    weighted by full run length -> a few long runs decide the stopping round (111..733 across folds).
  * The test model is a refit on all buildings for median(best_iter) * 1.1 rounds = 149 / 226 rounds,
    a regime whose fixed-round OOF F1 is ~0.959-0.964, below the reported 0.9658.
  * F1 keeps improving with more rounds even after the length-weighted log-loss turns.

For every fold and seed one model is trained for max(ROUNDS) rounds with NO access to the fold's labels;
OOF and test predictions are read out at each round count. Test predictions are the average of the five
fold models (the same models that produced the OOF, so the OOF threshold applies to them unchanged).

Outputs (outputs/rounds42/): oof_r{R}_ms{seed}.npy, test_r{R}_ms{seed}.npy (run level), rounds.json.
Competition data only; nothing is uploaded.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from compare_context import Evaluator, f1_counts
from explore_robust import Data, params_for
from train_runs import log

ROUNDS = (150, 300, 600, 900, 1200, 1800, 2400)


def train_seed(D, Xt, seed, threads, out):
    oof = {r: np.zeros(len(D.y)) for r in ROUNDS}
    test = {r: np.zeros(len(Xt)) for r in ROUNDS}
    for k in range(5):
        X = D.X(D.d["te_folds"][k])
        tr, va = np.where(D.fold != k)[0], D.fold == k
        dt = lgb.Dataset(X[tr], label=D.y[tr], weight=D.w[tr], feature_name=D.names,
                         categorical_feature=D.cat, free_raw_data=True)
        bst = lgb.train(params_for(seed, threads), dt, num_boost_round=max(ROUNDS))
        for r in ROUNDS:
            oof[r][va] = bst.predict(X[va], num_iteration=r)
            test[r] += bst.predict(Xt, num_iteration=r) / 5
        del X, bst, dt
        gc.collect()
        log(f"seed {seed} fold {k} done")
    for r in ROUNDS:
        np.save(out / f"oof_r{r}_ms{seed}.npy", oof[r].astype(np.float32))
        np.save(out / f"test_r{r}_ms{seed}.npy", test[r].astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/rounds42"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    D = Data(args.cache, 42)
    Xt = D.X_test()
    for seed in args.seeds:
        if all((args.out / f"test_r{r}_ms{seed}.npy").exists() for r in ROUNDS):
            log(f"skip seed {seed}")
            continue
        train_seed(D, Xt, seed, args.threads, args.out)
    ev = Evaluator(args.cache, Path("outputs/row42"))
    base = np.mean([np.load(f"outputs/episodes42/regularized_ms{s}_oof_run.npy") for s in (17, 1)], axis=0)
    cands = {"early_stop (current)": [base]}
    for r in ROUNDS:
        cands[f"fixed_{r}"] = [np.load(args.out / f"oof_r{r}_ms{s}.npy") for s in args.seeds]
    report, base_c, base_cc = {}, None, None
    for name, arrs in cands.items():
        m, c, cc = ev.metrics(ev.expand(np.mean(arrs, axis=0).astype(float)))
        if base_c is None:
            base_c, base_cc = c, cc
        for key, a, b in (("global", c, base_c), ("cross", cc, base_cc)):
            d = f1_counts(a[:, ev.draws].sum(axis=2)) - f1_counts(b[:, ev.draws].sum(axis=2))
            m[key + "_paired_delta_95"] = np.quantile(d, [.025, .5, .975]).tolist()
        if len(arrs) > 1:
            m["per_seed_f1"] = [ev.metrics(ev.expand(a.astype(float)))[0]["f1"] for a in arrs]
        report[name] = m
        print(f"{name:22s} F1 {m['f1']:.5f} th {m['threshold']:.3f} cross {m['cross_threshold_f1']:.5f} "
              f"resAP {m['residual_ap']:.5f} dG {np.round(m['global_paired_delta_95'], 4).tolist()} "
              f"dC {np.round(m['cross_paired_delta_95'], 4).tolist()} "
              f"seeds {np.round(m.get('per_seed_f1', []), 5).tolist()}", flush=True)
    (args.out / "rounds.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
