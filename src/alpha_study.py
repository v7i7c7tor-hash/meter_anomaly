"""Run-weight exponent alpha (sample weight = run_length ** alpha) re-tested WITHOUT early stopping.

Theory: the metric counts rows, so the run-level loss that matches it weights each run by its length
(alpha = 1). Label noise is per series / per long run, so smaller alpha trades that bias for variance.
Earlier comparisons (configs length075 / length1, 2026-11-16..17) used early stopping on the evaluation
fold with length-weighted validation loss, which itself depends on the weights, so they were confounded
(docs/research_20261118_critique.md section 4.1). Here every fold model runs a fixed number of rounds and
OOF / fold-average test predictions are read out at several round counts, exactly like rounds_study.py
(alpha = 0.5 is outputs/rounds42).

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

ROUNDS = (300, 600, 900, 1200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/alpha42"))
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.75, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--normalize", action="store_true",
                    help="rescale weights to the mean of L**0.5, so lambda_l2 / path_smooth act with the same "
                         "relative strength for every alpha (without it, alpha and regularisation are confounded)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    D = Data(args.cache, 42)
    Xt = D.X_test()
    for alpha in args.alphas:
        w = D.L ** alpha
        if args.normalize:
            w = w * (np.sqrt(D.L).mean() / w.mean())
        for seed in args.seeds:
            if all((args.out / f"a{alpha}_test_r{r}_ms{seed}.npy").exists() for r in ROUNDS):
                continue
            oof = {r: np.zeros(len(D.y)) for r in ROUNDS}
            test = {r: np.zeros(len(Xt)) for r in ROUNDS}
            for k in range(5):
                X = D.X(D.d["te_folds"][k])
                tr, va = np.where(D.fold != k)[0], D.fold == k
                dt = lgb.Dataset(X[tr], label=D.y[tr], weight=w[tr], feature_name=D.names,
                                 categorical_feature=D.cat, free_raw_data=True)
                bst = lgb.train(params_for(seed, args.threads), dt, num_boost_round=max(ROUNDS))
                for r in ROUNDS:
                    oof[r][va] = bst.predict(X[va], num_iteration=r)
                    test[r] += bst.predict(Xt, num_iteration=r) / 5
                del X, bst, dt
                gc.collect()
                log(f"alpha {alpha} seed {seed} fold {k} done")
            for r in ROUNDS:
                np.save(args.out / f"a{alpha}_oof_r{r}_ms{seed}.npy", oof[r].astype(np.float32))
                np.save(args.out / f"a{alpha}_test_r{r}_ms{seed}.npy", test[r].astype(np.float32))
    ev = Evaluator(args.cache, Path("outputs/row42"))
    load = lambda f: np.mean([np.load(str(f).format(s=s)) for s in args.seeds], axis=0).astype(float)  # noqa: E731
    base = ev.expand(load("outputs/rounds42/oof_r900_ms{s}.npy"))
    mb, cb, ccb = ev.metrics(base)
    report = {"alpha0.5_r900": mb}
    print(f"alpha 0.50 r 900 (reference): F1 {mb['f1']:.5f} cross {mb['cross_threshold_f1']:.5f} resAP {mb['residual_ap']:.5f}")
    for alpha in args.alphas:
        for r in ROUNDS:
            m, c, cc = ev.metrics(ev.expand(load(args.out / f"a{alpha}_oof_r{r}_ms{{s}}.npy")))
            dg = f1_counts(c[:, ev.draws].sum(axis=2)) - f1_counts(cb[:, ev.draws].sum(axis=2))
            dc = f1_counts(cc[:, ev.draws].sum(axis=2)) - f1_counts(ccb[:, ev.draws].sum(axis=2))
            m["delta_global_95"] = np.quantile(dg, [.025, .5, .975]).tolist()
            m["delta_cross_95"] = np.quantile(dc, [.025, .5, .975]).tolist()
            report[f"alpha{alpha}_r{r}"] = m
            print(f"alpha {alpha:.2f} r {r:4d}: F1 {m['f1']:.5f} th {m['threshold']:.3f} cross {m['cross_threshold_f1']:.5f} "
                  f"resAP {m['residual_ap']:.5f} dG {np.round(m['delta_global_95'], 4).tolist()} "
                  f"dC {np.round(m['delta_cross_95'], 4).tolist()}", flush=True)
    (args.out / "alpha.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
