"""Does the full-data refit put test probabilities on the same scale as the OOF predictions?

The decision threshold (0.2737) is chosen on OOF predictions of the five fold models, but test
predictions come from ONE model refit on all training buildings for median(best_iter) * 1.1 rounds.
If the refit is more / less confident, the OOF threshold is mis-calibrated for test.
Common Kaggle alternative: average the K fold models' test predictions (same models as the OOF).

For the frozen "regularized" run model (explore_robust.py params, fold seed 42) this script saves
  * fold-average test predictions  -> outputs/foldscale42/regularized_ms{seed}_foldavg_test_run.npy
  * refit test predictions         -> outputs/foldscale42/regularized_ms{seed}_refit_test_run.npy
and prints positive counts at the OOF threshold after the standard row expansion (rule A, 10% row model,
low-segment smoothing). Competition data only; nothing is uploaded.
"""
import argparse
import gc
from pathlib import Path

import numpy as np

from compare_context import Evaluator
from explore_robust import Data, fit, params_for
from train_runs import log

TH = 0.2737125098705292


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/foldscale42"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    D = Data(args.cache, 42)
    Xt = D.X_test()
    for seed in args.seeds:
        oof, foldavg, iters = np.zeros(len(D.y)), np.zeros(len(Xt)), []
        for k in range(5):
            X = D.X(D.d["te_folds"][k])
            tr = D.fold != k
            bst = fit(D, X, np.where(tr)[0], D.w, params_for(seed, args.threads), np.where(~tr)[0])
            oof[~tr] = bst.predict(X[~tr], num_iteration=bst.best_iteration)
            foldavg += bst.predict(Xt, num_iteration=bst.best_iteration) / 5
            iters.append(bst.best_iteration)
            del X, bst
            gc.collect()
            log(f"seed {seed} fold {k} iter {iters[-1]}")
        X = D.X(D.d["te_final"])
        bst = fit(D, X, np.arange(len(D.y)), D.w, params_for(seed, args.threads),
                  rounds=max(1, int(np.median(iters) * 1.1)))
        refit = bst.predict(Xt)
        del X, bst
        gc.collect()
        np.save(args.out / f"regularized_ms{seed}_oof_run.npy", oof.astype(np.float32))
        np.save(args.out / f"regularized_ms{seed}_foldavg_test_run.npy", foldavg.astype(np.float32))
        np.save(args.out / f"regularized_ms{seed}_refit_test_run.npy", refit.astype(np.float32))
        ref = np.load(f"outputs/episodes42/regularized_ms{seed}_test_run.npy")
        log(f"seed {seed}: refit matches saved episodes42 test: max|diff| {np.abs(refit - ref).max():.2e}")

    ev = Evaluator(args.cache, Path("outputs/row42"))
    load = lambda kind: np.mean([np.load(args.out / f"regularized_ms{s}_{kind}_test_run.npy") for s in args.seeds],  # noqa: E731
                                axis=0).astype(float)
    oof = ev.expand(np.mean([np.load(args.out / f"regularized_ms{s}_oof_run.npy") for s in args.seeds], axis=0).astype(float))
    print(f"OOF rows >= th: {(oof >= TH).sum():,} ({(oof >= TH).mean():.4%}); actual positives {int(ev.y.sum()):,}")
    for kind in ("refit", "foldavg"):
        p = ev.expand(load(kind), part="test")
        print(f"test {kind:8s}: rows >= th {(p >= TH).sum():,} ({(p >= TH).mean():.4%}); "
              f"mean p {p.mean():.5f}; rows in [0.15, 0.45) {((p >= .15) & (p < .45)).sum():,}")
    a, b = ev.expand(load("refit"), part="test") >= TH, ev.expand(load("foldavg"), part="test") >= TH
    print(f"refit-only positives {(a & ~b).sum():,}; foldavg-only positives {(b & ~a).sum():,}")


if __name__ == "__main__":
    main()
