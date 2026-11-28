"""Choosing the PAIR of final submissions when the Private score is the better of the two.

Kaggle scores the best of the (up to two) selected final submissions on the Private split, and the
Public / Private split of this competition is by building (docs/research_20261117_public.md). OOF F1 is
dominated by a handful of long runs whose label is a per-series convention, so two submissions that
make OPPOSITE calls on exactly those uncertain, high-impact runs have E[max(F1_A, F1_B)] > E[F1_A].

Simulation on the training OOF: every draw keeps a random half of the training buildings (the analogue
of the Private half of the test buildings) and scores A, B and max(A, B). Candidate B's are defined by
fixed, label-free rules on the OOF probabilities (no tuning on labels):
  * thr_lo / thr_hi    - the same model with a lower / higher global threshold
  * flip_big_<n>       - A with every non-rule identical-value run of >= n rows whose probability lies
                         in the uncertainty band [th/2, 2*th) flipped (positives -> 0, negatives -> 1)
  * other model        - the context model sub_both (different feature set / seeds)

Competition data only; nothing is uploaded.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_context import Evaluator
from train import best_f1


def counts_by_building(y, pred, bi, nb):
    return np.stack([np.bincount(bi, weights=y * pred, minlength=nb), np.bincount(bi, weights=pred, minlength=nb),
                     np.bincount(bi, weights=y, minlength=nb)])


def flip_runs(p, th, run_key, rule, min_len):
    """Prediction vector with large uncertain non-rule runs flipped."""
    n = np.bincount(run_key)
    mean = np.bincount(run_key, weights=p) / np.maximum(n, 1)
    cand = (n >= min_len) & (mean >= th / 2) & (mean < 2 * th)
    m = cand[run_key] & ~rule
    pred = p >= th
    out = pred.copy()
    out[m] = ~pred[m]
    return out, int(cand.sum()), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=Path("outputs/final_pair.json"))
    a = ap.parse_args()
    ev = Evaluator(a.cache, Path("outputs/row42"))
    y = ev.y.astype(float)
    _, _, rule, _ = ev.setup("train")
    run_key = ev.d["run_tr"]
    pA = ev.expand(np.mean([np.load(f"outputs/rounds42/oof_r900_ms{s}.npy") for s in (17, 1)], axis=0).astype(float))
    _, th = best_f1(ev.y, pA)
    predA = pA >= th
    nb = len(ev.buildings)
    cA = counts_by_building(y, predA, ev.bi, nb)
    cands = {"thr_lo (0.6 th)": pA >= .6 * th, "thr_hi (1.6 th)": pA >= 1.6 * th}
    for n in (200, 500, 1000):
        cands[f"flip_big_{n}"], runs, rows = flip_runs(pA, th, run_key, rule, n)
        print(f"flip_big_{n}: {runs} runs, {rows:,} rows flipped")
    pO = np.load("outputs/context_comparison/sub_both.oof.npy").astype(float)
    _, thO = best_f1(ev.y, pO)
    cands["other model (sub_both)"] = pO >= thO
    rng = np.random.default_rng(20261118)
    halves = np.array([rng.permutation(nb) < nb // 2 for _ in range(a.draws)])          # [draws, buildings]

    def f1(c):                                                                           # c: [3, nb]
        s = c @ halves.T                                                                  # [3, draws]
        return 2 * s[0] / (s[1] + s[2])

    fA = f1(cA)
    report = dict(threshold=th, A=dict(mean=fA.mean(), sd=fA.std(), full=float(2 * cA[0].sum() / (cA[1].sum() + cA[2].sum()))))
    print(f"A (fixed-900, th {th:.4f}): half-building F1 mean {fA.mean():.5f} sd {fA.std():.5f}")
    for name, predB in cands.items():
        fB = f1(counts_by_building(y, predB, ev.bi, nb))
        mx = np.maximum(fA, fB)
        report[name] = dict(B_mean=fB.mean(), max_mean=mx.mean(), gain_vs_A=(mx - fA).mean(),
                            gain_q=np.quantile(mx - fA, [.5, .9]).tolist(), p_B_better=(fB > fA).mean(),
                            rows_differ=int((predB != predA).sum()))
        print(f"{name:24s} B {fB.mean():.5f}  max(A,B) {mx.mean():.5f}  gain {(mx - fA).mean():+.5f} "
              f"(median {np.median(mx - fA):+.5f}, p90 {np.quantile(mx - fA, .9):+.5f})  "
              f"P(B>A) {(fB > fA).mean():.2f}  rows differ {int((predB != predA).sum()):,}")
    a.out.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
