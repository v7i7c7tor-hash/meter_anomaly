"""Greedy ensemble selection (Caruana et al., 2004) over saved run-level models, nested by folds.

Library: every `*_oof_run.npy` under outputs/{context,episodes,match,mix,research,rules,robust}42
that has a matching `*_test_run.npy`. Rule-A runs are forced to 1 before scoring (as at inference).

Outer loop: for every building fold k, selection (with replacement, `--steps` additions) and the
threshold use only the other four folds; fold k is scored with that recipe -> nested estimate.
Then the same procedure on all folds gives the exportable recipe. The baseline is the
2-seed "regularized" model scored with the same nested-threshold protocol.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from research_runs import weighted_best

DIRS = ["context42", "episodes42", "match42", "mix", "research42", "rules42", "robust42"]


def counts(y, L, pred):
    return np.array([np.sum(L * y * pred), np.sum(L * pred), np.sum(L * y)])


def f1c(c):
    return 2 * c[0] / (c[1] + c[2])


def select(P, y, L, steps, init=None):
    """Forward selection with replacement maximizing best-threshold weighted F1 on (y, L)."""
    scores = [weighted_best(y, L, P[:, j])[0] for j in range(P.shape[1])]
    chosen = [int(np.argmax(scores))] if init is None else list(init)
    s = P[:, chosen].sum(axis=1)
    best = weighted_best(y, L, s / len(chosen))[0]
    for _ in range(steps):
        trial = [weighted_best(y, L, (s + P[:, j]) / (len(chosen) + 1))[0] for j in range(P.shape[1])]
        j = int(np.argmax(trial))
        if trial[j] <= best + 1e-6:
            break
        chosen.append(j)
        s += P[:, j]
        best = trial[j]
    return chosen, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--out", type=Path, default=Path("outputs/ensemble_select.json"))
    args = ap.parse_args()
    d = dict(np.load("cache/runs_min2_f5_s42.npz", allow_pickle=True))
    feat = np.load("outputs/context42/features.npz")
    ra = feat["rule_tr"][:, 0] > 0
    y, L, fold = d["ysoft"], d["len_tr"][d["sel_tr"]].astype(float), d["fold_sel"]
    files = [f for dname in DIRS for f in sorted(Path("outputs", dname).glob("*_oof_run.npy"))
             if f.with_name(f.name.replace("_oof_run", "_test_run")).exists()]
    P = np.stack([np.load(f).astype(np.float64) for f in files], axis=1)
    P[ra] = 1
    print(f"library: {len(files)} models", flush=True)
    base_idx = [i for i, f in enumerate(files) if f.parent.name == "episodes42" and f.name.startswith("regularized_ms")]
    pred_sel, pred_base, recipes = np.zeros(len(y), bool), np.zeros(len(y), bool), []
    for k in range(5):
        tr, va = fold != k, fold == k
        chosen, inner = select(P[tr], y[tr], L[tr], args.steps)
        p = P[:, chosen].mean(axis=1)
        _, th = weighted_best(y[tr], L[tr], p[tr])
        pred_sel[va] = p[va] >= th
        pb = P[:, base_idx].mean(axis=1)
        _, thb = weighted_best(y[tr], L[tr], pb[tr])
        pred_base[va] = pb[va] >= thb
        names = [files[j].parent.name + "/" + files[j].name.replace("_oof_run.npy", "") for j in chosen]
        recipes.append(names)
        print(f"fold {k}: selected F1(inner) {inner:.5f}; held-out sel {f1c(counts(y[va], L[va], pred_sel[va])):.5f}"
              f" base {f1c(counts(y[va], L[va], pred_base[va])):.5f}; {names}", flush=True)
    nested = dict(selection=f1c(counts(y, L, pred_sel)), baseline=f1c(counts(y, L, pred_base)))
    chosen, full = select(P, y, L, args.steps)
    names = [files[j].parent.name + "/" + files[j].name.replace("_oof_run.npy", "") for j in chosen]
    print("nested repeated-run F1", nested, "\nfull-data recipe", names, f"in-sample {full:.5f}", flush=True)
    args.out.write_text(json.dumps(dict(nested=nested, fold_recipes=recipes, recipe=names, in_sample=full,
                                        library=[str(f) for f in files]), indent=2))


if __name__ == "__main__":
    main()
