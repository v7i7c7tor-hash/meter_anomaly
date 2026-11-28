"""Building-bootstrap threshold selection with cross-fold diagnostics.

Uses existing OOF probabilities only. Not nested model/rule selection: OOF
predictions outside a held-out fold may come from models fitted on that fold.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from research_runs import weighted_best

GRID = np.round(np.arange(.05, .60001, .005), 4)
METHODS = ("grid_global", "bootstrap_mean", "bootstrap_q10", "median_bootstrap_optimum")


def group_curves(y, p, weight, group):
    """[building, threshold] numerator/denominator; includes ties at threshold."""
    n = group.max() + 1
    bins = np.searchsorted(GRID, p, side="right")
    ix = group * (len(GRID) + 1) + bins
    def aggregate(w):
        hist = np.bincount(ix, weights=w, minlength=n * (len(GRID) + 1)).reshape(n, -1)
        return np.cumsum(hist[:, ::-1], axis=1)[:, ::-1][:, 1:]
    tp = aggregate(y * weight)
    pp = aggregate(weight)
    positives = np.bincount(group, weights=y * weight, minlength=n)
    return 2 * tp, pp + positives[:, None]


def select_thresholds(numerator, denominator, allowed):
    a, b = numerator[allowed], denominator[allowed]
    global_curve = a.sum(axis=0) / np.maximum(b.sum(axis=0), 1e-12)
    # Multinomial bootstrap resamples whole buildings, preserving all run labels.
    samples = np.random.default_rng(20261118).multinomial(len(a), np.full(len(a), 1 / len(a)), size=500)
    score = samples @ a / np.maximum(samples @ b, 1e-12)
    return dict(grid_global=float(GRID[np.argmax(global_curve)]),
                bootstrap_mean=float(GRID[np.argmax(score.mean(axis=0))]),
                bootstrap_q10=float(GRID[np.argmax(np.quantile(score, .1, axis=0))]),
                median_bootstrap_optimum=float(np.median(GRID[np.argmax(score, axis=1)])))


def evaluate(y, p, weight, building, fold):
    _, group = np.unique(building, return_inverse=True)
    num, den = group_curves(y, p, weight, group)
    fold_building = np.empty(num.shape[0], int)
    for b in range(num.shape[0]):
        fs = np.unique(fold[group == b])
        assert len(fs) == 1
        fold_building[b] = fs[0]
    selected = select_thresholds(num, den, np.ones(len(num), bool))
    cross = {method: np.zeros(len(y), bool) for method in METHODS}
    cross_thresholds = {method: [] for method in METHODS}
    for k in range(5):
        thresholds = select_thresholds(num, den, fold_building != k)
        for method, t in thresholds.items():
            cross[method][fold == k] = p[fold == k] >= t
            cross_thresholds[method].append(t)
    def f1(pred):
        return float(2*np.sum(weight*y*pred) / (np.sum(weight*y) + np.sum(weight*pred)))
    exact, th = weighted_best(y, weight, p)
    return dict(exact_global=dict(f1=exact, threshold=th), methods={
        method: dict(threshold=t, global_f1=f1(p >= t), cross_threshold_f1=f1(cross[method]),
                     cross_thresholds=cross_thresholds[method]) for method, t in selected.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/threshold_research.json"))
    args = ap.parse_args()
    k = pl.read_parquet("cache/feat_train.parquet", columns=["building_id", "meter", "run_id"])
    full = np.load("outputs/context_comparison/sub_both.oof.npy")
    data = dict(np.load("cache/runs_min2_f5_s42.npz", allow_pickle=True))
    reports = {"full_context42_four_seeds": evaluate(data["y"], full, np.ones(len(full)),
                                                   k["building_id"].to_numpy(), data["fold_row"])}
    print("full_context42_four_seeds", json.dumps(reports["full_context42_four_seeds"]), flush=True)
    runs = k.unique().sort(["building_id", "meter", "run_id"])
    for split in (42, 137):
        d = dict(np.load(f"cache/runs_min2_f5_s{split}.npz", allow_pickle=True))
        rule = np.load(f"outputs/context{split}/features.npz")["rule_tr"][:, 0] > 0
        p = np.mean([np.load(f"outputs/context{split}/both_ms{s}_oof_run.npy") for s in (17,1)], axis=0)
        p[rule] = 1
        reports[f"repeated_context{split}_two_seeds"] = evaluate(
            d["ysoft"], p, d["len_tr"][d["sel_tr"]], runs["building_id"].to_numpy()[d["sel_tr"]], d["fold_sel"])
        print(f"repeated_context{split}_two_seeds", json.dumps(reports[f"repeated_context{split}_two_seeds"]), flush=True)
    args.out.write_text(json.dumps(dict(results=reports, grid=GRID.tolist(), bootstrap_draws=500,
        caveat="Exploratory threshold diagnostics on selected OOF models. Cross-fold thresholds are not fully nested validation. No Public scores used."), indent=2))


if __name__ == "__main__":
    main()
