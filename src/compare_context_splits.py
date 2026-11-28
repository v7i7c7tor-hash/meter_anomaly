"""Compare feature ablations on two existing building splits, on repeated runs only."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from research_runs import weighted_best
from compare_context import counts, f1_counts


def soft_ap(y, weight, pred):
    order = np.argsort(-pred, kind="stable")
    tp = np.cumsum((y * weight)[order])
    total = np.cumsum(weight[order])
    ends = np.r_[np.flatnonzero(np.diff(pred[order]) != 0), len(pred) - 1]
    return float(np.sum(np.diff(np.r_[0., tp[ends]]) * tp[ends] / total[ends]) / tp[-1])


def main():
    reports = {}
    k = pl.read_parquet("cache/feat_train.parquet", columns=["building_id", "meter", "run_id"])
    runs = k.unique().sort(["building_id", "meter", "run_id"])
    for split in (42, 137):
        root = Path(f"outputs/context{split}")
        d = dict(np.load(f"cache/runs_min2_f5_s{split}.npz", allow_pickle=True))
        feat = np.load(root / "features.npz")
        y, L, fold = d["ysoft"], d["len_tr"][d["sel_tr"]], d["fold_sel"]
        _, bi = np.unique(runs["building_id"].to_numpy()[d["sel_tr"]], return_inverse=True)
        # A repeated run and every run in its building must stay in one fold.
        for b in np.unique(bi):
            assert len(np.unique(fold[bi == b])) == 1
        ra = feat["rule_tr"][:, 0] > 0
        for seeds in ((17, 1), (2, 3), (17, 1, 2, 3)):
            baseline = None
            for name in ("control", "context", "regime", "both", "recurrence"):
                files = [root / f"{name}_ms{s}_oof_run.npy" for s in seeds]
                if not all(p.exists() for p in files):
                    continue
                p = np.mean([np.load(f) for f in files], axis=0)
                p[ra] = 1
                f1, t = weighted_best(y, L, p)
                cross = np.zeros(len(y), bool)
                thresholds = []
                for f in range(5):
                    _, th = weighted_best(y[fold != f], L[fold != f], p[fold != f])
                    cross[fold == f] = p[fold == f] >= th
                    thresholds.append(th)
                def weighted_counts(pred):
                    return np.array([np.bincount(bi, weights=L * y * pred), np.bincount(bi, weights=L * pred),
                                     np.bincount(bi, weights=L * y)])
                c = weighted_counts(p >= t)
                if name == "control":
                    baseline = c
                rng = np.random.default_rng(20261117)
                samples = rng.integers(0, c.shape[1], (3000, c.shape[1]))
                delta = f1_counts(c[:, samples].sum(axis=2)) - f1_counts(baseline[:, samples].sum(axis=2))
                result = dict(f1=f1, threshold=t, cross_threshold_f1=float(f1_counts(weighted_counts(cross).sum(axis=1))),
                              cross_thresholds=thresholds, residual_ap=soft_ap(y[~ra], L[~ra], p[~ra]),
                              delta_vs_control_95=np.quantile(delta, [.025, .5, .975]).tolist(),
                              files=[str(f) for f in files])
                key = f"split{split}_seeds{'_'.join(map(str, seeds))}_{name}"
                reports[key] = result
                print(key, json.dumps(result), flush=True)
    Path("outputs/context_split_comparison.json").write_text(json.dumps(dict(results=reports,
        caveat="Repeated runs only; soft labels weighted by row counts; identical frozen rules. Split137 is a robustness check after previous research, not untouched holdout."), indent=2))


if __name__ == "__main__":
    main()
