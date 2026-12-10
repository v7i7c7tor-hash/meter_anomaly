"""Full-row comparison with paired building bootstrap and cross-fold thresholds.

Bootstrap thresholds stay fixed for all draws. These are descriptive diagnostics
after feature/model/rule selection, not unbiased nested-validation estimates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from rule_features import rule_rows
from train import best_f1, run_smooth


def counts(y, pred, group):
    return np.array([np.bincount(group, weights=y * pred), np.bincount(group, weights=pred),
                     np.bincount(group, weights=y)])


def f1_counts(c):
    return np.divide(2 * c[0], c[1] + c[2], out=np.zeros_like(c[0], dtype=float), where=(c[1] + c[2]) > 0)


class Evaluator:
    def __init__(self, cache, row):
        self.cache, self.row = cache, row
        self.d = dict(np.load(cache / "runs_min2_f5_s42.npz", allow_pickle=True))
        assert np.array_equal(self.d["fold_row"], np.load(row / "fold.npy"))
        assert np.array_equal(self.d["row_id"], np.load(row / "row_id.npy"))
        assert np.array_equal(self.d["y"], np.load(row / "y.npy"))
        self.y, self.fold = self.d["y"], self.d["fold_row"]
        self.parts = {}
        k = pl.read_parquet(cache / "feat_train.parquet", columns=["building_id", "meter", "is_zero"])
        self.buildings, self.bi = np.unique(k["building_id"].to_numpy(), return_inverse=True)
        self.series, self.si = np.unique(k["building_id"].to_numpy() * 10 + k["meter"].to_numpy(), return_inverse=True)
        self.zero = k["is_zero"].to_numpy()
        self.draws = np.random.default_rng(20261117).integers(0, len(self.buildings), size=(3000, len(self.buildings)))

    def setup(self, part):
        if part in self.parts:
            return self.parts[part]
        suffix = "tr" if part == "train" else "te"
        f = pl.read_parquet(self.cache / f"feat_{part}.parquet",
                            columns=["building_id", "meter", "lseg_id", "glow"])
        ids = f.select(pl.struct(["building_id", "meter", "lseg_id"]).rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()
        r = run_smooth(np.load(self.row / f"row42_{'oof' if part == 'train' else 'test'}.npy"), self.d[f"run_{suffix}"])
        self.parts[part] = (ids, f["glow"].to_numpy(), rule_rows(self.cache, part), r)
        return self.parts[part]

    def expand(self, p, part="train"):
        ids, glow, rule, row = self.setup(part)
        suffix = "tr" if part == "train" else "te"
        rk, selected = self.d[f"run_{suffix}"], self.d[f"sel_{suffix}"]
        if p.shape != selected.shape or not np.isfinite(p).all():
            raise ValueError("Invalid selected-run probabilities")
        allrun = np.full(int(rk.max()) + 1, np.nan)
        allrun[selected] = p
        p = np.where(np.isfinite(allrun[rk]), .9 * allrun[rk] + .1 * row, row)
        mean = np.bincount(ids, weights=p) / np.bincount(ids)
        p = np.where(glow, .85 * p + .15 * mean[ids], p)
        p[rule] = 1
        return p

    def metrics(self, p):
        y = self.y
        score, t = best_f1(y, p)
        c = counts(y, p >= t, self.bi)
        cross = np.zeros(len(y), bool)
        thresholds = []
        for k in range(5):
            m = self.fold == k
            _, th = best_f1(y[~m], p[~m])
            cross[m] = p[m] >= th
            thresholds.append(th)
        cross_c = counts(y, cross, self.bi)
        boot = f1_counts(c[:, self.draws].sum(axis=2))
        residual = ~self.setup("train")[2]
        residual_c = counts(y[residual], (p >= t)[residual], self.bi[residual])
        return dict(f1=score, threshold=t, f1_at_half=float(f1_counts(counts(y, p >= .5, self.bi).sum(axis=1))),
                    threshold_band_f1={str(round(float(t0), 2)): float(f1_counts(counts(y, p >= t0, self.bi).sum(axis=1)))
                                       for t0 in np.arange(.15, .451, .05)},
                    cross_threshold_f1=float(f1_counts(cross_c.sum(axis=1))), cross_thresholds=thresholds,
                    folds=[float(f1_counts(counts(y[self.fold == k], (p >= t)[self.fold == k],
                                                self.bi[self.fold == k]).sum(axis=1))) for k in range(5)],
                    residual_f1=float(f1_counts(residual_c.sum(axis=1))),
                    residual_ap=float(average_precision_score(y[residual], p[residual])),
                    bootstrap_f1_95=np.quantile(boot, [.025, .5, .975]).tolist()), c, cross_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--row", type=Path, default=Path("outputs/row42"))
    ap.add_argument("--models", type=Path, default=Path("outputs/context42"))
    ap.add_argument("--out", type=Path, default=Path("outputs/context_comparison"))
    ap.add_argument("--export", help="Name of a recipe to export locally (never uploads)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(args.cache, args.row)
    baseline = np.load("submissions/sub_rules2.oof.npy").astype(float)
    recipes = {}
    for name in ("control", "context", "regime", "both", "recurrence"):
        files = sorted(args.models.glob(f"{name}_ms*_oof_run.npy"))
        if files:
            recipes[name] = files
    matches = sorted(Path("outputs/match42").glob("rules_match*_oof_run.npy"))
    if matches:
        recipes["match"] = matches
    results, vectors = {}, {"baseline": baseline}
    for name, files in recipes.items():
        vectors[name] = ev.expand(np.mean([np.load(p) for p in files], axis=0))
        if name != "control":
            vectors[name + "_blend25"] = .75 * baseline + .25 * vectors[name]
    reference_counts = reference_cross = control_counts = None
    for name, p in vectors.items():
        result, c, cross_c = ev.metrics(p)
        if name == "baseline":
            reference_counts, reference_cross = c, cross_c
        if name == "control":
            control_counts = c
        for key, a, b in (("global", c, reference_counts), ("cross", cross_c, reference_cross)):
            delta = f1_counts(a[:, ev.draws].sum(axis=2)) - f1_counts(b[:, ev.draws].sum(axis=2))
            result[f"{key}_paired_delta_95"] = np.quantile(delta, [.025, .5, .975]).tolist()
            result[f"{key}_paired_fraction_positive"] = float(np.mean(delta > 0))
        if control_counts is not None:
            delta = f1_counts(c[:, ev.draws].sum(axis=2)) - f1_counts(control_counts[:, ev.draws].sum(axis=2))
            result["vs_control_paired_delta_95"] = np.quantile(delta, [.025, .5, .975]).tolist()
        without = f1_counts(c.sum(axis=1)[:, None] - c) - f1_counts(reference_counts.sum(axis=1)[:, None] - reference_counts)
        result["leave_one_building_delta_range"] = [float(without.min()), float(without.max())]
        result["flips_from_baseline"] = int(np.sum((p >= result["threshold"]) != (baseline >= results.get("baseline", result)["threshold"])))
        if name in ("context", "regime", "both"):
            old_pred = baseline >= results["baseline"]["threshold"]
            new_pred = p >= result["threshold"]
            group_errors = pl.DataFrame({"building_meter": ev.series,
                "old_errors": np.bincount(ev.si, weights=old_pred != ev.y).astype(int),
                "new_errors": np.bincount(ev.si, weights=new_pred != ev.y).astype(int)})
            group_errors = group_errors.with_columns(
                errors_removed=pl.col("old_errors") - pl.col("new_errors")).sort("errors_removed", descending=True)
            group_errors.write_csv(args.out / f"{name}_error_changes.csv")
        results[name] = result
        print(name, json.dumps(result), flush=True)
    report = dict(results=results, recipes={n: [str(p) for p in files] for n, files in recipes.items()},
                  row_weight=.1, smoothing=.85, baseline="submissions/sub_rules2.oof.npy",
                  caveat="Rules, feature families, and thresholds are selected using these labels. Cross-threshold is not nested model selection; bootstrap is descriptive. No Public score or external data used.")
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2))
    # Preserve a concrete error queue for the established model, without discarding hard series from the metric.
    error = (baseline >= results["baseline"]["threshold"]) != ev.y
    q = pl.DataFrame({"building_meter": ev.series, "errors": np.bincount(ev.si, weights=error).astype(int),
                      "positives": np.bincount(ev.si, weights=ev.y).astype(int),
                      "rows": np.bincount(ev.si) }).sort("errors", descending=True)
    q.write_csv(args.out / "baseline_error_series.csv")
    if args.export:
        name = args.export
        if name not in vectors or name == "baseline":
            raise ValueError("Choose a completed non-baseline recipe")
        core = name.removesuffix("_blend25")
        files = recipes[core]
        paths = [Path(str(p).replace("_oof_run.npy", "_test_run.npy")) for p in files]
        test = ev.expand(np.mean([np.load(p) for p in paths], axis=0), "test")
        if name.endswith("_blend25"):
            test = .75 * np.load("submissions/sub_rules2.test.npy") + .25 * test
        p, threshold = vectors[name], results[name]["threshold"]
        ids = ev.d["row_id"]
        submission = pl.DataFrame({"row_id": ids, "anomaly": (test >= threshold).astype(np.int8)}).sort("row_id")
        sample = pl.read_csv("data/sample_submission.csv")
        assert np.array_equal(submission["row_id"].to_numpy(), sample.sort("row_id")["row_id"].to_numpy())
        assert submission["row_id"].n_unique() == len(ids) and np.isfinite(test).all()
        dest = args.out / f"sub_{name}.csv"
        submission.write_csv(dest)
        np.save(dest.with_suffix(".oof.npy"), p)
        np.save(dest.with_suffix(".test.npy"), test)
        info = dict(recipe=name, files=[str(p) for p in paths], threshold=threshold,
                    metrics=results[name], rows=len(ids), positive_rows=int(submission["anomaly"].sum()),
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        dest.with_suffix(".json").write_text(json.dumps(info, indent=2))
        print("EXPORTED", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
