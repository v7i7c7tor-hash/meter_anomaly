"""Evaluate complete predictions and write a validated candidate submission.

Public probe scores are recorded as diagnostics only. Selection uses train
OOF labels. Building bootstrap preserves the correlation within a building.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import f1_score, precision_score, recall_score

from blend import lseg_smooth
from train import best_f1, run_smooth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--research", type=Path, default=Path("outputs/research42"))
    ap.add_argument("--row", type=Path, default=Path("outputs/row42"))
    ap.add_argument("--row-tag", default="row42")
    ap.add_argument("--members", nargs="+", default=[])
    ap.add_argument("--out", type=Path, default=Path("submissions/sub_research.csv"))
    ap.add_argument("--row-weight", type=float, default=.2)
    ap.add_argument("--rule", action="store_true", help="force rows of the deterministic zero-run rule to 1")
    args = ap.parse_args()
    d = dict(np.load(args.cache / "runs_min2_f5_s42.npz"))
    y, fold, rk = d["y"], d["fold_row"], d["run_tr"]
    if not np.array_equal(fold, np.load(args.row / "fold.npy")):
        raise ValueError("Row/run model folds must match")
    if not np.array_equal(y, np.load(args.row / "y.npy")):
        raise ValueError("Row/run model labels must align")
    if not np.array_equal(d["row_id"], np.load(args.row / "row_id.npy")):
        raise ValueError("Row/run test prediction order must match")
    row = run_smooth(np.load(args.row / f"{args.row_tag}_oof.npy"), rk)
    keys = pl.read_parquet(args.cache / "feat_train.parquet", columns=["building_id", "meter", "is_zero"])
    elec = (keys["meter"].to_numpy() == 0) & keys["is_zero"].to_numpy()
    _, bi = np.unique(keys["building_id"].to_numpy(), return_inverse=True)
    sel = d["sel_tr"]
    rule = {}
    if args.rule:
        from rule_features import rule_rows
        rule = {part: rule_rows(args.cache, part) for part in ("train", "test")}
    def full(run_pred, part="train"):
        run_key, selected = (rk, sel) if part == "train" else (d["run_te"], d["sel_te"])
        fallback = row if part == "train" else run_smooth(np.load(args.row / f"{args.row_tag}_test.npy"), run_key)
        allrun = np.full(int(run_key.max()) + 1, np.nan)
        allrun[selected] = run_pred
        return np.where(np.isfinite(allrun[run_key]),
                        (1 - args.row_weight) * allrun[run_key] + args.row_weight * fallback, fallback)
    def post(p, part="train"):
        p = lseg_smooth(p, args.cache / f"feat_{part}.parquet", .85)
        if part == "train":
            p[elec] = 1
        else:
            k = pl.read_parquet(args.cache / "feat_test.parquet", columns=["meter", "is_zero"])
            p[(k["meter"].to_numpy() == 0) & k["is_zero"].to_numpy()] = 1
        if args.rule:
            p[rule[part]] = 1
        return p
    def metrics(p):
        f1, th = best_f1(y, p)
        pred = p >= th
        cross = np.zeros(len(y), bool)
        thresholds = []
        for k in range(5):
            tr, va = fold != k, fold == k
            _, t = best_f1(y[tr], p[tr])
            thresholds.append(t)
            cross[va] = p[va] >= t
        return dict(f1=f1, threshold=th, precision=float(precision_score(y, pred)),
                    recall=float(recall_score(y, pred)), positive_rate=float(pred.mean()),
                    f1_at_half=float(f1_score(y, p >= .5)),
                    folds=[float(f1_score(y[fold == k], pred[fold == k])) for k in range(5)],
                    cross_threshold_f1=float(f1_score(y, cross)), cross_thresholds=thresholds)
    table = {}
    preds = {}
    available = sorted(args.research.glob("*_oof_run.npy"))
    available_tags = {p.name.removesuffix("_oof_run.npy") for p in available}
    if not set(args.members) <= available_tags:
        raise ValueError(f"Requested OOF models are not complete: {set(args.members) - available_tags}")
    for file in available:
        tag = file.name.removesuffix("_oof_run.npy")
        info = json.loads((args.research / f"{tag}_cv.json").read_text())
        if info["fold_seed"] != 42:
            raise ValueError("This full-row evaluator requires seed-42 run predictions")
        pred = np.load(file)
        if pred.shape != sel.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid run predictions: {tag}")
        preds[tag] = pred
        p = post(full(pred))
        table[tag] = metrics(p)
        print(tag, json.dumps(table[tag]), flush=True)
    if not preds:
        raise ValueError("No completed research models")
    # A small, explicit set of recipes, recorded alongside all individual
    # results. No continuous weight optimizer or public score feedback.
    recipes = {
        "ensemble_core": ["control", "balanced", "shallow"],
        "ensemble_randomized": ["control", "balanced", "extra"],
        "ensemble_structure": ["control", "balanced", "structural", "peer"],
        "ensemble_diverse": ["control", "balanced", "extra", "structural", "peer"],
    }
    for name, recipe in recipes.items():
        if set(recipe) <= set(preds):
            table[name] = metrics(post(full(np.mean([preds[n] for n in recipe], axis=0))))
            print(name, json.dumps(table[name]), flush=True)
    members = args.members or list(preds)
    for n in members:
        if n not in preds:
            raise ValueError(f"Missing OOF member {n}")
    p = post(full(np.mean([preds[n] for n in members], axis=0)))
    selected = metrics(p)
    table["selected_ensemble"] = selected
    # Paired building bootstrap, fixed global OOF thresholds; descriptive, not
    # an unbiased post-selection significance test.
    reference_tag = "control" if "control" in preds else members[0]   # bootstrap baseline
    control = post(full(preds[reference_tag]))
    def counts(probs, t):
        pred = probs >= t
        return np.array([np.bincount(bi, weights=y * pred), np.bincount(bi, weights=pred),
                         np.bincount(bi, weights=y)])
    a = counts(p, selected["threshold"])
    b = counts(control, table[reference_tag]["threshold"])
    rng = np.random.default_rng(20261116)
    samples = rng.integers(0, a.shape[1], size=(3000, a.shape[1]))
    def boot(c):
        s = c[:, samples].sum(axis=2)
        return 2 * s[0] / (s[1] + s[2])
    delta = boot(a) - boot(b)
    test = post(full(np.mean([np.load(args.research / f"{n}_test_run.npy") for n in members], axis=0), "test"), "test")
    row_id = d["row_id"]
    if test.shape != row_id.shape or not np.isfinite(test).all():
        raise ValueError("Invalid test probability vector")
    reference = pl.read_csv("data/sample_submission.csv")["row_id"].to_numpy()
    if not np.array_equal(np.sort(row_id), np.sort(reference)) or len(np.unique(row_id)) != len(row_id):
        raise ValueError("Submission row IDs do not match sample submission")
    sub = pl.DataFrame({"row_id": row_id, "anomaly": (test >= selected["threshold"]).astype(np.int8)}).sort("row_id")
    assert sub.null_count().sum_horizontal().item() == 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sub.write_csv(args.out)
    report = dict(models=table, members=members, recipes=recipes, row_weight=args.row_weight,
                  row_model=f"{args.row},{args.row_tag}", feature_cache=str(args.cache),
                  bootstrap_delta_95=np.quantile(delta, [.025, .5, .975]).tolist(),
                  bootstrap_fraction_positive=float(np.mean(delta > 0)),
                  test_positive_rate=float(sub["anomaly"].mean()),
                  public_all1_score=.13074, public_prevalence=.13074 / (2 - .13074),
                  submission=str(args.out), rows=sub.height,
                  sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
                  caveat="OOF model/threshold selection is not nested CV; bootstrap is descriptive. Public prevalence only describes public subset.")
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    np.save(args.out.with_suffix(".oof.npy"), p.astype(np.float32))
    np.save(args.out.with_suffix(".test.npy"), test.astype(np.float32))
    print(json.dumps({k: v for k, v in report.items() if k != "models"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
