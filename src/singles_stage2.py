"""Stage-2 model for single rows (runs of length 1) with the regime features they never received.

Gap found in the 2026-11-18 critique (docs/research_20261118_critique.md): regime_features.py was
written for NON-constant segments, but explore_context.py only averages it over runs of length >= 2.
Every length-1 row (3.0M train rows, ~18% of OOF errors) is still predicted by the 2026-11-16 row
model `row42` alone, which has no regime or rule-proximity features.

Stage 2, single non-rule rows only, same building folds as row42 (so its OOF is a valid input):
  inputs  = logit(row42 OOF), 11 regime features, distance (rows) to the previous / next rule-A row,
            meter, is_zero
  model   = LightGBM, FIXED rounds (no early stopping on the evaluation fold)
  test    = average of the five fold models on row42_test + test features
The full-row F1 is then computed with the fixed-900-round run model (outputs/rounds42).

Competition data only; nothing is uploaded.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from compare_context import Evaluator, f1_counts
from regime_features import NAMES as REGIME_NAMES, regime_features
from rule_features import rule_rows
from train_runs import log

KEY = ["building_id", "meter"]


def rule_gaps(cache, part):
    f = pl.read_parquet(cache / f"feat_{part}.parquet", columns=KEY + ["timestamp"])
    f = f.with_columns(ra=pl.Series(rule_rows(cache, part)), i=pl.int_range(pl.len()).over(KEY))
    f = f.with_columns(last=pl.when(pl.col("ra")).then(pl.col("i")).forward_fill().over(KEY),
                       nxt=pl.when(pl.col("ra")).then(pl.col("i")).backward_fill().over(KEY))
    gp = (pl.col("i") - pl.col("last")).cast(pl.Float32)
    gn = (pl.col("nxt") - pl.col("i")).cast(pl.Float32)
    return f.select(gp.alias("ra_gap_prev"), gn.alias("ra_gap_next")).to_numpy()


def expand_with_row(ev, p_run, row, part="train"):
    """Evaluator.expand with a caller-supplied row-model vector (same 0.9/0.1 blend, smoothing, rule A)."""
    ids, glow, rule, _ = ev.setup(part)
    suffix = "tr" if part == "train" else "te"
    rk, selected = ev.d[f"run_{suffix}"], ev.d[f"sel_{suffix}"]
    allrun = np.full(int(rk.max()) + 1, np.nan)
    allrun[selected] = p_run
    p = np.where(np.isfinite(allrun[rk]), .9 * allrun[rk] + .1 * row, row)
    mean = np.bincount(ids, weights=p) / np.bincount(ids)
    p = np.where(glow, .85 * p + .15 * mean[ids], p)
    p[rule] = 1
    return p


def matrix(cache, part, row_p):
    f = pl.read_parquet(cache / f"feat_{part}.parquet", columns=KEY + ["timestamp", "meter_reading", "is_zero"])
    rg = regime_features(f.select(KEY + ["timestamp", "meter_reading"])).to_numpy()
    lg = np.log(np.clip(row_p, 1e-6, 1 - 1e-6) / (1 - np.clip(row_p, 1e-6, 1 - 1e-6)))
    X = np.c_[lg, rg, rule_gaps(cache, part), f["meter"].to_numpy(), f["is_zero"].to_numpy()].astype(np.float32)
    names = ["row42_logit"] + REGIME_NAMES + ["ra_gap_prev", "ra_gap_next", "meter", "is_zero"]
    return X, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/singles42"))
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(args.cache, Path("outputs/row42"))
    d = ev.d
    single_tr = (d["len_tr"][d["run_tr"]] == 1) & ~rule_rows(args.cache, "train")
    single_te = (d["len_te"][d["run_te"]] == 1) & ~rule_rows(args.cache, "test")
    _, _, _, row_tr = ev.setup("train")
    _, _, _, row_te = ev.setup("test")
    Xtr, names = matrix(args.cache, "train", row_tr)
    Xte, _ = matrix(args.cache, "test", row_te)
    log(f"singles train {single_tr.sum():,} (pos {int(ev.y[single_tr].sum()):,}), test {single_te.sum():,}")
    y, fold = ev.y.astype(float), ev.fold
    params = dict(objective="binary", learning_rate=.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=.8,
                  bagging_fraction=.8, bagging_freq=1, lambda_l2=10, verbosity=-1, num_threads=args.threads, seed=7)
    oof = row_tr.copy()
    test = np.zeros(len(row_te))
    idx_tr, idx_te = np.where(single_tr)[0], np.where(single_te)[0]
    for k in range(5):
        tr, va = idx_tr[fold[idx_tr] != k], idx_tr[fold[idx_tr] == k]
        bst = lgb.train(params, lgb.Dataset(Xtr[tr], label=y[tr], feature_name=names, categorical_feature=["meter"]),
                        num_boost_round=args.rounds)
        oof[va] = bst.predict(Xtr[va])
        test[idx_te] += bst.predict(Xte[idx_te]) / 5
        log(f"fold {k}: singles AP row42 {average_precision_score(y[va], row_tr[va]):.4f} -> "
            f"stage2 {average_precision_score(y[va], oof[va]):.4f}")
    ap_old = average_precision_score(y[idx_tr], row_tr[idx_tr])
    ap_new = average_precision_score(y[idx_tr], oof[idx_tr])
    log(f"all singles AP: row42 {ap_old:.4f} -> stage2 {ap_new:.4f}")
    imp = dict(zip(names, bst.feature_importance("gain").round(1).tolist()))
    # full-row F1 with the fixed-900 run model; only the row input of single rows changes
    run = np.mean([np.load(f"outputs/rounds42/oof_r900_ms{s}.npy") for s in (17, 1)], axis=0).astype(float)
    old = expand_with_row(ev, run, row_tr)
    assert np.allclose(old, ev.expand(run))       # identical to the standard expansion
    new = expand_with_row(ev, run, oof)           # singles are never inside a selected run
    report = {}
    for name, p in (("fixed900", old), ("fixed900+singles_stage2", new)):
        m, c, cc = ev.metrics(p)
        report[name] = (m, c, cc)
        print(f"{name:26s} F1 {m['f1']:.5f} cross {m['cross_threshold_f1']:.5f} resAP {m['residual_ap']:.5f} "
              f"folds {np.round(m['folds'], 4).tolist()}", flush=True)
    (m0, c0, cc0), (m1, c1, cc1) = report["fixed900"], report["fixed900+singles_stage2"]
    dg = f1_counts(c1[:, ev.draws].sum(axis=2)) - f1_counts(c0[:, ev.draws].sum(axis=2))
    dc = f1_counts(cc1[:, ev.draws].sum(axis=2)) - f1_counts(cc0[:, ev.draws].sum(axis=2))
    print(f"paired delta global {np.round(np.quantile(dg, [.025, .5, .975]), 4).tolist()} "
          f"cross {np.round(np.quantile(dc, [.025, .5, .975]), 4).tolist()}")
    np.save(args.out / "singles_oof_row.npy", oof.astype(np.float32))
    np.save(args.out / "singles_test_row.npy", test.astype(np.float32))
    (args.out / "singles.json").write_text(json.dumps(dict(ap_row42=ap_old, ap_stage2=ap_new, importance=imp,
        f1=dict(base=m0["f1"], new=m1["f1"]), cross=dict(base=m0["cross_threshold_f1"], new=m1["cross_threshold_f1"]),
        delta_global_95=np.quantile(dg, [.025, .5, .975]).tolist(),
        delta_cross_95=np.quantile(dc, [.025, .5, .975]).tolist()), indent=2))


if __name__ == "__main__":
    main()
