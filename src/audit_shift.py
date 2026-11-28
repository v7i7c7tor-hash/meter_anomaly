"""Can label-free series features distinguish train from test buildings?"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/shift_audit.json"))
    args = ap.parse_args()
    keys = ["building_id", "meter"]
    cols = ["site_id", "use_id", "log_sqft", "year_built", "floor_count", "s_n", "s_zero",
            "s_flat", "s_long24", "s_lr_mean", "s_lr_std", "s_nuniq", "s_t0", "s_t1", "s_low",
            "s_tcorr", "s_warm_cold", "s_zero_warm", "s_zero_cold"]
    tables = []
    for domain, part in enumerate(("train", "test")):
        f = pl.read_parquet(args.cache / f"feat_{part}.parquet", columns=keys + cols + ["month", "is_zero", "lr_norm"])
        agg = [pl.col(c).first() for c in cols]
        for m in range(1, 13):
            mask = pl.col("month") == m
            agg += [pl.col("is_zero").filter(mask).mean().alias(f"zero_month{m}"),
                    pl.col("lr_norm").filter(mask).median().alias(f"level_month{m}")]
        tables.append(f.group_by(keys).agg(agg).with_columns(domain=pl.lit(domain)))
    table = pl.concat(tables).sort(keys)
    feats = [c for c in table.columns if c not in ("building_id", "domain")]
    X = table.select(feats).to_numpy().astype(np.float32)
    y, groups = table["domain"].to_numpy(), table["building_id"].to_numpy()
    _, gi = np.unique(groups, return_inverse=True)
    weights = 1 / np.bincount(gi)[gi]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    p = np.zeros(len(y))
    importances = np.zeros(len(feats))
    scores = []
    for tr, va in folds.split(X, y, groups):
        model = lgb.LGBMClassifier(n_estimators=120, learning_rate=.03, num_leaves=7,
                                  min_child_samples=25, reg_lambda=10, colsample_bytree=.7,
                                  random_state=42, n_jobs=2, verbosity=-1)
        model.fit(X[tr], y[tr], sample_weight=weights[tr], feature_name=feats,
                  categorical_feature=[feats.index(c) for c in ("meter", "site_id", "use_id")])
        p[va] = model.predict_proba(X[va])[:, 1]
        importances += model.booster_.feature_importance("gain")
        scores.append(float(roc_auc_score(y[va], p[va], sample_weight=weights[va])))
    result = dict(auc=float(roc_auc_score(y, p, sample_weight=weights)), fold_auc=scores,
                  buildings=int(len(np.unique(groups))), series=len(y),
                  top_features=sorted(zip(feats, importances.tolist()), key=lambda t: -t[1])[:15],
                  scope="Building-grouped domain classification, equal weight per building; no anomaly labels used",
                  caveat="AUC near 0.5 only means this classifier did not detect shift; it cannot rule out conditional label shift.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
