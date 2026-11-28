"""Run-level adversarial validation: which TEST runs look unlike any training run?

The label-free expected-F1 check (src/expected_f1.py) says the OOF -> Public gap must come from
CONFIDENT errors, i.e. p(y | x) differs on test buildings. Confident errors are most likely where the
model extrapolates: test runs in regions of feature space with little training support.

Classifier train-run (0) vs test-run (1) on BEHAVIOURAL run features only (no site / building metadata,
no target encoding, no calendar position), LightGBM, building-grouped 5-fold CV so that buildings cannot
be memorised. Every run gets an out-of-fold "test-likeness" score. Reported: AUC, top features, and the
test series holding the most rows in highly test-like runs (score >= the 99th percentile of the scores of
TRAIN runs), with the main model's prediction for them.

The earlier row-level check (AUC 0.40) mixed rows of the same run and is not comparable.
Competition data only; nothing is uploaded.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from context_features import NAMES as CONTEXT_NAMES
from explore_robust import Data
from feature_audit import CAL, META, family
from regime_features import NAMES as REGIME_NAMES
from rule_features import NAMES as RULE_NAMES
from train_runs import log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/adversarial42"))
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    D = Data(args.cache, 42)
    base = [n for n in D.d["feat_names"] if not n.startswith("te_")]
    names = base + list(RULE_NAMES) + CONTEXT_NAMES + list(REGIME_NAMES)
    keep = [i for i, n in enumerate(names) if n not in META and n not in CAL]
    f = D.feat
    Xtr = np.c_[D.d["Xb_tr"], f["rule_tr"], f["context_tr"], f["regime_tr"]][:, keep]
    Xte = np.c_[D.d["Xb_te"], f["rule_te"], f["context_te"], f["regime_te"]][:, keep]
    names = [names[i] for i in keep]
    runs_te = pl.read_parquet(args.cache / "feat_test.parquet", columns=["building_id", "meter", "run_id"]) \
        .unique().sort(["building_id", "meter", "run_id"])
    b_te = runs_te["building_id"].to_numpy()[D.d["sel_te"]]
    m_te = runs_te["meter"].to_numpy()[D.d["sel_te"]]
    L_te = D.d["len_te"][D.d["sel_te"]].astype(float)
    X = np.r_[Xtr, Xte]
    y = np.r_[np.zeros(len(Xtr)), np.ones(len(Xte))]
    L = np.r_[D.L, L_te]
    groups = np.r_[D.building, b_te]
    ub = np.unique(groups)
    fold_of = dict(zip(ub, np.random.default_rng(42).permutation(len(ub)) % 5))
    fold = np.array([fold_of[g] for g in groups])
    score = np.zeros(len(y))
    gain = np.zeros(len(names))
    params = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=.7,
                  bagging_fraction=.8, bagging_freq=1, lambda_l2=10, verbosity=-1, num_threads=args.threads, seed=3)
    for k in range(5):
        tr, va = fold != k, fold == k
        bst = lgb.train(params, lgb.Dataset(X[tr], label=y[tr], weight=np.sqrt(L[tr]), feature_name=names),
                        num_boost_round=300)
        score[va] = bst.predict(X[va])
        gain += bst.feature_importance("gain")
        log(f"fold {k}: AUC {roc_auc_score(y[va], score[va], sample_weight=np.sqrt(L[va])):.4f}")
    auc_w = roc_auc_score(y, score, sample_weight=np.sqrt(L))
    auc_rows = roc_auc_score(y, score, sample_weight=L)
    top = np.argsort(-gain)[:15]
    s_tr, s_te = score[:len(Xtr)], score[len(Xtr):]
    cut = np.quantile(s_tr, .99)
    hi = s_te >= cut
    p_te = np.mean([np.load(f"outputs/rounds42/test_r900_ms{s}.npy") for s in (17, 1)], axis=0)
    ra_te = f["rule_te"][:, 0] > 0
    df = pl.DataFrame(dict(building_id=b_te, meter=m_te, L=L_te, s=s_te, p=p_te, ra=ra_te, hi=hi))
    by = df.filter(pl.col("hi")).group_by(["building_id", "meter"]).agg(
        rows=pl.col("L").sum(), runs=pl.len(), mean_p=(pl.col("p") * pl.col("L")).sum() / pl.col("L").sum(),
        rows_pred_pos=pl.col("L").filter(pl.col("p") >= .2387).sum(), rule_rows=pl.col("L").filter(pl.col("ra")).sum()
    ).sort("rows", descending=True)
    rep = dict(auc_sqrtL=auc_w, auc_rows=auc_rows, top_features=[(names[i], family(names[i]), float(gain[i])) for i in top],
               cut_train_q99=float(cut), test_rows_highly_test_like=float(L_te[hi].sum()),
               train_rows_above_cut=float(D.L[s_tr >= cut].sum()), top_series=by.head(25).to_dicts())
    print(f"AUC (weight sqrt L) {auc_w:.4f}; AUC (weight rows) {auc_rows:.4f}")
    print("top features:", "; ".join(f"{names[i]} ({family(names[i])})" for i in top))
    print(f"test rows in runs above the train 99th-percentile score: {L_te[hi].sum():,.0f} "
          f"(train rows above it: {D.L[s_tr >= cut].sum():,.0f})")
    print(by.head(25))
    np.save(args.out / "score_test_runs.npy", s_te.astype(np.float32))
    np.save(args.out / "score_train_runs.npy", s_tr.astype(np.float32))
    (args.out / "adversarial.json").write_text(json.dumps(rep, indent=2, default=float))


if __name__ == "__main__":
    main()
