"""Boosting rounds of the ROW model (row42), the only predictor of single-row runs.

row42 (run_research.ps1: train.py --leaves 63 --min-leaf 300 --patience 150) early-stops every fold on the
fold's binary log-loss (best iterations 83/174/128/123/274) and the test model is a full refit for
mean*1.1 = 172 rounds. The run model had the same pattern and gained when moved to fixed rounds
(docs/research_20261118_critique.md 4.1); this script repeats that study for the row model.

Phase 1: the five fold models of row42 (identical data, keep-mask, weights, params, threads) are trained to
max(ROUNDS) rounds; OOF is read out at every round count and at each fold's early-stopping iteration
(must reproduce outputs/row42/row42_oof.npy exactly). Phase 2: test predictions = average of the five fold
models, each fed TE built from ITS OWN training buildings (fold-consistent, see consistency_study.py).

Outputs: outputs/rowrounds42/r{R}/row42_{oof,test}.npy (+ fold/y/row_id), usable as an Evaluator row dir.
`--evaluate` (after the main run): full-row OOF of the 900-round run model with each row model, paired
building bootstrap vs row42 -> outputs/rowrounds42/evaluate.json; also writes the fold-consistent run-model
test vectors outputs/consistency42/test_cons_ms{17,1}.npy for export_candidate.py.
Competition data only; nothing is uploaded.
"""
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from train import NON_FEATURES, CATEGORICAL, TargetEncoder, load_matrix, make_folds
from train_runs import log

ROUNDS = (100, 200, 400, 700, 1000)
OUT = Path("outputs/rowrounds42")
CACHE = Path("cache")
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.6,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255, num_threads=16, verbose=-1,
              seed=42, cat_smooth=10, max_cat_to_onehot=32, metric="binary_logloss")
BEST = [83, 174, 128, 123, 274]       # row42_cv.json best_iters


def staged(bst, X, rows, stops, chunk=400_000):
    """Probabilities of X[rows] after each number of rounds in `stops` (raw scores accumulated segment by
    segment, rows predicted in chunks so no full copy of X[rows] is made)."""
    out = {r: np.empty(len(rows)) for r in stops}
    for s in range(0, len(rows), chunk):
        xb = X[rows[s:s + chunk]]
        raw, prev = np.zeros(len(xb)), 0
        for r in sorted(stops):
            raw += bst.predict(xb, start_iteration=prev, num_iteration=r - prev, raw_score=True)
            out[r][s:s + chunk], prev = 1 / (1 + np.exp(-raw)), r
        del xb
    return out


def fill_te(X, ci, names, res):
    for n in names:
        X[:, ci[n]] = res[n]


def evaluate():
    """Full-row OOF with the 900-round run model and each row model; paired building bootstrap vs row42."""
    from sklearn.metrics import average_precision_score
    from compare_context import Evaluator, f1_counts
    from train import run_smooth
    ev = Evaluator(CACHE, Path("outputs/row42"))
    d, y = ev.d, ev.y
    run = np.mean([np.load(f"outputs/rounds42/oof_r900_ms{s}.npy") for s in (17, 1)], axis=0).astype(float)
    ids, glow, rule, _ = ev.setup("train")
    singles = (d["len_tr"][d["run_tr"]] == 1) & ~rule
    m0, c0, cc0 = ev.metrics(ev.expand(run))

    def paired(c, ref):
        dl = f1_counts(c[:, ev.draws].sum(axis=2)) - f1_counts(ref[:, ev.draws].sum(axis=2))
        return np.round(np.quantile(dl, [.025, .5, .975]), 5).tolist()

    rep = {}
    for name, path in [("early_stop(row42)", Path("outputs/row42/row42_oof.npy"))] + \
                      [(f"fixed_{r}", OUT / f"r{r}" / "row42_oof.npy") for r in ROUNDS]:
        raw = np.load(path).astype(float)
        ev.parts["train"] = (ids, glow, rule, run_smooth(raw, d["run_tr"]))
        m, c, cc = ev.metrics(ev.expand(run))
        rep[name] = dict(f1=m["f1"], threshold=m["threshold"], cross=m["cross_threshold_f1"],
                         residual_ap=m["residual_ap"], residual_f1=m["residual_f1"],
                         singles_ap=float(average_precision_score(y[singles], raw[singles])),
                         singles_positives=int(y[singles].sum()),
                         global_paired=paired(c, c0), cross_paired=paired(cc, cc0))
        print(name, json.dumps(rep[name]), flush=True)
    (OUT / "evaluate.json").write_text(json.dumps(rep, indent=2))
    for s in (17, 1):     # fold-consistent run-model test vectors for export_candidate.py
        t = np.load(f"outputs/consistency42/test_fold_folds_ms{s}.npy").mean(axis=0)
        np.save(f"outputs/consistency42/test_cons_ms{s}.npy", t.astype(np.float32))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ftr, fte = CACHE / "feat_train.parquet", CACHE / "feat_test.parquet"
    base_cols = [c for c in pl.read_parquet_schema(ftr) if c not in NON_FEATURES]
    keys = ["building_id", "meter", "site_id", "timestamp", "is_zero", "run_id"]
    k_tr = pl.read_parquet(ftr, columns=keys + ["anomaly"])
    k_te = pl.read_parquet(fte, columns=keys + ["row_id"])
    y = k_tr["anomaly"].to_numpy().astype(np.int8)
    enc = TargetEncoder(k_tr.drop("anomaly"), k_te.drop("row_id"))
    te_names = enc.names()
    names = base_cols + te_names
    ci = {c: j for j, c in enumerate(names)}
    cat = [ci[c] for c in CATEGORICAL if c in ci]
    run_tr = k_tr.select(pl.struct(["building_id", "meter", "run_id"]).rank("dense") - 1).to_series().to_numpy()
    run_te = k_te.select(pl.struct(["building_id", "meter", "run_id"]).rank("dense") - 1).to_series().to_numpy()
    fold_of = make_folds(k_tr.select(["building_id", "site_id"]).unique(), 5, 42)
    fold = np.array([fold_of[int(b)] for b in k_tr["building_id"].to_numpy()], dtype=np.int8)
    assert np.array_equal(fold, np.load("outputs/row42/fold.npy"))

    X = np.empty((k_tr.height, len(names)), np.float32)
    load_matrix(ftr, base_cols, X)
    easy = (X[:, ci["is_zero"]] == 0) & (X[:, ci["run_len"]] == 1)
    rng = np.random.default_rng(42)
    keep = (~easy) | (y == 1) | (rng.random(len(y)) < 0.3)
    w = np.where(easy & (y == 0), 1.0 / 0.3, 1.0).astype(np.float32)
    log(f"train matrix {X.shape}; kept {keep.mean():.3f}")

    stops = sorted(set(ROUNDS) | set(BEST))
    oof = {r: np.zeros(len(y)) for r in stops}
    for k in range(5):
        va, trm = fold == k, fold != k
        loo, full = enc.transform(y, trm, rows_loo=np.where(trm)[0], rows_full=np.where(va)[0])
        TargetEncoder.add_run_means(loo, run_tr[trm])
        TargetEncoder.add_run_means(full, run_tr[va])
        for n in te_names:
            X[trm, ci[n]] = loo[n]
            X[va, ci[n]] = full[n]
        del loo, full
        tr_idx = np.where(trm & keep)[0]
        dtr = lgb.Dataset(X[tr_idx], label=y[tr_idx], weight=w[tr_idx], feature_name=names,
                          categorical_feature=cat, free_raw_data=True)
        bst = lgb.train(PARAMS, dtr, num_boost_round=max(ROUNDS))
        bst.save_model(str(OUT / f"fold{k}.txt"))
        va_idx = np.where(va)[0]
        for r, p in staged(bst, X, va_idx, stops).items():
            oof[r][va_idx] = p
        del dtr, bst
        gc.collect()
        log(f"fold {k} trained")
    ref = np.load("outputs/row42/row42_oof.npy")
    repro = np.zeros(len(y))
    for k in range(5):
        repro[fold == k] = oof[BEST[k]][fold == k]
    check = float(np.abs(repro - ref).max())
    log(f"reproduction of row42 OOF at the early-stopping iterations: max abs diff {check:.2e}")
    del X
    gc.collect()

    Xt = np.empty((k_te.height, len(names)), np.float32)
    load_matrix(fte, base_cols, Xt)
    test = {r: np.zeros(k_te.height) for r in ROUNDS}
    for k in range(5):
        _, full = enc.transform(y, fold != k, rows_loo=None, rows_full=np.arange(k_te.height), te_rows=True)
        TargetEncoder.add_run_means(full, run_te)
        fill_te(Xt, ci, te_names, full)
        del full
        bst = lgb.Booster(model_file=str(OUT / f"fold{k}.txt"))
        for r, p in staged(bst, Xt, np.arange(k_te.height), ROUNDS).items():
            test[r] += p / 5
        del bst
        gc.collect()
        log(f"test fold {k} done")
    for r in ROUNDS:
        d = OUT / f"r{r}"
        d.mkdir(exist_ok=True)
        np.save(d / "row42_oof.npy", oof[r].astype(np.float32))
        np.save(d / "row42_test.npy", test[r].astype(np.float32))
        np.save(d / "fold.npy", fold)
        np.save(d / "y.npy", y)
        np.save(d / "row_id.npy", k_te["row_id"].to_numpy())
    (OUT / "rows.json").write_text(json.dumps(dict(rounds=ROUNDS, best_iters=BEST, reproduction_max_abs=check,
                                                   params=PARAMS), indent=2))
    log("done")


if __name__ == "__main__":
    import sys
    evaluate() if "--evaluate" in sys.argv else main()
