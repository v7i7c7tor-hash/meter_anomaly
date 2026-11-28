"""Critique round 6: target encoding computed on the rows the model actually decides (non-rule-A rows).

Finding (docs/research_20261120_critique6.md): 67.7% of the training positives are rule-A rows, which are
forced to 1 after prediction anyway. The seven TE features (anomaly rate of OTHER training buildings at the same
site / meter / hour / day / month) are computed on ALL rows, so for the runs the model has to decide (non-rule
runs) they mostly measure "how many peers are inside a long zero run" - a label-free fact already given by the
peer_ra / sync features - instead of the annotators' discretionary decisions. Univariate, row-weighted, on
validation runs: te_smt AUC 0.651 (all rows) vs 0.760 (non-rule rows only); on non-rule zero runs >= 48 rows the
all-row TE is INVERTED (AUC 0.39), the residual one is not (0.52-0.71).

RESULT: rejected. Every residual variant is worse on both building splits (F1 -0.002..-0.009, residual AP
-0.005..-0.012); small-pool gating of the all-row TE is a no-op (-0.0012, CI incl. 0). Non-rule positives sit
in few buildings, so the residual TE mostly copies 1-2 buildings' labelling convention (pseudo-replication);
the model already separates the rule-A part with peer_ra / sync_*. Kept as a documented negative result.

"Residual TE" = the same TargetEncoder fitted on training-fold rows that are NOT rule A (leave-own-building-out
for training runs, full pool for validation runs, fold-consistent pools for test as in consistency_study.py).

  build    residual TE for fold seeds 42 and 137 (+ fold-consistent all-row TE for the 137 test runs)
           -> outputs/residual_te/res_te_s{split}.npz
  train    900-round "regularized" run model (params of explore_robust, seeds 17 / 1) with
             add      = current features + 14 residual TE columns (nr_te_*)
             replace  = residual TE columns instead of the all-row TE columns
             addg     = add, residual TE blanked where the site x meter pool has < 8 other buildings
             gate     = current features, all-row TE blanked where the pool has < 4 buildings
           on both building splits (--splits / --configs / --seeds select a subset; every fold model is
           saved under outputs/residual_te/parts/, so an interrupted run resumes); split-42 models also
           predict test with fold-consistent TE.
  report   full-row metrics (Evaluator: 10% row42, low-segment smoothing, rule A forced), paired building
           bootstrap vs the 900-round baseline of the same split, threshold plateau / cliff, the long non-rule
           zero-run AUC, test positives -> outputs/residual_te/report.json

Run from the project root:  $env:PYTHONPATH="src"; python -X utf8 src/residual_te.py build train report
Competition data only; nothing is uploaded.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from compare_context import Evaluator, counts, f1_counts
from explore_robust import Data, params_for
from rule_features import rule_rows
from train import TargetEncoder
from train_runs import te_to_runs, log

ROUNDS, SEEDS, THREADS, SPLITS = 900, (17, 1), 12, (42, 137)
CACHE, OUT = Path("cache"), Path("outputs/residual_te")
KEYS = ["building_id", "meter", "site_id", "timestamp", "is_zero"]
CONFIGS = ("add", "replace", "addg", "gate")
GATE_RES, GATE_ALL = 8, 4      # from the pool-size table, chosen after seeing add / replace on split 42
BASE_OOF = {42: "outputs/rounds42/oof_r900_ms{}.npy", 137: "outputs/consistency42/split137_ms{}.npy"}
BASE_TEST = "outputs/consistency42/test_cons_ms{}.npy"     # fold-consistent test of the current candidate


# --------------------------------------------------------------------------- build
def part_build(_):
    k_tr = pl.read_parquet(CACHE / "feat_train.parquet", columns=KEYS)
    k_te = pl.read_parquet(CACHE / "feat_test.parquet", columns=KEYS)
    enc = TargetEncoder(k_tr, k_te)
    names = [n for n in enc.names() if not n.startswith("r")]
    ra = rule_rows(CACHE, "train")
    n_te_rows = k_te.height
    del k_tr, k_te
    for split in SPLITS:
        d = np.load(CACHE / f"runs_min2_f5_s{split}.npz", allow_pickle=True)
        y, fold_row = d["y"], d["fold_row"]
        run_tr, run_te, sel_tr, sel_te = d["run_tr"], d["run_te"], d["sel_tr"], d["sel_te"]
        R_tr, R_te = len(d["len_tr"]), len(d["len_te"])
        assert [str(n) for n in d["feat_names"]][-14:] == names
        tr = np.full((5, len(sel_tr), len(names)), np.nan, np.float32)
        te = np.full((5, len(sel_te), len(names)), np.nan, np.float32)
        te_all = np.full((5, len(sel_te), len(names)), np.nan, np.float32)   # all-row TE, fold-consistent
        all_te_rows = np.arange(n_te_rows)
        for k in range(5):
            trm, va = np.where(fold_row != k)[0], np.where(fold_row == k)[0]
            fit = (fold_row != k) & ~ra
            loo, full = enc.transform(y, fit, rows_loo=trm, rows_full=va)
            te_to_runs(loo, names, trm, run_tr, R_tr, sel_tr, tr[k])
            te_to_runs(full, names, va, run_tr, R_tr, sel_tr, tr[k])
            _, full = enc.transform(y, fit, rows_loo=None, rows_full=all_te_rows, te_rows=True)
            te_to_runs(full, names, all_te_rows, run_te, R_te, sel_te, te[k])
            if split != 42:      # split 42 already has it (outputs/consistency42/te_test_folds.npy)
                _, full = enc.transform(y, fold_row != k, rows_loo=None, rows_full=all_te_rows, te_rows=True)
                te_to_runs(full, names, all_te_rows, run_te, R_te, sel_te, te_all[k])
            del loo, full
            gc.collect()
            log(f"split {split} fold {k}: residual TE built")
        if split == 42:
            te_all = np.load("outputs/consistency42/te_test_folds.npy")
        np.savez(OUT / f"res_te_s{split}.npz", train=tr, test=te, test_all=te_all, names=np.array(names))
        del d, tr, te, te_all
        gc.collect()


def load_res(split):
    z = np.load(OUT / f"res_te_s{split}.npz")
    return z["train"], z["test"], z["test_all"], [str(n) for n in z["names"]]


# --------------------------------------------------------------------------- train
def design(D, config, te_all, te_res, part="tr"):
    """Feature matrix and names for a config; te_* are run-level TE blocks for the matching part."""
    f, d = D.feat, D.d
    nb = d[f"Xb_{part}"].shape[1]
    base_names = D.names[:nb]
    te_names = D.names[nb:nb + 14]
    rest_names = D.names[nb + 14:]
    rest = np.c_[f[f"rule_{part}"], f[f"context_{part}"], f[f"regime_{part}"]]
    rte_names = ["nr_" + n for n in te_names]        # nr_te_smt, nr_te_smt_n, ...
    rates = [i for i, n in enumerate(te_names) if not n.endswith("_n")]
    pool = np.nan_to_num(te_all[:, te_names.index("te_smt_n")])   # other training buildings, same site x meter
    if config == "gate":        # all-row TE blanked where the peer pool is too small to carry a shared event
        te = te_all.copy()
        te[np.ix_(pool < GATE_ALL, rates)] = np.nan
        return np.c_[d[f"Xb_{part}"], te, rest], base_names + te_names + rest_names
    if config == "addg":        # residual TE only where the pool is large enough (AUC 0.70 -> 0.81 at > 15)
        te_res = te_res.copy()
        te_res[np.ix_(pool < GATE_RES, rates)] = np.nan
        config = "add"
    if config == "add":
        return np.c_[d[f"Xb_{part}"], te_all, rest, te_res], base_names + te_names + rest_names + rte_names
    return np.c_[d[f"Xb_{part}"], te_res, rest], base_names + rte_names + rest_names


def part_train(args):
    """Resumable: every fold model is saved as outputs/residual_te/parts/<tag>_k<k>.npz."""
    (OUT / "parts").mkdir(exist_ok=True)
    for split in args.splits:
        D = Data(CACHE, split)
        res_tr, res_te, all_te, _ = load_res(split)
        for config in args.configs:
            for seed in args.seeds:
                tag = f"{config}_s{split}_ms{seed}"
                if (OUT / f"oof_{tag}.npy").exists():
                    log(f"skip {tag}")
                    continue
                oof = np.zeros(len(D.y))
                test = np.zeros((5, len(D.d["sel_te"])), np.float32)
                for k in range(5):
                    part = OUT / "parts" / f"{tag}_k{k}.npz"
                    va = D.fold == k
                    if part.exists():
                        z = np.load(part)
                        oof[va], test[k] = z["oof"], z["test"]
                        log(f"{tag} fold {k} loaded")
                        continue
                    X, names = design(D, config, D.d["te_folds"][k], res_tr[k])
                    cat = [names.index(c) for c in ("site_id", "meter", "use_id")]
                    tr = np.where(D.fold != k)[0]
                    dt = lgb.Dataset(X[tr], label=D.y[tr], weight=D.w[tr], feature_name=names,
                                     categorical_feature=cat, free_raw_data=True)
                    bst = lgb.train(params_for(seed, THREADS), dt, num_boost_round=ROUNDS)
                    oof[va] = bst.predict(X[va])
                    del X, dt
                    Xt, _ = design(D, config, all_te[k], res_te[k], "te")
                    test[k] = bst.predict(Xt)
                    if seed == SEEDS[0] and k == 0:
                        imp = dict(zip(names, bst.feature_importance("gain")))
                        tot = sum(imp.values())
                        top = sorted(((v / tot, n) for n, v in imp.items() if "te_" in n), reverse=True)[:10]
                        log(f"{tag} fold 0 TE gain shares: {[(n, round(v, 4)) for v, n in top]}")
                    del Xt, bst
                    gc.collect()
                    np.savez(part, oof=oof[va].astype(np.float32), test=test[k])
                    log(f"{tag} fold {k} done")
                np.save(OUT / f"oof_{tag}.npy", oof.astype(np.float32))
                np.save(OUT / f"test_folds_{tag}.npy", test)
        del D
        gc.collect()


# --------------------------------------------------------------------------- report
def f1_curve(y, p, grid):
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp, pos = np.cumsum(ys), ys.sum()
    out = []
    for t in grid:
        k = np.searchsorted(-ps, -t, side="right")       # rows with p >= t
        out.append(2 * tp[k - 1] / (k + pos) if k else 0.)
    return np.array(out)


def plateau(y, p, t_opt, f_opt):
    grid = np.round(np.arange(.10, .501, .0025), 4)
    f = f1_curve(y, p, grid)
    near = grid[f >= f_opt - .001]
    above = grid[(grid > t_opt) & (f < f_opt - .005)]
    below = grid[(grid < t_opt) & (f < f_opt - .005)]
    return dict(plateau_lo=float(near.min()) if len(near) else None, plateau_hi=float(near.max()) if len(near) else None,
                cliff_above=float(above.min() - t_opt) if len(above) else None,
                cliff_below=float(t_opt - below.max()) if len(below) else None)


def part_report(_):
    ev = Evaluator(CACHE, Path("outputs/row42"))
    y = ev.y
    D = Data(CACHE, 42)
    Lr, ysoft = D.L, D.y
    zero = D.d["Xb_tr"][:, D.names.index("is_zero")] > .5
    long_amb = ~D.ra & zero & (Lr >= 48)
    rep = {}

    def paired(c, ref):
        dlt = f1_counts(c[:, ev.draws].sum(axis=2)) - f1_counts(ref[:, ev.draws].sum(axis=2))
        return np.quantile(dlt, [.025, .5, .975]).tolist() + [float(np.mean(dlt > 0))]

    test_rows = {}
    for split in SPLITS:
        base_run = np.mean([np.load(BASE_OOF[split].format(s)) for s in SEEDS], axis=0).astype(float)
        bm, bc, bcc = ev.metrics(ev.expand(base_run))
        bm.update(plateau(y, ev.expand(base_run), bm["threshold"], bm["f1"]))
        bm["long_ambiguous_auc"] = float(roc_auc_score(ysoft[long_amb] > .5, base_run[long_amb], sample_weight=Lr[long_amb]))
        rep[f"base_s{split}"] = bm
        log(f"base s{split}: F1 {bm['f1']:.5f} th {bm['threshold']:.4f} cross {bm['cross_threshold_f1']:.5f} "
            f"resAP {bm['residual_ap']:.5f} longAUC {bm['long_ambiguous_auc']:.4f}")
        for config in CONFIGS:
            files = [OUT / f"oof_{config}_s{split}_ms{s}.npy" for s in SEEDS]
            if not all(f.exists() for f in files):
                continue
            run_p = np.mean([np.load(f) for f in files], axis=0).astype(float)
            p = ev.expand(run_p)
            m, c, cc = ev.metrics(p)
            m.update(plateau(y, p, m["threshold"], m["f1"]))
            m["global_paired_delta_95_frac"] = paired(c, bc)
            m["cross_paired_delta_95_frac"] = paired(cc, bcc)
            m["long_ambiguous_auc"] = float(roc_auc_score(ysoft[long_amb] > .5, run_p[long_amb],
                                                          sample_weight=Lr[long_amb]))
            m["seed_f1"] = [ev.metrics(ev.expand(np.load(f).astype(float)))[0]["f1"] for f in files]
            rep[f"{config}_s{split}"] = m
            log(f"{config} s{split}: F1 {m['f1']:.5f} th {m['threshold']:.4f} cross {m['cross_threshold_f1']:.5f} "
                f"resAP {m['residual_ap']:.5f} longAUC {m['long_ambiguous_auc']:.4f} "
                f"dG {np.round(m['global_paired_delta_95_frac'], 4).tolist()} "
                f"dX {np.round(m['cross_paired_delta_95_frac'], 4).tolist()} seeds {np.round(m['seed_f1'], 5).tolist()} "
                f"plateau [{m['plateau_lo']}, {m['plateau_hi']}] cliff+{m['cliff_above']}")
            if split == 42:
                tf = [OUT / f"test_folds_{config}_s42_ms{s}.npy" for s in SEEDS]
                pt = ev.expand(np.mean([np.load(f).mean(0) for f in tf], axis=0).astype(float), "test")
                test_rows[config] = (pt, m["threshold"])
    # test: compare with the current candidate (same procedure, fold-consistent TE)
    base_t = ev.expand(np.mean([np.load(BASE_TEST.format(s)) for s in SEEDS], axis=0).astype(float), "test")
    th0 = rep["base_s42"]["threshold"]
    b = base_t >= th0
    k_te = pl.read_parquet(CACHE / "feat_test.parquet", columns=["building_id", "meter"])
    series = k_te["building_id"].to_numpy() * 10 + k_te["meter"].to_numpy()
    for config, (pt, th) in test_rows.items():
        a = pt >= th
        flip = a != b
        su, sc = np.unique(series[flip], return_counts=True)
        top = sorted(zip(sc.tolist(), su.tolist()), reverse=True)[:10]
        rep[f"{config}_s42"]["test"] = dict(positives=int(a.sum()), base_positives=int(b.sum()),
                                            added=int((a & ~b).sum()), removed=int((b & ~a).sum()),
                                            top_series=[dict(series=int(s), rows=int(c)) for c, s in top])
        log(f"test {config}: {json.dumps(rep[f'{config}_s42']['test'])}")
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["build", "train", "report"])
    ap.add_argument("--splits", nargs="+", type=int, default=list(SPLITS))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in args.parts:
        log(f"=== {p}")
        dict(build=part_build, train=part_train, report=part_report)[p](args)


if __name__ == "__main__":
    main()
