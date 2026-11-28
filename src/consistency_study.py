"""Critique round 5: does the submitted test procedure equal the procedure the OOF evaluates?

Every part uses the fixed-900-round "regularized" run model of rounds_study.py (same params, seeds 17 / 1,
12 threads), so its OOF reproduces outputs/rounds42/oof_r900_ms*.npy exactly (checked in `pool`).

  pool      Fold model k is trained and validated with TE built from the fold's training buildings
            (~4/5 of 339; te_*_n = number of other buildings in the pool). The submitted fold-average feeds the
            same model TE built from ALL 339 buildings (te_test), a pool the model never saw. Rebuild
            fold-consistent test TE (te_test_k), predict test both ways with the same models, save per-fold
            test predictions, and measure leaf-level pseudo-replication (building / series Kish n_eff of the
            non-rule positive mass in the leaf of every positive training run, vs a permutation null).
  emulate   The same mismatch on labelled data: each fold model trains on a random 80% (per site) of its
            training buildings with TE from that subset; validation runs are scored with TE from the subset
            (matched = what OOF measures) and from all training-fold buildings (pool x1.25 = the test case).
  split137  The 900-round model on the second building split (fold seed 137): replication of the fixed-rounds
            result, and a second independent OOF per run (mean of two splits = a 2-model bag).
  balanced  Building-balanced weights: w = sqrt(L) / (W_b / median W)^0.5, renormalised to the same mean.
  smooth    m-estimate (m = 3 buildings) of the three timestamp-level TE values toward the fold's meter(/zero)
            rate; empty pools get the prior instead of NaN.
  calib     Calibration-in-the-large of non-rule runs, in-sample (each fold model on its training runs) vs OOF:
            separates "the loss/weights are miscalibrated" from "calibrated on seen buildings only".
  report    Metrics and paired building-bootstrap deltas vs the 900-round baseline -> report.json.

Run from the project root:  $env:PYTHONPATH="src"; python -X utf8 src/consistency_study.py pool emulate ...
Competition data only; nothing is uploaded.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from compare_context import Evaluator, counts, f1_counts
from explore_robust import Data, params_for
from train import TargetEncoder
from train_runs import te_to_runs, log

ROUNDS, SEEDS, THREADS = 900, (17, 1), 12
OUT = Path("outputs/consistency42")
CACHE = Path("cache")
TH_R900 = 0.23868831253238024          # sub_r900_mag threshold (full-row OOF optimum)
KEYS = ["building_id", "meter", "site_id", "timestamp", "is_zero"]


def encoder():
    k_tr = pl.read_parquet(CACHE / "feat_train.parquet", columns=KEYS)
    k_te = pl.read_parquet(CACHE / "feat_test.parquet", columns=KEYS)
    enc = TargetEncoder(k_tr, k_te)
    names = [n for n in enc.names() if not n.startswith("r")]
    return enc, names, k_tr["building_id"].to_numpy(), k_tr["site_id"].to_numpy()


def te_runs(enc, names, D, fit, loo_rows, full_rows, test=False):
    """Run-level TE (same aggregation as train_runs.prepare) from the rows in `fit`."""
    d = D.d
    part = "te" if test else "tr"
    out = np.full((len(d[f"sel_{part}"]), len(names)), np.nan, np.float32)
    loo, full = enc.transform(d["y"], fit, rows_loo=loo_rows, rows_full=full_rows, te_rows=test)
    for res, rows in ((loo, loo_rows), (full, full_rows)):
        if rows is not None:
            te_to_runs(res, names, rows, d[f"run_{part}"], len(d[f"len_{part}"]), d[f"sel_{part}"], out)
    return out


def x_test(D, te):
    f = D.feat
    return np.c_[D.d["Xb_te"], te, f["rule_te"], f["context_te"], f["regime_te"]]


def train(D, X, idx, seed, w=None):
    dt = lgb.Dataset(X[idx], label=D.y[idx], weight=(D.w if w is None else w)[idx], feature_name=D.names,
                     categorical_feature=D.cat, free_raw_data=True)
    return lgb.train(params_for(seed, THREADS), dt, num_boost_round=ROUNDS)


def leaf_support(leaf, grp, mass):
    """Kish n_eff of groups within each leaf, computed on `mass`; returned per sample."""
    G = int(grp.max()) + 1
    key = leaf.astype(np.int64) * G + grp
    u, inv = np.unique(key, return_inverse=True)
    W = np.bincount(inv, weights=mass)
    lu = u // G
    s1 = np.bincount(lu, weights=W, minlength=int(leaf.max()) + 1)
    s2 = np.bincount(lu, weights=W * W, minlength=int(leaf.max()) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        neff = np.where(s2 > 0, s1 * s1 / s2, np.nan)
    return neff[leaf]


def pseudo_replication(D, bst, X, tr, k, rng):
    """Group n_eff of the non-rule positive training mass in the leaf of each non-rule positive run."""
    meter = X[:, D.names.index("meter")].astype(int)
    _, b_idx = np.unique(D.building, return_inverse=True)
    _, s_idx = np.unique(D.building * 10 + meter, return_inverse=True)
    idx = np.where(tr)[0]
    Xi = X[idx]
    mass = np.where(D.ra[idx], 0., D.w[idx] * D.y[idx])
    pos = mass > 0
    groups = {"building": b_idx[idx], "series": s_idx[idx]}
    perms = {}
    for gname, g in groups.items():
        perms[gname] = g.copy()
        perms[gname][pos] = rng.permutation(g[pos])     # null: same group sizes, random membership
    vals = {g: [] for g in groups}
    nulls = {g: [] for g in groups}
    for t in range(0, ROUNDS, 10):
        leaf = bst.predict(Xi, pred_leaf=True, start_iteration=t, num_iteration=1).ravel()
        for gname, g in groups.items():
            vals[gname].append(leaf_support(leaf, g, mass)[pos])
            nulls[gname].append(leaf_support(leaf, perms[gname], mass)[pos])
    del Xi
    out = {}
    for gname in groups:
        v, n = np.concatenate(vals[gname]), np.concatenate(nulls[gname])
        wt = np.tile(mass[pos], len(vals[gname]))
        out[gname] = dict(
            median=float(np.median(v)), null_median=float(np.median(n)),
            share_lt2=float(np.average(v < 2, weights=wt)), share_lt3=float(np.average(v < 3, weights=wt)),
            share_lt5=float(np.average(v < 5, weights=wt)),
            null_share_lt2=float(np.average(n < 2, weights=wt)), null_share_lt3=float(np.average(n < 3, weights=wt)),
            null_share_lt5=float(np.average(n < 5, weights=wt)),
            mean_neff=float(np.average(v, weights=wt)), null_mean_neff=float(np.average(n, weights=wt)))
    out["fold"], out["positive_runs"] = k, int(pos.sum())
    return out


# --------------------------------------------------------------------------- parts
def part_pool(D):
    enc, names, _, _ = encoder()
    d, n_te = D.d, len(D.d["run_te"])
    check = te_runs(enc, names, D, np.ones(len(d["y"]), bool), None, np.arange(n_te), test=True)
    diff = float(np.abs(np.nan_to_num(check, nan=-9.) - np.nan_to_num(d["te_test"], nan=-9.)).max())
    log(f"all-building pool reproduces te_test: max abs diff {diff}")
    assert diff < 1e-5
    te_k = np.stack([te_runs(enc, names, D, d["fold_row"] != k, None, np.arange(n_te), test=True)
                     for k in range(5)])
    np.save(OUT / "te_test_folds.npy", te_k)
    del enc
    gc.collect()
    j = names.index("te_smt_n")
    pool = dict(validation=[float(np.nanmean(d["te_folds"][k][D.fold == k, j])) for k in range(5)],
                fold_train=[float(np.nanmean(d["te_folds"][k][D.fold != k, j])) for k in range(5)],
                test_full=float(np.nanmean(d["te_test"][:, j])),
                test_fold=[float(np.nanmean(te_k[k][:, j])) for k in range(5)])
    log(f"mean te_smt_n: {pool}")
    Xt_full = D.X_test()
    rng = np.random.default_rng(20261118)
    repl, checks = [], {}
    for seed in SEEDS:
        oof, pf, pc = np.zeros(len(D.y)), np.zeros((5, len(Xt_full))), np.zeros((5, len(Xt_full)))
        for k in range(5):
            X = D.X(d["te_folds"][k])
            tr, va = D.fold != k, D.fold == k
            bst = train(D, X, np.where(tr)[0], seed)
            oof[va] = bst.predict(X[va])
            pf[k] = bst.predict(Xt_full)
            pc[k] = bst.predict(x_test(D, te_k[k]))
            if seed == SEEDS[0]:
                repl.append(pseudo_replication(D, bst, X, tr, k, rng))
                log(f"fold {k} pseudo-replication {json.dumps(repl[-1])}")
            del X, bst
            gc.collect()
            log(f"pool seed {seed} fold {k} done")
        ref_o = np.load(f"outputs/rounds42/oof_r900_ms{seed}.npy")
        ref_t = np.load(f"outputs/rounds42/test_r900_ms{seed}.npy")
        checks[seed] = dict(oof_max_abs=float(np.abs(oof - ref_o).max()),
                            test_max_abs=float(np.abs(pf.mean(0) - ref_t).max()))
        log(f"reproduction vs rounds42 seed {seed}: {checks[seed]}")
        np.save(OUT / f"oof_ms{seed}.npy", oof.astype(np.float32))
        np.save(OUT / f"test_full_folds_ms{seed}.npy", pf.astype(np.float32))
        np.save(OUT / f"test_fold_folds_ms{seed}.npy", pc.astype(np.float32))
    (OUT / "pool.json").write_text(json.dumps(dict(pool_te_smt_n=pool, reproduction=checks,
                                                   pseudo_replication=repl), indent=2))


def part_emulate(D):
    enc, names, bld_row, site_row = encoder()
    d = D.d
    fold_row = d["fold_row"]
    ub, first = np.unique(bld_row, return_index=True)
    b_site, b_fold = site_row[first], fold_row[first]
    rng = np.random.default_rng(20261118)
    oof = {(s, v): np.zeros(len(D.y)) for s in SEEDS for v in ("matched", "pool125")}
    pools = []
    for k in range(5):
        keep = []
        for s in np.unique(b_site):
            cand = ub[(b_site == s) & (b_fold != k)]
            if len(cand):
                keep += list(rng.choice(cand, max(1, int(round(.8 * len(cand)))), replace=False))
        in_s = np.isin(bld_row, keep)
        va_rows = np.where(fold_row == k)[0]
        te_s = te_runs(enc, names, D, in_s, np.where(in_s)[0], va_rows)
        X_s, X_full = D.X(te_s), D.X(d["te_folds"][k])
        tr = np.where((D.fold != k) & np.isin(D.building, keep))[0]
        va = D.fold == k
        j = names.index("te_smt_n")
        pools.append(dict(fold=k, train_buildings=len(keep), matched=float(np.nanmean(te_s[va, j])),
                          pool125=float(np.nanmean(d["te_folds"][k][va, j]))))
        for seed in SEEDS:
            bst = train(D, X_s, tr, seed)
            oof[(seed, "matched")][va] = bst.predict(X_s[va])
            oof[(seed, "pool125")][va] = bst.predict(X_full[va])
            del bst
            gc.collect()
        del X_s, X_full, te_s
        gc.collect()
        log(f"emulate fold {k} done: {pools[-1]}")
    for (seed, v), a in oof.items():
        np.save(OUT / f"emulate_{v}_ms{seed}.npy", a.astype(np.float32))
    (OUT / "emulate_pools.json").write_text(json.dumps(pools, indent=2))


def part_split137(_):
    D = Data(CACHE, 137)
    for seed in SEEDS:
        oof = np.zeros(len(D.y))
        for k in range(5):
            X = D.X(D.d["te_folds"][k])
            bst = train(D, X, np.where(D.fold != k)[0], seed)
            oof[D.fold == k] = bst.predict(X[D.fold == k])
            del X, bst
            gc.collect()
        np.save(OUT / f"split137_ms{seed}.npy", oof.astype(np.float32))
        log(f"split137 seed {seed} done")


def part_balanced(D):
    _, bi = np.unique(D.building, return_inverse=True)
    total = np.bincount(bi, weights=D.w)[bi]
    w = D.w / (total / np.median(total)) ** .5
    w *= D.w.mean() / w.mean()
    log(f"balanced weights: Kish n_eff building share before "
        f"{np.bincount(bi, weights=D.w).sum() ** 2 / (np.bincount(bi, weights=D.w) ** 2).sum():.1f}, after "
        f"{np.bincount(bi, weights=w).sum() ** 2 / (np.bincount(bi, weights=w) ** 2).sum():.1f} buildings")
    for seed in SEEDS:
        oof = np.zeros(len(D.y))
        for k in range(5):
            X = D.X(D.d["te_folds"][k])
            bst = train(D, X, np.where(D.fold != k)[0], seed, w)
            oof[D.fold == k] = bst.predict(X[D.fold == k])
            del X, bst
            gc.collect()
        np.save(OUT / f"balanced_ms{seed}.npy", oof.astype(np.float32))
        log(f"balanced seed {seed} done")


def smooth_te(te, X_meter, X_zero, prior_m, prior_mz, prior_all, names, m=3.):
    te = te.copy()
    for col, prior in (("te_smt", prior_m[X_meter]), ("te_smtz", prior_mz[X_meter, X_zero]), ("te_st", prior_all)):
        v, n = te[:, names.index(col)].astype(float), te[:, names.index(col + "_n")].astype(float)
        n = np.nan_to_num(n)
        te[:, names.index(col)] = np.where(n > 0, (np.nan_to_num(v) * n + m * prior) / (n + m), prior)
    return te


def part_smooth(D):
    d = D.d
    names = [str(n) for n in d["feat_names"]][-14:]
    base = [str(n) for n in d["feat_names"]]
    meter = np.nan_to_num(d["Xb_tr"][:, base.index("meter")]).astype(int)
    zero = (d["Xb_tr"][:, base.index("is_zero")] > .5).astype(int)
    y_row, fold_row = d["y"].astype(float), d["fold_row"]
    k_tr = pl.read_parquet(CACHE / "feat_train.parquet", columns=["meter", "is_zero"])
    m_row, z_row = k_tr["meter"].to_numpy().astype(int), k_tr["is_zero"].to_numpy().astype(int)
    for seed in SEEDS:
        oof = np.zeros(len(D.y))
        for k in range(5):
            fit = fold_row != k
            pm = np.bincount(m_row[fit], weights=y_row[fit], minlength=4) / np.bincount(m_row[fit], minlength=4)
            pmz = np.zeros((4, 2))
            for z in (0, 1):
                f2 = fit & (z_row == z)
                pmz[:, z] = np.bincount(m_row[f2], weights=y_row[f2], minlength=4) / np.maximum(
                    np.bincount(m_row[f2], minlength=4), 1)
            te = smooth_te(d["te_folds"][k], meter, zero, pm, pmz, float(y_row[fit].mean()), names)
            X = D.X(te)
            bst = train(D, X, np.where(D.fold != k)[0], seed)
            oof[D.fold == k] = bst.predict(X[D.fold == k])
            del X, bst
            gc.collect()
        np.save(OUT / f"smooth3_ms{seed}.npy", oof.astype(np.float32))
        log(f"smooth seed {seed} done")


def part_calib(D):
    """Calibration-in-the-large of the non-rule runs: in-sample (training runs of each fold model) vs OOF."""
    d, rows = D.d, []
    for k in range(5):
        X = D.X(d["te_folds"][k])
        tr, va = D.fold != k, D.fold == k
        bst = train(D, X, np.where(tr)[0], SEEDS[0])
        for part, m in (("in_sample", tr), ("oof", va)):
            p = bst.predict(X[m])
            nr = ~D.ra[m]
            r = dict(fold=k, part=part)
            for a in (.5, 1.):
                wt = D.L[m][nr] ** a
                r[f"Ep_a{a}"] = float(np.average(p[nr], weights=wt))
                r[f"Ey_a{a}"] = float(np.average(D.y[m][nr], weights=wt))
            band = nr & (p > .05) & (p < .5)
            r["band_rows"] = int(D.L[m][band].sum())
            r["band_row_rate"] = float(np.average(D.y[m][band], weights=D.L[m][band])) if band.any() else None
            r["band_mean_p"] = float(np.average(p[band], weights=D.L[m][band])) if band.any() else None
            rows.append(r)
            log(f"calib {r}")
        del X, bst
        gc.collect()
    (OUT / "calib.json").write_text(json.dumps(rows, indent=2))


# --------------------------------------------------------------------------- report
def fixed_f1(y, pred):
    return float(2 * np.sum(y * pred) / (np.sum(pred) + np.sum(y)))


def part_report(D):
    ev = Evaluator(CACHE, Path("outputs/row42"))
    y = ev.y
    base_run = np.mean([np.load(f"outputs/rounds42/oof_r900_ms{s}.npy") for s in SEEDS], axis=0).astype(float)
    base = ev.expand(base_run)
    bm, bc, bcc = ev.metrics(base)
    rep = dict(baseline=bm)

    def paired(c, ref):
        dlt = f1_counts(c[:, ev.draws].sum(axis=2)) - f1_counts(ref[:, ev.draws].sum(axis=2))
        return np.quantile(dlt, [.025, .5, .975]).tolist()

    def evaluate(name, run_p, ref_c=bc, ref_cc=bcc):
        m, c, cc = ev.metrics(ev.expand(run_p))
        m["global_paired_delta_95"], m["cross_paired_delta_95"] = paired(c, ref_c), paired(cc, ref_cc)
        rep[name] = m
        log(f"{name}: F1 {m['f1']:.5f} th {m['threshold']:.4f} cross {m['cross_threshold_f1']:.5f} "
            f"resAP {m['residual_ap']:.5f} dG {np.round(m['global_paired_delta_95'], 4).tolist()}")
        return m, c

    # emulate: matched (OOF-like) vs pool x1.25 (test-like); the test-like case keeps the matched threshold
    if all((OUT / f"emulate_{v}_ms{s}.npy").exists() for s in SEEDS for v in ("matched", "pool125")):
        rm = np.clip(np.mean([np.load(OUT / f"emulate_matched_ms{s}.npy") for s in SEEDS], axis=0), 1e-6, 1 - 1e-6)
        rx = np.clip(np.mean([np.load(OUT / f"emulate_pool125_ms{s}.npy") for s in SEEDS], axis=0), 1e-6, 1 - 1e-6)
        rm, rx = rm.astype(float), rx.astype(float)
        pm, px = ev.expand(rm), ev.expand(rx)
        mm, cm, _ = ev.metrics(pm)
        mx, _, _ = ev.metrics(px)
        t = mm["threshold"]
        cx = counts(y, px >= t, ev.bi)
        rep["emulate"] = dict(
            matched=dict(f1=mm["f1"], threshold=t, cross=mm["cross_threshold_f1"], residual_ap=mm["residual_ap"]),
            pool125_at_matched_threshold=dict(f1=fixed_f1(y, px >= t), paired_delta_95=paired(cx, cm),
                                              positives_delta=int((px >= t).sum() - (pm >= t).sum()),
                                              flipped_rows=int(((px >= t) != (pm >= t)).sum())),
            pool125_own_threshold=dict(f1=mx["f1"], threshold=mx["threshold"], residual_ap=mx["residual_ap"]),
            mean_abs_run_delta_nonrule=float(np.mean(np.abs(rx - rm)[~D.ra])),
            run_logit_delta_nonrule_mean=float(np.mean((np.log(rx / (1 - rx)) - np.log(rm / (1 - rm)))[~D.ra])),
            pools=json.loads((OUT / "emulate_pools.json").read_text()))
        log(f"emulate: {json.dumps(rep['emulate'])}")

    # pool: same models, test TE from all buildings (submitted) vs fold-consistent
    if all((OUT / f"test_fold_folds_ms{s}.npy").exists() for s in SEEDS):
        pf = np.mean([np.load(OUT / f"test_full_folds_ms{s}.npy") for s in SEEDS], axis=0).astype(float)
        pc = np.mean([np.load(OUT / f"test_fold_folds_ms{s}.npy") for s in SEEDS], axis=0).astype(float)
        ef, ec = ev.expand(pf.mean(0), "test"), ev.expand(pc.mean(0), "test")
        a, b = ef >= TH_R900, ec >= TH_R900
        k_te = pl.read_parquet(CACHE / "feat_test.parquet", columns=["building_id", "meter"])
        series = k_te["building_id"].to_numpy() * 10 + k_te["meter"].to_numpy()
        flip = a != b
        su, sc = np.unique(series[flip], return_counts=True)
        top = sorted(zip(sc.tolist(), su.tolist()), reverse=True)[:8]
        singles = [int((ev.expand(pf[k], "test") >= TH_R900).sum()) for k in range(5)]
        singles_c = [int((ev.expand(pc[k], "test") >= TH_R900).sum()) for k in range(5)]
        near = np.abs(ef - TH_R900) < .03
        rep["pool"] = dict(
            positives_submitted_procedure=int(a.sum()), positives_fold_consistent=int(b.sum()),
            added_by_consistent=int((b & ~a).sum()), removed_by_consistent=int((a & ~b).sum()),
            top_flipped_series=[dict(series=int(s), rows=int(c)) for c, s in top],
            flipped_series=int(len(su)),
            mean_abs_run_delta=float(np.mean(np.abs(pf.mean(0) - pc.mean(0)))),
            single_fold_positives_full=singles, single_fold_positives_consistent=singles_c,
            rows_within_003_of_threshold=int(near.sum()),
            **json.loads((OUT / "pool.json").read_text()))
        log(f"pool: {json.dumps({k: v for k, v in rep['pool'].items() if k != 'pseudo_replication'})}")

    if all((OUT / f"split137_ms{s}.npy").exists() for s in SEEDS):
        p137 =np.mean([np.load(OUT / f"split137_ms{s}.npy") for s in SEEDS], axis=0).astype(float)
        es137 = np.mean([np.load(f"outputs/episodes137/regularized_ms{s}_oof_run.npy") for s in SEEDS],
                        axis=0).astype(float)
        es42 = np.mean([np.load(f"outputs/episodes42/regularized_ms{s}_oof_run.npy") for s in SEEDS],
                       axis=0).astype(float)
        m137, c137 = evaluate("split137_r900", p137)
        mes, ces = evaluate("split137_early_stop", es137)
        m137["paired_vs_split137_early_stop"] = paired(c137, ces)
        evaluate("split42_early_stop", es42)
        bag = ev.expand((base_run + p137) / 2)
        mb, cb, _ = ev.metrics(bag)
        rep["two_split_bag"] = dict(f1=mb["f1"], threshold=mb["threshold"], residual_ap=mb["residual_ap"],
                                    f1_at_single_split_threshold=fixed_f1(y, bag >= bm["threshold"]),
                                    positives_at_single_threshold=int((bag >= bm["threshold"]).sum()),
                                    positives_base=int((base >= bm["threshold"]).sum()),
                                    paired_vs_base=paired(cb, bc))
        log(f"two-split bag: {json.dumps(rep['two_split_bag'])}")
    for name in ("balanced", "smooth3"):
        if all((OUT / f"{name}_ms{s}.npy").exists() for s in SEEDS):
            evaluate(name, np.mean([np.load(OUT / f"{name}_ms{s}.npy") for s in SEEDS], axis=0).astype(float))
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+",
                    choices=["pool", "emulate", "split137", "balanced", "smooth", "calib", "report"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data(CACHE, 42)
    for p in args.parts:
        log(f"=== {p}")
        dict(pool=part_pool, emulate=part_emulate, split137=part_split137, balanced=part_balanced,
             smooth=part_smooth, calib=part_calib, report=part_report)[p](D)


if __name__ == "__main__":
    main()
