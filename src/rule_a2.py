"""Critique round 7 (docs/research_20261122_rule_a2.md): rule A's wrap exemption is too wide.

Rule A exempts a pair of chilled-water zero runs that touches both ends of the year. 12 training series use it:
11 are normal (year-end run starts at hour 6876-8146), one (1022/m1) is all-positive and its year-end run starts
at hour 2791. Rule A2 = the exemption also needs the year-end run to start at hour >= 4833 (midpoint). All 12 exempt
test series start at 7066-7769, so A2 changes NO test row directly; it changes what the model trains on
(`ra`, peer features), which rows the residual TE may use (1022 is the only peer of 998/m1) and the threshold.

Pre-registered before any result (all metrics EXCLUDE series 1022/m1, so the rule cannot pay for itself):
adopt only if F1 does not drop on either split, mean gain >= 0.002, residual AP does not drop on either split,
series-level n_eff of the error change >= 10 and no net regression without the two best series.

  build    A2 rule features, residual TE under A2 for fold seeds 42 / 137 -> outputs/rule_a2/
  train    --configs a2 (features only), a2_add (+ residual TE), a2_rep (residual TE replaces all-row TE);
           every fold model is saved under outputs/rule_a2/parts/ (resumable)
  report   outputs/rule_a2/report.json

Run from the project root with PYTHONPATH=src. Competition data only; nothing is uploaded.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from compare_context import Evaluator
from explore_robust import Data, params_for
from residual_te import design, f1_curve
from rule_features import WRAP_DEC, rule_rows, run_rule_features
from train import TargetEncoder, best_f1
from train_runs import log, te_to_runs

CACHE, OUT = Path("cache"), Path("outputs/rule_a2")
KEYS = ["building_id", "meter", "site_id", "timestamp", "is_zero"]
ROUNDS, SEEDS, THREADS = 900, (17, 1), 12
CONFIGS = {"a2": None, "a2_add": "add", "a2_rep": "replace"}
BASE = {42: "outputs/rounds42/oof_r900_ms{}.npy", 137: "outputs/consistency42/split137_ms{}.npy"}
HELD = 10221                                       # 1022/m1: the series that defines A2, never scored


def part_build(_):
    ra = {p: rule_rows(CACHE, p, WRAP_DEC) for p in ("train", "test")}
    old = {p: rule_rows(CACHE, p) for p in ("train", "test")}
    y = np.load("outputs/row42/y.npy")
    log(f"A2 train rows {ra['train'].sum()} (A {old['train'].sum()}), precision {y[ra['train']].mean():.6f}; "
        f"test rows changed {(ra['test'] != old['test']).sum()}")
    d = np.load(CACHE / "runs_min2_f5_s42.npz", allow_pickle=True)
    sel = {"tr": d["sel_tr"], "te": d["sel_te"]}
    if not (OUT / "rule_feats.npz").exists():
        rf = run_rule_features(CACHE, WRAP_DEC)
        np.savez(OUT / "rule_feats.npz", rule_tr=rf["train"][sel["tr"]], rule_te=rf["test"][sel["te"]])
        del rf
        gc.collect()
        log("rule features built")
    k_tr = pl.read_parquet(CACHE / "feat_train.parquet", columns=KEYS)
    k_te = pl.read_parquet(CACHE / "feat_test.parquet", columns=KEYS)
    enc, n_te = TargetEncoder(k_tr, k_te), k_te.height
    del k_tr, k_te
    names = [n for n in enc.names() if not n.startswith("r")]
    for split in (42, 137):
        d = np.load(CACHE / f"runs_min2_f5_s{split}.npz", allow_pickle=True)
        fold_row, run_tr, run_te = d["fold_row"], d["run_tr"], d["run_te"]
        R_tr, R_te = len(d["len_tr"]), len(d["len_te"])
        tr = np.full((5, len(sel["tr"]), len(names)), np.nan, np.float32)
        te = np.full((5, len(sel["te"]), len(names)), np.nan, np.float32)
        for k in range(5):
            a, b = np.where(fold_row != k)[0], np.where(fold_row == k)[0]
            fit = (fold_row != k) & ~ra["train"]
            loo, full = enc.transform(y, fit, rows_loo=a, rows_full=b)
            te_to_runs(loo, names, a, run_tr, R_tr, sel["tr"], tr[k])
            te_to_runs(full, names, b, run_tr, R_tr, sel["tr"], tr[k])
            del loo, full
            if split == 42:
                rows = np.arange(n_te)
                _, full = enc.transform(y, fit, rows_loo=None, rows_full=rows, te_rows=True)
                te_to_runs(full, names, rows, run_te, R_te, sel["te"], te[k])
                del full
            gc.collect()
        np.savez(OUT / f"res_te_s{split}.npz", train=tr, test=te)
        log(f"residual TE split {split}")


def a2_data(split):
    D = Data(CACHE, split)
    z = np.load(OUT / "rule_feats.npz")
    D.feat["rule_tr"], D.feat["rule_te"] = z["rule_tr"], z["rule_te"]
    D.ra = z["rule_tr"][:, 0] > 0
    return D


def matrix(D, config, te_all, te_res, part="tr"):
    if config == "a2":                             # current columns, A2 rule features
        f, d = D.feat, D.d
        return np.c_[d[f"Xb_{part}"], te_all, f[f"rule_{part}"], f[f"context_{part}"], f[f"regime_{part}"]], D.names
    return design(D, CONFIGS[config], te_all, te_res, part)


def part_train(a):
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    te_all42 = np.load("outputs/consistency42/te_test_folds.npy")
    for split in a.splits:
        D = a2_data(split)
        z = np.load(OUT / f"res_te_s{split}.npz")
        rtr, rte = z["train"], z["test"]
        for config in a.configs:
            for seed in a.seeds:
                for k in range(5):
                    part = OUT / "parts" / f"{config}_s{split}_ms{seed}_k{k}.npz"
                    if part.exists():
                        continue
                    X, names = matrix(D, config, D.d["te_folds"][k], rtr[k])
                    cat = [names.index(c) for c in ("site_id", "meter", "use_id")]
                    tr, va = np.where(D.fold != k)[0], D.fold == k
                    dt = lgb.Dataset(X[tr], label=D.y[tr], weight=D.w[tr], feature_name=list(names),
                                     categorical_feature=cat, free_raw_data=True)
                    bst = lgb.train(params_for(seed, THREADS), dt, num_boost_round=ROUNDS)
                    oof = bst.predict(X[va]).astype(np.float32)
                    del X, dt
                    test = np.zeros(0, np.float32)
                    if split == 42:
                        test = bst.predict(matrix(D, config, te_all42[k], rte[k], "te")[0]).astype(np.float32)
                    np.savez(part, oof=oof, test=test)
                    del bst
                    gc.collect()
                    log(f"{part.stem} done")
        del D
        gc.collect()


def load_oof(config, split, seeds=SEEDS):
    fold = np.load(CACHE / f"runs_min2_f5_s{split}.npz", allow_pickle=True)["fold_sel"]
    out = np.zeros(len(fold))
    for s in seeds:
        for k in range(5):
            out[fold == k] += np.load(OUT / "parts" / f"{config}_s{split}_ms{s}_k{k}.npz")["oof"] / len(seeds)
    return out


class A2Evaluator(Evaluator):
    def setup(self, part):
        if part not in self.parts:
            ids, glow, _, r = super().setup(part)
            self.parts[part] = (ids, glow, rule_rows(self.cache, part, WRAP_DEC), r)
        return self.parts[part]


def score(y, p, rule, keep):
    f, t = best_f1(y[keep], p[keep])
    res = keep & ~rule
    grid = np.round(np.arange(.1, .6, .01), 2)
    return dict(f1=f, th=t, res_ap=float(average_precision_score(y[res], p[res])),
                curve=dict(zip(map(str, grid), f1_curve(y[keep], p[keep], grid).round(5).tolist())))


def audit(y, pa, ta, pb, tb, series, keep):
    ea, eb = ((pa >= ta) != y)[keep], ((pb >= tb) != y)[keep]
    su, si = np.unique(series[keep], return_inverse=True)
    d = np.bincount(si, weights=eb.astype(float) - ea)
    w = np.abs(d[d != 0])
    o = np.argsort(d)
    return dict(errors=(int(ea.sum()), int(eb.sum())), n_eff=float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.,
                best=[(int(su[i]), int(d[i])) for i in o[:4]], worst=[(int(su[i]), int(d[i])) for i in o[::-1][:4]],
                net_without_top2=int(d.sum() - d[o[:2]].sum()))


def part_report(a):
    ev_old, ev = Evaluator(CACHE, Path("outputs/row42")), A2Evaluator(CACHE, Path("outputs/row42"))
    y, series = ev.y, ev.series[ev.si]
    keep = series != HELD
    rule = ev.setup("train")[2]
    rep = {}
    for split, f in BASE.items():
        base_run = np.mean([np.load(f.format(s)) for s in SEEDS], axis=0).astype(float)
        pb = ev.expand(base_run)
        b = score(y, pb, rule, keep)
        b["f1_all_rows_ruleA"] = best_f1(y, ev_old.expand(base_run))[0]
        b["f1_all_rows_ruleA2"] = best_f1(y, pb)[0]
        rep[f"base_s{split}"] = b
        log(f"base s{split}: F1 {b['f1']:.5f} th {b['th']:.4f} resAP {b['res_ap']:.5f} (all rows: A "
            f"{b['f1_all_rows_ruleA']:.5f} A2 {b['f1_all_rows_ruleA2']:.5f})")
        for c in a.configs:
            if not all((OUT / "parts" / f"{c}_s{split}_ms{s}_k{k}.npz").exists() for s in SEEDS for k in range(5)):
                continue
            p = ev.expand(load_oof(c, split))
            m = score(y, p, rule, keep)
            m["audit"] = audit(y, pb, b["th"], p, m["th"], series, keep)
            m["seed_f1"] = [best_f1(y[keep], ev.expand(load_oof(c, split, (s,)))[keep])[0] for s in SEEDS]
            rep[f"{c}_s{split}"] = m
            log(f"{c} s{split}: F1 {m['f1']:.5f} ({m['f1'] - b['f1']:+.5f}) th {m['th']:.4f} resAP {m['res_ap']:.5f} "
                f"({m['res_ap'] - b['res_ap']:+.5f}) seeds {np.round(m['seed_f1'], 5).tolist()} {m['audit']}")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["build", "train", "report"])
    ap.add_argument("--splits", nargs="+", type=int, default=[42, 137])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in a.parts:
        log(f"=== {p}")
        dict(build=part_build, train=part_train, report=part_report)[p](a)


if __name__ == "__main__":
    main()
