"""Target-encoding ablations of the fixed-round "regularized" run model.

Why (docs/research_20261118_critique.md):
  * src/feature_audit.py shows test positives lean MORE on target encoding than OOF positives
    (mean contribution +3.36 vs +2.81 logit; TE-driven share of positive rows 29.6% vs 26.2%).
    TE carries the annotation conventions of the TRAINING buildings of a site to the test buildings;
    if those conventions differ on test buildings, OOF cannot see it (OOF buildings share the training
    buildings' annotation pool), while Public can.
  * te_*_n counts are always one larger for test rows than for the leave-own-building-out training rows
    (and likewise between CV fit and validation rows): an artificial shift with no information.

Variants (fixed rounds, fold-average test, same folds / seeds as rounds_study.py):
  noTE  - all 14 te_* features removed
  noTEn - only the 7 te_*_n count features removed
Outputs: outputs/te_ablation42/<variant>_{oof,test}_r{R}_ms{seed}.npy and a comparison against
outputs/rounds42 (all TE features). Competition data only; nothing is uploaded.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from compare_context import Evaluator, f1_counts
from explore_robust import Data, params_for
from train import CATEGORICAL
from train_runs import log

ROUNDS = (600, 900)
VARIANTS = {"noTE": lambda n: n.startswith("te_"), "noTEn": lambda n: n.startswith("te_") and n.endswith("_n")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/te_ablation42"))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    D = Data(args.cache, 42)
    Xt_full = D.X_test()
    for var in args.variants:
        keep = np.array([i for i, n in enumerate(D.names) if not VARIANTS[var](n)])
        names = [D.names[i] for i in keep]
        cat = [names.index(c) for c in CATEGORICAL]
        Xt = Xt_full[:, keep]
        log(f"{var}: {len(D.names) - len(keep)} features removed, {len(keep)} kept")
        for seed in args.seeds:
            if all((args.out / f"{var}_test_r{r}_ms{seed}.npy").exists() for r in ROUNDS):
                continue
            oof = {r: np.zeros(len(D.y)) for r in ROUNDS}
            test = {r: np.zeros(len(Xt)) for r in ROUNDS}
            for k in range(5):
                X = D.X(D.d["te_folds"][k])[:, keep]
                tr, va = np.where(D.fold != k)[0], D.fold == k
                bst = lgb.train(params_for(seed, args.threads),
                                lgb.Dataset(X[tr], label=D.y[tr], weight=D.w[tr], feature_name=names,
                                            categorical_feature=cat, free_raw_data=True), num_boost_round=max(ROUNDS))
                for r in ROUNDS:
                    oof[r][va] = bst.predict(X[va], num_iteration=r)
                    test[r] += bst.predict(Xt, num_iteration=r) / 5
                del X, bst
                gc.collect()
                log(f"{var} seed {seed} fold {k} done")
            for r in ROUNDS:
                np.save(args.out / f"{var}_oof_r{r}_ms{seed}.npy", oof[r].astype(np.float32))
                np.save(args.out / f"{var}_test_r{r}_ms{seed}.npy", test[r].astype(np.float32))
    ev = Evaluator(args.cache, Path("outputs/row42"))
    load = lambda pat: np.mean([np.load(str(pat).format(s=s)) for s in args.seeds], axis=0).astype(float)  # noqa: E731
    report = {}
    for r in ROUNDS:
        base_oof = ev.expand(load(f"outputs/rounds42/oof_r{r}_ms{{s}}.npy"))
        base_test = ev.expand(load(f"outputs/rounds42/test_r{r}_ms{{s}}.npy"), "test")
        mb, cb, ccb = ev.metrics(base_oof)
        for var in args.variants:
            p = ev.expand(load(args.out / f"{var}_oof_r{r}_ms{{s}}.npy"))
            pt = ev.expand(load(args.out / f"{var}_test_r{r}_ms{{s}}.npy"), "test")
            m, c, cc = ev.metrics(p)
            dg = f1_counts(c[:, ev.draws].sum(axis=2)) - f1_counts(cb[:, ev.draws].sum(axis=2))
            dc = f1_counts(cc[:, ev.draws].sum(axis=2)) - f1_counts(ccb[:, ev.draws].sum(axis=2))
            a, b = base_test >= mb["threshold"], pt >= m["threshold"]
            m.update(delta_global_95=np.quantile(dg, [.025, .5, .975]).tolist(),
                     delta_cross_95=np.quantile(dc, [.025, .5, .975]).tolist(),
                     test_positives=int(b.sum()), base_test_positives=int(a.sum()),
                     test_added=int((b & ~a).sum()), test_removed=int((a & ~b).sum()))
            report[f"{var}_r{r}"] = m
            print(f"r {r} {var:6s}: F1 {mb['f1']:.5f} -> {m['f1']:.5f}  cross {mb['cross_threshold_f1']:.5f} -> "
                  f"{m['cross_threshold_f1']:.5f}  resAP {mb['residual_ap']:.5f} -> {m['residual_ap']:.5f}  "
                  f"dG {np.round(m['delta_global_95'], 4).tolist()}  test positives {a.sum():,} -> {b.sum():,} "
                  f"(+{m['test_added']:,} / -{m['test_removed']:,})", flush=True)
    (args.out / "te_ablation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
