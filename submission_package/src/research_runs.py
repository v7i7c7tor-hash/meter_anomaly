"""Reproducible structural experiments; building-exclusive folds and TE.

Experiments only fit repeated runs. Singleton predictions come from a row
model with exactly the same folds; without one, metrics cover repeated runs
only. No scores from the public leaderboard enter training or selection.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from train import CATEGORICAL
from train_runs import prepare, log


CONFIGS = {
    "control": {},
    "regularized": dict(leaf=80, l2=30),
    "length075": dict(alpha=.75, leaf=80, l2=30),
    "length1": dict(alpha=1., leaf=80, l2=30),
    "balanced": dict(balance=.5, leaf=50, l2=15),
    "extra": dict(extra=True, leaves=63, leaf=50, l2=15),
    "shallow": dict(leaves=15, leaf=50, l2=15),
    "structural": dict(augment=True, structural_te=True, leaf=50, l2=15),
    "structural075": dict(augment=True, structural_te=True, alpha=.75, leaf=80, l2=30),
    "xgb": dict(model="xgb", augment=True, alpha=.75),
    "peer": dict(augment=True, structural_te=True, peer=True, leaf=50, l2=15),
    "peer075": dict(augment=True, structural_te=True, peer=True, alpha=.75, leaf=80, l2=30),
    "f1stop": dict(f1stop=True),
    "f1struct": dict(f1stop=True, augment=True, structural_te=True, leaf=50, l2=15),
    # control / balanced / shallow + peer off-season run features (season_features.py)
    "season": dict(season=True),
    "season_bal": dict(season=True, balance=.5, leaf=50, l2=15),
    "season_shallow": dict(season=True, leaves=15, leaf=50, l2=15),
    # compact subset: only "does the run outlast the peers' shutdown" features
    "season_lite": dict(season=["ps_alone_frac", "ps_min", "pr_len_ratio", "pr_start_diff", "pr_end_diff"]),
    "season_lite_bal": dict(season=["ps_alone_frac", "ps_min", "pr_len_ratio", "pr_start_diff", "pr_end_diff"],
                            balance=.5, leaf=50, l2=15),
    # deterministic zero-run rule (rule_features.py): rule-A runs are predicted 1 and left out of
    # training, so the trees only model the residual anomalies; rule / peer-rule features are added
    "rules": dict(rules=True),
    "rules_bal": dict(rules=True, balance=.5, leaf=50, l2=15),
    "rules_shallow": dict(rules=True, leaves=15, leaf=50, l2=15),
    "rules_reg": dict(rules=True, leaf=80, l2=30),
    "rules_extra": dict(rules=True, extra=True, leaves=63, leaf=50, l2=15),
    "rules_aug": dict(rules=True, augment=True, leaf=50, l2=15),
    # ablation: rule features only, rule-A runs stay in training
    "rules_feat": dict(rules="feat"),
    "rules_feat_bal": dict(rules="feat", balance=.5, leaf=50, l2=15),
    "rules_feat_shallow": dict(rules="feat", leaves=15, leaf=50, l2=15),
    "rules_feat_reg": dict(rules="feat", leaf=80, l2=30),
    # other learners on the same rule-feature matrix (diversity for the blend)
    "rules_xgb": dict(rules="feat", model="xgb"),
    "rules_cat": dict(rules="feat", model="cat"),
    # + matched-run target encoding (match_features.py)
    "rules_match": dict(rules="feat", match=True),
    "rules_match_bal": dict(rules="feat", match=True, balance=.5, leaf=50, l2=15),
    "rules_match_shallow": dict(rules="feat", match=True, leaves=15, leaf=50, l2=15),
    "rules_match_xgb": dict(rules="feat", match=True, model="xgb"),
}


def metadata(path, selected):
    k = ["building_id", "meter", "run_id"]
    f = pl.read_parquet(path, columns=k + ["timestamp", "is_zero", "lr", "s_n"])
    r = (f.group_by(k).agg(pl.len().alias("L"), pl.col("lr").first(),
                          pl.col("is_zero").first(), pl.col("s_n").first(),
                          pl.col("timestamp").min().alias("start"),
                          pl.col("timestamp").max().alias("end"))
         .sort(k))
    sk = k[:2]
    r = r.with_columns(
        run_span=((pl.col("end") - pl.col("start")).dt.total_hours() + 1),
        prev_len=pl.col("L").shift(1).over(sk), next_len=pl.col("L").shift(-1).over(sk),
        prev2_len=pl.col("L").shift(2).over(sk), next2_len=pl.col("L").shift(-2).over(sk),
        series_runs=pl.len().over(sk),
        series_zero_runs=pl.col("is_zero").sum().over(sk),
        zero_longest=pl.col("L").filter(pl.col("is_zero")).max().over(sk),
        active_longest=pl.col("L").filter(~pl.col("is_zero")).max().over(sk),
        active_runs=(~pl.col("is_zero")).sum().over(sk),
        zero_total=pl.when(pl.col("is_zero")).then(pl.col("L")).otherwise(0).sum().over(sk),
    ).with_columns(
        run_fraction=pl.col("L") / pl.col("s_n"),
        span_coverage=pl.col("L") / pl.col("run_span"),
        zero_fragmentation=pl.col("series_zero_runs") / (pl.col("zero_total") + 1),
        zero_concentration=pl.col("zero_longest") / (pl.col("zero_total") + 1),
        active_mean_len=(pl.col("s_n") - pl.col("zero_total")) / (pl.col("active_runs") + 1),
    )
    names = [c for c in r.columns if c not in k + ["L", "lr", "is_zero", "s_n", "start", "end"]]
    # Selected run ids use the same lexicographic dense rank as train_runs.prepare.
    r = r[selected]
    return r["building_id"].to_numpy(), r.select(names).to_numpy().astype(np.float32), names


def structural_encoding(base, test, names, bids, test_bids, y, L, fit):
    """Smoothed run-label priors; training targets exclude their whole building.

    Each run counts once, preventing a 5000-hour outage from swamping a group.
    Prior 0.1 and strength 20 are fixed before validation, not label-selected.
    """
    ci = {c: i for i, c in enumerate(names)}
    def keys(x):
        return dict(meter=np.nan_to_num(x[:, ci["meter"]]).astype(int),
                    site=np.nan_to_num(x[:, ci["site_id"]]).astype(int),
                    zero=x[:, ci["is_zero"]].astype(int),
                    length=np.digitize(x[:, ci["run_len"]], [6, 24, 168, 720, 2000]),
                    dead=np.digitize(x[:, ci["s_zero"]], [.1, .5, .9]))
    a, b = keys(base), keys(test)
    outs, outt, outnames = [], [], []
    for spec in [("meter", "zero", "length"), ("site", "meter", "zero", "length"),
                 ("meter", "zero", "dead"), ("site", "meter", "zero", "dead")]:
        ka = np.stack([a[k] for k in spec], axis=1)
        kb = np.stack([b[k] for k in spec], axis=1)
        _, ids = np.unique(np.concatenate([ka, kb]), axis=0, return_inverse=True)
        ia, ib = ids[:len(ka)], ids[len(ka):]
        G = ids.max() + 1
        s = np.bincount(ia[fit], weights=y[fit], minlength=G)
        n = np.bincount(ia[fit], minlength=G).astype(float)
        _, own = np.unique(np.c_[ia, bids], axis=0, return_inverse=True)
        sb = np.bincount(own[fit], weights=y[fit], minlength=own.max() + 1)
        nb = np.bincount(own[fit], minlength=own.max() + 1)
        sa, na = s[ia].copy(), n[ia].copy()
        sa[fit] -= sb[own[fit]]
        na[fit] -= nb[own[fit]]
        outs += [(sa + 2) / (na + 20), np.log1p(na)]
        outt += [(s[ib] + 2) / (n[ib] + 20), np.log1p(n[ib])]
        name = "prior_" + "_".join(spec)
        outnames += [name, name + "_n"]
    return np.array(outs, dtype=np.float32).T, np.array(outt, dtype=np.float32).T, outnames


def weighted_best(ysoft, weight, p):
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    tp = np.cumsum((ysoft * weight)[order])
    pp = np.cumsum(weight[order])
    ends = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    f1 = 2 * tp[ends] / (pp[ends] + np.sum(ysoft * weight))
    i = np.argmax(f1)
    return float(f1[i]), float(ps[ends[i]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/research42"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--rounds", type=int, default=1800)
    ap.add_argument("--patience", type=int, default=150)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--model-seed", type=int, default=17,
                    help="LightGBM seed; non-default seeds write <config>_ms<seed> outputs for bagging")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = prepare(args.cache, 2, 5, args.seed)
    if args.prepare_only:
        return
    L, y, fold = d["len_tr"][d["sel_tr"]].astype(float), d["ysoft"], d["fold_sel"]
    bids, aug, aug_names = metadata(args.cache / "feat_train.parquet", d["sel_tr"])
    tbids, augt, _ = metadata(args.cache / "feat_test.parquet", d["sel_te"])
    base_names = list(d["feat_names"])
    peer = None
    if any(CONFIGS[tag].get("peer") for tag in args.configs):
        from peer_features import PeerEncoder
        ci = {c: i for i, c in enumerate(base_names)}
        peer = PeerEncoder(args.cache, bids, tbids, d["Xb_tr"][:, ci["meter"]], d["Xb_te"][:, ci["meter"]])
    sea = None
    if any(CONFIGS[tag].get("season") for tag in args.configs):
        from season_features import season_features, NAMES as sea_names
        sea = season_features(args.cache)
        sea = sea["train"][d["sel_tr"]], sea["test"][d["sel_te"]]
    rule = None
    if any(CONFIGS[tag].get("rules") for tag in args.configs):
        from rule_features import run_rule_features, NAMES as rule_names
        rule = run_rule_features(args.cache)
        rule = rule["train"][d["sel_tr"]], rule["test"][d["sel_te"]]
        ra_tr, ra_te = rule[0][:, 0] > 0, rule[1][:, 0] > 0
        log(f"rule-A runs: train {ra_tr.sum()} (label mean {y[ra_tr].mean():.4f}), test {ra_te.sum()}")
    match = None
    if any(CONFIGS[tag].get("match") for tag in args.configs):
        from match_features import MatchEncoder
        match = MatchEncoder(args.cache, d["sel_tr"], d["sel_te"])
        log("matched-run pairs ready")
    results = {}
    data_signature = {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                      for p in [args.cache / "feat_train.parquet", args.cache / "feat_test.parquet"]}
    code_signature = hashlib.sha256(b"".join(
        Path(__file__).with_name(name).read_bytes()
        for name in ("research_runs.py", "peer_features.py", "train_runs.py", "train.py", "rule_features.py", "match_features.py"))).hexdigest()
    for config in args.configs:
        cfg = CONFIGS[config]
        tag = config if args.model_seed == 17 else f"{config}_ms{args.model_seed}"
        signature = dict(data=data_signature, code=code_signature, config=cfg, seed=args.seed,
                         rounds=args.rounds, patience=args.patience, threads=args.threads)
        summary_path = args.out / f"{tag}_cv.json"
        existing = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        if (existing.get("signature") == signature and (args.out / f"{tag}_oof_run.npy").exists()
                and (not args.predict or (args.out / f"{tag}_test_run.npy").exists())):
            log(f"skip completed {tag}")
            continue
        w = L ** cfg.get("alpha", .5)
        if cfg.get("balance"):
            _, bi = np.unique(bids, return_inverse=True)
            total = np.bincount(bi, weights=w)[bi]
            w /= (total / np.median(total)) ** cfg["balance"]
        w *= (L ** cfg.get("alpha", .5)).mean() / w.mean()
        params = dict(objective="cross_entropy", metric="cross_entropy", learning_rate=.04,
                      num_leaves=cfg.get("leaves", 31), min_data_in_leaf=cfg.get("leaf", 30),
                      feature_fraction=.65, bagging_fraction=.8, bagging_freq=1,
                      lambda_l2=cfg.get("l2", 5), num_threads=args.threads, verbosity=-1,
                      extra_trees=cfg.get("extra", False), seed=args.model_seed, max_cat_to_onehot=32)
        if cfg.get("f1stop"):
            params["metric"] = "None"
        oof, iters, fixed_scores = np.zeros(len(L)), [], []
        for k in range(5 + int(args.predict)):
            final = k == 5
            tr = np.ones(len(L), bool) if final else fold != k
            va = ~tr
            hard = cfg.get("rules") is True   # rule-A runs: excluded from fitting / early stopping, predicted 1
            if hard:
                tr = tr & ~ra_tr
            vs = (va & ~ra_tr) if hard else va
            X = np.concatenate([d["Xb_tr"], d["te_final"] if final else d["te_folds"][k]], axis=1)
            Xt = np.concatenate([d["Xb_te"], d["te_test"]], axis=1)
            names = base_names.copy()
            if cfg.get("augment"):
                X, Xt = np.c_[X, aug], np.c_[Xt, augt]
                names += aug_names
            if cfg.get("season"):
                keep = list(sea_names) if cfg["season"] is True else cfg["season"]
                idx = [sea_names.index(c) for c in keep]
                X, Xt = np.c_[X, sea[0][:, idx]], np.c_[Xt, sea[1][:, idx]]
                names += keep
            if cfg.get("rules"):
                X, Xt = np.c_[X, rule[0]], np.c_[Xt, rule[1]]
                names += list(rule_names)
            if cfg.get("match"):
                a, b, ns = match.transform(y, tr)
                X, Xt, names = np.c_[X, a], np.c_[Xt, b], names + ns
            if cfg.get("structural_te"):
                a, b, ns = structural_encoding(d["Xb_tr"], d["Xb_te"], base_names, bids, tbids, y, L, tr)
                X, Xt, names = np.c_[X, a], np.c_[Xt, b], names + ns
            if cfg.get("peer"):
                a, b, ns = peer.transform(y, np.sqrt(L), d["Xb_tr"][:, ci["is_zero"]], tr)
                X, Xt, names = np.c_[X, a], np.c_[Xt, b], names + ns
            rounds = max(1, int(np.median(iters) * 1.1)) if final else args.rounds
            if cfg.get("model") == "cat":
                from catboost import CatBoost, Pool
                cp = dict(loss_function="CrossEntropy", eval_metric="CrossEntropy", learning_rate=.06, depth=6,
                          l2_leaf_reg=10, rsm=.65, subsample=.8, bootstrap_type="Bernoulli",
                          random_seed=args.model_seed, thread_count=args.threads, verbose=False,
                          allow_writing_files=False)
                xp = cp
                bst = CatBoost({**cp, "iterations": rounds} if final else
                               {**cp, "iterations": rounds, "od_type": "Iter", "od_wait": args.patience})
                bst.fit(Pool(X[tr], label=y[tr], weight=w[tr]),
                        eval_set=None if final else Pool(X[vs], label=y[vs], weight=L[vs]),
                        use_best_model=not final)
                ni = rounds if final else bst.get_best_iteration() + 1
                pv = bst.predict(Xt if final else X[va], prediction_type="Probability")[:, 1]
            elif cfg.get("model") == "xgb":
                import xgboost as xgb
                xp = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                          device="cpu", nthread=args.threads, learning_rate=.04, max_depth=5,
                          min_child_weight=30, subsample=.8, colsample_bytree=.7, reg_lambda=30, seed=args.model_seed)
                dt = xgb.DMatrix(X[tr], label=y[tr], weight=w[tr], feature_names=names)
                dv = None if final else xgb.DMatrix(X[vs], label=y[vs], weight=L[vs], feature_names=names)
                bst = xgb.train(xp, dt, num_boost_round=rounds, evals=[] if final else [(dv, "va")],
                                early_stopping_rounds=None if final else args.patience, verbose_eval=False)
                ni = rounds if final else bst.best_iteration + 1
                pv = bst.predict(xgb.DMatrix(Xt if final else X[va], feature_names=names), iteration_range=(0, ni))
            else:
                cat = [names.index(c) for c in CATEGORICAL if c in names]
                dt = lgb.Dataset(X[tr], label=y[tr], weight=w[tr], feature_name=names, categorical_feature=cat)
                dv = None if final else lgb.Dataset(X[vs], label=y[vs], weight=L[vs], reference=dt)
                feval = None
                fit_params = params.copy()
                if cfg.get("f1stop"):
                    fit_params["metric"] = "None"
                    def feval(p, dataset):
                        labels, weights = dataset.get_label(), dataset.get_weight()
                        pred = p >= .5
                        score = 2 * np.sum(weights * labels * pred) / (np.sum(weights * labels) + np.sum(weights * pred))
                        return "weighted_f1_at_half", float(score), True
                bst = lgb.train(fit_params, dt, num_boost_round=rounds, valid_sets=[] if final else [dv], feval=feval,
                                callbacks=[] if final else [lgb.early_stopping(args.patience, verbose=False)])
                ni = rounds if final else bst.best_iteration
                pv = bst.predict(Xt if final else X[va], num_iteration=ni)
            if hard:
                pv = np.where(ra_te if final else ra_tr[va], 1.0, pv)
            if final:
                np.save(args.out / f"{tag}_test_run.npy", pv.astype(np.float32))
                bst.save_model(str(args.out / f"{tag}_final.{ {'xgb': 'json', 'cat': 'cbm'}.get(cfg.get('model'), 'txt')}"))
            else:
                oof[va] = pv
                iters.append(ni)
                tp = np.sum(L[va] * y[va] * (pv >= .5))
                score = 2 * tp / (np.sum(L[va] * y[va]) + np.sum(L[va] * (pv >= .5)))
                fixed_scores.append(float(score))
                log(f"{tag} fold {k}: rounds={ni}, repeated-run F1@0.5={score:.5f}")
            del X, Xt, bst
            gc.collect()
        f1, th = weighted_best(y, L, oof)
        # Cross-fitted threshold diagnostic, NOT fully nested model selection.
        cross = np.zeros(len(y), bool)
        for k in range(5):
            tr, va = fold != k, fold == k
            _, t = weighted_best(y[tr], L[tr], oof[tr])
            cross[va] = oof[va] >= t
        cross_f1 = 2 * np.sum(L * y * cross) / (np.sum(L * y) + np.sum(L * cross))
        result = dict(config=cfg, params=xp if cfg.get("model") in ("xgb", "cat") else fit_params,
                      signature=signature, fold_seed=args.seed, f1_repeated=f1, threshold=th,
                      cross_threshold_f1=float(cross_f1), folds_at_half=fixed_scores, iters=iters,
                      features=names, max_rounds=args.rounds, patience=args.patience,
                      early_stopping_metric="weighted_f1_at_half" if cfg.get("f1stop") else "weighted_logloss",
                      note="Repeated runs only; cross-threshold score is not nested model selection")
        results[tag] = result
        np.save(args.out / f"{tag}_oof_run.npy", oof.astype(np.float32))
        (args.out / f"{tag}_cv.json").write_text(json.dumps(result, indent=2))
        log(f"DONE {tag}: F1={f1:.5f}, cross-threshold={cross_f1:.5f}, threshold={th:.4f}")
    log("Research batch complete")


if __name__ == "__main__":
    main()
