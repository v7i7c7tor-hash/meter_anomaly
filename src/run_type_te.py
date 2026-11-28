"""Run-type target encoding (critique round 7): how do OTHER buildings of the site label runs of the same TYPE?

Existing TE keys are all time keys (hour / day / month). Type keys (non-rule runs only, building-level means so one long
series counts once, leave-own-building-out, shrunk with M = 2 buildings toward the all-site rate of the type):
  K1 site x meter x zero x length bin      K2 site x zero x length bin
  K3 K1 x "run lies inside hours [3000, 7500]"
Pre-registered: adopt only if F1 does not drop on either split, mean gain >= 0.002, residual AP does not drop,
series n_eff of the error change >= 10, no net regression without the two best series.
    python src/run_type_te.py [--report] [--splits 42 137]       (resumable; outputs/run_type/)
Competition data only; nothing is uploaded.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from compare_context import Evaluator
from explore_robust import Data, params_for
from rule_a2 import audit, score
from train_runs import log

OUT, CACHE, SEEDS, M = Path("outputs/run_type"), Path("cache"), (17, 1), 2.
BASE = {42: "outputs/rounds42/oof_r900_ms{}.npy", 137: "outputs/consistency42/split137_ms{}.npy"}
NAMES = [f"rt{k}_{s}" for k in (1, 2, 3) for s in ("rate", "n")]
EDGES = [3, 6, 12, 24, 48]


def run_keys(D, part):
    s = "tr" if part == "train" else "te"
    f = pl.read_parquet(CACHE / f"feat_{part}.parquet", columns=["timestamp"])
    h = (f["timestamp"].dt.epoch("s") // 3600).to_numpy()
    h = h - 1451606400 // 3600
    rk, sel = D.d[f"run_{s}"], D.d[f"sel_{s}"]
    n = len(D.d[f"len_{s}"])
    h0, h1 = np.full(n, 10**9), np.full(n, -1)
    np.minimum.at(h0, rk, h)
    np.maximum.at(h1, rk, h)
    c = [str(x) for x in D.d["feat_names"]]
    X = D.d[f"Xb_{s}"]
    site, meter, z = (X[:, c.index(k)].astype(int) for k in ("site_id", "meter", "is_zero"))
    L = D.d[f"len_{s}"][sel]
    lb = np.digitize(L, EDGES)
    w = ((h0[sel] >= 3000) & (h1[sel] <= 7500)).astype(int)
    t = meter * 100 + z * 10 + lb
    return dict(site=site, t1=t, k1=site * 1000 + t, k2=site * 1000 + z * 10 + lb, t2=z * 10 + lb,
                k3=(site * 1000 + t) * 2 + w, t3=t * 2 + w)


def encode(D, K, KT, fit):
    """(train block with leave-own-building-out, test block)."""
    y, w = D.y, np.sqrt(D.L)
    _, b = np.unique(D.building, return_inverse=True)
    out, oute = [], []
    for k, t in (("k1", "t1"), ("k2", "t2"), ("k3", "t3")):
        def build(key):
            u, g = np.unique(key[fit] * 10000 + b[fit], return_inverse=True)
            s, c = np.bincount(g, weights=(y * w)[fit]), np.bincount(g, weights=w[fit])
            r, kk = s / c, u // 10000
            G = int(max(K[k].max(), K[t].max(), KT[k].max(), KT[t].max())) + 1
            return np.bincount(kk, weights=r, minlength=G), np.bincount(kk, minlength=G).astype(float), dict(zip(u.tolist(), r.tolist()))
        S, N, own = build(K[k])
        T, TN, _ = build(K[t])
        o = np.array([own.get(int(x), np.nan) for x in K[k] * 10000 + b])
        has = np.isfinite(o)
        s, n = S[K[k]] - np.where(has, o, 0), N[K[k]] - has
        ts, tn = T[K[t]], np.maximum(TN[K[t]], 1)
        out += [(s + M * ts / tn) / (n + M), n]
        s, n = S[KT[k]], N[KT[k]]
        oute += [(s + M * T[KT[t]] / np.maximum(TN[KT[t]], 1)) / (n + M), n]
    return np.column_stack(out).astype(np.float32), np.column_stack(oute).astype(np.float32)


def train(splits):
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    te42 = np.load("outputs/consistency42/te_test_folds.npy")
    for split in splits:
        D = Data(CACHE, split)
        K, KT = run_keys(D, "train"), run_keys(D, "test")
        f, d = D.feat, D.d
        names = D.names + NAMES
        for seed in SEEDS:
            for k in range(5):
                part = OUT / "parts" / f"s{split}_ms{seed}_k{k}.npz"
                if part.exists():
                    continue
                a, b = encode(D, K, KT, (D.fold != k) & ~D.ra)
                X = np.c_[D.X(d["te_folds"][k]), a]
                tr, va = np.where(D.fold != k)[0], D.fold == k
                dt = lgb.Dataset(X[tr], label=D.y[tr], weight=D.w[tr], feature_name=names, categorical_feature=D.cat)
                bst = lgb.train(params_for(seed, 12), dt, num_boost_round=900)
                oof, test = bst.predict(X[va]).astype(np.float32), np.zeros(0, np.float32)
                if k == 0 and seed == 17:
                    g = dict(zip(names, bst.feature_importance("gain")))
                    log(f"gain share {[(n, round(g[n] / sum(g.values()), 4)) for n in NAMES]}")
                del X, dt
                if split == 42:
                    test = bst.predict(np.c_[d["Xb_te"], te42[k], f["rule_te"], f["context_te"], f["regime_te"], b]).astype(np.float32)
                np.savez(part, oof=oof, test=test)
                del bst
                gc.collect()
                log(f"{part.stem} done")
        del D
        gc.collect()


def report():
    ev = Evaluator(CACHE, Path("outputs/row42"))
    y, series, rule = ev.y, ev.series[ev.si], ev.setup("train")[2]
    keep, rep = np.ones(len(y), bool), {}
    for split, f in BASE.items():
        fold = np.load(CACHE / f"runs_min2_f5_s{split}.npz", allow_pickle=True)["fold_sel"]
        if not all((OUT / "parts" / f"s{split}_ms{s}_k{k}.npz").exists() for s in SEEDS for k in range(5)):
            continue
        def oof(seeds):
            p = np.zeros(len(fold))
            for s in seeds:
                for k in range(5):
                    p[fold == k] += np.load(OUT / "parts" / f"s{split}_ms{s}_k{k}.npz")["oof"] / len(seeds)
            return ev.expand(p)
        pb = ev.expand(np.mean([np.load(f.format(s)) for s in SEEDS], axis=0).astype(float))
        b, p = score(y, pb, rule, keep), oof(SEEDS)
        m = score(y, p, rule, keep)
        m["audit"], m["seed_f1"] = audit(y, pb, b["th"], p, m["th"], series, keep), [score(y, oof((s,)), rule, keep)["f1"] for s in SEEDS]
        rep[str(split)] = dict(base=b, run_type=m)
        log(f"s{split}: F1 {b['f1']:.5f} -> {m['f1']:.5f} ({m['f1'] - b['f1']:+.5f}) th {m['th']:.4f} resAP {m['res_ap'] - b['res_ap']:+.5f} "
            f"seeds {np.round(m['seed_f1'], 5).tolist()} {m['audit']}")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--splits", nargs="+", type=int, default=[42, 137])
    a = ap.parse_args()
    if not a.report:
        train(a.splits)
    report()
