"""Critique round 6 (docs/research_20261120_critique6.md): reproduces every number of the report except the
model runs of src/residual_te.py.

  public         Public 0.94303 (sub_reg_mag) -> 0.94655 (sub_r900c_mag): which rows changed, and how much of
                 the gain one 1,057-row run explains (F1 = 2TP / (P + A) on Public, S = P + A ~ 279-285K).
  contamination  How much of the target encoding of non-rule runs is rule-A mass, and how the all-row TE vs
                 the residual (non-rule rows only) TE rank non-rule runs, overall / long ambiguous zero runs /
                 by peer-pool size. Needs outputs/residual_te/res_te_s42.npz (residual_te.py build).
  pooling        Within-series pooling of the ambiguous long zero runs (labels are per-series conventions)
                 on both building splits, with the concentration audit below.
  rowproc        Row-model test procedure (full refit vs fold average with fold-consistent TE) on singles.

`gain_audit(ev, p_a, p_b)` is the reusable part: besides the full-row F1 / paired bootstrap it reports how
CONCENTRATED an error change is (series-level Kish n_eff of the per-series error deltas, the top series,
and the net change after dropping the two series with the largest gain). A change carried by <= 3 series
is a long-run flip, not a model improvement.

Run from the project root:  $env:PYTHONPATH="src"; python -X utf8 src/critique6.py public contamination pooling rowproc
Competition data only; nothing is uploaded.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from compare_context import Evaluator, f1_counts
from explore_robust import Data

CACHE = Path("cache")
SEEDS = (17, 1)
OOF = {42: "outputs/rounds42/oof_r900_ms{}.npy", 137: "outputs/consistency42/split137_ms{}.npy"}


def series_of_rows():
    k = pl.read_parquet(CACHE / "feat_train.parquet", columns=["building_id", "meter"])
    return k["building_id"].to_numpy() * 10 + k["meter"].to_numpy()


def gain_audit(ev, p_a, p_b, srow):
    """Full-row comparison of two expanded OOF vectors (each at its own optimal threshold)."""
    ma, ca, _ = ev.metrics(p_a)
    mb, cb, _ = ev.metrics(p_b)
    dlt = f1_counts(cb[:, ev.draws].sum(axis=2)) - f1_counts(ca[:, ev.draws].sum(axis=2))
    ea, eb = (p_a >= ma["threshold"]) != ev.y, (p_b >= mb["threshold"]) != ev.y
    su, si = np.unique(srow, return_inverse=True)
    d = np.bincount(si, weights=eb.astype(float) - ea)
    w = np.abs(d[d != 0])
    top_gain = np.argsort(d)[:2]
    return dict(f1=(ma["f1"], mb["f1"]), cross=(ma["cross_threshold_f1"], mb["cross_threshold_f1"]),
                residual_ap=(ma["residual_ap"], mb["residual_ap"]), threshold=(ma["threshold"], mb["threshold"]),
                paired_95=np.quantile(dlt, [.025, .5, .975]).round(4).tolist(), p_positive=float(np.mean(dlt > 0)),
                errors=(int(ea.sum()), int(eb.sum())), series_better=int((d < 0).sum()), series_worse=int((d > 0).sum()),
                series_neff=float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.,
                top=[(int(su[i]), int(d[i])) for i in np.argsort(-np.abs(d))[:5]],
                net_without_top2_gainers=int(d.sum() - d[top_gain].sum()))


# --------------------------------------------------------------------------- parts
def part_public():
    te = pl.read_parquet(CACHE / "test.parquet", columns=["row_id", "building_id", "meter", "meter_reading"])
    a = pl.read_csv("submissions/sub_reg_mag.csv").rename({"anomaly": "a"})
    b = pl.read_csv("submissions/sub_r900c_mag.csv").rename({"anomaly": "b"})
    x = te.join(a, on="row_id").join(b, on="row_id").filter(pl.col("a") != pl.col("b"))
    print(f"changed rows {x.height}: added {int((x['b'] == 1).sum())}, removed {int((x['b'] == 0).sum())}")
    print(x.group_by(["building_id", "meter"]).agg(added=(pl.col("b") == 1).sum(), removed=(pl.col("b") == 0).sum(),
                                                   zero=(pl.col("meter_reading") == 0).sum())
          .sort(pl.col("added") + pl.col("removed"), descending=True).head(5))
    f_old, f_new = 0.94303, 0.94655
    for S in (278.9e3, 281.9e3, 285e3):
        f = 2 * (f_old * S / 2) / (S - 1057)
        print(f"S={S:,.0f}: 1,057 false positives removed -> {f:.5f}; observed {f_new}, residual {f_new - f:+.5f}")


def part_contamination():
    d = np.load(CACHE / "runs_min2_f5_s42.npz", allow_pickle=True)
    z = np.load("outputs/residual_te/res_te_s42.npz")
    names = [str(n) for n in z["names"]]
    ra = np.load("outputs/context42/features.npz")["rule_tr"][:, 0] > 0
    fold, ys = d["fold_sel"], d["ysoft"]
    L = d["len_tr"][d["sel_tr"]].astype(float)
    fn = [str(n) for n in d["feat_names"]]
    zero = d["Xb_tr"][:, fn.index("is_zero")] > .5
    meter = d["Xb_tr"][:, fn.index("meter")].astype(int)
    std, res = np.zeros((len(L), 14), np.float32), np.zeros((len(L), 14), np.float32)
    for k in range(5):
        m = fold == k
        std[m], res[m] = d["te_folds"][k][m], z["train"][k][m]
    amb = ~ra & zero & (L >= 48) & (meter > 0)
    yb = ys > .5
    for col in ("te_smt", "te_smtz", "te_st"):
        j, jn = names.index(col), names.index(col + "_n")
        pos_all = np.nan_to_num(std[:, j]) * np.nan_to_num(std[:, jn])
        n_rule = np.nan_to_num(std[:, jn]) - np.nan_to_num(res[:, jn])        # rule-A rows are all positive
        share = np.divide(n_rule, pos_all, out=np.full(len(L), np.nan), where=pos_all > 0)
        for name, m in (("non-rule runs", ~ra), ("long ambiguous zero runs", amb)):
            ok = m & np.isfinite(share)
            print(f"{col:8s} {name:25s}: rule-A share of the TE's positive mass {np.average(share[ok], weights=L[ok]):.3f}")
    for name, m in (("all non-rule runs", ~ra), ("long ambiguous zero runs", amb)):
        for col in ("te_smt", "te_smtz", "te_st", "te_smdz", "te_smmz"):
            j, out = names.index(col), []
            for arr in (std, res):
                ok = m & np.isfinite(arr[:, j])
                out.append((roc_auc_score(yb[ok], arr[ok, j], sample_weight=L[ok]), roc_auc_score(yb[ok], arr[ok, j])))
            print(f"{name:25s} {col:8s} AUC rows/runs: all-row {out[0][0]:.3f}/{out[0][1]:.3f}  "
                  f"residual {out[1][0]:.3f}/{out[1][1]:.3f}")
    j, n = names.index("te_smt"), np.nan_to_num(std[:, names.index("te_smt_n")])
    for lo, hi in ((0, 1.5), (1.5, 3.5), (3.5, 8), (8, 15), (15, 99)):
        m = ~ra & (n > lo) & (n <= hi) & np.isfinite(std[:, j]) & np.isfinite(res[:, j])
        a = [roc_auc_score(yb[m], arr[m, j], sample_weight=L[m]) for arr in (std, res)]
        print(f"pool ({lo},{hi}] buildings: runs {m.sum():6d} rows {L[m].sum():7.0f} positive rows "
              f"{np.sum(L[m] * ys[m]):6.0f} | row-weighted AUC all-row {a[0]:.3f} residual {a[1]:.3f}")


def part_pooling():
    ev = Evaluator(CACHE, Path("outputs/row42"))
    D = Data(CACHE, 42)
    zero = D.d["Xb_tr"][:, D.names.index("is_zero")] > .5
    meter = D.d["Xb_tr"][:, D.names.index("meter")].astype(int)
    runs = pl.read_parquet(CACHE / "feat_train.parquet", columns=["building_id", "meter", "run_id"]).unique() \
        .sort(["building_id", "meter", "run_id"])
    series = (runs["building_id"].to_numpy() * 10 + runs["meter"].to_numpy())[D.d["sel_tr"]]
    amb = ~D.ra & zero & (D.L >= 48) & (meter > 0)
    g = pl.DataFrame({"s": series[amb], "y": D.y[amb], "L": D.L[amb]}).group_by("s").agg(
        n=pl.len(), rate=(pl.col("y") * pl.col("L")).sum() / pl.col("L").sum())
    multi = g.filter(pl.col("n") >= 2)
    print(f"ambiguous long zero runs {amb.sum()} in {g.height} series; {multi.height} series with >= 2 runs, "
          f"{multi.filter((pl.col('rate') > .02) & (pl.col('rate') < .98)).height} of them mixed")
    srow = series_of_rows()
    _, inv = np.unique(series[amb], return_inverse=True)
    la = D.L[amb]

    def pooled(p, how, lam=1.):
        pa, q = np.clip(p[amb], 1e-6, 1 - 1e-6), p.copy()
        if how == "mean":
            m = np.bincount(inv, weights=pa) / np.bincount(inv)
        elif how == "lmean":
            m = np.bincount(inv, weights=pa * la) / np.bincount(inv, weights=la)
        elif how == "logit":
            m = 1 / (1 + np.exp(-np.bincount(inv, weights=np.log(pa / (1 - pa))) / np.bincount(inv)))
        else:
            m = np.zeros(inv.max() + 1)
            np.maximum.at(m, inv, pa)
        q[amb] = (1 - lam) * pa + lam * m[inv]
        return q

    for split, pattern in OOF.items():
        p = np.mean([np.load(pattern.format(s)) for s in SEEDS], axis=0).astype(float)
        for how, lam in (("mean", 1), ("lmean", 1), ("logit", 1), ("max", 1), ("mean", .5), ("logit", .5)):
            r = gain_audit(ev, ev.expand(p), ev.expand(pooled(p, how, lam)), srow)
            print(f"split {split} {how:5s} lam {lam}: F1 {r['f1'][0]:.5f}->{r['f1'][1]:.5f} cross {r['cross'][1]:.5f} "
                  f"resAP {r['residual_ap'][0]:.5f}->{r['residual_ap'][1]:.5f} th {r['threshold'][1]:.4f} "
                  f"paired {r['paired_95']} P(>0) {r['p_positive']:.2f} | errors {r['errors']} series +{r['series_better']}"
                  f"/-{r['series_worse']} n_eff {r['series_neff']:.1f} top {r['top'][:3]} "
                  f"net w/o top-2 gainers {r['net_without_top2_gainers']:+d}")


def part_rowproc():
    run_t = np.mean([np.load(f"outputs/consistency42/test_cons_ms{s}.npy") for s in SEEDS], axis=0).astype(float)
    run_o = np.mean([np.load(OOF[42].format(s)) for s in SEEDS], axis=0).astype(float)
    for row in ("outputs/row42", "outputs/rowrounds42/r100", "outputs/rowrounds42/r200", "outputs/rowrounds42/r400"):
        ev = Evaluator(CACHE, Path(row))
        o, t = ev.expand(run_o), ev.expand(run_t, "test")
        m, _, _ = ev.metrics(o)
        s_tr, s_te = ev.d["len_tr"][ev.d["run_tr"]] == 1, ev.d["len_te"][ev.d["run_te"]] == 1
        print(f"{row:26s} OOF F1 {m['f1']:.5f} th {m['threshold']:.4f} | singles >= th per 1000: "
              f"OOF {np.mean(o[s_tr] >= m['threshold']) * 1e3:.3f} test {np.mean(t[s_te] >= m['threshold']) * 1e3:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["public", "contamination", "pooling", "rowproc"])
    for p in ap.parse_args().parts:
        print(f"=== {p}", flush=True)
        dict(public=part_public, contamination=part_contamination, pooling=part_pooling, rowproc=part_rowproc)[p]()


if __name__ == "__main__":
    main()
