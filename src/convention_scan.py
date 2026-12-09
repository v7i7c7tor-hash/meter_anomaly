"""Round 9 (2026-12-09): scan the residual OOF errors of the final pipeline for row-level conventions that are
consistent ACROSS buildings (like rules B and C), MIGRATION.md 5.4 item 2.

    python src/convention_scan.py oof     # heavy (~Evaluator): full OOF of the 5 splits, B + C applied -> outputs/conv9
    python src/convention_scan.py scan    # light: error table by site x meter x run kind x length x position

Final pipeline = 50 run models (param_audit `repeat`, tag "base"), 10% row42, low-segment smoothing 0.15, rule A,
rules B + C, threshold 0.34 (magnitude rule has no train rows). A cell is a candidate only if its training label is
consistent across buildings (building-level majority share and n_eff), never if one or two series carry it.
Competition data only; local files only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

OUT = Path("outputs/conv9")
TH = np.float32(0.34)
LEN_EDGES = [1, 2, 6, 12, 24, 48, 168, 720, 10 ** 9]
LEN_NAMES = ["1", "2-5", "6-11", "12-23", "24-47", "48-167", "168-719", "720+"]


def part_oof(_):
    from param_report import Ctx, load
    from param_audit import SPLITS
    OUT.mkdir(parents=True, exist_ok=True)
    C = Ctx()
    np.save(OUT / "y.npy", C.y.astype(np.int8))
    np.save(OUT / "rule.npy", C.rule)
    for s in SPLITS:
        p = C.full(load("base", s), s).astype(np.float32)
        fold = C.ev.d["fold_row"] if s == 42 else np.load(f"outputs/param8/te_s{s}.npz")["fold_row"]
        np.save(OUT / f"oof_s{s}.npy", p)
        np.save(OUT / f"fold_s{s}.npy", fold.astype(np.int8))
        print(f"split {s}: F1@0.34 {C.f1(p, TH):.5f}", flush=True)


def table():
    f = pl.read_parquet("cache/feat_train.parquet",
                        columns=["building_id", "meter", "site_id", "timestamp", "meter_reading", "is_zero",
                                 "run_len", "run_pos", "hour", "dow", "gap_p", "gap_n"])
    s = f["building_id"].to_numpy().astype(np.int64) * 10 + f["meter"].to_numpy()
    assert (np.diff(s) >= 0).all(), "rows must be grouped by series"
    z, L, pos = f["is_zero"].to_numpy().astype(bool), f["run_len"].to_numpy(), f["run_pos"].to_numpy()
    same_prev = np.r_[False, s[1:] == s[:-1]]
    same_next = np.r_[s[:-1] == s[1:], False]
    prev_z = np.r_[False, z[:-1]] & same_prev
    next_z = np.r_[z[1:], False] & same_next
    prev_L = np.r_[0, L[:-1]] * same_prev
    next_L = np.r_[L[1:], 0] * same_next
    kind = np.where(z, np.where(L >= 2, "zero_run", "zero_1"),
                    np.where(L >= 12, "nz_stuck", np.where(L >= 2, "nz_short", "nz_1")))
    where = np.where(L == 1, "single", np.where(pos == 0, "first", np.where(pos == L - 1, "last", "inner")))
    # neighbourhood of zero runs: the non-zero row right after / before a zero run of >= 2 rows
    after_z = ~z & prev_z & (prev_L >= 2)
    nb = np.where(after_z, "after_zero", np.where(~z & next_z & (next_L >= 2), "before_zero", "-"))
    lb = np.digitize(L, LEN_EDGES[1:-1])
    return f.select("building_id", "meter", "site_id", "hour", "dow").with_columns(
        series=pl.Series(s), kind=pl.Series(kind), where=pl.Series(where), nb=pl.Series(nb),
        lenb=pl.Series(np.array(LEN_NAMES)[lb]))


def part_scan(a):
    from param_audit import SPLITS
    y = np.load(OUT / "y.npy").astype(np.int8)
    rule = np.load(OUT / "rule.npy")
    P = np.stack([np.load(OUT / f"oof_s{s}.npy") for s in SPLITS])
    pred = (P >= TH).astype(np.int8)
    err = (pred != y).mean(axis=0)                     # average over the 5 splits
    pm = pred.mean(axis=0)
    t = table().with_columns(y=pl.Series(y), err=pl.Series(err), pm=pl.Series(pm), rule=pl.Series(rule))
    tp = (pred * y).sum(axis=1); pp = pred.sum(axis=1); A = y.sum()
    print("F1@0.34 per split:", np.round(2 * tp / (pp + A), 5).tolist(), " total errors (mean):", round(err.sum()))
    nr = t.filter(~pl.col("rule"))
    for keys in (["kind"], ["kind", "where"], ["kind", "lenb"], ["nb"]):
        g = nr.group_by(keys).agg(rows=pl.len(), y=pl.col("y").mean(), pred=pl.col("pm").mean(), err=pl.col("err").sum(),
                                  fn=(pl.col("err") * pl.col("y")).sum()).sort("err", descending=True)
        with pl.Config(tbl_rows=40, tbl_width_chars=160, float_precision=4):
            print(g)

    keys = ["site_id", "meter", "kind", "lenb", "where", "nb"]
    # building-level label share per cell: does each building follow the same convention?
    bt = nr.group_by(keys + ["building_id"]).agg(n=pl.len(), yb=pl.col("y").mean(), eb=pl.col("err").sum())
    cell = bt.group_by(keys).agg(
        rows=pl.col("n").sum(), buildings=pl.len(),
        y=(pl.col("yb") * pl.col("n")).sum() / pl.col("n").sum(),
        b_pos=(pl.col("yb") >= .9).sum(), b_neg=(pl.col("yb") <= .1).sum(),
        err=pl.col("eb").sum(), n_eff=pl.col("eb").sum() ** 2 / (pl.col("eb") ** 2).sum())
    cell = cell.with_columns(maj=(pl.col("y") >= .5).cast(pl.Int8),
                             share=pl.max_horizontal("b_pos", "b_neg") / pl.col("buildings"),
                             gain=pl.col("err") - pl.min_horizontal(pl.col("y"), 1 - pl.col("y")) * pl.col("rows"))
    cand = cell.filter((pl.col("buildings") >= 5) & (pl.col("share") >= .8) & (pl.col("gain") >= 20)).sort("gain", descending=True)
    with pl.Config(tbl_rows=60, tbl_width_chars=200, float_precision=3):
        print("\ncandidate cells (>=5 buildings, >=80% of buildings on one side, gain = errors now - minority rows):")
        print(cand.head(60))
    OUT.mkdir(exist_ok=True)
    cand.write_csv(OUT / "cells.csv")
    cell.sort("err", descending=True).write_csv(OUT / "cells_all.csv")


KEYS = ["site_id", "meter", "kind", "lenb", "where", "nb"]
EX = 10221   # series 1022/m1 (5,983 rows; moves F1 by 0.011 on its own)
"""Pre-registered 2026-12-09, BEFORE any `rule` result: the cell-majority procedure is adopted only if, at threshold
0.34, (1) the mean F1 gain over the 5 splits is > 0 with full data AND without 1022/m1, (2) >= 4 of 5 splits gain,
(3) series-level Kish n_eff of the error change >= 10 on every gaining split, (4) no regression after dropping the two
best series (summed over splits). Settings tried: min_b 5, share .8 and .9 (two settings, both reported)."""


def cell_ids(t):
    return t.select(pl.struct(KEYS).rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()


def majority_cells(cid, b, y, use, min_b, share):
    """Per cell: +1 / -1 when >= share of its >= min_b buildings (estimation rows `use`) are >= .9 / <= .1 positive."""
    t = pl.DataFrame({"c": cid[use], "b": b[use], "y": y[use].astype(np.float64)})
    g = t.group_by(["c", "b"]).agg(yb=pl.col("y").mean()).group_by("c").agg(
        nb=pl.len(), pos=(pl.col("yb") >= .9).sum(), neg=(pl.col("yb") <= .1).sum())
    g = g.filter(pl.col("nb") >= min_b)
    out = np.zeros(int(cid.max()) + 1, np.int8)
    c = g["c"].to_numpy()
    out[c[(g["pos"] / g["nb"]).to_numpy() >= share]] = 1
    out[c[(g["neg"] / g["nb"]).to_numpy() >= share]] = -1
    return out


def part_rule(a):
    from param_audit import SPLITS
    y = np.load(OUT / "y.npy").astype(np.int8)
    rule = np.load(OUT / "rule.npy")
    t = table()
    cid, b, s = cell_ids(t), t["building_id"].to_numpy(), t["series"].to_numpy()
    su, si = np.unique(s, return_inverse=True)
    ex = s != EX
    res = {}

    def f1(pred, m):
        return 2 * (pred[m] * y[m]).sum() / (pred[m].sum() + y[m].sum())

    for min_b, share in ((5, .8), (5, .9)):
        rows, gains, e_all = [], [], np.zeros(len(su))
        for sp in SPLITS:
            p = np.load(OUT / f"oof_s{sp}.npy")
            fold = np.load(OUT / f"fold_s{sp}.npy")
            q = p.copy()
            for k in np.unique(fold):
                mk = majority_cells(cid, b, y, (fold != k) & ~rule, min_b, share)[cid]
                m = (fold == k) & ~rule
                q[m & (mk == 1)] = 1
                q[m & (mk == -1)] = 0
            a0, a1 = (p >= TH).astype(np.int8), (q >= TH).astype(np.int8)
            e = np.bincount(si, weights=(a1 != y).astype(float) - (a0 != y), minlength=len(su))
            e_all += e
            w = np.abs(e[e != 0])
            r = dict(split=sp, f1=f1(a0, slice(None)), d=f1(a1, slice(None)) - f1(a0, slice(None)),
                     d_ex=f1(a1, ex) - f1(a0, ex), changed=int((a0 != a1).sum()), net_err=int(e.sum()),
                     n_eff=float(w.sum() ** 2 / max((w ** 2).sum(), 1)),
                     top=[(int(su[i]), int(e[i])) for i in np.argsort(e)[:3]])
            rows.append(r)
            print(f"min_b {min_b} share {share} split {sp}: F1 {r['f1']:.5f} d {r['d']:+.5f} d_ex1022 {r['d_ex']:+.5f} "
                  f"changed {r['changed']} net_err {r['net_err']:+d} n_eff {r['n_eff']:.1f} top {r['top']}", flush=True)
        top2 = np.argsort(e_all)[:2]
        d, dx = np.mean([r["d"] for r in rows]), np.mean([r["d_ex"] for r in rows])
        wins = sum(r["d"] > 0 for r in rows)
        ok = bool(d > 0 and dx > 0 and wins >= 4 and all(r["n_eff"] >= 10 for r in rows if r["d"] > 0)
                  and e_all.sum() - e_all[top2].sum() < 0)
        summary = dict(mean_d=d, mean_d_ex=dx, wins=wins, net_err=int(e_all.sum()),
                       net_err_without_top2=int(e_all.sum() - e_all[top2].sum()),
                       top2=[(int(su[i]), int(e_all[i])) for i in top2], adopt=ok)
        print(f"  -> {summary}", flush=True)
        res[f"{min_b}_{share}"] = dict(splits=rows, summary=summary)
    (OUT / "rule.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["oof", "scan", "rule"])
    a = ap.parse_args()
    {"oof": part_oof, "scan": part_scan, "rule": part_rule}[a.part](a)
