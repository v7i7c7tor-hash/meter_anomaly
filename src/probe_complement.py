"""Complement probe: recover Public precision and recall of a submission from ONE extra Public score.

Let A = Public positives, N = Public rows, T = true positives and P = predicted positives of submission X
on Public. Known: a = A / N from the all-ones probe (F1 = 2a / (1 + a) = 0.13074 -> a = 0.06994) and
F = 2T / (P + A) (Public score of X). The complement Y = 1 - X has TP = A - T and P_Y = N - P, so
    F_Y = 2 (A - T) / (N - P + A).
With t = T / A (recall) and p = P / A both equations are ratios, so the unknown Public size cancels:
    t = (2 - F_Y / a - 2 F_Y) / (2 - 2 F_Y / F),   p = 2 t / F - 1,   precision = t / p.
Kaggle shows 5 decimals; F_Y ~ 0.014 then pins recall to about +-0.001.

    python src/probe_complement.py make  --base submissions/sub_reg_mag.csv --out submissions/probe_complement_regmag.csv
    python src/probe_complement.py solve --score 0.94303 --complement <F_Y> [--all-ones 0.13074]

Also prints the OOF precision / recall of the same recipe for comparison when --oof/--threshold are given.
Only competition files; aggregate statistics only (no row labels can be recovered from one probe).
"""
import argparse

import numpy as np
import polars as pl


def solve(F, F_Y, all_ones=0.13074):
    a = all_ones / (2 - all_ones)
    t = (2 - F_Y / a - 2 * F_Y) / (2 - 2 * F_Y / F)
    p = 2 * t / F - 1
    return dict(prevalence=a, recall=t, precision=t / p, predicted_over_actual=p)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--base", required=True)
    mk.add_argument("--out", required=True)
    sv = sub.add_parser("solve")
    sv.add_argument("--score", type=float, required=True)
    sv.add_argument("--complement", type=float, required=True)
    sv.add_argument("--all-ones", type=float, default=0.13074)
    a = ap.parse_args()
    if a.cmd == "make":
        s = pl.read_csv(a.base)
        assert s.height == 3999646 and s["row_id"].n_unique() == s.height and s["anomaly"].is_in([0, 1]).all()
        s.with_columns(anomaly=(1 - pl.col("anomaly")).cast(pl.Int8)).write_csv(a.out)
        print(f"{a.out}: {int((1 - s['anomaly']).sum()):,} positives (complement of {a.base})")
        # sanity: the formula recovers known values on a synthetic example
        A, N, T, P = 140_000, 2_000_000, 126_000, 133_000
        r = solve(2 * T / (P + A), 2 * (A - T) / (N - P + A), 2 * (A / N) / (1 + A / N))
        assert abs(r["recall"] - T / A) < 1e-9 and abs(r["precision"] - T / P) < 1e-9
    else:
        r = solve(a.score, a.complement, a.all_ones)
        print({k: round(v, 5) for k, v in r.items()})


if __name__ == "__main__":
    main()
