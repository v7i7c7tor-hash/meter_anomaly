"""Blend OOF/test predictions of several runs, pick the F1-optimal threshold
on OOF, and write a validated submission.

Usage:
  python src/blend.py --out <file.csv> --runs <dir>,<tag>[,weight] [<dir>,<tag>[,weight] ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import f1_score

from train import best_f1, run_smooth

N_TEST = 3_999_646


def lseg_smooth(p: np.ndarray, feat_path: Path, beta: float) -> np.ndarray:
    """Partially pull predictions towards their blip-tolerant low-segment mean
    (rows are in feature-file order, the same order as the saved predictions)."""
    k = pl.read_parquet(feat_path, columns=["building_id", "meter", "lseg_id", "glow"])
    lk = k.select(pl.struct(["building_id", "meter", "lseg_id"]).rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()
    glow = k["glow"].to_numpy()
    m = (np.bincount(lk, weights=p) / np.bincount(lk))[lk]
    return np.where(glow, beta * p + (1 - beta) * m, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rank", action="store_true", help="average ranks instead of probabilities")
    ap.add_argument("--cache", type=Path, default=None, help="feature cache (needed for --lseg-beta < 1)")
    ap.add_argument("--lseg-beta", type=float, default=1.0,
                    help="p <- beta*p + (1-beta)*mean(p over the blip-tolerant low segment)")
    ap.add_argument("--elec-rule", action="store_true", help="electricity (meter 0) zero readings -> anomaly")
    ap.add_argument("--threshold", type=float, default=None, help="override the OOF-optimal threshold")
    args = ap.parse_args()

    oofs, tests, ws = [], [], []
    ref = None
    for spec in args.runs:
        parts = spec.split(",")
        d, tag = Path(parts[0]), parts[1]
        w = float(parts[2]) if len(parts) > 2 else 1.0
        oofs.append(np.load(d / f"{tag}_oof.npy").astype(np.float64))
        tests.append(np.load(d / f"{tag}_test.npy").astype(np.float64))
        ws.append(w)
        if ref is None:
            ref = d
        print(f"{d.name}/{tag}: weight {w}, OOF best F1 (smoothed) "
              f"{json.loads((d / f'{tag}_cv.json').read_text())['f1_smooth']:.5f}")
    y = np.load(ref / "y.npy")
    run_tr, run_te = np.load(ref / "run_tr.npy"), np.load(ref / "run_te.npy")
    row_id = np.load(ref / "row_id.npy")
    fold = np.load(ref / "fold.npy")

    def to_rank(a):
        r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r / len(a)

    ws = np.array(ws) / np.sum(ws)
    if args.rank:
        # rank-average on OOF; map test through the OOF quantiles of each model
        oof = sum(w * to_rank(o) for w, o in zip(ws, oofs))
        test = sum(w * np.interp(t, np.sort(o), np.linspace(0, 1, len(o))) for w, o, t in zip(ws, oofs, tests))
    else:
        oof = sum(w * o for w, o in zip(ws, oofs))
        test = sum(w * t for w, t in zip(ws, tests))

    oof_s = run_smooth(oof, run_tr)
    test_s = run_smooth(test, run_te)
    if args.lseg_beta < 1.0:
        oof_s = lseg_smooth(oof_s, args.cache / "feat_train.parquet", args.lseg_beta)
        test_s = lseg_smooth(test_s, args.cache / "feat_test.parquet", args.lseg_beta)
    if args.elec_rule:
        for part, arr in (("train", oof_s), ("test", test_s)):
            k = pl.read_parquet(args.cache / f"feat_{part}.parquet", columns=["meter", "is_zero"])
            arr[(k["meter"].to_numpy() == 0) & k["is_zero"].to_numpy()] = 1.0
    f1, th = best_f1(y, oof_s)
    print(f"blend OOF F1 (smoothed) {f1:.5f} @ {th:.4f}")
    if args.threshold is not None:
        th = args.threshold
        print(f"threshold overridden -> {th}: OOF F1 {f1_score(y, oof_s >= th):.5f}")
    for k in np.unique(fold):
        m = fold == k
        print(f"   fold {k}: {f1_score(y[m], oof_s[m] >= th):.5f}")
    # sensitivity of F1 to the threshold
    for d in (-0.1, -0.05, 0.05, 0.1):
        print(f"   th {th + d:.3f}: F1 {f1_score(y, oof_s >= th + d):.5f}")

    pred = (test_s >= th).astype(np.int8)
    sub = pl.DataFrame({"row_id": row_id.astype(np.int64), "anomaly": pred}).sort("row_id")
    # validate format
    assert sub.height == N_TEST, sub.height
    assert sub["row_id"].n_unique() == N_TEST
    assert sub["row_id"].min() == 0 and sub["row_id"].max() == N_TEST - 1
    assert set(sub["anomaly"].unique().to_list()) <= {0, 1}
    assert sub.null_count().sum_horizontal().item() == 0
    sub.write_csv(args.out)
    print(f"wrote {args.out}: positive rate {pred.mean():.4f} (train {y.mean():.4f}, OOF pred {np.mean(oof_s >= th):.4f})")


if __name__ == "__main__":
    main()
