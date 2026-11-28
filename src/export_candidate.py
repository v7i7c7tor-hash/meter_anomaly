"""Export a run-level recipe (OOF + test .npy lists) as a full submission with the standard expansion.

Standard expansion = Evaluator.expand (10% row42 model, low-segment smoothing, rule A forced to 1); the
threshold is the full-row OOF optimum of the same recipe. Optionally applies the magnitude rule
(src/magnitude_rule.py, factor 10) and reports how the file differs from a reference submission.

    python src/export_candidate.py --oof a_oof.npy b_oof.npy --test a_test.npy b_test.npy \
        --out submissions/x.csv [--magnitude] [--reference submissions/sub_reg_mag.csv]

Local file only; nothing is uploaded.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from compare_context import Evaluator
from magnitude_rule import flagged_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--magnitude", action="store_true")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--row", type=Path, default=Path("outputs/row42"),
                    help="row-model directory (row42_oof.npy / row42_test.npy / fold.npy / y.npy / row_id.npy)")
    a = ap.parse_args()
    assert len(a.oof) == len(a.test)
    ev = Evaluator(a.cache, a.row)
    oof = ev.expand(np.mean([np.load(f) for f in a.oof], axis=0).astype(float))
    m, _, _ = ev.metrics(oof)
    test = ev.expand(np.mean([np.load(f) for f in a.test], axis=0).astype(float), "test")
    sub = pl.DataFrame({"row_id": ev.d["row_id"], "anomaly": (test >= m["threshold"]).astype(np.int8)}).sort("row_id")
    sample = pl.read_csv("data/sample_submission.csv").sort("row_id")
    assert np.array_equal(sub["row_id"].to_numpy(), sample["row_id"].to_numpy())
    assert sub["row_id"].n_unique() == sub.height and np.isfinite(test).all()
    n_mag = 0
    if a.magnitude:
        flag = flagged_rows(str(a.cache))
        n_mag = int(sub.filter(pl.col("row_id").is_in(flag["row_id"].implode()) & (pl.col("anomaly") == 0)).height)
        sub = sub.with_columns(anomaly=pl.when(pl.col("row_id").is_in(flag["row_id"].implode())).then(1)
                               .otherwise(pl.col("anomaly")).cast(pl.Int8))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sub.write_csv(a.out)
    np.save(a.out.with_suffix(".oof.npy"), oof.astype(np.float32))
    np.save(a.out.with_suffix(".test.npy"), test.astype(np.float32))
    info = dict(oof=a.oof, test=a.test, row=str(a.row), threshold=m["threshold"], metrics=m, magnitude_added=n_mag,
                rows=sub.height, positive_rows=int(sub["anomaly"].sum()),
                sha256=hashlib.sha256(a.out.read_bytes()).hexdigest(), status="Local offline candidate, not uploaded")
    if a.reference:
        ref = pl.read_csv(a.reference).sort("row_id")
        x, r = sub["anomaly"].to_numpy(), ref["anomaly"].to_numpy()
        info["vs_reference"] = dict(reference=str(a.reference), reference_positives=int(r.sum()),
                                    added=int(((x == 1) & (r == 0)).sum()), removed=int(((x == 0) & (r == 1)).sum()))
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"{a.out}: F1 {m['f1']:.5f} th {m['threshold']:.4f} cross {m['cross_threshold_f1']:.5f}; "
          f"positives {info['positive_rows']:,} (magnitude +{n_mag}); {info.get('vs_reference', '')}")


if __name__ == "__main__":
    main()
