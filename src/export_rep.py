"""Final submission (critique round 8, adopted 2026-11-26 after Public 0.94973):
test = mean of 25 fold models x 2 seeds (5 building splits, src/param_audit.py `repeat`), standard expansion
(10% row42, low-segment smoothing, rule A), rules B + C, magnitude rule, threshold 0.34.

    python src/export_rep.py --threshold 0.34 --out submissions/sub_rep_th34_bc_mag.csv \
        [--reference submissions/probe_rep_th34.csv]

--reference: an existing file to compare with (reported, never fatal: a different CPU / thread count can move a
few rows near the threshold). Writes <out>.json with counts and the SHA-256. Local file only; nothing is uploaded.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

import subrun_rules as SR
from compare_context import Evaluator
from magnitude_rule import flagged_rows
from param_audit import CACHE, OUT, SEEDS, SPLITS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    a = ap.parse_args()
    ev = Evaluator(CACHE, Path("outputs/row42"))
    c, b = SR.masks_test(CACHE, ev.y)
    rule = ev.setup("test")[2]
    ids = pl.Series(ev.d["row_id"])
    mag = ids.is_in(pl.Series(flagged_rows(str(CACHE))["row_id"]).implode()).to_numpy()
    parts = [OUT / "parts" / f"base_s{s}_ms{m}_k{k}.npz" for s in SPLITS for m in SEEDS for k in range(5)]
    missing = [p.name for p in parts if not p.exists()]
    assert not missing, f"missing fold models (run param_audit.py repeat): {missing[:5]}"
    t = np.mean([np.load(p)["test"] for p in parts], axis=0).astype(float)
    p = SR.apply(ev.expand(t, "test"), c, b, rule)
    sub = pl.DataFrame({"row_id": ids, "anomaly": ((p >= np.float32(a.threshold)) | mag).astype(np.int8)}).sort("row_id")
    sample = pl.read_csv("data/sample_submission.csv").sort("row_id")
    assert sub["row_id"].equals(sample["row_id"]) and sub["anomaly"].is_in([0, 1]).all()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sub.write_csv(a.out)
    info = dict(threshold=a.threshold, fold_models=len(parts), rows=sub.height, positives=int(sub["anomaly"].sum()),
                sha256=hashlib.sha256(a.out.read_bytes()).hexdigest(), status="Local file, not uploaded")
    if a.reference and a.reference.exists():
        ref = pl.read_csv(a.reference).sort("row_id")
        x, r = sub["anomaly"].to_numpy(), ref["anomaly"].to_numpy()
        near = np.abs(p - a.threshold) < .01
        info["vs_reference"] = dict(reference=str(a.reference), differ=int((x != r).sum()),
                                    added=int(((x == 1) & (r == 0)).sum()), removed=int(((x == 0) & (r == 1)).sum()),
                                    rows_near_threshold=int(near.sum()))
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
