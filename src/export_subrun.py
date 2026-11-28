"""Write submissions/sub_r900c_bc_mag.csv = sub_r900c_mag + sub-run rules B and C (src/subrun_rules.py).

Same run model, row model, threshold (not re-tuned) and magnitude rule as sub_r900c_mag. Without B / C the script must
reproduce submissions/sub_r900c_mag.csv row by row (asserted). Local file only; nothing is uploaded.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

import subrun_rules as SR
from compare_context import Evaluator, counts, f1_counts
from magnitude_rule import flagged_rows
from train import best_f1

TH = 0.23868831253238024
SRC, OUT = Path("outputs/consistency42/sub_r900c_mag"), Path("submissions/sub_r900c_bc_mag.csv")


def main():
    ev = Evaluator(Path("cache"), Path("outputs/row42"))
    y, rule_te = ev.y, ev.setup("test")[2]
    t = np.load(f"{SRC}.test.npy").astype(np.float64)
    th32 = np.float32(TH)
    c, b = SR.masks_test("cache", y)
    flag = pl.Series(flagged_rows("cache")["row_id"])
    ids = pl.Series(ev.d["row_id"])
    mag = ids.is_in(flag.implode()).to_numpy()

    def file(p):
        return pl.DataFrame({"row_id": ids, "anomaly": ((p >= th32) | mag).astype(np.int8)}).sort("row_id")

    ref = pl.read_csv("submissions/sub_r900c_mag.csv").sort("row_id")
    base = file(t)
    assert base["row_id"].equals(ref["row_id"])
    diff = int((base["anomaly"].to_numpy() != ref["anomaly"].to_numpy()).sum())
    assert diff == 0, diff
    sub = file(SR.apply(t, c, b, rule_te))
    sample = pl.read_csv("data/sample_submission.csv").sort("row_id")
    assert sub["row_id"].equals(sample["row_id"]) and sub["anomaly"].is_in([0, 1]).all()
    sub.write_csv(OUT)
    o = np.load(f"{SRC}.oof.npy").astype(np.float64)
    co, bo = SR.masks_train("cache", y, ev.fold)
    q = SR.apply(o, co, bo, ev.setup("train")[2])
    f = lambda p, th: float(f1_counts(counts(y, p >= th, ev.bi).sum(axis=1)))
    a, r = sub["anomaly"].to_numpy(), ref["anomaly"].to_numpy()
    info = dict(threshold=TH, oof_f1=f(q, th32), oof_f1_before=f(o, th32), oof_best_after=best_f1(y, q),
                positives=int(a.sum()), added=int(((a == 1) & (r == 0)).sum()), removed=int(((a == 0) & (r == 1)).sum()),
                reproduces_reference=True, sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
                status="Local offline candidate, not uploaded")
    OUT.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
