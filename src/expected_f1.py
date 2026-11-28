"""Label-free estimate of the test F1 from the model's own probability distribution.

If p(y | x) were the same on train and test buildings, the OOF calibration table
(positive rate per probability bin x run-length class, row-weighted) would transfer, and
    E[TP] = sum_{pred=1} q,  E[FP] = sum_{pred=1} (1 - q),  E[FN] = sum_{pred=0} q
would give the expected test F1 (rule-A rows are certain positives). Comparing this estimate with the
OOF F1 and the Public score separates two explanations of the OOF -> Public gap
(docs/research_20261118_critique.md):
  * estimate << OOF    -> the test buildings simply contain more ambiguous probability mass;
  * estimate ~= OOF    -> the gap needs p(y | x) to change (different conventions / test-only patterns).
Related idea: Garg et al. (2022), Leveraging Unlabeled Data to Predict Out-of-Distribution Performance.

Uncertainty of the calibration table: building bootstrap of the OOF (the test side is fixed).
Competition data only; nothing is uploaded.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_context import Evaluator
from train import best_f1

LEN_CLASSES = ((1, 2), (2, 12), (12, 500), (500, 10 ** 9))


def cells(p, L, th):
    edges = np.unique(np.r_[0, .01, .02, .05, .1, .15, .2, th, .25, .3, .35, .4, .5, .6, .7, .8, .9, .95, 1.0001])
    pb = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    lc = np.zeros(len(p), int)
    for j, (a, b) in enumerate(LEN_CLASSES):
        lc[(L >= a) & (L < b)] = j
    return pb * len(LEN_CLASSES) + lc, (len(edges) - 1) * len(LEN_CLASSES)


def expected(q_cell, cell_te, pred_te, rule_te, n_cells):
    q = q_cell[cell_te]
    q[rule_te] = 1.0
    tp, fp, fn = q[pred_te].sum(), (1 - q[pred_te]).sum(), q[~pred_te].sum()
    return 2 * tp / (2 * tp + fp + fn), tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--rounds-dir", type=Path, default=Path("outputs/rounds42"))
    ap.add_argument("--r", type=int, default=900)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("outputs/expected_f1.json"))
    a = ap.parse_args()
    ev = Evaluator(a.cache, Path("outputs/row42"))
    y = ev.y.astype(float)
    load = lambda kind: np.mean([np.load(a.rounds_dir / f"{kind}_r{a.r}_ms{s}.npy") for s in (17, 1)], axis=0)  # noqa: E731
    p, pt = ev.expand(load("oof").astype(float)), ev.expand(load("test").astype(float), "test")
    _, _, rule, _ = ev.setup("train")
    _, _, rule_te, _ = ev.setup("test")
    L = ev.d["len_tr"][ev.d["run_tr"]]
    Lt = ev.d["len_te"][ev.d["run_te"]]
    f1, th = best_f1(ev.y, p)
    c_tr, n_cells = cells(p, L, th)
    c_te, _ = cells(pt, Lt, th)
    nr = ~rule

    def table(mask):
        num = np.bincount(c_tr[mask], weights=y[mask], minlength=n_cells)
        den = np.bincount(c_tr[mask], minlength=n_cells).astype(float)
        prior = (num.sum() + 1) / (den.sum() + 2)
        return (num + 5 * prior) / (den + 5)            # light shrinkage for empty / tiny cells

    q = table(nr)
    f_in, *_ = expected(q, c_tr, p >= th, rule, n_cells)
    f_te, tp, fp, fn = expected(q, c_te, pt >= th, rule_te, n_cells)
    rng = np.random.default_rng(11)
    nb = len(ev.buildings)
    boots = []
    for _ in range(a.boot):
        w = np.bincount(rng.integers(0, nb, nb), minlength=nb)[ev.bi]
        num = np.bincount(c_tr[nr], weights=(y * w)[nr], minlength=n_cells)
        den = np.bincount(c_tr[nr], weights=w[nr].astype(float), minlength=n_cells)
        prior = (num.sum() + 1) / (den.sum() + 2)
        boots.append(expected((num + 5 * prior) / (den + 5), c_te, pt >= th, rule_te, n_cells)[0])
    boots = np.array(boots)
    # where is the ambiguous mass?  rows with 0.1 <= p < 0.45 (non-rule) by length class
    amb = {}
    for j, (lo, hi) in enumerate(LEN_CLASSES):
        m_o = nr & (p >= .1) & (p < .45) & (L >= lo) & (L < hi)
        m_t = ~rule_te & (pt >= .1) & (pt < .45) & (Lt >= lo) & (Lt < hi)
        amb[f"len[{lo},{hi})"] = dict(oof_rows=int(m_o.sum()), test_rows=int(m_t.sum()))
    rep = dict(oof_f1=f1, threshold=th, in_sample_expected_f1=f_in, expected_test_f1=f_te,
               expected_test_f1_boot_95=np.quantile(boots, [.025, .5, .975]).tolist(),
               expected_counts_test=dict(tp=tp, fp=fp, fn=fn), ambiguous_rows=amb,
               public_reference=dict(sub_reg_mag=0.94303, note="Public includes the magnitude fix (+0.0115 on rules2)"))
    print(json.dumps(rep, indent=2, default=float))
    a.out.write_text(json.dumps(rep, indent=2, default=float))


if __name__ == "__main__":
    main()
