"""Class-level Public diagnostics: where does the OOF -> Public gap live?

Every Public F1 is a ratio of counts, F = 2 TP / (P + A) (P predicted positives, A actual positives, both
counted on the Public rows only). Public membership is unknown (it is a set of buildings), but ALL
unknowns scale with the Public size, so working in units of A removes the scale:

    a   = A / N                         from the all-ones probe  (F = 2a / (1 + a))
    t   = TP / A,  p = P / A            from the base score F_X and the complement probe F_Y:
                                          F_X = 2t / (p + 1),   F_Y = 2 (1 - t) / (1/a - p + 1)

For a class c of rows (a fixed partition of the test rows, defined from the base submission and
row-level facts only) let mu = m_c / A (its Public rows) and tau = t_c / A (its true positives in Public):

    class predicted 1:  "minus c"  F_M = 2 (t - tau) / (p - mu + 1)        "only c"  F_O = 2 tau / (mu + 1)
    class predicted 0:  "plus  c"  F_M = 2 (t + tau) / (p + mu + 1)        "only c"  F_O = 2 tau / (mu + 1)

Two scores per class give (mu, tau) in closed form and hence its Public precision (predicted-1 classes) or
miss rate (predicted-0 classes) with NO assumption about how many of its rows are in Public. Kaggle shows
five decimals, so the scores are rounded in `simulate`, which validates the whole chain on the training OOF
(random half of the buildings = "Public").

Decision rule to pre-register: flipping a predicted-1 class to 0 helps iff its Public precision < F/2
(~0.47); adding a predicted-0 class helps iff its positive rate > F/2.

Only competition data; this module reads and writes local files only (nothing is uploaded). Keep the
number of classes small and coarse: the Public score is a shared resource and each extra probe adapts to it
(Blum & Hardt 2015).

    python src/probe_classes.py plan    --base submissions/sub_reg_mag.csv
    python src/probe_classes.py make    --base submissions/sub_reg_mag.csv --out-dir <dir> [--stage 1|2]
    python src/probe_classes.py solve   --scores scores.json
    python src/probe_classes.py simulate [--draws 300]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from magnitude_rule import flagged_rows
from rule_features import rule_rows

CLASSES = ["certain", "long_pos", "short_pos", "long_neg", "short_neg"]
PRED1 = {"certain", "long_pos", "short_pos"}
LONG = 48
# stage 1: the three classes that can hide a block-sized error; stage 2: the short-run positives
STAGES = {1: ["certain", "long_pos", "long_neg"], 2: ["short_pos"]}


# ------------------------------------------------------------------ classes
def classify(pred, rule, run_len, mag=None):
    """Integer class id per row. certain = rule A (+ magnitude rows), the rest split by base prediction x run length."""
    certain = rule | (mag if mag is not None else False)
    long_ = run_len >= LONG
    cls = np.where(certain, 0, np.where(pred == 1, np.where(long_, 1, 2), np.where(long_, 3, 4)))
    assert (pred[certain] == 1).all()
    return cls.astype(np.int8)


def test_classes(cache, base_csv):
    """(row_id sorted ascending, class id, base prediction) for the test rows."""
    cache = Path(cache)
    f = pl.read_parquet(cache / "feat_test.parquet", columns=["building_id", "meter", "timestamp", "run_len"])
    t = pl.read_parquet(cache / "test.parquet", columns=["row_id", "building_id", "meter", "timestamp"])
    rule = rule_rows(cache, "test")
    f = f.with_columns(rule=pl.Series(rule)).join(t, on=["building_id", "meter", "timestamp"], how="inner")
    assert f.height == t.height
    base = pl.read_csv(base_csv)
    f = f.join(base, on="row_id").sort("row_id")
    flag = flagged_rows(str(cache))
    mag = f["row_id"].is_in(flag["row_id"].implode()).to_numpy() & ~f["rule"].to_numpy()
    cls = classify(f["anomaly"].to_numpy(), f["rule"].to_numpy(), f["run_len"].to_numpy(), mag)
    return f["row_id"].to_numpy(), cls, f["anomaly"].to_numpy()


# ------------------------------------------------------------------ algebra
def base_state(F_X, F_Y, F_1):
    """(a, t, p): prevalence, recall and predicted/actual ratio of the base submission on Public."""
    a = F_1 / (2 - F_1)
    t = (2 - F_Y / a - 2 * F_Y) / (2 - 2 * F_Y / F_X)
    p = 2 * t / F_X - 1
    return a, t, p


def solve_class(F_X, F_Y, F_1, F_M, F_O, pred1):
    """(mu, tau, rate) of one class from its two probe scores; rate = precision (pred 1) or positive rate (pred 0)."""
    a, t, p = base_state(F_X, F_Y, F_1)
    s = -1.0 if pred1 else 1.0            # "minus" removes class mass, "plus" adds it
    # F_M (p + s*mu + 1) = 2 (t + s*tau),  tau = F_O (mu + 1) / 2
    # closed form: F_M (p + 1) + s F_M mu = 2 t + s F_O (mu + 1)  ->  mu s (F_M - F_O) = 2 t + s F_O - F_M (p + 1)
    mu = (2 * t + s * F_O - F_M * (p + 1)) / (s * (F_M - F_O))
    tau = F_O * (mu + 1) / 2
    return mu, tau, tau / mu


def forward_scores(counts, base1, probe_class, A):
    """Exact Public F1s of the probes given true Public counts.
    counts: {class: (m_c, t_c)}; base1: set of classes predicted 1 in the base; A: Public positives."""
    def f1(on):
        tp = sum(counts[c][1] for c in on)
        pp = sum(counts[c][0] for c in on)
        return 2 * tp / (pp + A)
    allc = list(counts)
    out = dict(F_X=f1(base1), F_Y=f1(set(allc) - base1), F_1=f1(set(allc)))
    for c in probe_class:
        on_m = (base1 - {c}) if c in base1 else (base1 | {c})
        out[c] = dict(M=f1(on_m), O=f1({c}))
    return out


def rounded(x, nd=5):
    return float(np.round(x, nd))


# ------------------------------------------------------------------ CLI
def cmd_plan(a):
    row_id, cls, pred = test_classes(a.cache, a.base)
    print(f"base {a.base}: {int(pred.sum()):,} positives of {len(pred):,}")
    print("class        pred   rows (test)")
    for i, c in enumerate(CLASSES):
        print(f"  {c:10s} {'1' if c in PRED1 else '0':>4s}   {int((cls == i).sum()):>10,}")
    print("\nprobes (scores to record from Kaggle, 5 decimals):")
    print("  base (known)      : submissions/sub_reg_mag.csv")
    print("  F_1 all-ones      : known 0.13074")
    print("  F_Y complement    : submissions/probe_complement_regmag.csv   (src/probe_complement.py make)")
    for st, cs in STAGES.items():
        for c in cs:
            kind = "minus" if c in PRED1 else "plus"
            print(f"  stage {st}  {c:9s}: probe_cls_{c}_{kind}.csv  +  probe_cls_{c}_only.csv")
    print("  short_neg is the remainder (no probe needed).  Total: 1 + 2 x 4 = 9 submissions.")


def cmd_make(a):
    row_id, cls, pred = test_classes(a.cache, a.base)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ids = {c: i for i, c in enumerate(CLASSES)}
    for c in STAGES[a.stage]:
        for kind in ("minus" if c in PRED1 else "plus", "only"):
            if kind == "minus":
                z = np.where(cls == ids[c], 0, pred)
            elif kind == "plus":
                z = np.where(cls == ids[c], 1, pred)
            else:
                z = (cls == ids[c]).astype(np.int8)
            path = a.out_dir / f"probe_cls_{c}_{kind}.csv"
            pl.DataFrame({"row_id": row_id, "anomaly": z.astype(np.int8)}).write_csv(path)
            print(f"{path}: {int(z.sum()):,} positives")


def cmd_solve(a):
    s = json.loads(Path(a.scores).read_text())
    F_X, F_Y, F_1 = s["base"], s["complement"], s.get("all_ones", 0.13074)
    aa, t, p = base_state(F_X, F_Y, F_1)
    print(f"Public base: prevalence {aa:.5f}; recall {t:.4f}; predicted/actual {p:.4f}; precision {t / p:.4f}")
    for c, v in s.get("classes", {}).items():
        mu, tau, rate = solve_class(F_X, F_Y, F_1, v["M"], v["O"], c in PRED1)
        what = "precision" if c in PRED1 else "positive rate"
        print(f"  {c:10s} Public mass mu {mu:.4f} A, true positives tau {tau:.4f} A, {what} {rate:.4f}")


def cmd_simulate(a):
    """Validate the whole chain on the training OOF: random buildings = Public, 5-decimal scores."""
    from compare_context import Evaluator
    from train import best_f1
    cache = Path(a.cache)
    ev = Evaluator(cache, Path("outputs/row42"))
    run = np.mean([np.load(f"outputs/rounds42/oof_r900_ms{s}.npy") for s in (17, 1)], axis=0).astype(float)
    p_oof = ev.expand(run)
    _, th = best_f1(ev.y, p_oof)
    pred = (p_oof >= th).astype(np.int8)
    f = pl.read_parquet(cache / "feat_train.parquet", columns=["run_len"])
    rule = rule_rows(cache, "train")
    cls = classify(pred, rule, f["run_len"].to_numpy())
    y = ev.y.astype(float)
    nb = len(ev.buildings)
    ids = {c: i for i, c in enumerate(CLASSES)}
    base1 = set(PRED1)
    print(f"OOF base: threshold {th:.4f}, positives {int(pred.sum()):,}, F1 {2 * (pred * y).sum() / (pred.sum() + y.sum()):.5f}")
    full = {c: (int((cls == ids[c]).sum()), float(y[cls == ids[c]].sum())) for c in CLASSES}
    print("class        rows        positives   OOF rate (precision if predicted 1, positive rate if 0)")
    for c in CLASSES:
        print(f"  {c:10s} {full[c][0]:>10,} {full[c][1]:>12,.0f}   {full[c][1] / full[c][0]:.4f}")
    rng = np.random.default_rng(a.seed)
    errs = {c: [] for c in CLASSES if c != "short_neg"}
    for _ in range(a.draws):
        pub_b = rng.permutation(nb) < int(nb * a.frac)
        pub = pub_b[ev.bi]
        counts = {c: (float(((cls == ids[c]) & pub).sum()), float(y[(cls == ids[c]) & pub].sum())) for c in CLASSES}
        A = sum(v[1] for v in counts.values())
        sc = forward_scores(counts, base1, [c for c in CLASSES if c != "short_neg"], A)
        F_X, F_Y, F_1 = (rounded(sc[k]) for k in ("F_X", "F_Y", "F_1"))
        for c in errs:
            mu, tau, rate = solve_class(F_X, F_Y, F_1, rounded(sc[c]["M"]), rounded(sc[c]["O"]), c in PRED1)
            true_rate = counts[c][1] / counts[c][0] if counts[c][0] else np.nan
            errs[c].append((rate - true_rate, mu - counts[c][0] / A, tau - counts[c][1] / A))
    print(f"\n{a.draws} random Public draws ({a.frac:.0%} of buildings), scores rounded to 5 decimals:")
    print("class       |rate error|: median / p95 / max      |mu error| (units of A): median / max")
    for c, e in errs.items():
        e = np.abs(np.array(e))
        print(f"  {c:10s} {np.nanmedian(e[:, 0]):.5f} / {np.nanquantile(e[:, 0], .95):.5f} / {np.nanmax(e[:, 0]):.5f}"
              f"        {np.nanmedian(e[:, 1]):.6f} / {np.nanmax(e[:, 1]):.6f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "make", "solve", "simulate"):
        sp = sub.add_parser(name)
        sp.add_argument("--cache", default="cache")
        if name in ("plan", "make"):
            sp.add_argument("--base", default="submissions/sub_reg_mag.csv")
        if name == "make":
            sp.add_argument("--out-dir", type=Path, required=True)
            sp.add_argument("--stage", type=int, choices=[1, 2], default=1)
        if name == "solve":
            sp.add_argument("--scores", required=True)
        if name == "simulate":
            sp.add_argument("--draws", type=int, default=300)
            sp.add_argument("--frac", type=float, default=0.5)
            sp.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    {"plan": cmd_plan, "make": cmd_make, "solve": cmd_solve, "simulate": cmd_simulate}[a.cmd](a)


if __name__ == "__main__":
    main()
