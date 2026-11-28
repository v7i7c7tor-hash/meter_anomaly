"""Reference distribution for F1(Public) - F1(OOF) and transfer of class rates between building halves.

The earlier "z = -3..-4" (docs/research_20261118_critique.md) compared Public with the spread of F1 over random
halves of the SAME 339 training buildings (sampling without replacement -> finite-population factor ~0.5).
Public is ~52% of 334 DIFFERENT buildings, so Var(Public - OOF) = s2/n_pub + s2/N_train (Nadeau & Bengio 2003
style correction), about 3x the half-sample variance. This script estimates it four ways, all on the fixed-900-round
OOF (outputs/rounds42/oof_r900_ms{17,1}.npy):
  a  random half without replacement vs full OOF (the old reference)
  b  superpopulation: bootstrap n_pub buildings and, independently, N_train buildings
  c  disjoint halves H1 - H2, scaled by sqrt(1.5 / 2)
  d  as b, stratified by site (Public = Binomial(test buildings of the site, .52) per site)
Then: Kish effective number of buildings carrying OOF errors, and for the probe classes of src/probe_classes.py,
how much a class rate measured on one half differs from the other half (what a Public class probe can tell about
Private). Competition data only; nothing is uploaded.

    PYTHONPATH=src python -X utf8 src/gap_null.py            (~10 min)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from compare_context import Evaluator
from probe_classes import CLASSES, classify, rule_rows
from train import best_f1

PUBLIC = {"sub_rules2": (0.92863, 0.96014), "rules2_mag": (0.94016, 0.96014), "sub_reg_mag": (0.94303, 0.96579)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--frac", type=float, default=0.52)
    ap.add_argument("--out", type=Path, default=Path("outputs/gap_null.json"))
    a = ap.parse_args()
    ev = Evaluator(a.cache, Path("outputs/row42"))
    y = ev.y.astype(float)
    p = ev.expand(np.mean([np.load(f"outputs/rounds42/oof_r900_ms{s}.npy") for s in (17, 1)], axis=0).astype(float))
    _, th = best_f1(ev.y, p)
    pred = (p >= th).astype(float)
    nb = len(ev.buildings)
    tp = np.bincount(ev.bi, weights=y * pred, minlength=nb)
    pp = np.bincount(ev.bi, weights=pred, minlength=nb)
    aa = np.bincount(ev.bi, weights=y, minlength=nb)

    def f1(w):
        return 2 * (w @ tp) / (w @ pp + w @ aa)

    base = f1(np.ones(nb))
    err = pp + aa - 2 * tp
    srt = np.sort(err)[::-1]
    res = {"oof_f1": base, "threshold": th, "buildings": nb,
           "kish_neff_error_buildings": float(err.sum() ** 2 / (err ** 2).sum()),
           "error_share_top5_10_20": [float(srt[:k].sum() / srt.sum()) for k in (5, 10, 20)]}

    bd = pl.read_csv("data/building_data.csv")
    site_of = dict(zip(bd["building_id"].to_list(), bd["site_id"].to_list()))
    site_tr = np.array([site_of[b] for b in ev.buildings])
    te_b = pl.read_csv("data/test_set.csv", columns=["building_id"])["building_id"].unique().to_list()
    n_te_site = {}
    for b in te_b:
        n_te_site[site_of[b]] = n_te_site.get(site_of[b], 0) + 1
    n_pub = int(round(len(te_b) * a.frac))
    groups = {s: np.where(site_tr == s)[0] for s in np.unique(site_tr)}

    rng = np.random.default_rng(0)
    ref = {k: np.empty(a.draws) for k in "abcd"}
    for i in range(a.draws):
        h = rng.permutation(nb) < nb // 2
        ref["a"][i] = f1(h.astype(float)) - base
        ref["c"][i] = (f1(h.astype(float)) - f1((~h).astype(float))) * np.sqrt(1.5 / 2)
        wp = np.bincount(rng.integers(0, nb, n_pub), minlength=nb).astype(float)
        wt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        ref["b"][i] = f1(wp) - f1(wt)
        wp, wt = np.zeros(nb), np.zeros(nb)
        for s, idx in groups.items():
            k = rng.binomial(n_te_site.get(s, 0), a.frac)
            if k:
                np.add.at(wp, rng.choice(idx, k), 1)
            np.add.at(wt, rng.choice(idx, len(idx)), 1)
        ref["d"][i] = f1(wp) - f1(wt)
    names = {"a": "half_without_replacement (old)", "b": "superpopulation", "c": "disjoint_halves_scaled",
             "d": "superpopulation_site_stratified"}
    res["reference"] = {}
    print(f"OOF F1 {base:.5f} (th {th:.4f}); Kish n_eff of error-carrying buildings {res['kish_neff_error_buildings']:.1f}"
          f" of {nb}; top 5/10/20 buildings hold {[round(x, 3) for x in res['error_share_top5_10_20']]} of errors")
    print(f"{'reference':34s}{'sd':>8s}  " + "  ".join(f"{k} z / p_left" for k in PUBLIC))
    for k, arr in ref.items():
        row = {"sd": float(arr.std()), "quantiles_001_01_025_05_50": np.quantile(arr, [.001, .01, .025, .05, .5]).tolist()}
        cells = []
        for name, (pub, oof) in PUBLIC.items():
            g = pub - oof
            row[name] = {"gap": g, "z": g / arr.std(), "p_left": float((arr <= g).mean())}
            cells.append(f"{g / arr.std():6.2f} / {(arr <= g).mean():.4f}")
        res["reference"][names[k]] = row
        print(f"{names[k]:34s}{arr.std():8.4f}  " + "  ".join(cells))

    # class-rate transfer between disjoint halves
    rl = pl.read_parquet(a.cache / "feat_train.parquet", columns=["run_len"])["run_len"].to_numpy()
    cls = classify(pred.astype(np.int8), rule_rows(a.cache, "train"), rl)
    zero = ev.zero.astype(bool)
    masks = {c: cls == i for i, c in enumerate(CLASSES)}
    masks["long_neg_zero"] = masks["long_neg"] & zero
    masks["long_neg_nonzero"] = masks["long_neg"] & ~zero
    masks["short_neg_zero"] = masks["short_neg"] & zero
    masks["long_pos_zero"] = masks["long_pos"] & zero
    rng = np.random.default_rng(1)
    splits = [rng.permutation(nb) < int(nb * a.frac) for _ in range(5000)]
    res["class_transfer"] = {}
    print(f"\n{'class':18s}{'rows':>10s}{'bldgs':>7s}{'n_eff':>7s}{'rate':>8s}{'sd(H1-H2)':>11s}{'P(|H1-all|>.10)':>17s}")
    for c, m in masks.items():
        n_b = np.bincount(ev.bi, weights=m, minlength=nb)
        k_b = np.bincount(ev.bi, weights=m * y, minlength=nb)
        full = k_b.sum() / n_b.sum()
        d = np.array([k_b[h].sum() / max(n_b[h].sum(), 1) - k_b[~h].sum() / max(n_b[~h].sum(), 1) for h in splits])
        hit = np.mean([abs(k_b[h].sum() / max(n_b[h].sum(), 1) - full) > .10 for h in splits])
        ne = n_b.sum() ** 2 / (n_b ** 2).sum()
        res["class_transfer"][c] = {"rows": int(m.sum()), "buildings": int((n_b > 0).sum()), "kish_neff": float(ne),
                                    "rate": float(full), "sd_half_diff": float(d.std()), "p_dev_gt_0.10": float(hit)}
        print(f"{c:18s}{int(m.sum()):>10,}{int((n_b > 0).sum()):>7d}{ne:>7.1f}{full:>8.4f}{d.std():>11.4f}{hit:>17.3f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
