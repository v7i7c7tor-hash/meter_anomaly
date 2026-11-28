"""Full-row comparison: diverse learners alone and blended (fixed weights) with 2-seed "regularized".

Same Evaluator as compare_robust.py. Blend weights are fixed a priori (0.25 / 0.5), not tuned.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_context import Evaluator, f1_counts
from explore_diverse import CONFIGS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/diverse42"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[17])
    args = ap.parse_args()
    ev = Evaluator(Path("cache"), Path("outputs/row42"))
    base = np.mean([np.load(f"outputs/episodes42/regularized_ms{s}_oof_run.npy").astype(float) for s in (17, 1)], axis=0)
    cands = {"regularized": base}
    for name in CONFIGS:
        files = [args.root / f"{name}_ms{s}_oof_run.npy" for s in args.seeds]
        if all(f.exists() for f in files):
            q = np.mean([np.load(f).astype(float) for f in files], axis=0)
            cands[name] = q
            for w in (.25, .5):
                cands[f"{name}+reg{int(w*100)}"] = (1 - w) * base + w * q
    report, base_c, base_cross = {}, None, None
    for name, p_run in cands.items():
        m, c, cc = ev.metrics(ev.expand(p_run))
        if base_c is None:
            base_c, base_cross = c, cc
        for key, a, b in (("global", c, base_c), ("cross", cc, base_cross)):
            delta = f1_counts(a[:, ev.draws].sum(axis=2)) - f1_counts(b[:, ev.draws].sum(axis=2))
            m[key + "_paired_delta_95"] = np.quantile(delta, [.025, .5, .975]).tolist()
        report[name] = m
        print(f"{name:18s} F1 {m['f1']:.5f} cross {m['cross_threshold_f1']:.5f} resAP {m['residual_ap']:.5f} "
              f"folds {np.round(m['folds'], 4).tolist()} dG {np.round(m['global_paired_delta_95'], 4).tolist()} "
              f"dC {np.round(m['cross_paired_delta_95'], 4).tolist()}", flush=True)
    (args.root / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
