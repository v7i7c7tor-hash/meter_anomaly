"""Full-row comparison of explore_robust.py configs against the 2-seed "regularized" model.

Same Evaluator as compare_context / compare_episodes (rule A forced, 10% row model, low-segment
smoothing, cross-fold thresholds, paired building bootstrap). Descriptive only: model families,
rules and thresholds were all chosen on these training labels. No Public score is used.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_context import Evaluator, f1_counts
from explore_robust import CONFIGS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/robust42"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 1])
    args = ap.parse_args()
    ev = Evaluator(Path("cache"), Path("outputs/row42"))
    recipes = {"regularized": [Path(f"outputs/episodes42/regularized_ms{s}_oof_run.npy") for s in args.seeds]}
    for name in CONFIGS:
        files = [args.root / f"{name}_ms{s}_oof_run.npy" for s in args.seeds]
        if all(f.exists() for f in files):
            recipes[name] = files
    report, base_c, base_cross = {}, None, None
    for name, files in recipes.items():
        p = ev.expand(np.mean([np.load(f).astype(float) for f in files], axis=0))
        m, c, cc = ev.metrics(p)
        if base_c is None:
            base_c, base_cross = c, cc
        for key, a, b in (("global", c, base_c), ("cross", cc, base_cross)):
            delta = f1_counts(a[:, ev.draws].sum(axis=2)) - f1_counts(b[:, ev.draws].sum(axis=2))
            m[key + "_paired_delta_95"] = np.quantile(delta, [.025, .5, .975]).tolist()
        report[name] = m
        print(f"{name:12s} F1 {m['f1']:.5f} cross {m['cross_threshold_f1']:.5f} resAP {m['residual_ap']:.5f} "
              f"folds {np.round(m['folds'], 4).tolist()} dGlobal {np.round(m['global_paired_delta_95'], 4).tolist()} "
              f"dCross {np.round(m['cross_paired_delta_95'], 4).tolist()}", flush=True)
    (args.root / "comparison.json").write_text(json.dumps(dict(results=report,
        recipes={k: [str(f) for f in v] for k, v in recipes.items()}), indent=2))


if __name__ == "__main__":
    main()
