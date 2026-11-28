"""Static, exportable figure for the offline feature study; no external data."""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/mplconfig").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    data = json.loads(Path("outputs/context_comparison/comparison.json").read_text())["results"]
    split = json.loads(Path("outputs/context_split_comparison.json").read_text())["results"]
    names = ["baseline", "control", "context", "regime", "both", "match"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = ["#6b7280", "#64748b", "#0284c7", "#d97706", "#059669", "#7c3aed"]
    ax = axes[0, 0]
    x = np.arange(len(names))
    ax.bar(x - .18, [data[n]["f1"] for n in names], .36, label="OOF-tuned threshold", color="#0284c7")
    ax.bar(x + .18, [data[n]["cross_threshold_f1"] for n in names], .36, label="Cross-fold threshold", color="#059669")
    ax.set(xticks=x, xticklabels=names, ylim=(.93, .975), ylabel="Full-row F1", title="A. Complete predictions (split 42)")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for name, color in zip(names, colors):
        curve = data[name]["threshold_band_f1"]
        ax.plot([float(k) for k in curve], list(curve.values()), marker=".", label=name, color=color)
    ax.set(xlabel="Fixed threshold", ylabel="Full-row F1", title="B. Threshold sensitivity")
    ax.legend(fontsize=8, ncols=2)
    ax = axes[1, 0]
    for i, name in enumerate(names[2:5]):
        lo, mid, hi = data[name]["vs_control_paired_delta_95"]
        ax.errorbar(mid, i, xerr=[[mid - lo], [hi - mid]], fmt="o", capsize=4, color=colors[i+2])
    ax.axvline(0, color="#6b7280", linestyle="--")
    ax.set(yticks=range(3), yticklabels=names[2:5], xlabel="F1 delta vs. matched control",
           title="C. Paired building bootstrap, 95% interval")
    ax = axes[1, 1]
    for name, color in zip(names[1:5], colors[1:5]):
        values = [split[f"split{s}_seeds17_1_{name}"]["residual_ap"] for s in (42, 137)]
        ax.plot([0, 1], values, "o-", label=name, color=color)
    ax.set(xticks=[0, 1], xticklabels=["Building split 42", "Building split 137"], ylabel="Residual AP (repeated runs)",
           title="D. Same two model seeds on both splits")
    ax.legend(fontsize=8)
    fig.suptitle("Meter anomaly: offline feature ablations\nIntervals are descriptive; rules and models were selected using training labels.", fontsize=12)
    fig.savefig("docs/context_research_20261117.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
