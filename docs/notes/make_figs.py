"""產生 docs/notes/fig/ 的圖（只讀既有結果檔，不訓練、不改任何既有檔案）。

用法（在專案根目錄）：
    & "$env:USERPROFILE\\venvs\\meter\\Scripts\\python.exe" -X utf8 docs/notes/make_figs.py

資料來源：
    fig1  各版本的 Public / OOF 分數：數字抄自 README.md 與 docs/research_*.md（見 notes.md 時間線），寫死在本檔
    fig2  outputs/param8/repeat.json 的 curve 欄位（各分折、閾值 0.14–0.40 的 OOF F1）
    fig3  outputs/conv9/oof_s{42,137,7,2024,99}.npy + y.npy（最終流程的 5 套分折 OOF），在本檔重算混淆矩陣
    fig4  docs/research_20261209_conventions.md 第 2.1 節的表（非規則 A 列的錯誤，5 套分折平均）
    fig5  docs/research_20261122_params.md 第 4 節的表（LightGBM 參數一次改一個的 ΔF1）
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = Path(__file__).resolve().parent / "fig"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "sans-serif"], "axes.unicode_minus": False, "font.size": 10,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


def fig1():
    # (名稱, Public, OOF 或 None)；OOF = 分折 42、OOF 最佳門檻（最終版另以空心點標 5 套平均 @0.34）
    rows = [
        ("submission\n(11-15)", 0.85875, 0.9160),
        ("sub_base", 0.86280, 0.9230),
        ("sub_research", 0.86378, 0.92889),
        ("sub_research\n_ruleA", 0.90600, 0.95159),
        ("sub_rules2", 0.92863, 0.96014),
        ("probe_rules2\n_mag", 0.94016, None),
        ("sub_reg_mag", 0.94303, 0.96579),
        ("sub_r900c\n_mag", 0.94655, 0.96708),
        ("sub_r900c\n_bc_mag", 0.94744, 0.96808),
        ("probe_rep_th34\n(最終)", 0.94973, None),
    ]
    x = np.arange(len(rows))
    pub = np.array([r[1] for r in rows])
    oof = np.array([np.nan if r[2] is None else r[2] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(x, pub, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=2, label="Public LB")
    m = ~np.isnan(oof)
    ax.plot(x[m], oof[m], color=ORANGE, lw=2, marker="s", ms=7, mec="white", mew=2,
            label="OOF F1（分折 42、最佳門檻）")
    ax.plot([x[-1] + 0.2], [0.94858], ls="none", marker="s", ms=8, mfc="white", mec=ORANGE, mew=2,
            label="OOF F1（5 套分折平均、門檻 0.34）")
    ax.annotate("0.94858", (x[-1] + 0.2, 0.94858), textcoords="offset points", xytext=(0, -16), ha="center",
                color=INK, fontsize=9)
    for i in (0, 3, 6, 9):
        ax.annotate(f"{pub[i]:.5f}", (x[i], pub[i]), textcoords="offset points",
                    xytext=(0, -16) if i < 9 else (-30, -18), ha="center", color=INK, fontsize=9)
    ax.annotate("規則 A", (3, pub[3]), textcoords="offset points", xytext=(-6, 12), ha="right", color=INK2, fontsize=9)
    ax.annotate("量級規則", (5, pub[5]), textcoords="offset points", xytext=(0, 10), ha="center", color=INK2, fontsize=9)
    ax.annotate("門檻 0.34", (9, pub[9]), textcoords="offset points", xytext=(0, 10), ha="center", color=INK2, fontsize=9)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=8)
    ax.set_ylabel("F1")
    ax.set_ylim(0.84, 0.98)
    ax.set_title("主要版本的 Public LB 與 OOF F1（依提交順序）", loc="left", color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(FIG / "fig1_score_progress.png")
    plt.close(fig)


def fig2():
    rep = json.loads((ROOT / "outputs/param8/repeat.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, s in enumerate(["s42", "s137", "s7", "s2024", "s99"]):
        c = rep[s]["curve"]
        th = np.array([float(k) for k in c]); f = np.array(list(c.values()))
        ax.plot(th, f, color=GRAY, lw=1.2, label="單一分折（42／137／7／2024／99）" if i == 0 else None)
        ax.annotate(s[1:], (th[-1], f[-1]), textcoords="offset points", xytext=(4, 0), va="center",
                    color=INK2, fontsize=8)
    c = rep["mean5"]["curve"]
    th = np.array([float(k) for k in c]); f = np.array(list(c.values()))
    ax.plot(th, f, color=BLUE, lw=2, label="5 套分折平均預測（mean5）")
    for t, name in ((0.2387, "0.2387（舊）"), (0.34, "0.34（採用）")):
        ax.axvline(t, color=INK2, lw=1, ls="--")
        ax.text(t, 0.9705, name, ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xlabel("閾值"); ax.set_ylabel("OOF F1")
    ax.set_ylim(0.935, 0.972); ax.set_xlim(0.135, 0.425)
    ax.set_title("閾值與 OOF F1（最終段落模型，依建築分組 5 折）", loc="left", color=INK, pad=18)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.savefig(FIG / "fig2_threshold_f1.png")
    plt.close(fig)


def fig3():
    o = ROOT / "outputs/conv9"
    y = np.load(o / "y.npy").astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, th in zip(axes, (0.2387, 0.34)):
        cm = np.zeros((2, 2))
        for s in (42, 137, 7, 2024, 99):
            pr = np.load(o / f"oof_s{s}.npy") >= np.float32(th)
            cm += [[(~pr & ~y).sum(), (pr & ~y).sum()], [(~pr & y).sum(), (pr & y).sum()]]
        cm /= 5
        rate = cm / cm.sum(1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1.15)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,.0f}\n({rate[i, j]:.1%})", ha="center", va="center", fontsize=10,
                        color="white" if rate[i, j] > 0.6 else INK)
        tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
        ax.set_title(f"閾值 {th}：F1 {2 * tp / (2 * tp + fp + fn):.4f}", color=INK, fontsize=10)
        ax.set_xticks([0, 1], ["預測正常", "預測異常"]); ax.set_yticks([0, 1], ["實際正常", "實際異常"])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("OOF 混淆矩陣（5 套分折的平均列數；括號內為各列比例）", x=0.02, y=1.04, ha="left", color=INK)
    fig.savefig(FIG / "fig3_confusion.png")
    plt.close(fig)


def fig4():
    kinds = ["零值段（長度 ≥ 2）", "非零卡值段（≥ 12）", "非零單點", "非零短常數段（2–11）", "零值單點"]
    err = np.array([18536, 4341, 2904, 1294, 471]); fn = np.array([15534, 3123, 2219, 1197, 292])
    fp = err - fn
    yy = np.arange(len(kinds))[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(yy, fn, color=BLUE, height=0.6, label="漏判 FN", edgecolor="white", linewidth=2)
    ax.barh(yy, fp, left=fn, color=ORANGE, height=0.6, label="誤報 FP", edgecolor="white", linewidth=2)
    for k in range(len(kinds)):
        ax.text(err[k] + 200, yy[k], f"{err[k]:,}（FN {fn[k]:,}）", va="center", color=INK, fontsize=9)
    ax.set_yticks(yy, kinds); ax.set_xlabel("錯誤列數"); ax.set_xlim(0, 23500)
    ax.grid(axis="y", visible=False)
    ax.set_title("最終流程的殘差錯誤（非規則 A 列，5 套分折平均，門檻 0.34）", loc="left", color=INK)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(FIG / "fig4_error_breakdown.png")
    plt.close(fig)


def fig5():
    rows = [("葉數 15", -0.0033, -0.0012), ("葉數 63", -0.0007, -0.0025), ("min_data 40", -0.0000, -0.0035),
            ("min_data 160", -0.0023, 0.0000), ("L2 5", -0.0052, -0.0036), ("L2 100", -0.0027, -0.0024),
            ("path_smooth 0", -0.0002, -0.0030), ("path_smooth 50", -0.0007, -0.0012),
            ("feature_fraction 0.3", -0.0028, -0.0027), ("feature_fraction 1.0", -0.0007, -0.0028),
            ("bagging 0.5", -0.0093, -0.0025), ("lr 0.02 × 1800", -0.0007, -0.0019),
            ("lr 0.08 × 450", -0.0005, 0.0007), ("max_bin 63", -0.0019, -0.0024), ("one-hot 上限 4", -0.0029, -0.0014),
            ("ff_bynode 0.3", -0.0062, -0.0021), ("min_sum_hessian 1", -0.0007, -0.0008), ("max_depth 6", -0.0007, -0.0021)]
    yy = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(0.002, color=INK2, lw=1, ls=":")
    ax.text(0.002, len(rows) - 0.3, "採用判準 +0.002", ha="center", va="bottom", color=INK2, fontsize=8)
    ax.plot([r[1] for r in rows], yy, "o", color=BLUE, ms=7, mec="white", mew=1.5, label="分折 42")
    ax.plot([r[2] for r in rows], yy, "s", color=ORANGE, ms=7, mec="white", mew=1.5, label="分折 137")
    ax.set_yticks(yy, [r[0] for r in rows], fontsize=9)
    ax.set_xlabel("相對基準的 ΔF1（OOF 最佳門檻）")
    ax.grid(axis="y", visible=False)
    ax.set_title("LightGBM 參數一次改一個（種子 17，固定 900 輪）", loc="left", color=INK, pad=14)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(FIG / "fig5_param_sweep.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
        print("ok", f.__name__)
