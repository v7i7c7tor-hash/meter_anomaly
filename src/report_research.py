"""Render the measured experiment ledger and a standalone comparison figure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", type=Path, default=Path("submissions/sub_research.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/research_20261116.md"))
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    result = json.loads(args.result.read_text())
    models = result["models"]
    selected = models["selected_ensemble"]
    repeats = {}
    for seed in (42, 137):
        repeats[seed] = {p.name.removesuffix("_cv.json"): json.loads(p.read_text())
                         for p in (args.outputs / f"research{seed}").glob("*_cv.json")}
    shift = json.loads((args.outputs / "shift_audit.json").read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure = args.out.with_suffix(".png")
    ordered = sorted(models, key=lambda k: models[k]["f1"])
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    positions = np.arange(len(ordered))
    ax.barh(positions - .18, [models[k]["f1"] for k in ordered], .35, label="OOF-selected threshold")
    ax.barh(positions + .18, [models[k]["cross_threshold_f1"] for k in ordered], .35,
            label="Cross-fold threshold diagnostic")
    ax.set_yticks(positions, ordered)
    ax.set_xlim(.87, .96)
    ax.set_xlabel("Full-row F1 (same building folds; not nested model selection)")
    ax.axvline(models["control"]["f1"], color="black", linestyle="--", linewidth=1, label="Matched pipeline control")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    table = "\n".join(f"| {name} | {m['f1']:.5f} | {m['cross_threshold_f1']:.5f} | {m['threshold']:.4f} |"
                       for name, m in sorted(models.items(), key=lambda kv: -kv[1]["f1"]))
    common = sorted(set(repeats[42]) | set(repeats[137]))
    repeat_rows = []
    for name in common:
        values = []
        for seed in (42, 137):
            m = repeats[seed].get(name)
            values += [f"{m['f1_repeated']:.5f}" if m else "—",
                       f"{m['cross_threshold_f1']:.5f}" if m else "—"]
        repeat_rows.append("| " + name + " | " + " | ".join(values) + " |")
    lo, mid, hi = result["bootstrap_delta_95"]
    alternative_text = ""
    alt_path = Path("submissions/sub_research_extra.json")
    if alt_path.exists():
        alternative = json.loads(alt_path.read_text())
        am = alternative["models"]["selected_ensemble"]
        alternative_text = (f"另提供 `{alternative['submission']}`：完整 OOF F1 **{am['f1']:.5f}**，"
                            f"跨 fold 閾值 F1 {am['cross_threshold_f1']:.5f}。\n"
                            "它的本地最高分較高，但 fold 波動較大；主版本以閾值穩定性作為取捨。\n")
    text = f"""# 模型架構重新檢視與實驗紀錄（2026-11-16）

## 交付結果

- 新候選提交：`{result['submission']}`，共 {result['rows']:,} 列；row_id 與 sample submission 完全對齊。
- 完整 OOF F1：**{selected['f1']:.5f}**；同流程 control：{models['control']['f1']:.5f}。先前 README 的集成紀錄為 0.9230，屬歷史參考，並非本輪同參數重跑對照。
- Precision：{selected['precision']:.5f}；Recall：{selected['recall']:.5f}；閾值：{selected['threshold']:.6f}。
- Test 預測異常率：{result['test_positive_rate']:.3%}。**尚未取得新提交的 Public／Private 分數。**
- 段落模型成員：{', '.join(result['members'])}，等權平均；逐列模型 `{result.get('row_model', 'outputs/row42,row42')}` 混合權重 {result['row_weight']:.0%}，單點列完全沿用逐列預測。
- 提交 SHA-256：`{result['sha256']}`。

{alternative_text}

本輪完成 14 組主要段落模型設定，另用第二組建築切分複核 6 組設定，並重建兩個逐列模型。
候選設定有時同時改變正則化與加權，並非全部都是單因素消融，不能把所有增益歸因於單一改動。
結構／近鄰特徵在第二切分改善較多，原切分卻不穩定；提高長段權重、XGBoost、F1 早停也未穩定勝出。
因此主提交保留較精簡的組合，其餘實驗完整記錄，不以新方法的數量作為採用標準。

## probe_all1 的正確解讀

全判 1 時，F1 = 2π/(1+π)，所以 π = 0.13074/(2−0.13074) = **6.99421%**。
這是 Public 評分子集的異常比例估計；分數經過四捨五入，且 Public 子集的列數未知，
不能據此得到完整 test 的異常數或確切 FP/FN。訓練異常率約 6.905%，兩者接近。
沒有把 6.99421% 當作 test 強制配額，也沒有用 Public 分數選超參數。

建築分組的 train/test 對抗驗證 AUC = **{shift['auc']:.5f}**（{shift['buildings']} 棟、{shift['series']} 條序列，建築等權）。
這個診斷模型沒有可靠的分布辨識能力，因此本輪未加入密度比重加權。
它不能證明完全不存在 covariate shift，更不能排除 conditional label shift。

## 架構調整與公開方法

1. **修正 F1 閾值搜尋**：相同機率的所有列一起移動；舊實作可能計入無法由單一閾值實現的分數。
   測試以窮舉實際閾值檢驗，而不是只比對內部實作。
2. **建築平衡的段落學習**：原段長權重 L^0.5，再除以該建築總權重的平方根，最後維持平均權重尺度。
   目的是減少擁有大量段落的建築主導訓練。這是群組平衡加權，**不是完整 Group DRO 的 minimax 演算法**。
3. **段落形態特徵**：前後段長、實際時間跨度／觀測覆蓋率、全年零值段數、零值集中程度、非零段平均長度等。
   不使用 anomaly 標籤，也不把缺少的時間列補成零。
4. **平滑的段落標註統計**：依表種、是否為零、段長分箱、全年零值率分箱，以及部分 site 組合，
   計算其他建築的段落標註率；使用固定 Beta(2,18) 型平滑，即 (正類段數+2)/(段數+20)。
   每個 fold 重算；訓練樣本移除整棟自己的標籤，驗證標籤完全不參與。
5. **相似序列鄰居回歸**：以每月零值率與標準化負載輪廓找同表種的其他建築，使用 3／10／30 個鄰居。
   標準化只以當前訓練建築估計；標註轉移排除自身建築與驗證建築。
   這是距離加權近鄰特徵，並未實作完整圖上的 harmonic label propagation。
6. **早停與競賽指標對齊**：`f1stop`／`f1struct` 用段長加權、固定閾值 0.5 的驗證 F1 早停，
   訓練損失仍是 cross entropy；最終閾值另外從 OOF 決定。
7. **重新嘗試模型與參數**：段長指數 0.75／1、較強正則化、淺樹、LightGBM 隨機切分、CPU XGBoost，
   並重建舊特徵逐列 LightGBM。LightGBM 的 `extra_trees` 變體仍是 boosting，不等同 sklearn ExtraTrees 森林。
8. **快取與堆疊稽核**：快取加入來源檔案指紋；新實驗輸出加入設定指紋。
   舊 `stack.py` 的一般 OOF 再堆疊不等於完整巢狀驗證，可能間接使用外層驗證標籤；本輪未用它挑主模型。

原始資料的 154,530 個重複值段合計 939,698 列，約占訓練列 23.5%，包含約 97.17% 的異常標籤。
因此保留逐列模型處理單點，將主要實驗集中在段落判斷。

## 完整資料的 OOF 結果

以下各模型都使用相同逐列混合、低值段平滑（beta=0.85）與既有電表零值規則。
「跨 fold 閾值」是在其他 fold 的 OOF 上選閾值，再套至該 fold；它是閾值穩定性診斷，**不是完整巢狀模型選擇分數**。

| 模型 | OOF F1 | 跨 fold 閾值 F1 | 全域閾值 |
|---|---:|---:|---:|
{table}

![OOF comparison]({figure.name})

## 第二組建築切分

以下是**僅重複值段**的 F1，不能與上表完整資料 F1 混比。
seed=137 是同一批訓練資料的另一種建築切分，不是獨立新資料集。
每次切分的標註統計都重新建置；沒有將 seed=42 的逐列 OOF 拼入 seed=137。

| 模型 | seed 42 OOF | seed 42 跨閾值 | seed 137 OOF | seed 137 跨閾值 |
|---|---:|---:|---:|---:|
{chr(10).join(repeat_rows)}

## 不確定性與限制

- 候選模型五折完整 F1：{', '.join(f'{x:.5f}' for x in selected['folds'])}。
- 候選模型相對 control 的建築配對 bootstrap（3,000 次）改善量 95% 區間：**[{lo:+.5f}, {hi:+.5f}]**，中位數 {mid:+.5f}。
- 這是固定 OOF 閾值下的描述性重抽樣；模型與閾值已用 OOF 選擇，不能當作選模後無偏的顯著性檢定。
- 多次嘗試仍可能對既有 CV 過擬合；改善本地分數不保證 Public 或 Private 同幅提升。
- F1 最適閾值等於最佳 F1 的一半，需要**機率已校準**等條件；本輪加權模型沒有假定符合，因此未硬套此規則。

## 驗證與重現

已執行 6 個測試：可實現的同分數閾值、窮舉一致性、退化／無效輸入、加權軟標籤等價性、
分組標註統計的防洩漏、近鄰標註轉移的防洩漏。提交檔驗證列數、完整唯一 row_id、二元預測與缺失值。

```powershell
powershell -ExecutionPolicy Bypass -File run_research.ps1
```

逐項參數與每折迭代數保存在 `{args.outputs.as_posix()}/research42/*_cv.json`、`{args.outputs.as_posix()}/research137/*_cv.json`；
完整評估與提交雜湊在 `{args.result.as_posix()}`。此腳本會重建特徵和模型，耗時取決於硬體。
既有 `submission.csv` 與先前提交檔保留。

## 方法來源

- Lipton et al., [Thresholding Classifiers to Maximize F1 Score](https://arxiv.org/abs/1402.1892)：F1 閾值與校準條件。
- Prokhorenkova et al., [CatBoost: unbiased boosting with categorical features](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)：標註統計的 prediction shift／洩漏問題；本輪採建築排除，沒有宣稱重現 ordered boosting。
- Sagawa et al., [Distributionally Robust Neural Networks for Group Shifts](https://arxiv.org/abs/1911.08731)：群組泛化與正則化；本輪是較簡單的群組平衡對照。
- scikit-learn, [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html)：距離加權的非參數鄰居方法。
- LightGBM, [Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)：隨機切分、軟標籤與正則化設定。
- Chen & Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754)：另一種梯度提升樹實作。
- Sugiyama et al., [Covariate Shift Adaptation by Importance Weighted Cross Validation](https://www.jmlr.org/papers/v8/sugiyama07a.html)：只有具備適當分布假設時才採密度比加權。
- scikit-learn, [Nested versus non-nested cross-validation](https://sklearn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)：區別調參分數與泛化估計。
"""
    args.out.write_text(text, encoding="utf-8")
    print(args.out)
    print(figure)


if __name__ == "__main__":
    main()
