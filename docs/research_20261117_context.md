# 2026-11-17：區段上下文、讀值重現模式與相對行為特徵

本輪只做離線研究，沒有提交 Kaggle，也沒有取得或使用外部資料集。所有特徵來自既有競賽資料的衍生快取；公開資料只閱讀方法文獻。不辨識匿名建築、不比對外部電表資料，也不重建原始資料來源。

## 完成結果與候選

**合併 38 個新上下文特徵與 11 個既有相對行為特徵，四種子平均的完整 OOF F1 為 0.96538；既有 `sub_rules2` 為 0.96014。** 同設定四種子 control 為 0.95966，因此對照改善不是來自增加模型數量。主分折的跨折門檻 F1 也提高，但第二套分折的跨折門檻結果沒有完全重現，保留為離線候選，尚未確認 Public／Private 增益。

主分折 seed 42，完整 4,006,232 列：

| 配置 | OOF 最佳門檻 F1 | 跨折門檻 F1 | Rule A 以外 AP |
|---|---:|---:|---:|
| 既有 sub_rules2 | 0.96014 | 0.94976 | 0.90123 |
| 同設定 control，4 seeds | 0.95966 | 0.94917 | 0.90054 |
| + context，4 seeds | 0.96160 | 0.94922 | 0.90972 |
| + regime，4 seeds | 0.96189 | 0.95017 | 0.90369 |
| **+ both，4 seeds** | **0.96538** | **0.96023** | **0.91103** |
| 既有 matched-run，12 models | 0.96002 | 0.95017 | 0.90278 |

合併版相對既有候選的 F1 增量為 **+0.00523**，固定各自 OOF 門檻的配對建築 bootstrap 95% 區間為 **[+0.00156, +0.00990]**；相對同設定 control 的區間為 **[+0.00186, +0.01072]**。刪除任一棟建築後，相對既有候選的改善仍介於 **+0.00400 至 +0.00570**。不過跨折門檻版本的配對區間包含零，不能把全域最佳門檻的改善外推成必然泛化提升。

第二套分折 seed 137，相同模型種子 17、1，**只評估重複區段**：

| 配置 | 區段加權 F1 | 跨折門檻 F1 | Rule A 以外區段 AP |
|---|---:|---:|---:|
| control | 0.95547 | 0.94894 | 0.91104 |
| context | 0.96067 | 0.95086 | 0.92932 |
| regime | 0.95668 | 0.95147 | 0.91130 |
| both | 0.96023 | 0.94739 | 0.93193 |

**解讀：** 上下文特徵對異常排序的改善在兩套分折都存在；合併版的門檻穩定性還不夠。不能只拿第一張表宣稱提升已經完全驗證。單獨 regime 的跨分折排序增益很小，適合視為互補特徵；matched-run 與固定 25% 新模型混合都沒有超越直接使用合併版，這輪不優先採用。

完整列合併版在固定門檻 0.25 時 F1 為 0.96527，接近最佳門檻 0.255245 的 0.96538；提高到 0.35 則降為 0.94307。預測機率尺度已改變，不能直接沿用舊模型的門檻或預設 0.5。

改善分散於多個序列：1012／meter 3 減少 693 個錯誤、998／meter 1 減少 627 個、1098／meter 2 減少 419 個。也有退步，例如 776／meter 2 增加 186 個錯誤、758／meter 2 增加 173 個；完整清單已保留，沒有只列成功案例。

![離線比較圖](context_research_20261117.png)

本機候選：[outputs/context_comparison/sub_both.csv](../outputs/context_comparison/sub_both.csv)。共 **3,999,646 列**、**253,327 列預測異常**，與 `sub_rules2.csv` 有 **6,934 列**判斷不同。已核對 sample submission 的 row_id、唯一性、0／1 標籤、機率有限值與完整 OOF 分數。沒有上傳；舊候選保留。

SHA-256：`a90a192a768af9e9b9208cde90ff2b7f59a1f2d24eb62bb41b070098012e096d`

下一輪優先做固定特徵下的門檻穩健化及剩餘長區段誤差分析；先凍結此候選，再取得正常提交的驗證結果，不再為些微 OOF 波動盲目擴大參數搜尋。若要主張整個解題流程的無偏泛化分數，仍需把規則發現與門檻選擇一起放進內層驗證。

## 實驗設計

對照組沿用既有 `rules_feat` 的 LightGBM 設定、特徵順序與折內 target encoding。seed 17 的對照預測與既有 `outputs/match42/rules_feat_oof_run.npy` **逐值相同**，確認新實驗沒有悄悄更換基準。

- 建築分組 5-fold，主分折 seed 42 使用模型種子 17、1、2、3；第二套分折 seed 137 使用模型種子 17、1。
- 四個配置：control、context、regime、both。共 24 組配置，每組 5 折及一個全量模型，共 144 次訓練。
- 完整列評估固定使用 10% 原 row42 模型、85% 低值區段平滑係數與原 Rule A。沒有搜尋新混合權重。
- 另比較已存在的 12 個 matched-run 模型平均，以及固定 25% 新模型／75% `sub_rules2` 的混合，不使用 Public 分數選擇。
- 評估完整 OOF F1、跨折門檻 F1、固定門檻曲線、Rule A 以外的 AP，以及 3,000 次配對建築 bootstrap。bootstrap **固定門檻**，不在每次抽樣重新找最佳門檻。
- 每次刪除一棟建築，檢查改善是否依賴單一建築；主要成績保留所有難例，不刪除低分建築。

**評估界線：** Rule A 的常數在先前探索中使用整份 train 標籤決定；本輪凍結這套規則，只比較特徵增量。因此這些 OOF 是既有規則下的比較，不是整個規則發現流程的完全無偏評估。跨折門檻也不是完整 nested CV；第二套分折是穩健性檢查，曾經參與既有研究，不能稱為全新 holdout。bootstrap 區間是探索後的描述性不確定性，不能解讀為未經選擇的顯著性檢定。

## 特徵與觀察

`src/context_features.py` 新增 **38 個無標籤特徵**：

1. 同一讀值分散在多少區段、最長區段占該讀值全部出現次數的比例、本區段占比、前後再次出現的間隔。
2. 全序列讀值熵、改變頻率，以及非零相鄰差分的典型尺度。
3. 24／168／720 筆的前後背景波動、變化頻率、前後水準差、讀值相對背景的偏離程度及缺值時間覆蓋率。

背景視窗排除**整個目標區段**，避免長時間卡值自己把背景波動壓到零。視窗以觀測筆數計算，另外輸出時間覆蓋率；不是把缺測時間當成連續小時。無背景時保留 NaN，不捏造零波動。

`regime` 把先前已有、尚未納入這套 run 模型比較的 **11 個相對行為特徵**平均到區段，包括短期重現讀值比例、相對於自身典型差分的局部變動、相對波動與水準。`both` 同時加入兩組，共 49 個特徵。這 11 個特徵不是本輪新發明，增量是整合與受控驗證。

首兩種子的 gain 排名顯示，720 筆背景偏離程度、同值最長區段占比、同值區段數及全序列變化頻率最常被使用。gain 只是描述模型如何使用特徵，不能單獨當作泛化能力證據。

## 驗證與產物

- `src/test_context.py`：長區段背景排除、序列邊界、重現間隔、缺測覆蓋率，以及列順序／標籤／其他建築變動的不變性。
- `src/test_context_metrics.py`：建築彙整 F1 與直接計算一致、含機率並列的 soft-label AP 與展開成原始列的 AP 一致。
- 全部 **18 項 unittest 通過**；`run_context_research.ps1` 通過 PowerShell 語法解析。
- `outputs/context42/`、`outputs/context137/`：模型、OOF、test 機率、特徵快取、參數、種子與來源簽章。
- `outputs/context_comparison/comparison.json`：完整列比較、門檻敏感度與配對 bootstrap。
- `outputs/context_split_comparison.json`：兩套分折的相同模型種子比較；只評估重複區段，不能與完整列 F1 直接比較。
- `outputs/context_comparison/*_error_changes.csv`：逐序列改善／退步清單；`baseline_error_series.csv` 是既有模型誤差排序。
- `outputs/context_initial/baseline_error_runs.csv`：既有模型最嚴重的 100 個區段，附時間範圍、讀值、標籤比例與預測。

現有 `sub_rules2` 的最大錯誤序列是 building 1012／meter 3，漏判 3,246 列；另有 1022／meter 1 的年初長零段，以及部分非零卡值造成的誤報。這些是競賽內的匿名鍵，僅用來定位誤差，沒有加入建築 ID 專屬硬規則。

重跑本輪（需要既有競賽特徵快取及 row42／sub_rules2 對照產物）：

```powershell
powershell -ExecutionPolicy Bypass -File run_context_research.ps1
& "$env:USERPROFILE\venvs\meter\Scripts\python.exe" -X utf8 src/plot_context_report.py
& "$env:USERPROFILE\venvs\meter\Scripts\python.exe" -X utf8 src/compare_context.py --export both
```

腳本只寫本機檔案，不提交。首次兩種子與新增兩種子分別保留原實驗的 8／4 執行緒設定。已完成且來源簽章相同的實驗會跳過；修改程式來源會觸發重跑。

## 公開方法來源

- [Chris Deotte 與 Carol McDonald：Kaggle 得獎解法中的特徵工程與驗證](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/)：參考群組統計、先理解錯誤再設計特徵、與問題切分相符的驗證。本文的交易資料、特徵值與身份推斷方法均未引入本競賽。
- [Lubba et al. (2019), catch22: CAnonical Time-series CHaracteristics](https://arxiv.org/abs/1901.10200)：參考以精簡、可解釋的分布及動態統計描述序列。這裡是自行設計的上下文與重現特徵，**不是聲稱實作或執行了 catch22**；未使用文中的資料集或預訓練模型。
- [scikit-learn：Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)：用來界定模型／門檻選擇後評分的樂觀偏差；本輪報告明確區分診斷與完整 nested CV。
