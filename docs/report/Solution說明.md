# Solution 說明：建築電表異常偵測（NTU 115-1 ML，Kaggle）

整理日期：2026-12-11。本文只根據本專案資料夾的程式碼、設定檔、結果檔、研究文件與 git 歷史撰寫，沒有新實驗。每個數字附來源；找不到的寫「未找到紀錄」。各實驗的完整列表見 [實驗紀錄.md](實驗紀錄.md)。

**最終提交**：`submissions/sub_rep_th34_bc_mag.csv`，Public F1 **0.94973**，SHA-256 `0638ea811e533afceca392d05d56e7de703c928e3054ebc338f4b269ce810425`，收錄於 commit `12607e3ff52fb9201b82dcb8677dbf303aa3a504`，由 `run_final.ps1` 從原始資料一鍵重現（見 `submission_package/`）。

**評分指標**：binary F1，正類 = 異常（`anomaly = 1`）（`README.md` L3）。

---

## 1. 硬體規格

所有實驗與最終提交檔都在原筆電上產生；2026-12-09 把專案搬到目前的桌機，從原始 CSV 完整重跑，輸出檔與原檔逐位元相同（`docs/notes/report.md` §1；commit `3c0449c` 訊息「desktop migration verified」）。

| 項目 | 原筆電（實驗與提交） | 桌機（重現驗證，2026-12-11 以唯讀指令查詢） |
|---|---|---|
| CPU | AMD Ryzen 7 260，8 核 16 執行緒 | AMD Ryzen 7 7700，8 核 16 執行緒，最高 3801 MHz |
| RAM | 16 GB（可用 15.3 GB） | 31.2 GB（16 GB × 2，4800 MT/s） |
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU 8 GB（只有序列神經網路實驗使用）；內顯 AMD Radeon 780M | AMD Radeon RX 9060 XT；內顯 AMD Radeon Graphics（都沒有使用） |

- 筆電欄的來源是 `docs/notes/report.md` §1（使用者 2026-12-10 提供筆電「系統 > 關於」頁面，commit `f01aa16`）。桌機欄的查詢指令：`Get-CimInstance Win32_Processor／Win32_ComputerSystem／Win32_PhysicalMemory／Win32_VideoController`。
- 最終流程只用 CPU。執行緒數寫死在程式裡（段落模型 12：`src/param_audit.py` L28；逐列模型 16：`src/train.py` `model_params`），目的是讓不同電腦上的浮點加總順序一致（`docs/MIGRATION.md` §6）。
- 原筆電從原始資料完整重跑約 40 分鐘（逐列模型 9 分鐘、50 個段落模型 23 分鐘），峰值記憶體約 11 GB（`docs/MIGRATION.md` 第 8 步；`run_final.ps1` 檔頭）。桌機重跑的耗時：資料夾內未找到紀錄。

## 2. 軟體規格

| 項目 | 版本 | 來源 |
|---|---|---|
| 作業系統 | 桌機：Windows 11 家用版 10.0.26200（64 位元）；原筆電：Windows 11，版號未找到紀錄 | `Get-CimInstance Win32_OperatingSystem`（2026-12-11） |
| Python | 3.12.10（venv） | `requirements-lock.txt` L1；`python --version` |
| 模型 | LightGBM 4.7.0（最終流程）；XGBoost 3.4.1、CatBoost 1.2.10（只在實驗中使用） | `pip freeze` |
| 資料處理 | Polars 2.1.0、NumPy 2.5.4、PyArrow 26.0.1、pandas 3.1.1 | 同上 |
| 其他 | scikit-learn 1.9.1、SciPy 1.18.1、Matplotlib 3.11.2 | 同上 |
| 實驗用 | PyTorch 2.11.0+cu128（只有 `src/seq_nn.py`，不在最終流程，也不在鎖定清單） | `requirements-lock.txt` L3 |

2026-12-11 在桌機 venv 執行 `pip freeze` 的結果與 `requirements-lock.txt` 完全相同（36 個套件），全文見 `submission_package/environment.txt`。

## 3. 資料前處理與特徵

### 3.1 資料與標籤

- 只用 Competition Data 的 5 個檔案：`training_set.csv`、`test_set.csv`、`building_data.csv`、`site_data.csv`、`sample_submission.csv`（`run_final.ps1` L31–33 會檢查；`src/convert.py` 只讀 `data/`）。
- 訓練 4,006,232 列、339 棟建築；測試 3,999,646 列；表種 4 種（0 電力、1 冰水、2 蒸汽、3 熱水）。訓練與測試的建築完全不重疊（訓練是偶數 building_id、測試是奇數）（`docs/notes/notes.md` §0.2；`docs/MIGRATION.md` §5.1）。
- **標籤定義**：每列一個 0／1 標籤（`anomaly`），由競賽提供。訓練異常率 6.905%（276,637 列）（`docs/notes/notes.md` §0.2）。
- **段落模型的標籤**：連續相同讀數視為一段（長度 ≥ 2），一段一個樣本，標籤 = 段內異常比例（軟標籤，`ysoft`）（`src/train_runs.py` 檔頭；`src/explore_robust.py` L51）。理由：標籤在同值段內幾乎一致，段內多數決的 F1 上限 0.998（`README.md` L173）。
- 對最終方案影響最大的資料觀察（`README.md` L169–174；`docs/research_20261116.md` L213–233）：
  1. 83% 的異常是讀數 0。電力表的 0 值 100% 異常；其他表的 0 值是否異常取決於季節與前後情境。
  2. 67.7% 的異常（187,285 列）可以由一組確定性的零值段規則完全解釋，訓練集精確率 1.000（規則 A，見 §4A）。
  3. 同一站點、同一時刻常有多棟建築一起被標異常；測試建築與訓練建築共用站點與時間軸。

### 3.2 缺值與異常值

| 情況 | 處理 | 來源 |
|---|---|---|
| 讀數缺值、負值 | 訓練、測試都是 0 列，不需處理 | `docs/notes/notes.md` §0.2（2026-12-10 由原始資料唯讀計算） |
| 時間序列缺少的小時 | 不補格點。缺測占序列期間 2.67%（訓練）／2.66%（測試）。記錄與前／後一筆的間隔（`gap_p`、`gap_n`）；零值段以「列」計，缺漏的小時不會切斷段 | `src/features.py` L93–94；`src/rule_features.py` 檔頭；`docs/notes/notes.md` §0.2 |
| 天氣缺值 | 各站點內線性內插，頭尾再向前／向後補值 | `src/features.py` L361 |
| 特徵算不出來（例如沒有背景資料） | 保留 NaN，交給 LightGBM 原生處理 | `src/train.py` `load_matrix`（`fill_nan(None)`） |
| 極端高讀數 | 讀數取 `log1p`，不截斷。訓練集高於序列中位數 10 倍的列只有 1.3% 被標異常，所以不另外處理；測試集有一條序列超過同表種其他所有序列最大值 10 倍以上，訓練集沒有這類，由「量級規則」處理（§4A） | `src/features.py` L40；`README.md` L230；`docs/research_20261117_public.md` L16 |

### 3.3 類別不平衡

異常率約 6.9%。沒有做過採樣或 SMOTE 類的重抽樣，處理方式是：

1. **指標對齊**：直接在 OOF 上搜尋 F1 的閾值，不用 0.5（`src/train.py` `best_f1`）。
2. **段落化**：異常集中在長段，改成一段一樣本後，段數層級的類別比例和列層級不同；樣本權重 = 段長^0.5（`src/explore_robust.py` L52）。0.75、1.0 都較差，Kish 有效樣本數也支持 0.5（`docs/research_20261116.md` OOF 表的 length075／length1；`README.md` L64）。
3. **逐列模型的簡單負樣本降採樣**：「非 0 且不在同值段內」的列只保留 30%（seed 42），權重 1/0.3（`src/train.py` L266–270）。

### 3.4 特徵

段落模型共 307 欄：逐列特徵在段內取平均 221 欄、TE 14 欄、規則特徵 23 欄、上下文特徵 38 欄、相對型態特徵 11 欄（`src/param_audit.py` `x_test`；`src/explore_robust.py` L50）。逐列模型 239 欄（221＋TE 14＋段內平均 TE 4，`outputs/row42/row42_cv.json`）。除 TE 外都不使用標籤；用到「其他建築」的特徵排除自身建築，並把訓練與測試建築一起計算（`src/features.py` 檔頭）。

「理由」欄只寫紀錄中有的理由；沒有的標「理由未記錄」。

| 特徵群 | 代表特徵 | 理由 |
|---|---|---|
| 表種 `meter` | 類別特徵 | 0 值的意義依表種不同：電力表 0 值 100% 異常，其他表取決於季節（`README.md` L169–171） |
| 站點 `site_id` | 類別特徵 | 理由未記錄。事後證據：不用站點資訊的模型 Public 由 0.86248 降到 0.84893（實驗紀錄 E010） |
| 建築用途 `use_id` | 類別特徵 | 理由未記錄（最早的 `src/features.py` 只把它列在「building metadata」組）。整理時的推斷已經使用者確認：測試建築都沒出現在訓練中，用途是測試建築也有的屬性（`docs/notes/notes.md` §5.1） |
| 讀數水準 | log 讀數、是否為 0、序列分位數、相對序列中位數 | 83% 的異常是 0，要知道讀數相對該序列平常水準的位置（`README.md` L169） |
| 時間間隔 `gap_p`／`gap_n` | 與前／後一筆相隔小時數 | 理由未記錄（`features.py` 無註解）。後續腳本註解寫到同值段會跨越缺測（`src/episode_features.py` L60） |
| 日曆 | 小時、星期、月、年內日、週末 | 理由未記錄。紀錄只有相關的資料觀察：0 值是否異常取決於季節（`README.md` L170–171） |
| 常數段（卡值） | 段長、段內位置、段前後 24 小時／7 天／30 天的水準與 0 值比例 | 非 0 異常有 84% 位於長度 ≥ 12 的卡值段；標籤在段內一致（`README.md` L172–173） |
| 滾動統計、尖峰、水準驟降 | 5／25／169／721 小時滾動平均、標準差、z 分數；相對最高 7／30 天水準 | 理由未記錄；只記錄效果：加入水準驟降特徵（與月層級 TE）後段落模型 0.9130 → 0.9158（`README.md` L210） |
| 低值段 | 低於序列典型非 0 讀數 2% 的段（中間 ≤ 5 列雜訊被吸收）、長度、是否延續到結尾 | 偵測壞掉的表（`README.md` L179–180；`src/features.py` L142–152） |
| 日／週輪廓 | 同小時、同星期小時的典型讀數與偏差 | 理由未記錄（只列在特徵清單，`README.md` L181） |
| 同建築其他表 | 同棟其他表此刻是否為 0／卡住；同棟電力表的狀態 | 理由未記錄（只列在特徵清單，`README.md` L183）。反面結果：直接把同棟各表的零值段平滑成同一標籤不成立（標籤只有 61% 一致），所以只當特徵（`docs/research_20261116.md` L148） |
| 建築資訊 | 建造年份、樓層數、log 面積 | 理由未記錄。整理時的推斷已經使用者確認（同 `use_id`；`docs/notes/notes.md` §5.1） |
| 同站其他建築 | 同站同表種此刻其他建築的 0 值／卡值比例（排除自身） | 同站同時刻常有多棟建築一起被標異常，測試與訓練建築共用站點與時間軸（`README.md` L174、L183–184） |
| 天氣與季節 | 氣溫、7／30 天平均、段內相對氣溫、該序列在相近氣溫下的典型讀數與 0 值比例 | 冰水表冬天、蒸汽／熱水表夏天停機多半正常，季節決定 0 值是否異常（`README.md` L170–171、L182） |
| 預期讀數（R3） | 每條序列「天氣＋小時＋星期 → log 讀數」模型的預期值與殘差 | 第一次提交 Public 遠低於 OOF，錯誤集中在長零值／低值段。只用正常運轉的列擬合、刻意不放日期，停機時殘差會變大（`src/features.py` L317–323 docstring；`docs/claude_memory/meter-anomaly-competition.md` L21–24） |
| 目標編碼（TE） | 同站 ×（表種）× 時刻／日／月（× 是否為 0）的其他訓練建築異常率與建築數 | 同站同時刻的集體事件。每折只用訓練折標籤，訓練列排除自己的建築，使分布與「未見過的建築」一致（`README.md` L186–188；`src/train.py` `TargetEncoder`） |
| 規則特徵 | 是否命中規則 A、零值段起訖小時、是否在夏季窗口內、同站同儕此刻在規則 A 段內的比例等 23 欄 | 規則 A 解釋 67.7% 的異常；讓模型知道規則以外哪些零值段是正常的（`docs/research_20261116.md` L237–253；`src/rule_features.py` 檔頭） |
| 上下文 | 同一讀值重複出現幾段、最長段占比、前後 24／168／720 筆的背景波動與水準差 | 理由未記錄；只記錄效果：與相對型態合用時 4 種子 OOF 0.95966 → 0.96538（`docs/research_20261117_context.md` L7） |
| 相對型態（regime） | 滾動視窗內的波動、水準、重複讀值比例，各自除以序列平常值 | 用相對量描述狀態變化，參考 Killick et al. 2012 的變點概念（`docs/research_20261116.md` 第九輪方法來源）。單獨使用是雜訊等級，與上下文合用才保留 |

## 4. 模型／演算法

### A. 模型選擇與描述

最終流程（`run_final.ps1` → `src/param_audit.py` → `src/export_rep.py`）有三個部分：

**(1) 段落層級 LightGBM（主模型）。** 每段連續相同讀數一個樣本（`src/train_runs.py` `prepare`，長度 ≥ 2）。逐列模型會把一段 5,000 列的長段看成 5,000 筆幾乎相同的樣本，用一片葉子記住它；一段一樣本後 `min_data_in_leaf` 以段數計（`README.md` L192–195）。這是早期最大的結構改進（逐列 0.9082 → 段落 0.9130）。最終用 5 套建築分折 × 5 折 × 2 個種子共 50 個模型，test 預測取平均（`src/export_rep.py` L38–39）。

**(2) 逐列 LightGBM `row42`。** 在段內取平均後佔 10% 權重，長度 1 的單點列只用它（`src/compare_context.py` L50、L62）。單獨的 OOF F1 0.9006（`outputs/row42/row42_cv.json`）。

**(3) 後處理與確定性規則**（順序見 `src/compare_context.py` L54–66、`src/subrun_rules.py` `apply`、`src/export_rep.py` L40–41）：

1. 低值段平滑：`p ← 0.85·p + 0.15·mean(低值段)`。
2. **規則 A**（零值段，`src/rule_features.py` L31 與檔頭）：電力表所有 0 值；冰水表連續 ≥ 48 列的零值段，但同時涵蓋第 0–500 小時與第 8283–8783 小時的跨年冬季停機那一對除外；蒸汽／熱水表連續 ≥ 48 列、且不完全落在第 3000–7500 小時（夏季）內的零值段。命中 → 1。訓練集精確率 1.000。
3. **規則 C**（`src/subrun_rules.py`）：非零卡值段（≥ 12 列）的第一列，在「訓練建築中第一列多半不標」的站點改成 0（每站需 ≥ 8 段、≥ 3 條序列）。
4. **規則 B**（`src/event_rule.py`）：同站同一小時，其他訓練建築的非規則 A 列至少 4 列且 ≥ 80% 異常 → 1。
5. **量級規則**（`src/magnitude_rule.py`）：test 讀數超過同表種其他所有序列最大值 10 倍 → 1。訓練集沒有這類，只由 Public 探測支持（實驗紀錄 E024）。
6. 閾值 0.34 → 0／1。

所有規則常數都由訓練標籤歸納、只保留訓練集精確率 1.000（A）或在多套分折都通過驗證（B、C）的（`src/rule_features.py` 檔頭；`docs/research_20261122_rule_a2.md` L9）。

**為什麼是 LightGBM。** 資料是表格型特徵。其他模型都試過、沒有比較好：CatBoost 段落 0.9110、XGBoost 段落 0.90014、ExtraTrees 0.9233、CNN＋BiGRU 序列神經網路 0.9007；與 LightGBM 混合也沒有穩定增益（實驗紀錄 E006、E017、E019、E029）。

### B. 參數調校、閾值、random seeds、驗證方式

**驗證方式。** test 是沒看過的建築，所以全部用依建築分組的 5 折交叉驗證：每個站點的建築打亂後輪流分到各折（`src/train.py` `make_folds`）。TE 在每折內只用訓練折標籤重算，test 的 TE 也改成與 OOF 一致的建築池（實驗紀錄 E030）。後期發現換一套建築分折的差異約是換種子的 18 倍（`README.md` L44），改用 5 套分折（seed 42、137、7、2024、99）報平均與標準差（`docs/research_20261122_params.md` §2）。

**段落 LightGBM 參數**（`src/explore_robust.py` L40–43；`src/param_audit.py` L28）：objective `cross_entropy`、learning_rate 0.04、num_leaves 31、min_data_in_leaf 80、feature_fraction 0.65、bagging_fraction 0.8（freq 1）、lambda_l2 30、path_smooth 10、max_cat_to_onehot 32、固定 900 輪、12 執行緒。

**逐列 LightGBM 參數**（`run_final.ps1` L44–45；`src/train.py` `model_params`；`outputs/row42/row42_cv.json`）：objective `binary`、learning_rate 0.05、num_leaves 63、min_data_in_leaf 300、feature_fraction 0.6、bagging_fraction 0.8、lambda_l2 10、最多 2200 輪、提前停止 150 輪；最終模型用各折停止輪數平均 × 1.1 在全部訓練建築上重訓（`src/train.py` L333）。

| 參數 | 怎麼決定 | 來源 |
|---|---|---|
| 正則化（min_data 80、L2 30、path_smooth 10） | 主分折 OOF 0.96409 → 0.96579，殘差 AP 最好 | `docs/research_20261117_episodes.md` L14–18 |
| 固定 900 輪 | 提前停止讓 test 重訓只有 149／226 輪；600–900 輪是 F1 的平台，OOF +0.0013 | `docs/research_20261118_critique.md` L121–129 |
| 其他 18 組參數（一次改一個） | 事先寫定判準，沒有一組通過 | `docs/research_20261122_params.md` §4 |
| 段長權重指數 0.5 | 0.75、1.0 較差 | `docs/research_20261116.md` OOF 表 |
| 逐列權重 0.1、低值段平滑 0.15 | 沿用 `sub_rules2` 起的設定；平滑 0.85／0.15 自第一次提交起使用 | `docs/research_20261116.md` L298–309；`README.md` L200 |

**閾值怎麼選。**

1. 早期取 OOF 上 F1 最高的閾值（第一次提交 0.3555、`sub_base` 0.474，之後 0.205–0.27）。
2. 第八輪發現閾值 0.2387 由單一條序列（1022/m1，5,983 列）決定，它一條就讓 F1 變動 0.011。排除它後 5 套平均的最佳閾值是 0.34，但 OOF 分不出 0.22–0.36（`docs/research_20261122_params.md` §3）。
3. 事先登記判讀規則（升 ≥ 0.0005 才改、降 ≥ 0.0005 維持），送一次探測 `probe_rep_th34.csv`：Public +0.00229，所以採用 0.34。被移除的 2,556 列反推精確率 0.22–0.35，低於損益平衡點 F/2 ≈ 0.475（同上 L115、L125–126）。再往上 [0.34, 0.40) 的 OOF 精確率 0.80，所以停在 0.34（`README.md` L14）。

**Random seeds。**

| 用途 | seed | 來源 |
|---|---|---|
| 逐列模型的建築分折、簡單負樣本降採樣、LightGBM seed | 42 | `src/train.py` L222（`--seed` 預設 42，`run_final.ps1` 沒有覆寫）、L268、L274 |
| 段落模型的建築分折 | 42、137、7、2024、99 | `src/param_audit.py` L28 `SPLITS` |
| 段落 LightGBM 的模型 seed | 17、1 | `src/param_audit.py` L28 `SEEDS` |
| 評估用的建築 bootstrap（不影響提交檔） | 20261117 | `src/compare_context.py` L41 |

**採用新改動的規則（第 6、8 輪起事先登記）。** 5 套分折都比較；同時報「排除 1022/m1」的 F1；錯誤變化的序列層級有效樣本數 ≥ 10，且去掉增益最大的 2 條序列後不退步；用同一閾值比較（`docs/MIGRATION.md` §5.2）。

## 5. 結果說明

### 5.1 最終交件

| 項目 | 內容 |
|---|---|
| 檔案 | `submissions/sub_rep_th34_bc_mag.csv`（與 `submissions/probe_rep_th34.csv`、`submissions/reference/sub_rep_th34_bc_mag.csv` 位元相同） |
| SHA-256 | `0638ea811e533afceca392d05d56e7de703c928e3054ebc338f4b269ce810425` |
| commit | `12607e3ff52fb9201b82dcb8677dbf303aa3a504`（2026-11-28）；最終流程的程式在之後的 commit 都沒有改動（`git diff 12607e3 HEAD -- src run_final.ps1` 只多了第九輪新增的 `src/convention_scan.py`） |
| 列數／陽性 | 3,999,646 列，253,271 列判異常（`submissions/sub_rep_th34_bc_mag.json`） |
| Public LB | **0.94973**（`README.md` L12） |
| Private LB | 未公布（未找到紀錄） |
| 建議的第二個選擇 | `submissions/sub_r900c_bc_mag.csv`（閾值 0.2387，Public 0.94744，SHA-256 `a9ff0092…`）（`docs/MIGRATION.md` §5.5） |
| Kaggle 上實際勾選的 2 個檔案 | 未找到紀錄 |
| OOF（5 套分折，@0.34） | 0.9486 ± 0.0060；排除 1022/m1 的 5 套平均 OOF 0.9695（`docs/notes/notes.md` §0.3；`docs/research_20261122_params.md` L41） |

### 5.2 哪些改動有效

| 改動 | Public 變化 | 說明 |
|---|---:|---|
| 規則 A | +0.042（0.86378 → 0.90600，只加規則） | 舊模型在 test 漏掉 17,127 列規則 A 列。最大的單一增益（E022） |
| 規則特徵＋三種 GBM 集成 | +0.065（0.86378 → 0.92863） | 含規則 A 的效果（E023） |
| 量級規則 | +0.0115（→ 0.94016） | 只命中一棟 Public 建築，對 Private 沒有證據（E024） |
| 上下文特徵＋較強正則化 | +0.0029（→ 0.94303） | E027 |
| 固定 900 輪、TE 一致化 | +0.0035（→ 0.94655） | 事後分析：幾乎全由一段 1,057 列零值段解釋（E030） |
| 規則 B＋C | +0.00089（→ 0.94744） | 與事先推算相符；3 套新分折都重現 +0.0009～+0.0010（E033） |
| 50 模型平均＋閾值 0.34 | +0.00229（→ 0.94973） | 事先登記的探測（E035） |

### 5.3 沒有用的改動

參數搜尋（18 組）、種子 bagging、建築層級 bagging、confident learning 標籤清理、Caruana 集成選擇、堆疊、XGBoost／CatBoost／ExtraTrees／序列神經網路混合、同儕停機季特徵、殘差 TE、建築平衡權重、TE 平滑、序列內合併、跨建築列級慣例。數字見實驗紀錄 E016–E020、E028–E029、E031–E032、E034、E036；完整清單見 `docs/notes/notes.md` §3。

### 5.4 CV 與 LB 的落差

- **早期落差大**：第一次提交 OOF 0.916、Public 0.859（落差 0.057）。主因之一是模型沒有學到規則 A 的季節邊界，在 test 漏判 17,127 列。加入規則 A 與規則特徵後，落差從 0.065（`sub_research`）縮小到 0.023（`sub_reg_mag`）。
- **後期約 0.01–0.02**（`sub_r900c_bc_mag` OOF 0.968 對 Public 0.947），紀錄中的解釋（`docs/research_20261122_params.md` L33；`docs/research_20261118_inference.md`）：
  1. OOF 本身偏樂觀：0.968 是 5 套分折中最好的一套；5 套平均在同一閾值只有 0.958。分折與閾值都在同一批資料上挑選。
  2. Public 是另外約 174 棟建築，以建築抽樣的標準差約 0.0106；對 5 套平均只差 −1.0 到 −1.4 個標準差。
  3. 剩下的錯誤以序列為單位：65% 的錯誤在 5 套分折都錯，同站、同型態的零值段有的建築整段標異常、有的整段標正常，讀數本身分不出來。
- **紀錄中被更正過的說法**：曾認為落差是「概念偏移」、z 值 −3～−4，後來更正為參考分布選錯、只是中等證據（`docs/research_20261118_hypotheses.md`；`docs/research_20261118_inference.md`）。
- **閾值 0.34 是例外**：在 OOF 上它比 0.2387 低（0.9486 對 0.9580），因為 1022/m1 落到閾值下；排除這條序列後，OOF 與 Public 都支持 0.34。

## 6. 其他

### 6.1 主要發現與心得（取自紀錄）

1. **先看標籤怎麼來的，再調模型。** 最大的進步（Public +0.042）來自發現標籤的確定性規則；之前大量的模型與參數嘗試只有 ±0.003。
2. **驗證協定要先於比較。** 換一套建築分折的差異是換種子的 18 倍；只看一套分折時，很多 ±0.001–0.003 的「改進」其實是雜訊。
3. **注意由少數序列決定的分數。** 一條 5,983 列的序列能讓 F1 變動 0.011；改用「有效樣本數 ≥ 10、去掉前 2 條不退步」的規則後，假增益少了很多（E032）。
4. **Public 只回答事先登記的問題。** 探測都先寫好判讀規則，且只針對涵蓋很多序列的類別；單一建築的探測對 Private 沒有資訊。
5. **段落模型的結構限制要用規則補。** 一段只給一個機率，表達不了段內邊界；跨建築一致的站別慣例做成規則有效（B、C），逐序列的慣例做成標籤特徵會讓模型抄少數建築（`docs/research_20261122_rule_a2.md`）。
6. **限制**：量級規則只有一次 Public 探測支持；閾值 0.34 的決定有一部分依賴 Public。

### 6.2 競賽規則遵守

- **只用 Competition Data 的檔案**：最終流程只讀 `data/` 的 5 個檔案（`run_final.ps1` L31–33、`src/convert.py`）；天氣來自競賽提供的 `site_data.csv`。
- **沒有使用外部資料**：沒有外部天氣、公開能源資料集或預訓練模型（`docs/MIGRATION.md` §5.5；`run_final.ps1` 檔頭「Uses only data/ (Competition Data). No network access」）。
- **沒有嘗試識別匿名來源**：建築、站點、序列編號只當作競賽內的匿名鍵；規則常數全部由本競賽訓練標籤歸納與驗證（`src/rule_features.py` 檔頭；`docs/research_20261122_params.md` L3）。沒有把資料歸因到任何具名的外部資料集。
- **公開方法註明出處**：例如 Killick et al. 2012（變點）、Kish 1965（有效樣本數）、Lipton et al. 2014（F1 閾值）、Prokhorenkova et al. 2018（目標統計量的 prediction shift）、Blum & Hardt 2015（The Ladder），見各篇 `docs/research_*.md` 末尾。
- **可重現**：`run_final.ps1` 從原始 CSV 重建最終檔；2026-11-26 在原筆電從乾淨資料夾驗證逐位元相同（`run_final.ps1` 檔頭），2026-12-09 在桌機重跑也逐位元相同（`docs/notes/report.md` §1）。

### 6.3 文件與程式碼不一致之處（以程式碼為準）

| # | 文件的說法 | 程式碼（最終流程） |
|---|---|---|
| 1 | `README.md` L148–155「重現」節：用 `run_all.ps1`、`requirements.txt`，約 45 分鐘，模型 seed 0..n-1 | 最終流程是 `run_final.ps1`、`requirements-lock.txt`；段落模型 seed 17／1、分折 seed 42／137／7／2024／99（`src/param_audit.py` L28）；`run_final.ps1` 檔頭寫 40 分鐘 |
| 2 | `README.md` L192–197「方法」節：段落模型 `min_data_in_leaf=30`、早停、集成 R＋R2＋RC（CatBoost）＋v2b | 最終只用 LightGBM：`min_data_in_leaf` 80、`lambda_l2` 30、`path_smooth` 10、固定 900 輪（`src/explore_robust.py` L40–43） |
| 3 | `README.md` L200：後處理「以 OOF 選全域 F1 最佳閾值」 | 固定閾值 0.34（`run_final.ps1` L53，`--threshold 0.34`）；0.34 不是 OOF 最佳點（全資料最佳 0.2249） |
| 4 | `src/train.py` L12–13 docstring：簡單負樣本 = 非 0、不在同值段、「not a site-synchronous event」 | L266 只判斷「非 0 且 `run_len == 1`」，沒有站級事件條件 |
| 5 | `src/export_rep.py` docstring 範例用 `--reference submissions/probe_rep_th34.csv` | `run_final.ps1` L52 用 `submissions/reference/sub_rep_th34_bc_mag.csv`（兩檔 SHA-256 相同，不影響結果） |
| 6 | 逐列特徵欄數：`docs/research_20261118_critique.md` §1 寫 227 欄 | 段落矩陣的基本特徵 221 欄（`outputs/row42/row42_cv.json` 239 = 221＋18 個 TE 欄）；差異原因未找到紀錄 |

README 的「方法」與「重現」兩節是第一次提交時的版本（`3b56f66`），之後沒有更新；最新流程寫在 README 上方的日期段落與 `docs/MIGRATION.md` §5.1。

### 6.4 未找到紀錄的項目

Private LB；Kaggle 上實際勾選的 2 個最終提交；每次提交的 Kaggle 時間與總提交次數；原筆電的 Windows 版號；桌機完整重跑的耗時；`sub_rules`、`probe_dead98／95`、`sub_gbmnn50` 等檔案的 Public 分數；`sub_row`、`sub_th025`、`sub_th065` 的 OOF；多個特徵群的設計理由（見 §3.4 標「理由未記錄」者）。
