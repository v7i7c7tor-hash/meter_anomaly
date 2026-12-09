# 電表異常偵測競賽：整理筆記

整理日期：2026-12-10。只根據專案內既有紀錄整理，沒有新實驗、沒有訓練、沒有連 Kaggle。
唯一的新計算是用既有 OOF 檔重算混淆矩陣與閾值 0.34 的平均 F1（`docs/notes/make_figs.py`），結果與原紀錄逐位相同（見第 0.3 節）。

- 「來源」欄寫檔名與位置（行號或章節）。`README` = 專案根目錄 `README.md`；`MEM` = `docs/claude_memory/meter-anomaly-competition.md`（Claude Code 專案記憶的副本）。
- `V1:` 開頭的來源指第一版專案 `C:\Users\user\meter-anomaly`（2026-11-09～11-13，本機另一個資料夾，2026-12-10 唯讀查閱，沒有修改）。見 §1.0、§5.1。
- 日期是**紀錄日期**（README 或報告的標題日期），不是 Kaggle 上的提交時間；Kaggle 提交時間未找到紀錄。
- 找不到的寫「未找到紀錄」。各處數字不一致的並列在第 4 節。

---

## 0. 速查

### 0.1 驗證方式代號

| 代號 | 意思 | 來源 |
|---|---|---|
| **G42** | 依建築分組 5 折（每個 site 的建築平均分到各折），分折 seed 42；OOF F1 在 OOF 上取最佳閾值 | README L3–4、L154 |
| **G42+137** | 同上，另用分折 seed 137 複核 | `docs/research_20261118_model.md` 摘要 |
| **G5** | 5 套建築分折 42／137／7／2024／99，每套 5 折 × 模型種子 17、1 | `docs/research_20261122_params.md` §2 |
| **@th** | 在固定閾值 th 下計算，不是各自取最佳閾值 | 同上 |

模型種子：段落模型 17、1（`research_20261122_params.md` §2、§4）；早期 `sub_research` 時代用 4 種子比較（`research_20261116.md` 第四輪）。

### 0.2 資料規模

| 項目 | 數值 | 來源 |
|---|---|---|
| 訓練列數 | 4,006,232 | `research_20261117_context.md` 「主分折 seed 42，完整 4,006,232 列」；`outputs/conv9/y.npy` 長度相同 |
| 訓練異常列 | 276,637（6.905%） | `outputs/conv9/y.npy` 加總（本筆記計算）；README L131「train 異常率 6.91%」 |
| 測試列數 | 3,999,646 | `research_20261116.md` 「交付結果」 |
| 建築 | 訓練 339 棟（偶數 id），train+test 共 673 棟、944 條序列 | `research_20261118_inference.md`（MEM 第 4 輪摘要）；`research_20261116.md` 「673 棟、944 條序列」；MEM「train = even building ids, test = odd」 |
| 表種 | 0 電力、1 冰水、2 蒸汽、3 熱水 | `research_20261116.md` 第七輪規則 A 表 |
| 段落（連續相同讀數，長度 ≥ 2） | 訓練 154,530 段，合計 939,698 列，含約 97.17% 的異常 | `research_20261116.md` 「架構調整」末段；`cache/runs_min2_f5_s42.npz` 的 `Xb_tr` 為 154,530 列 |
| Public 子集異常率 | 6.99421%（由全 1 探測 0.13074 反推） | README L245–246；`research_20261116.md` 「probe_all1 的正確解讀」 |
| Public 建築數 | 約 174 棟（另一批建築） | `research_20261118_inference.md`；README L49 |

### 0.3 最終流程 OOF（本筆記用既有檔重算，用來核對）

檔案：`outputs/conv9/oof_s{42,137,7,2024,99}.npy`、`outputs/conv9/y.npy`（由 `src/convention_scan.py oof` 產生：50 個段落模型、row42 10%、低值段平滑、規則 A、規則 B+C）。

| 分折 | F1 @0.34 | 原紀錄 | F1 @0.2387 | 原紀錄 |
|---|---:|---|---:|---|
| 42 | 0.93817 | `outputs/conv9/oof.log`、`research_20261209_conventions.md` §2 | 0.96806 | `research_20261122_params.md` §2 |
| 137 | 0.95191 | 同上 | 0.95969 | 同上 |
| 7 | 0.94911 | 同上 | 0.95107 | 同上 |
| 2024 | 0.95135 | 同上 | 0.96257 | 同上 |
| 99 | 0.95235 | 同上 | 0.94860 | 同上 |
| **平均 ± 樣本標準差** | **0.9486 ± 0.0060**（本筆記計算） | 原文只列 5 個值 | **0.9580 ± 0.0081** | `research_20261122_params.md` §2 |

5 套平均的混淆矩陣（每套列數平均）：@0.34 TP 254,273、FP 5,182、FN 22,364、TN 3,724,413；@0.2387 TP 260,996、FP 7,220、FN 15,641、TN 3,722,375（本筆記計算，`fig/fig3_confusion.png`）。

---

## 1. 時間線（有 Public 分數或曾為主候選的版本）

CV 欄註明驗證方式；「—」表示該檔沒有對應的 OOF（例如量級規則在訓練集沒有樣本）。

| 紀錄日期 | 檔案 | 改了什麼 | 為什麼 | CV F1（驗證方式、閾值） | Public LB | 採用？ | 來源 |
|---|---|---|---|---|---:|---|---|
| 11-15 | `submission.csv` | 逐列 LightGBM v1/v2＋段落 LightGBM R/R2＋CatBoost RC 集成，段內平均與低值段平滑 | 第一版；段落模型避免長段被逐列模型「記住」 | 0.9160（G42，th 0.3555） | 0.85875 | 被取代 | README L131–132、L212；MEM（「2026-11-16: first submission scored Public LB 0.85875」） |
| 11-16（見第 4 節） | `sub_base.csv` | ＋R3（每序列天氣/時段→預期讀數）、電表 0 值硬規則 | 電表 0 值在訓練集 100% 異常 | 0.9230（G42，th 0.474） | 0.86280 | 被取代 | README L169、L214、L228；MEM |
| 同上 | `sub_th025.csv`／`sub_th065.csv` | 閾值探測 | 判斷 test 上是過度還是不足預測 | 未找到紀錄 | 0.85690／0.83989 | 診斷：閾值近最佳 | README L221–222（只有設計）；MEM（分數） |
| 同上 | `sub_ens2.csv` | 7 模型集成 | — | 0.9244（G42） | 0.86248 | 否 | README L228；MEM |
| 同上 | `sub_gen.csv` | 不用 site 資訊的模型 | 檢查 site 專屬資訊是否是落差來源 | 0.905（G42，Rgen） | 0.84893 | 否；結論：site 資訊在 test 有幫助 | README L228；MEM |
| 同上 | `probe_dead0.csv` | 零值比例 ≥ 0.75 的非電表序列全改判正常 | 類別探測 | — | 0.77214 | 否；這類在 test 多為異常（推算精確率約 75%，OOF 96%） | README L233–237；MEM |
| 同上 | `sub_row.csv` | 只用逐列模型 | 探測 | 未找到紀錄 | 0.85965 | 否 | README L236；MEM |
| 同上 | `probe_all1.csv` | 全部判 1 | 反推 Public 異常率 | — | 0.13074 | 診斷 | README L245 |
| 11-16 | `sub_research.csv` | 段落模型重構（14 組設定）、修正 F1 閾值搜尋、建築平衡加權等 | 第一次提交後的架構重檢 | 0.92889（G42，th 0.3658；P 0.94656、R 0.91187）；4 種子誠實估計約 0.926 | 0.86378 | 當時最佳 | `research_20261116.md` 「交付結果」、第四輪 |
| 11-16 | `sub_research_extra.csv` | 另一組設定 | — | 0.93026（G42；跨折閾值 0.91782） | 0.85978 | 否：折間波動大 | 同上 |
| 11-17 | `sub_rules.csv` | 規則 A 強制＋23 個規則特徵，12 模型集成 | 發現訓練標籤 67.7% 由確定性零值段規則產生 | 0.95655（G42，th 0.221） | 未找到紀錄 | 被 `sub_rules2` 取代 | `research_20261116.md` 第七輪 |
| 11-17 | `sub_research_ruleA.csv` | 舊模型＋規則 A 強制（＋17,127 列陽性） | 單獨驗證規則 A 在 test 是否成立 | 0.95159（G42） | 0.90600 | 診斷：規則 A 成立 | `research_20261117_public.md` 表 1 |
| 11-17 | `sub_rules2.csv` | 12 LightGBM＋4 XGBoost＋2 CatBoost（規則特徵），逐列權重 0.1 | 穩健指標三項都小幅上升 | 0.96014（G42，th 0.205） | 0.92863 | 被取代 | `research_20261116.md` 第八輪 §3；`research_20261117_public.md` |
| 11-17 | `probe_rules2_mag.csv` | ＋量級規則：讀數 > 同表種其他序列最大值 10 倍 → 異常（3,036 列，一條序列） | test 有讀數 2.19e7 的序列，訓練集沒有這類 | —（訓練集無此類） | 0.94016 | **採用量級規則** | `research_20261117_public.md` §1 |
| 11-17 | `probe_mag1_m3.csv` | 熱水表放寬到 1 倍（＋2,201 列） | 測量級門檻 | — | 0.93288 | 否：維持 10 倍 | `research_20261117_public.md` 續篇 |
| 11-17 | `sub_reg_mag.csv` | `sub_regularized`（＋38 個 context、11 個 regime 特徵；min_data_in_leaf 80、L2 30、path_smooth 10）＋量級規則 | context 特徵兩套分折 AP 都改善；正則化殘差 AP 最好 | 0.96579（G42，th 0.2737，2 種子；增量區間含 0） | 0.94303 | 被取代 | `research_20261117_episodes.md`；`research_20261117_public.md` 續篇 |
| 11-18 | `sub_r900_mag.csv` → `sub_r900c_mag.csv` | 段落模型固定 900 輪；test 的 TE 改為與 OOF 一致的建築池 | 提前停止讓 test 重訓只有 149／226 輪；程序一致性 | 0.96708（G42）；分折 137 為 0.95974 | 0.94655（11-20 紀錄） | 被取代 | `research_20261118_critique.md`；`research_20261118_model.md` 摘要；`research_20261120_critique6.md` §1 |
| 11-22 | `sub_r900c_bc_mag.csv` | ＋規則 B（同站同小時事件）＋規則 C（卡值段第一列的站別慣例） | 段落模型一段只給一個機率，表達不了段內邊界 | +0.00100／+0.00106（G42+137，10 折全正）；0.96808（G42 最佳閾值）／0.96806（@0.2387） | 0.94744 | **最終備選 B** | `research_20261122_rule_a2.md` 摘要；`research_20261122_params.md` §2、§9 |
| 11-26 | `probe_rep_th34.csv` = `sub_rep_th34_bc_mag.csv` | 5 套分折 × 5 折 × 2 種子共 50 個段落模型平均；閾值 0.2387 → 0.34（移除 2,556 列） | 閾值 0.2387 由一條序列（1022/m1）決定；排除後 OOF 最佳點在 0.34 | 0.9486 ± 0.0060（G5 @0.34，本筆記計算）；排除 1022/m1 的 5 套平均預測 0.9695（@0.34） | **0.94973** | **最終 A**（SHA-256 `0638ea81…`） | `research_20261122_params.md` §3、§9；`submissions/probe_rep_th34.json`；`docs/MIGRATION.md` |
| 12-09 | `submissions/probe_cls34/`（3 檔） | long_neg 類別探測重建 | MIGRATION 5.4 的方向 1 | — | 未提交 | 建議不送 | `research_20261209_conventions.md` §1 |

Public 進程（主線）：0.85875 → 0.86280 → 0.86378 → 0.90600 → 0.92863 → 0.94016 → 0.94303 → 0.94655 → 0.94744 → 0.94973（`fig/fig1_score_progress.png`）。

### 1.0 更早的第一版專案（`C:\Users\user\meter-anomaly`，11-09～11-13）

目前 repo 的文件都沒有提到這一段（README、MEM 把 0.85875 稱為 first submission）。第一版用另一套程式：逐列特徵分層 L0–L10（`V1:src/features.py` L1–31）、5 折依建築分組並依建築異常率分層（`V1:folds.csv`，`V1:docs/eda_summary.md` L79；分折 seed 未找到紀錄），採用規則是「單一門檻的留出 F1」（其他 4 折選門檻、套到留出折）進步 ≥ 0.005 且 ≥ 4/5 折（`V1:AGENTS.md` 規則 5）。

| Kaggle 時間（UTC） | 檔案 | 內容 | CV（第一版 5 折） | Public | 來源 |
|---|---|---|---|---:|---|
| 11-09 15:35 | `sub_v1.csv` | L0–L3＋L7，LightGBM 800 輪 | in-sample 0.8519；留出單一門檻 0.8253 | ERROR（沒有分數） | `V1:docs/daily/2026-11-12_public_verification.json`；`V1:experiments.csv` |
| 11-10 01:33 | `sub_ens3_single.csv` | LightGBM／XGBoost／CatBoost 平均，單一門檻 0.45 | 留出單一門檻 0.9120 | 0.88130 | 同上；`V1:` git `ae722fa` |
| 11-10 01:36 | `sub_ens3_mthr.csv` | 同上，依表種門檻 {0.29, 0.46, 0.53, 0.45} | 留出依表種門檻 0.9099 | **0.88287** | 同上；`V1:` git `8e2fa3a` |
| 11-10 12:26 | `sub_ens3_nl8c_single.csv` | 拿掉 L8c，三模型各 3 種子平均，門檻 0.46 | 留出單一門檻 0.9136 | 0.88167 | 同上；`V1:` git `65baf18` |
| 11-10 12:29 | `sub_nl8c_lgb3_single.csv` | 拿掉 L8c，LightGBM 3 種子平均，門檻 0.46 | 留出單一門檻 0.9181 | 0.87741 | 同上 |
| 11-13 | （決策，無提交） | 主候選 `nl8c_lgb3_single`、備選 `ens3_single`；Kaggle 最終勾選狀態「沒有現存確認證據」 | — | — | `V1:docs/daily/2026-11-13_candidate_decision.md` |

時區：json 的時間欄沒有時區；`ens3_mthr` 的 git 提交時間是 2026-11-10 09:36 +0800，對應 json 的 01:36，所以 json 是 UTC。從第一版轉到目前 repo（11-15／16 起）的原因：未找到紀錄。

### 1.1 沒有提交、但影響決策的離線輪次

| 紀錄日期 | 主題 | 結論 | 來源 |
|---|---|---|---|
| 11-16 | 序列神經網路（CNN＋BiGRU） | 3 種子 OOF 0.9007；與 GBM 線性混合沒有增益 | `research_20261116.md` 第五輪 |
| 11-16 | 資料稽核、同儕停機季特徵 | 沒有洩漏；26 個特徵全加 0.9108（對照 0.9204） | 同上 第六輪 |
| 11-17 | 規則邊界、穩健評估、演算法多樣性 | 規則 A 的 48／3000／7500 已是網格最佳；新增 `src/robust_f1.py` | 同上 第八輪 |
| 11-17 | context 特徵 | 4 種子 0.96538（G42）；分折 137 跨折閾值未完全重現 | `research_20261117_context.md` |
| 11-17 | 穩健訓練與集成選擇 | 四種技法都沒有穩定增益（見第 3 節） | `research_20261117_robust.md` |
| 11-17 | 異質學習器 | ExtraTrees 等混合沒有增益 | `research_20261117_diverse.md` |
| 11-18 | 批判性檢視（五篇） | 落差統計、假說檢驗、模型三個隱含假設 | `research_20261118_*.md` |
| 11-20 | 目標編碼缺陷 | 診斷成立，修正都沒通過；新增採用規則 | `research_20261120_critique6.md` |
| 11-22 | 參數選擇的批判 | 5 套分折；18 組參數都沒過；OOF 0.968 是最幸運的一套 | `research_20261122_params.md` |
| 12-09 | 跨建築一致的列級慣例 | 5 套分折全部退步，不採用 | `research_20261209_conventions.md` |

---

## 2. 最終流程（`run_final.ps1`）

| 步驟 | 內容 | 來源 |
|---|---|---|
| 1 | CSV → parquet（`src/convert.py`） | `docs/MIGRATION.md` §5.1、`run_final.ps1` |
| 2 | 無標籤逐列特徵（`src/features.py`） | 同上 |
| 3 | 逐列 LightGBM `row42`：佔 10% 權重，並負責單點列 | `docs/MIGRATION.md` §5.1 |
| 4 | 段落模型：50 個 LightGBM（5 套分折 × 5 折 × 種子 17／1），固定 900 輪；test 用 50 個模型平均 | 同上；`src/param_audit.py` |
| 5 | 後處理：低值段平滑 0.15；規則 A／B／C；量級規則 10 倍 | 同上 |
| 6 | 閾值 0.34 → `submissions/sub_rep_th34_bc_mag.csv` | 同上；`src/export_rep.py` |

段落模型參數：objective cross_entropy、learning_rate 0.04、num_leaves 31、min_data_in_leaf 80、feature_fraction 0.65、bagging_fraction 0.8（freq 1）、lambda_l2 30、path_smooth 10、max_cat_to_onehot 32、900 輪；樣本權重 = 段長^0.5；標籤 = 段內異常比例（軟標籤）（`src/explore_robust.py` `params_for`、`Data`）。

重現：2026-11-26 在原筆電演練，`run_final.ps1` 輸出 SHA-256 與原檔相同、0 列差異（`docs/MIGRATION.md` §3）；2026-12-09 桌機完整重現逐位元相同（`git log` 3c0449c 的訊息、MEM 索引）。

---

## 3. 沒採用的方向與原因

| 方向 | 結果（驗證方式） | 不採用的原因 | 來源 |
|---|---|---|---|
| 第二層堆疊 `stack.py` | 未提升 | 可能間接用到外層驗證標籤 | README L164；`research_20261116.md` 架構第 8 點 |
| 依類別（表種、是否為 0、段長）分別選閾值 | 巢狀 CV 0.911–0.915，對照 0.923（G42） | 退步 | README L242 |
| 較強正則化段落模型 R4 加入集成 | 單模型 0.9158 → 0.9192，集成 0.9227–0.9230（G42） | 集成無提升 | README L243–244 |
| XGBoost 段落模型（早期） | 0.90014（G42） | 較弱 | `research_20261116.md` OOF 表 |
| 種子 bagging（4 種子） | 0.92574；原 0.92889 是種子 17 的有利波動 | 無增益 | `research_20261116.md` 第四輪 |
| 自我訓練（偽標籤） | 0.92885／0.92891／0.92468，對照 0.92881 | 無增益 | 同上 |
| 雙胞胎序列標籤轉移、跨表零值段平滑 | test 雙胞胎已一致 F1 0.996；跨表標籤只有 61% 一致 | 無增益／假設不成立 | 同上 |
| 序列神經網路混合 | 單獨 0.9007；混 20% 0.9257、50% 0.9241 | 無 OOF 增益 | 同上 第五輪 |
| 同儕停機季特徵（26 個） | 0.9108，對照 0.9204；精簡 5 個 0.92919 對 0.92889 | 退步或在雜訊內 | 同上 第六輪 |
| 只學殘差（規則 A 段落移出訓練） | 0.9433，對照 0.95655 | 退步 | 同上 第七輪 |
| 缺口補成陽性（閉運算） | G=1 時 0.9601 → 0.9593 | 補上的列只有 6.6% 是異常 | 同上 第九輪 |
| regime 特徵單獨用於短段 | AP 0.642 → 0.650，F1 0.632 → 0.622 | 雜訊等級 | 同上 |
| 段落對段落標籤編碼（Jaccard） | 完整集成 0.9647 對 0.9652 | 無增益 | 同上 |
| 近零值延伸規則 A | 新增列精確率 0.22–0.70 | 誤報多 | `research_20261117_public.md` |
| 死表規則（`probe_dead98`／`dead95`） | OOF 0.96578 → 0.96848，但規則就是從那一條序列看出來的（樣本內） | 未找到提交紀錄；第八輪判定 287/m3 維持正常 | `research_20261117_public.md` 續篇；`research_20261122_params.md` §6 |
| 建築層級 bagging | −0.0010 [−0.0056, +0.0022]（G42） | 每個模型少看 20% 建築 | `research_20261117_robust.md` §2 |
| 多種子平均 | +0.0006 [−0.0004, +0.0016] | 區間含 0，跨折閾值反而降 | 同上 |
| Confident learning 標籤清理 | 移除 −0.0170；降權 −0.0042 | 被清掉的是少數但真實的慣例 | 同上 |
| Caruana 貪婪集成選擇（113 模型） | 巢狀 0.948，對照 0.956 | 過擬合少數長段 | 同上 §3；README L86 |
| 學習式校準、短段第二階段堆疊 | 跨折閾值 0.9653 → 0.9535；0.9581 | 退步 | MEM 第 12b 輪；README L86 |
| LightGBM extra_trees／ExtraTrees 混合 | 單獨 0.9557／0.9233；混 25% 區間含 0 或為負 | 無增益 | `research_20261117_diverse.md` §2 |
| 天氣時間軸對齊 | 錯位 4–9 小時已確認，修正後沒有增益 | 無增益 | `research_20261118_critique.md` 摘要 |
| regime 特徵補到單點列 | −0.003 | 退步 | 同上 |
| 建築平衡權重、TE 平滑 m=3 | −0.0029、−0.0011 | 退步 | `research_20261118_model.md` 摘要 |
| 逐列模型改固定輪數 | 單點 AP 0.711 → 0.734，F1 不變 | 最佳閾值落在針尖（0.2449 vs 0.2450 差 0.0013） | 同上；MEM 第 5 輪 |
| 殘差 TE（新增／取代／篩選） | 兩套分折 −0.002～−0.009 | 退步 | `research_20261120_critique6.md` 摘要 |
| 序列內最大值合併 | 分折 42 +0.0067 | 只靠 2 條序列（n_eff 3.5），去掉後兩套都退步 | 同上 |
| 規則 A2（跨年豁免收緊） | 重訓 −0.0027（分折 42）；test 改動 0 列 | 退步 | `research_20261122_rule_a2.md` 摘要 |
| 段型態 TE | −0.0058／−0.0033 | 退步 | 同上 |
| 中斷區塊合併 | 13 對中標籤一致只有 46% | 假設不成立 | 同上 |
| LightGBM 參數 18 組（一次改一個） | 無一達判準（兩套分折 AP、band F1 不降且 ΔF1 ≥ 0.002） | 見 `fig/fig5_param_sweep.png` | `research_20261122_params.md` §4 |
| 5 套平均集成作為主檔（@0.2387） | 殘差 AP 0.9111 對 0.9083，但與現行檔差的 2,291 列中 2,100 列是同一條序列 | n_eff 1.2，與站 2 的證據相反；只用於門檻探測 | 同上 §6 |
| 站 2／13 長度 12–47 零值段判正常 | 5 套分折全正（+0.0003～+0.0007） | n_eff 4.6–7.1，未達 10 | 同上 §6 |
| 跨建築一致的列級慣例（`convention_scan.py`） | ≥80%：−0.0152；≥90%：−0.0065（G5，0／5 分折進步） | 退步 | `research_20261209_conventions.md` §2.3 |
| long_neg 類別探測 | 未提交 | 整類改判要陽性率 > 0.475 才有用（OOF 0.039）；只剩 2 天 | 同上 §1 |

採用規則（第 6、8 輪起登記）：5 套分折平均與標準差；同時報「排除 1022/m1」；錯誤變化的序列層級 n_eff ≥ 10，且去掉增益最大的 2 條序列後不退步；同一閾值比較（`docs/MIGRATION.md` §5.2）。

---

## 4. 數字或說法不一致之處（並列）

| # | 項目 | 說法 A | 說法 B | 備註 |
|---|---|---|---|---|
| 1 | OOF 與 Public 落差的參考標準差 | 0.017（README L217–218，規則 A 之前的模型；`research_20261117_public.md` §3 沿用） | 0.006–0.008（`research_20261118_critique.md` 摘要 1）；之後改為 0.0106（`research_20261118_inference.md`，Public 是另外約 174 棟） | 後者是最新更正 |
| 2 | Public 落差的 z 值 | −3～−4（`research_20261118_critique.md`） | −2.1～−2.3（`research_20261118_inference.md`）；改用 5 套分折後 −1.0～−1.4（`research_20261122_params.md` §2） | 參考分布與 OOF 基準都改過 |
| 3 | 落差的原因 | 「概念偏移」（`research_20261118_deepdive.md`） | 已收回，只是排除法（`research_20261118_hypotheses.md`；README L56） | — |
| 4 | 現行模型的 OOF | 0.968（分折 42） | 5 套平均：最佳閾值 0.9623 ± 0.0034、@0.2387 0.9580 ± 0.0081（`research_20261122_params.md` §2）；@0.34 0.9486 ± 0.0060（本筆記） | 0.968 是 5 套中最幸運的 |
| 5 | 固定 900 輪的種子雜訊 | 0.0004（`research_20261118_deepdive.md`；README L66） | 約 0.002（`research_20261122_params.md` §4 更正） | 前者只有 2 個種子 |
| 6 | Public 0.94655 的意義 | 送出時的理由是固定 900 輪的 OOF +0.0013（README L74） | 幾乎全由 1021/m3 一段 1,057 列零值段解釋（`research_20261120_critique6.md` §1） | — |
| 7 | 最終閾值 | OOF 最佳 0.2249（5 套平均，全部資料）；0.2387（分折 42） | 0.34（排除 1022/m1 的 OOF 最佳；Public 探測 +0.00229 支持） | 在 OOF 上 0.34 反而較低（第 0.3 節）；OOF 分不出 0.22–0.36（`research_20261122_params.md` §3） |
| 8 | `sub_base` 的紀錄日期 | MEM：「2026-11-17 Public: sub_base 0.86280…」 | README 把它放在 11-16 晚的 `sub_research` 之前；MEM 下一段又寫「2026-11-16 Public: sub_ens2…」 | 確切提交日期未找到紀錄 |
| 9 | `sub_regularized` 的閾值 | 0.28（`research_20261117_public.md` 離線檢查） | 0.2737（`research_20261117_robust.md` §1）；0.27371（`research_20261117_episodes.md`） | 應是同一值的四捨五入 |
| 10 | 量級規則改動列數 | 3,036 列命中 | 3,034 列（原本判正常的） | 兩者都對：命中 3,036，其中 3,034 列原為 0（`research_20261117_public.md` §1） |
| 11 | 逐列特徵欄數 | 227 欄（`research_20261118_critique.md` §1；`research_20261117_diverse.md` §1） | 段落模型的基本特徵 221 欄＋TE 14 欄（`cache/runs_min2_f5_s42.npz` 的 `Xb_tr`、`feat_names`） | 可能是逐列與段落矩陣口徑不同；未找到說明 |
| 12 | 第六輪報告兩處敘述 | 原文 | 2026-11-22 就地更正（`research_20261120_critique6.md` 開頭） | — |
| 13 | 原電腦完整重現時間 | 約 45 分鐘（README L154，`run_all.ps1`） | 40 分鐘（`docs/MIGRATION.md` 第 8 步，`run_final.ps1`） | 不同腳本 |
| 14 | 第一次提交 | 0.85875（MEM「2026-11-16: first submission scored Public LB 0.85875」；README L131–132） | 11-09～11-10 已有 5 次提交，4 次有分數，最佳 0.88287（`V1:docs/daily/2026-11-12_public_verification.json`，見 §1.0） | 前者是目前 repo 的第一次；report.md 已改寫為「第一版／改寫後第一次」 |
| 15 | 缺測多寡 | 補成完整小時格點後缺 109,833 小時，占 2.67%（`V1:results/eda_report.md` §4，train） | 只有 0.074% 的列前面空檔超過 1 小時（`docs/research_20261118_deepdive.md` §3.4，train） | 口徑不同（缺的小時數 vs 前面有空檔的列數），兩者可同時成立：缺測集中在少數長空檔 |

---

## 5. 未找到紀錄

- `AGENTS.md`：本專案根目錄與上層兩層都沒有。第一版專案有一份（`V1:AGENTS.md`），內容是第一版的實驗、佇列與 Kaggle 提交規則，本次整理沒有適用的條文。
- 老師的報告範例檔：專案內沒有；report.md 依任務說明的章節撰寫。
- Private LB 分數（截止 2026-12-11 23:59 台灣時間，尚未公布）。
- Kaggle 上實際勾選的 2 個最終提交（文件只有建議：A = `sub_rep_th34_bc_mag`、B = `sub_r900c_bc_mag`）。
- 每次提交的 Kaggle 時間、總提交次數。
- `sub_rules.csv`、`probe_dead98.csv`、`probe_dead95.csv`、`sub_gbmnn50.csv`、`probe_zero1.csv`、`probe_nz0.csv`、`probe_wcw0.csv`、`probe_zm1/3.csv`、`probe_complement_regmag.csv` 的 Public 分數（後者文件明寫「從未送出」）。
- `sub_row`、`sub_th025`、`sub_th065` 的 OOF。
- 原始讀數 `meter_reading` 的缺值列數：train 已找到，是 0（`V1:results/eda_report.md` §3「NaN: 0　負值: 0」）；test 未找到紀錄。
- 原筆電的完整硬體規格：只有「8 核筆電」（`docs/MIGRATION.md` 第 8 步）、「16 執行緒 CPU」（README L154）、「RTX 5050」（MEM，裝 torch 時）、「記憶體約 16 GB 時…」（`docs/MIGRATION.md` §5.6，語意是假設）。
- 特徵群的設計理由：見 §5.1。第一版紀錄補上了大部分；仍沒有單獨理由的是用途 `use_id` 與建築資訊三欄（只有分組層級的理由）。
- 從第一版轉到目前 repo 的原因，以及目前 `features.py` 是否刻意從第一版改寫。

### 5.1 特徵群設計理由：補齊方式與依據（2026-12-10 補，第二版）

目前 repo 的 `features.py` 檔頭（L1–19）只列分組，沒有理由；git 中 `src/features.py` 只有 `3b56f66`、`12607e3` 兩次提交，訊息也沒寫理由。理由改從第一版專案找（唯讀）：
- `V1:PLAN.md` §5「特徵路線圖」（L110–133）：每層一欄「物理／資料上的理由」。
- `V1:docs/eda_summary.md` §5（L81–98）：依 EDA 數字排的特徵優先順序與理由。
- `V1:experiments.csv`：每個實驗的 `reason` 欄與比較結果。
- `V1:docs/daily/2026-11-10.md`：實驗結果與特徵想法。

**對應關係的限制**：目前的 `features.py` 是 polars 改寫版，分組名稱與內容和第一版的 L3／L4／L5／L7 對應，但沒有文件說明它承襲第一版；第一版的消融數字是在第一版程式、第一版 5 折上量的，不是目前流程的效果。

| 目前特徵群 | 目前程式位置 | 第一版對應 | 第一版紀錄的理由 | 第一版的實驗證據 | 目前 repo 的事後證據 |
|---|---|---|---|---|---|
| 用途 `use_id` | `src/features.py` L378–385 | L7 中繼資料＋天氣 | 只有分組理由：「冰水在冬天、熱水在夏天是 0 屬於正常」（`V1:PLAN.md` L123）。用途本身沒有單獨理由。另：只出現在 test 的 3 類（占 test 列 2.32%）併入 Other，因為「GBDT 對沒看過的類別要分到哪一邊沒有依據」（`V1:src/features.py` L44–46；`V1:docs/eda_summary.md` L78） | 未單獨消融 | 建築／站屬性增益 0.6%（`docs/research_20261118_deepdive.md` §3.1，固定 900 輪、5 折，`src/feature_audit.py`；分折 seed 未寫） |
| 時間間隔 `gap_p`／`gap_n` | L93–94 | L8a 跨缺小時的連續段 | 原本的段長「遇到缺小時就把同值連續段切斷」；train 補格點後缺 109,833 小時（2.67%）（`V1:docs/daily/2026-11-10.md` L222；`V1:results/eda_report.md` §4） | 規則 F1 0.6919 → 0.6957（`V1:docs/eda_summary.md` L39）；`run_len_gap` 占 v2_all 60.5% gain；拿掉 L8a 留出單一門檻 F1 0.9035 → 0.8689、0/5 折（`V1:experiments.csv` `abl_noL8a`，單次） | 目前流程不補格點，段本來就跨缺測（規則 A「缺漏的小時不會中斷零值段」，`docs/research_20261116.md` L224）；`gap_*` 標出缺測位置。後續腳本註解也寫同一考量（`src/episode_features.py` L60、`src/context_features.py` L4）。`gap_*` 本身的用途是依此推回，沒有直接紀錄 |
| 日曆（hour、dow、month、doy、is_we） | L43–46 | L7 的時間欄 | 「預設只用 hour、weekday 這類會重複的規律」；doy、month「可能讓模型記住 train 的建築在某幾天出事」，要單獨消融；出發點是「第九、十週講義：特徵給得太仔細也是過擬合」（`V1:PLAN.md` L130–133） | `nd_lgb_s1/2/3`：拿掉 doy、month，理由「檢查模型是不是在背各 site 的季節日期」；3 種子平均留出單一門檻 F1 0.8944 vs 0.9125（−0.0181），0/5 折 → DROP，保留日期特徵（`V1:experiments.csv`） | 日曆與位置增益 0.1%，「沒有靠日期記憶的跡象」（deepdive §3.1、§3.4） |
| 日／週輪廓（`prof_*`、`dev_prof_*`、`m_*`） | L232–246 | L4 週期殘差；`m_zero` 對應 L8c 的「當月 0 值比例」 | 「對應 S-H-ESD 的季節性離群概念；也就是老師 Global AI Challenge 冠軍解法裡的 Time-of-Week 輪廓模型」（`V1:PLAN.md` L120）；「主要針對『其他』4.27%、<24h 短異常 8.4% 和段落邊界……不期待大幅進步」（`V1:docs/eda_summary.md` L90） | L4＋L5＋L6 一起加：單獨 +0.0026（4/5，「勉強 KEEP」，可信度低），疊在 L8 上 +0.0067（`V1:docs/daily/2026-11-10.md` 第一輪）。L8c（含當月 0 值比例）單 seed 消融「可能是負貢獻」，之後拿掉（`V1:experiments.csv` `nl8c_*`） | 未找到單獨增益（deepdive 歸入「逐列水準與滾動統計」8.9%）。目前的 `m_*` 是否刻意重新加入：未找到紀錄 |
| 同建築其他表（`b_o*`、`e_*`、`b_has_e`） | L248–262 | L5 跨電表 | 「整棟停電 vs 單一電表故障」（`V1:PLAN.md` L121）；「電力也同時為 0 或卡住，代表整棟資料中斷（異常）；只有蒸汽為 0、電力正常，比較可能是季節停機」（`V1:docs/eda_summary.md` L88）；「電、冰水正常而熱水為 0，更像季節性停用；全部電表同時為 0 才像是整棟斷線」（`V1:docs/daily/2026-11-10.md` L163） | 同上（L4–L6 合併評估） | 跨表種增益 0.4%（deepdive §3.1）；硬平滑不成立，標籤只有 61% 一致（`docs/research_20261116.md` L148） |
| 建築資訊（`year_built`、`floor_count`、`log_sqft`） | L378–385 | L7 | 只有分組理由（同用途）。日誌另有「（推測，未驗證）b1012 與 b1022 被判相反，可能和建築層級的特徵（面積、樓層、用途）……有關」（`V1:docs/daily/2026-11-10.md` L157），是事後推測，不是設計理由 | 未單獨消融 | 增益 0.6%（與站屬性合計）；單位面積強度檢查沒找到新區塊（`docs/research_20261118_hypotheses.md` L21） |
| 預期讀數（`exp_*`、`res_exp*`） | L317–355 `add_expected` | 無（目前 repo 新增） | docstring：只用 active 列擬合天氣＋小時＋星期 → log 讀數；「No calendar date is used, so the model cannot simply interpolate across an outage」。加入時機：改寫後第一次提交 Public 0.85875 對 OOF 0.916、錯誤在長零值／低值段之後（MEM L21–24） | — | 天氣與期望讀數增益 3.9%；對齊天氣後 R² 最多 +0.05、F1 無增益（`docs/research_20261118_critique.md` L151） |

兩版的差異（不是矛盾，但報告引用時要注意）：
- 第一版把 test 專有的 3 種用途併入 Other；目前 `building_table` 直接對全部類別編號（`src/features.py` L379–381），沒有併入。是否刻意：未找到紀錄。
- 第一版補成完整小時格點；目前不補格點。

注意：deepdive §3.1 的增益佔比是描述「模型怎麼用特徵」，文件本身也說 gain 不能單獨當作泛化能力證據（`docs/research_20261117_context.md` L70）。

---

## 6. 待確認清單

1. 你說的 `AGENTS.md` 是否指第一版專案那份（`C:\Users\user\meter-anomaly\AGENTS.md`）；本專案沒有。
2. Kaggle 最終勾選的 2 個提交是否已設定（截止 2026-12-11 23:59）。第一版在 11-13 定過主候選 `nl8c_lgb3_single`、備選 `ens3_single`；如果當時在 Kaggle 上勾過，要換成目前的 A／B。
3. 報告的硬體規格要寫原筆電（實驗與最終檔在那台產生）還是這台桌機（12-09 完整重現）。report.md 兩者都列，筆電部分有缺。
4. `probe_dead98`／`probe_dead95`、`sub_rules` 到底有沒有送過。
5. `sub_base` 等早期提交的確切日期。
6. 報告是否要寫「用 Public 探測決定閾值」：這是事實，但有對 Public 過擬合的疑慮；報告已註明事先登記的判讀規則與 OOF 的支持證據。
7. report.md 表 3 的理由多數改引第一版紀錄（§5.1）。要確認：目前 `features.py` 是否確實從第一版改寫而來；用途與建築資訊三欄要不要補單獨理由；第一版沒把 test 專有用途併入 Other 的差異是否刻意。
8. 老師的範例格式（頁數計算方式、字型、是否要封面／學號）。
9. 未提交的 `submissions/probe_cls34/`（3 個探測檔，約 3 × 38 MB）要不要納入 git（目前 `.gitignore` 沒有排除 `submissions/*.csv`）。
10. 報告要不要寫第一版這一段（§1.0）。report.md 已在摘要、5.1 表、5.3 各加一句；圖 1 的分數進程仍從 0.85875 開始，沒有重畫。

---

## 7. 大檔路徑（只記路徑）

| 路徑 | 內容 |
|---|---|
| `data/` | 5 個競賽原始檔（338 MB） |
| `cache/` | parquet、逐列特徵、段落矩陣（3.3 GB）；`cache/runs_min2_f5_s42.npz` 是段落特徵與分折 |
| `outputs/param8/parts/` | 最終檔用的 50 個段落模型預測（360 個 npz，含其他實驗） |
| `outputs/param8/repeat.json` | 各分折的閾值–F1 曲線（`fig2` 的來源） |
| `outputs/conv9/` | 最終流程 5 套分折的完整 OOF（`fig3` 的來源） |
| `submissions/sub_rep_th34_bc_mag.csv`、`submissions/reference/` | 最終檔與比對用參考檔 |
| `submissions/probe_cls34/` | 未提交的 long_neg 探測 |
| `C:\Users\user\meter-anomaly\`（第一版，本 repo 外） | `PLAN.md`、`AGENTS.md`、`experiments.csv`、`docs/eda_summary.md`、`docs/daily/`、`results/eda_report.md`、`results/sub_*.csv` |
| `C:\Users\user\.claude\projects\C--Users-user-meter-anomaly\*.jsonl` | 第一版的 Claude Code 對話紀錄（7 份，11-09～11-15） |
