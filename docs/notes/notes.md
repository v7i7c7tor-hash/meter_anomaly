# 電表異常偵測競賽：整理筆記

整理日期：2026-12-10。只根據專案內既有紀錄整理，沒有新實驗、沒有訓練、沒有連 Kaggle。
新計算只有兩項：用原始資料唯讀計算缺值與缺測（§0.2），以及用既有 OOF 檔重算混淆矩陣與閾值 0.34 的平均 F1（`docs/notes/make_figs.py`），結果與原紀錄逐位相同（見第 0.3 節）。

- 「來源」欄寫檔名與位置（行號或章節）。`README` = 專案根目錄 `README.md`；`MEM` = `docs/claude_memory/meter-anomaly-competition.md`（Claude Code 專案記憶的副本）。
- `0782d32:` 開頭的來源指本專案第一次 commit（2026-11-16 12:58 +0800）的檔案版本，用 `git show 0782d32:<路徑>` 讀取，是本專案最早的紀錄。該版 README 的「方法」一節原文仍保留在目前 README 的 L166–184（`0782d32:README.md` L41–59）。
- 整理規則：本專案沒有 `AGENTS.md`，對應的是 `docs/MIGRATION.md` §5（給接手者的交接摘要：§5.2 採用規則、§5.5 競賽規則、§5.6 開發約定）。本筆記與報告依 §5.5 檢查過：沒有把資料歸因到任何具名的外部資料集。
- `V1:` 開頭的來源只出現在附錄 §8，指第一版專案 `C:\Users\user\meter-anomaly`（獨立的另一套程式，不納入報告；2026-12-10 唯讀查閱）。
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
| 讀數缺值、負值 | train、test 都是 0 列 | `data/training_set.csv`、`data/test_set.csv` 的 `meter_reading`（本筆記 2026-12-10 用 polars 唯讀計算） |
| 缺測小時（每條序列第一筆到最後一筆之間） | train 109,833 小時（2.67%）；test 109,132 小時（2.66%） | 同上 |
| 前面空檔 > 1 小時的列 | train 2,967 列（0.0741%）；test 4,929 列（0.123%） | 同上；train 與 `docs/research_20261118_deepdive.md` §3.4 的 0.074% 一致 |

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

重現：2026-11-26 在原筆電演練，`run_final.ps1` 輸出 SHA-256 與原檔相同、0 列差異（`docs/MIGRATION.md` §3）；2026-12-09 桌機完整重現逐位元相同（`git log` 2d63be0 的訊息、MEM 索引）。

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
| 14 | 第一次提交 | 0.85875（MEM「2026-11-16: first submission scored Public LB 0.85875」；README L131–132） | 同一競賽在 11-09～11-10 已有第一版專案的提交，最佳 0.88287（附錄 §8） | 第一版是獨立專案；本筆記與報告的「第一次提交」指本專案的 0.85875 |
| 15 | `probe_rep_th34` 的提交日期 | 2026-11-26（MEM L251「2026-11-26: Public probe_rep_th34 = 0.94973」；`run_final.ps1` L5「Public 0.94973 (2026-11-26)」） | Kaggle 提交清單顯示「19d ago」，使用者 2026-12-11 貼上，約為 11-22（與 `sub_r900c_bc_mag` 同為 19d） | Kaggle 只顯示相對天數；未找到確切時間，不判定哪一個對 |

---

## 5. 未找到紀錄

- `AGENTS.md`：本專案沒有這個檔名。使用者說明任務提示是參考舊電腦的檔案結構寫的；本專案對應的規則檔是 `docs/MIGRATION.md` §5（見檔頭）。
- 老師的報告範例檔：專案內沒有；report.md 依任務說明的章節撰寫。
- Private LB 分數（截止 2026-12-11 23:59 台灣時間，尚未公布）。
- 每次提交的確切 Kaggle 時間、總提交次數。使用者 2026-12-11 貼上的 Kaggle 提交清單（相對天數）：`probe_rep_th34` 0.94973、`sub_r900c_bc_mag` 0.94744（19d ago）；`sub_r900c_mag` 0.94655（23d）；`probe_mag1_m3` 0.93288、`sub_reg_mag` 0.94303、`probe_rules2_mag` 0.94016、`sub_research_ruleA` 0.90600、`sub_rules2` 0.92863（24d）；`sub_research_extra` 0.85978、`sub_research` 0.86378、`probe_all1` 0.13074、`sub_row` 0.85965（25d）。分數全部與 §1 一致。清單只有這 12 筆，較早的提交（`submission.csv`、`sub_base` 等）不在其中，可能是分頁。
- `sub_rules.csv`、`probe_dead98.csv`、`probe_dead95.csv`、`sub_gbmnn50.csv`、`probe_zero1.csv`、`probe_nz0.csv`、`probe_wcw0.csv`、`probe_zm1/3.csv`、`probe_complement_regmag.csv` 的 Public 分數（後者文件明寫「從未送出」）。
- `sub_row`、`sub_th025`、`sub_th065` 的 OOF。
- （已補）原筆電規格由使用者提供筆電的「系統 > 關於」頁面（2026-12-10；Windows 規格 2026-12-11）：Windows 11 家用版 25H2、OS 組建 26200.9974、AMD Ryzen 7 260 3.80 GHz、RAM 16.0 GB（15.3 GB 可用）、NVIDIA GeForce RTX 5050 Laptop GPU 8 GB＋AMD Radeon 780M；與既有紀錄一致：「8 核筆電」（`docs/MIGRATION.md` 第 8 步）、「16 執行緒 CPU」（README L154）、「RTX 5050」（MEM）、「記憶體約 16 GB」（`docs/MIGRATION.md` §5.6）。
- 用途 `use_id` 與建築資訊（`year_built`、`floor_count`、`log_sqft`）的設計理由：最早紀錄（`0782d32`）只列入特徵組，沒有寫理由（§5.1）。

### 5.1 特徵群設計理由：補齊方式與依據（2026-12-10）

依使用者指示，5 組特徵（用途、日曆、日／週輪廓、同建築其他表、建築資訊）改以本專案**最早的紀錄**為依據、不加推斷：第一次 commit `0782d32`（2026-11-16 12:58 +0800）的 `README.md` 與 `src/features.py`、`src/train.py`。`src/features.py` 在 `0782d32` 之後只有 `cae703c` 一次改動（+42 行，`git diff 0782d32 HEAD --stat`），上述 5 組的程式碼與檔頭說明兩版相同；下表的程式行號用目前版本。

另外查過、沒有更早或更詳細理由的範圍：`docs/` 全部研究文件、MEM（最早一段寫於 11-15～11-16，L11–24）、`src/` 其他腳本的註解、這台桌機上的 Claude Code 對話紀錄（只有 12-09 之後）。

`features.py` 檔頭（L11–18，兩版相同）的分組：1. per-series（含「hour/week profiles」）；2. cross-meter「what the other meters of the same building do at t」；3. cross-site；4.「weather + building metadata + calendar」。

| 特徵群 | 程式位置 | 最早紀錄寫的內容 | 最早紀錄沒寫的部分 | 事後證據（不是設計理由） |
|---|---|---|---|---|
| 用途 `use_id` | `src/features.py` L378–385 `building_table` | 檔頭列在第 4 組「building metadata」；`0782d32:src/train.py` L28 `CATEGORICAL = ["site_id", "meter", "use_id"]`（當類別特徵） | 設計理由。report.md 的理由是推斷，2026-12-10 經使用者確認後刪除標記。推斷依據：訓練與測試建築不重疊（`0782d32:README.md` L3–4），模型無法使用建築編號；最早的資料觀察寫「不同建築標註並不一致」（L46）；`use_id` 是測試建築也有的屬性 | 「建築／站屬性」增益 0.6%（`docs/research_20261118_deepdive.md` §3.1，固定 900 輪、5 折，`src/feature_audit.py`；分折 seed 文件未寫）；§3.4「模型沒有靠記住哪棟建築」 |
| 時間間隔 `gap_p`／`gap_n` | `src/features.py` L93–94 | 最早紀錄沒有說明。間接依據在後續腳本：`src/episode_features.py` L60「A repeated-value run may span missing hours」；`src/context_features.py` L4「coverage features explicitly expose missing timestamps」；規則 A 的定義「缺漏的小時不會中斷零值段」（`docs/research_20261116.md` L224） | `features.py` 本身沒有註解 | 缺測很少：前面空檔 > 1 小時的列 train 0.074%（deepdive §3.4；本筆記由原始資料重算為 2,967 列 = 0.0741%）、test 0.123%（本筆記計算，§0.2）。MEM L76 只記「Gap features already exist」 |
| 日曆（hour、dow、month、doy、is_we） | `src/features.py` L42–46 | 檔頭列在第 4 組「calendar」。資料觀察（`0782d32:README.md` L44–46 = README L169–171）：冰水／蒸汽／熱水表的 0 值是否異常取決於季節與前後情境；（L49 = README L174）同站同時刻多棟一起被標異常，含夏令時間切換的 02:00–03:00。程式：hour、is_we 是輪廓的分組鍵（L234–235），month 是月層級統計的分組鍵（L236–239），hour、dow 是預期讀數模型的輸入（L317 `EXP_X`） | 沒有寫「把日曆欄位直接放進模型」的理由；report.md 只並列上述觀察與程式用途，不連成因果 | 「日曆與位置」增益 0.1%，「模型幾乎不用，沒有靠日期記憶的跡象」（deepdive §3.1、§3.4） |
| 日／週輪廓（`prof_h`、`prof_wh`、`dev_prof_*`、`m_*`） | `src/features.py` L232–246 | `0782d32:README.md` L56（= README L181）：「滾動統計、日/週輪廓偏差、尖峰、相對序列中位數與最高 7/30 天水準（水準驟降）」；檔頭第 1 組「hour/week profiles」。程式：輪廓 = 序列 × 小時（× 平日／週末）的 log 讀數中位數，偏差 = 讀數 − 輪廓；月層級平均、0 值比例、卡值比例 | 沒有單獨寫動機 | 未找到單獨的增益數字（deepdive §3.1 把它歸入「逐列水準與滾動統計」8.9%，無法拆開） |
| 同建築其他表（`b_o*`、`e_*`、`b_has_e`） | `src/features.py` L248–262 | `0782d32:README.md` L58（= README L183）：「跨表（同建築其他表此刻是否為 0 / 卡住）」；檔頭第 2 組。資料觀察（L44 = README L169）：電力表 0 值 100% 異常。程式另取同棟電力表此刻的 `is_zero`、`lr_norm`、`run_len`、`dev_med25`、`rz169` | 沒有寫「為何單獨取電力表」 | 反面結果：「同建築跨表零值段平滑」不成立，標籤只有 61% 一致（`docs/research_20261116.md` L148；MEM L40）。「跨表種」增益 0.4%（deepdive §3.1） |
| 建築資訊（`year_built`、`floor_count`、`log_sqft`） | `src/features.py` L378–385 | 檔頭列在第 4 組「building metadata」；面積取 log | 設計理由。report.md 的理由是推斷，2026-12-10 經使用者確認後刪除標記。推斷依據：同上；面積取 log 與讀數取 `log1p` 同尺度（程式事實），「讀數量級與建築規模有關」是推斷 | 增益 0.6%（與站屬性合計，deepdive §3.1）；單位面積強度檢查沒找到新區塊（`docs/research_20261118_hypotheses.md` L21，一次性資料分析，未存腳本） |
| 預期讀數（`exp_*`、`res_exp*`） | `src/features.py` L317–355 `add_expected` | docstring：每條序列只用「active」列（非低值、`run_len` < 6）擬合天氣＋小時＋星期 → log 讀數；「No calendar date is used, so the model cannot simply interpolate across an outage」。加入時機：第一次提交 Public 0.85875 對 OOF 0.916，錯誤集中在長零值／低值段，之後加入 R3（MEM L21–24） | 無（「停機時殘差變大」是 docstring 的直接含意） | 「天氣與期望讀數」增益 3.9%（deepdive §3.1）；改用對齊後的天氣，R² 最多提升約 0.05，F1 沒有增益（`docs/research_20261118_critique.md` L151） |

注意：deepdive §3.1 的增益佔比是描述「模型怎麼用特徵」，文件本身也說 gain 不能單獨當作泛化能力證據（`docs/research_20261117_context.md` L70）。第一版專案（附錄 §8）的特徵理由屬於另一套獨立程式，不用來解釋本專案的特徵。
---

## 6. 整理過程的決定（2026-12-10～12-11，已定案）

1. 規則檔：本專案以 `docs/MIGRATION.md` §5 代替 `AGENTS.md`。repo 沒有 remote，整理過程中沒有推送任何東西，與 §5.6「一律不上傳任何東西」一致。
2. Kaggle 最終選擇：使用者 2026-12-11 選了 Public 最高的兩個，`probe_rep_th34.csv`（0.94973，與 `sub_rep_th34_bc_mag.csv` SHA-256 相同，`0638ea81…`）與 `sub_r900c_bc_mag.csv`（0.94744），與建議的 A／B 相同。
3. 硬體規格：report.md 兩台都列（筆電做實驗與最終檔，桌機 12-09 完整重現），筆電規格與 Windows 版號由使用者提供。
4. `probe_dead98`／`probe_dead95`、`sub_rules`：使用者貼的 Kaggle 清單（§5）在 23d～25d 之間是連續的，其中沒有這三個檔；它們的紀錄日期（11-17）落在這段期間，因此視為沒有送出，§1 的 Public 欄維持「未找到紀錄」。
5. 早期提交的確切日期：Kaggle 只顯示相對天數，本筆記一律用紀錄日期（檔頭說明），不另外推算。
6. 報告保留「用 Public 探測決定閾值」的敘述，並寫明事先登記的判讀規則與 OOF 的支持證據，以及這個決定的限制（report.md 第 6 節）。
7. report.md 表 3 的用途、建築資訊兩列：理由是推斷，2026-12-10 經使用者確認；其餘 3 列是最早紀錄的原文（§5.1）。
8. 報告第 6 節的心得依使用者提供的要點（AI 工具協助、逐漸了解機器學習應用）延伸，延伸內容取自報告第 4–6 節已有的紀錄；參考文獻原列 3 篇（Ke et al. 2017、Lipton et al. 2014、Cawley & Talbot 2010），2026-12-11 依使用者指示（太基礎）全部移除。
9. 報告格式：依任務說明的 6 個章節撰寫；評分說明為「有記錄且有交就會拿到完整的基本分」，不另做格式編修。名次尚未公布，報告只寫最終 Public F1。
10. `submissions/probe_cls34/` 的 3 個探測檔（各 38,885,365 bytes）依使用者指示 commit 進 git，沒有送到 Kaggle。三個檔是一組：`probe_complement_th34`（基準的補集）、`probe_cls_long_neg_plus`（基準＋long_neg 全判 1）、`probe_cls_long_neg_only`（只有 long_neg 判 1），要 3 個分數一起才能用 `src/probe_classes.py solve` 解出 long_neg 在 Public 的陽性率（`docs/research_20261209_conventions.md` §1）。同一份文件建議不送。
11. 2026-12-11 依使用者要求重新檢查 report.md 與 experiment_log.md，並改寫成較口語的第一人稱，數字沒有更動。改正兩處：(a) report §5.3 原本把「OOF 0.916、Public 0.859」和「落差 0.065」放在同一句，但前者其實差 0.057；0.065 是 `sub_research` 的落差（0.92889 − 0.86378），0.023 是 `sub_reg_mag` 的落差（0.96579 − 0.94303），依據 `docs/report/Solution說明.md` L187。(b) experiment_log 的「電表 0 值」統一為「電力表 0 值」；「第八輪」改為日期 11-22，「第 6、8 輪」改為 11-20、11-22（MEM L213、L237）。report §5.1「A、B 只差閾值」有依據：`research_20261122_params.md` L115（A = 現行檔減 2,556 列、新增 0 列）與 L129。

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

---

## 8. 附錄：第一版專案（獨立，不納入報告）

使用者說明：本專案是在另一台筆電上獨立發展的，與第一版無承襲關係。這裡只記錄，因為兩者在同一個 Kaggle 競賽，與最終勾選有關（§6 第 2 項）。

本專案的文件都沒有提到這一段。第一版用另一套程式：逐列特徵分層 L0–L10（`V1:src/features.py` L1–31）、5 折依建築分組並依建築異常率分層（`V1:folds.csv`，`V1:docs/eda_summary.md` L79；分折 seed 未找到紀錄），採用規則是「單一門檻的留出 F1」（其他 4 折選門檻、套到留出折）進步 ≥ 0.005 且 ≥ 4/5 折（`V1:AGENTS.md` 規則 5）。

| Kaggle 時間（UTC） | 檔案 | 內容 | CV（第一版 5 折） | Public | 來源 |
|---|---|---|---|---:|---|
| 11-09 15:35 | `sub_v1.csv` | L0–L3＋L7，LightGBM 800 輪 | in-sample 0.8519；留出單一門檻 0.8253 | ERROR（沒有分數） | `V1:docs/daily/2026-11-12_public_verification.json`；`V1:experiments.csv` |
| 11-10 01:33 | `sub_ens3_single.csv` | LightGBM／XGBoost／CatBoost 平均，單一門檻 0.45 | 留出單一門檻 0.9120 | 0.88130 | 同上；`V1:` git `ae722fa` |
| 11-10 01:36 | `sub_ens3_mthr.csv` | 同上，依表種門檻 {0.29, 0.46, 0.53, 0.45} | 留出依表種門檻 0.9099 | **0.88287** | 同上；`V1:` git `8e2fa3a` |
| 11-10 12:26 | `sub_ens3_nl8c_single.csv` | 拿掉 L8c，三模型各 3 種子平均，門檻 0.46 | 留出單一門檻 0.9136 | 0.88167 | 同上；`V1:` git `65baf18` |
| 11-10 12:29 | `sub_nl8c_lgb3_single.csv` | 拿掉 L8c，LightGBM 3 種子平均，門檻 0.46 | 留出單一門檻 0.9181 | 0.87741 | 同上 |
| 11-13 | （決策，無提交） | 主候選 `nl8c_lgb3_single`、備選 `ens3_single`；Kaggle 最終勾選狀態「沒有現存確認證據」 | — | — | `V1:docs/daily/2026-11-13_candidate_decision.md` |

時區：json 的時間欄沒有時區；`ens3_mthr` 的 git 提交時間是 2026-11-10 09:36 +0800，對應 json 的 01:36，所以 json 是 UTC。
