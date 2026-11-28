# 2026-11-17：中斷卡值、近似平坦區段與穩健門檻

接續上一輪 `context + regime` 候選（完整 OOF F1 0.96538）。本輪只使用 Competition Data 已建立的快取。沒有下載外部資料、模型權重或匿名建築對照資料，也沒有提交 Kaggle。

## 完成結果

**最值得保留的是較強正則化的 context 模型。** 它沒有新增特徵，但在主分折完整列的 OOF F1 為 **0.96579**、跨折門檻 F1 為 **0.96530**、Rule A 以外 AP 為 **0.92130**。相對上一輪四種子候選，F1 只提高 **0.00041**，配對建築 bootstrap 95% 增量區間為 **[-0.00136, +0.00251]**，仍包含零。刪除任一建築後的增量範圍為 **[-0.00027, +0.00065]**，也未能排除個別建築的影響。這是研究候選，沒有足夠證據宣布取代舊候選。

完整列評估（主分折 42，共 4,006,232 列）：

| 配置 | 完整 OOF F1 | 跨折門檻 F1 | 規則以外 AP |
|---|---:|---:|---:|
| 上一輪 context，4 seeds | 0.96538 | 0.96023 | 0.91103 |
| 同種子 context 對照，2 seeds | 0.96409 | 0.95923 | 0.91030 |
| episode，2 seeds | 0.96486 | 0.95962 | 0.91473 |
| nearflat，2 seeds | 0.96510 | 0.96254 | 0.91446 |
| all，2 seeds | 0.96500 | 0.95845 | 0.90976 |
| **regularized，2 seeds** | **0.96579** | **0.96530** | **0.92130** |
| length075，2 seeds | 0.96131 | 0.95668 | 0.90618 |
| residual_stop，2 seeds | 0.96386 | 0.95891 | 0.91016 |
| all／舊 context 固定 50:50 | 0.96468 | 0.95812 | 0.91133 |

與**同種子兩模型**的 context 對照相比，正則化使完整 F1 增加約 **0.00170**、殘差 AP 增加約 **0.01101**；與既有四模型候選相比的增幅較小，兩個比較基準都保留，避免把模型數量差異混在特徵效果中。

兩套分折、同種子 17 與 1，**只評估重複區段**：

| 分折 | 配置 | 加權區段 F1 | 跨折門檻 F1 | 規則以外區段 AP |
|---|---|---:|---:|---:|
| 42 | context 對照 | 0.96535 | 0.96470 | 0.92296 |
| 42 | all | 0.96609 | 0.95294 | 0.92431 |
| 42 | regularized | 0.96533 | 0.95615 | 0.93307 |
| 42 | residual_stop | 0.96508 | 0.96460 | 0.92218 |
| 137 | context 對照 | 0.96023 | 0.94739 | 0.93193 |
| 137 | all | 0.96127 | 0.94986 | 0.93288 |
| 137 | regularized | 0.96167 | 0.95011 | 0.93299 |
| 137 | residual_stop | 0.96323 | 0.95516 | 0.93227 |

**具體判斷：**

- 新區段特徵在部分分折提高 AP 或重複區段 F1，但完整列與跨折門檻沒有一致改善；本輪不採用「加完全部特徵」作為主方向。
- 正則化的殘差排序在兩套分折都改善，適合保留作為多樣化模型。完整列最佳門檻約 **0.27371**；主分折五個跨折門檻約 **0.27047～0.27915**，但純區段評估仍有波動，不把完整列數字解讀為問題已完全解決。
- residual_stop 改善第二套分折，卻沒有改善主分折完整列，因此暫時保留為後續實驗的訓練選項。
- length075 與固定 50:50 新特徵混合均退步，不繼續沿用。這些失敗配置與預測仍保留，避免下輪重做。

![本輪離線比較圖](episode_research_20261117.png)

正則化候選另存於 [outputs/episode_candidate/sub_regularized.csv](../outputs/episode_candidate/sub_regularized.csv)，舊 `sub_both.csv` 保留。完整 JSON、參數、OOF／test 機率與模型均保存在 `outputs/episode_comparison`、`outputs/episode_candidate` 與 `outputs/episodes{42,137}`。

候選含 **3,999,646 列**、**253,987 列預測異常**，與上一輪候選有 **1,316 列**判斷不同。已核對 row_id 對齊與唯一性、二元標籤、預測有限值、OOF 重現與候選雜湊；18 組模型的 OOF／test 維度與值域均通過檢查。

SHA-256：`dba51070f284a7407587b11a8f76d2a0fc2e2bef56c4e62f0a4f14504b321a4b`

下一輪應優先評估正則化的**多模型種子重現性**與真正獨立的驗證，不再只為少數長區段的門檻翻轉擴大特徵集。如果要聲稱整個流程有無偏分數，還需把既有 Rule A 的發現與模型選擇放進 nested CV。

## 問題與特徵

舊候選仍會漏掉同一值反覆卡住、但被短暫跳動切斷的區段。例如匿名 building 250／meter 3 的 38.0992 讀值有兩個相隔一筆的長段，分別長 255 與 136 筆，原候選機率都很低。這是探索特徵的線索；程式中沒有針對任何建築 ID 加規則。

新模組 `src/episode_features.py` 提供 **36 個無標籤特徵**：

- **21 個中斷卡值特徵：** 同一讀值的區段，若中間最多隔 1／6／24 筆不同讀值，就形成同值事件鏈。描述合併跨度、同值觀測總數、純度、分段數、目標段占比、在事件中的位置與時間覆蓋率。不同值不會因為靠近就合併。跳動本身不會被強制貼相同標籤。
- **15 個近似平坦區段特徵：** 相鄰 `log1p(reading)` 差不超過 0.001／0.01／0.05 的連續觀測，描述長度、目標段與區塊的長度比、位置、時間跨度與區塊值域。缺測時間會切斷區塊；另外使用值域區分慢速爬升與真正卡值。這不是「以分箱邊界判斷同值」；相鄰差分定義可容許緩慢累積漂移。

中斷容差以**觀測筆數**計算，所以會另外輸出實際時間覆蓋率。近似平坦區塊取目標段中點所在的連續區塊；若原始同值段跨缺測，`run_share` 實際是長度比，可能大於 1，不能當作 0～1 的機率。

## 受控訓練比較

全部沿用上一輪的 Rule A、context、regime、LightGBM、折內 target encoding。兩種子均固定為 17、1，5-fold 以建築分組。主分折為 seed 42；預先指定 `all`、`regularized`、`residual_stop` 也跑 seed 137。

| 配置 | 本輪改動 |
|---|---|
| episode | 加入 21 個中斷卡值特徵 |
| nearflat | 加入 15 個近似平坦特徵 |
| all | 同時加入 36 個特徵 |
| regularized | 固定上一輪特徵，min_data_in_leaf=80、lambda_l2=30、path_smooth=10 |
| length075 | 固定上一輪特徵，訓練樣本權重由 L^0.5 改為 L^0.75，總平均權重與對照相同 |
| residual_stop | 固定上一輪特徵與訓練資料，只在 Rule A 以外的驗證區段計算 early stopping loss |

共完成 18 組配置（主分折 12 組、第二套 6 組），每組 5 折與一個全量模型，合計 **108 次訓練**。比較同種子 context 對照，另保留上一輪四種子完整候選。固定測試一個 50:50 新 `all`／舊四種子混合，不用連續最佳化混合權重。

完整列評估仍固定 10% row42、85% 低值段平滑係數與 Rule A。第二套分折只評估重複讀值區段，不能直接與完整列分數比較。模型選擇和 Rule A 發現都使用過這份 train；第二套分折也曾參與研究，因此是穩健性檢查，並非 untouched holdout。跨折門檻不是整個流程的 nested CV，bootstrap 區間也是探索後的描述性統計。

## 門檻研究

`src/threshold_research.py` 比較固定 0.005 網格、500 次建築 bootstrap 平均 F1、10% 分位 F1 與每次抽樣最佳門檻的中位數。只用 OOF，不參考 Public 分數。

主分折完整列的網格門檻 0.255，F1 為 **0.96535**，跨折門檻 F1 **0.96484**；原本精確搜尋每個機率的跨折門檻 F1 是 **0.96023**。但兩者主要差異是 building 762／meter 2 的一段 **2,428 列**異常，其機率約 **0.25533**；門檻約 0.255 與 0.258 就會使它整段翻轉。

這個提升不能視為新模型能力。第二套分折、同兩種子的重複區段，網格／bootstrap 平均／10% 分位方法的跨折門檻 F1 都約 **0.94740**，沒有改善既有 **0.94739**；bootstrap 最佳門檻中位數反而下降至 **0.94645**。本輪不因為主分折數字漂亮，就升級粗網格門檻法為通用方案。

## 驗證與重跑

測試涵蓋：相同值才可跨短中斷合併、不同值不誤併、缺測切斷連續近似平坦區塊、緩慢漂移的值域、列順序與標籤變更不影響特徵、其他建築資料變更不影響本建築，以及群組機率直方圖在門檻 ties 下與直接加權 F1 完全一致。

新增 5 項有意義的邊界／不變性測試，連同既有測試共 **23 項通過**；重跑 PowerShell 腳本通過語法解析。

```powershell
powershell -ExecutionPolicy Bypass -File run_episode_research.ps1
& "$env:USERPROFILE\venvs\meter\Scripts\python.exe" -X utf8 src/plot_episode_report.py
& "$env:USERPROFILE\venvs\meter\Scripts\python.exe" -X utf8 src/compare_episodes.py --out outputs/episode_candidate --full context_two_seeds regularized --export regularized
```

依賴既有 `cache/runs_min2_f5_s{42,137}.npz`、`outputs/context{42,137}/features.npz`、context 模型與 row42 產物。程式用來源雜湊、資料快取時間／大小與完整參數簽章避免誤用舊實驗；實驗輸出隔離在 `outputs/episodes42`、`outputs/episodes137`，沒有覆蓋上一輪模型。

## 方法來源與適用範圍

- [Carmona et al.，Neural Contextual Anomaly Detection for Time Series](https://arxiv.org/abs/2107.07702)：參考以可疑片段與背景對照判斷情境異常的思路。本輪自行實作區段統計，沒有執行 NCAD、使用外部基準資料或預訓練模型。
- [Child Mind Institute Detect Sleep States 第一名公開解法的 tasks.py](https://github.com/sakami0000/child-mind-institute-detect-sleep-states-1st-place/blob/main/tasks.py)：閱讀固定序列分折、保存 OOF 與不同模型輸出、可重跑流程的實作。本輪借鑑實驗管理方式，沒有下載其資料、權重或複製其模型來訓練。
- [LightGBM 官方參數文件](https://lightgbm.readthedocs.io/en/latest/Parameters.html)：依文件測試 leaf 支持樣本數、L2 與 path_smooth 的節點估計平滑；效果由本競賽驗證決定。
- [Lipton et al. (2014)，Optimal Thresholding of Classifiers to Maximize F1 Measure](https://mlanthology.org/ecmlpkdd/2014/lipton2014ecmlpkdd-optimal/)：參考 F1 最佳門檻依賴分數分布的性質。模型輸出未經機率校準，因此沒有直接套用理論中的 calibrated probability 結論。
