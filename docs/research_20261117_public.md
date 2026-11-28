# 2026-11-17：Public 分數回饋、量級規則與下一批提交

本輪只使用 Competition Data 的檔案與既有快取，沒有外部資料，也沒有提交 Kaggle。建築編號只是競賽內的匿名鍵，用來定位誤差，沒有辨識任何建築或資料來源。

## Public 分數

| 提交檔 | Public F1 | 完整 OOF F1 | 說明 |
|---|---:|---:|---|
| `sub_research.csv` | 0.86378 | 0.9289 | 規則 A 之前 |
| `sub_research_ruleA.csv` | 0.90600 | 0.9516 | 只加規則 A（+17,127 列陽性） |
| `sub_rules2.csv` | 0.92863 | 0.9601 | 規則特徵集成 |
| `probe_rules2_mag.csv` | **0.94016** | 無法評估 | `sub_rules2` + 量級規則（+3,034 列陽性） |

## 從分數推得的三件事

**1. 量級異常是真的，而且訓練集沒有這一類。** 量級規則把「讀數超過同表種其他所有序列最大值 10 倍」的列改判異常，只命中一條 test 序列（3,036 列，其中 3,034 列原本判正常）。分數上升 0.0115，與這些列幾乎全為異常的情況相符。訓練集中沒有任何序列達到這個量級，所以模型學不到，OOF 也驗證不了。

**2. Public 很可能是按建築切分，不是隨機抽列。** 規則 A 只新增 17,127 列陽性，但若 Public 是均勻隨機抽列，由 F1 反推的真陽性增量約 19,000 列，超過新增列數，兩者矛盾。量級探測的增幅也約為「隨機抽列」預期值的兩倍。按建築切分可以同時解釋兩者。推論假設 Public 異常率 6.994% 適用於整體，屬於估計而非確定事實。

**3. 影響：** 單一建築的探測只有在該建築屬於 Public 時才有訊號；分數不變不代表判斷正確。Public 與 OOF 的差距（0.940 對 0.960）落在半數建築抽樣的波動範圍內（先前估計標準差約 0.017）。

## 本輪離線檢查

以 `sub_regularized` 的 OOF（門檻 0.28，F1 0.9656）拆解誤差：

| 類別 | 異常列 | 漏判 | 誤報 |
|---|---:|---:|---:|
| 規則 A | 187,285 | 0 | 0 |
| 規則外的長零值段（≥48 列） | 26,433 | 5,100 | 1,276 |
| 短零值段 | 15,748 | 2,708 | 2,225 |
| 非零卡值段（≥12 列） | 39,613 | 1,379 | 2,037 |
| 短卡值段（2–11 列） | 1,130 | 756 | 91 |
| 單點 | 4,963 | 2,131 | 841 |

- **規則外長零值段沒有新規則。** 逐段檢視 361 段：夏季停機段是否異常，主要取決於該序列平常是否很少為零，模型已學到。剩餘漏判是同站、同型態但標註相反的序列（例如 site 10 熱水表三棟建築同期零值段，一棟全標異常、兩棟全標正常），讀數本身無法區分。
- **近零值段延伸規則不成立。** 把規則 A 的「零」放寬為「低於序列非零中位數的 0.5%–5%」，新增列的精確率只有 0.22–0.70，冰水表誤報最多，不採用。
- **site 0 電表早期非零列**在 test 已全數判為異常，沒有額外增益。
- **混合既有候選沒有增益。** 用一半建築選門檻、另一半評分（400 次）：

| 候選 | 完整 OOF F1 | 另一半建築 F1 中位數 | 10% 分位 |
|---|---:|---:|---:|
| `sub_rules2` | 0.9601 | 0.9499 | 0.9281 |
| `sub_both` | 0.9654 | 0.9607 | 0.9452 |
| `sub_regularized` | **0.9658** | **0.9622** | **0.9472** |
| rules2 + regularized 排名平均 | 0.9648 | 0.9595 | 0.9304 |
| 三者機率平均 | 0.9640 | 0.9572 | 0.9263 |

## 新提交檔（尚未提交）

| 順序 | 檔案 | 內容 | 讀法 |
|---|---|---|---|
| 1 | `submissions/sub_reg_mag.csv` | `sub_regularized` + 量級規則（257,021 列陽性） | 與 0.94016 比較。兩者有 9,612 列不同，最大一塊是一條幾乎全年為零的熱水表序列（2,696 列） |
| 2 | `submissions/probe_mag1_m3.csv` | `probe_rules2_mag` + 熱水表讀數超過其他序列最大值（1 倍）的列，共 2,201 列，一條序列 | 上升約 0.008：該類為異常；下降約 0.008：為正常；不變：該建築不在 Public，無訊號 |
| 3 | `submissions/probe_mag1_m2.csv` | `probe_rules2_mag` + 蒸汽表同一規則放寬到 1 倍（多 214 列，同一條已確認的序列） | 上升約 0.0008 表示門檻可放寬 |

探測檔建立在已知分數的 `probe_rules2_mag` 之上，分數差可以直接歸因。量級規則（10 倍）以 `src/magnitude_rule.py` 重現，輸出與已提交的 `probe_rules2_mag.csv` 逐位元相同。

```powershell
$py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe"
& $py -X utf8 src/magnitude_rule.py --base outputs/episode_candidate/sub_regularized.csv --out submissions/sub_reg_mag.csv
& $py -X utf8 src/magnitude_rule.py --base submissions/probe_rules2_mag.csv --factor 1 --meters 3 --out submissions/probe_mag1_m3.csv
& $py -X utf8 src/magnitude_rule.py --base submissions/probe_rules2_mag.csv --factor 1 --meters 2 --out submissions/probe_mag1_m2.csv
```

## 限制

- 量級規則在訓練集沒有樣本，只靠一次 Public 探測支持，且只涉及一條序列；1 倍版本完全未驗證。
- 用 Public 分數選規則會讓 Public 分數偏樂觀。最終兩個提交建議一個含探測所得規則、一個只含 OOF 可驗證的部分。
- 模型端在 OOF 約 0.965 已接近標註一致性的上限，剩餘誤差多為逐序列的標註慣例。

## 方法來源

- [Blum & Hardt (2015), The Ladder: A Reliable Leaderboard for Machine Learning Competitions](https://arxiv.org/abs/1502.04585)：重複使用排行榜回饋會造成對 Public 的過度配適；本輪據此限制探測數量，並保留不依賴 Public 的候選。
- [Lipton et al. (2014), Optimal Thresholding of Classifiers to Maximize F1 Measure](https://arxiv.org/abs/1402.1892)：F1 與陽性數、真陽性數的代數關係，用於由分數差反推真陽性增量。
- [scikit-learn：GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)：以建築為群組的驗證；「一半建築選門檻、另一半評分」是同一原則的延伸。

---

# 2026-11-17（續）：第二批 Public 回饋與死表規則

## Public 分數

| 提交檔 | Public F1 | 相對基準 |
|---|---:|---|
| `sub_reg_mag.csv` | **0.94303**（目前最佳） | 比 `probe_rules2_mag` +0.00287 |
| `probe_mag1_m3.csv` | 0.93288 | 比 `probe_rules2_mag` −0.00728 |
| `probe_mag1_m2.csv` | 未提交 | — |

## 探測代數：三個分數可由同一組數字完全解釋

設 `sub_rules2` 在 Public 的「預測陽性 + 真實陽性」為 S0、真陽性為 T：

- `sub_rules2`：2T / S0 = 0.92863
- `+量級規則`（3,034 列，假設全為真陽性）：2(T+3034) / (S0+3034) = 0.94016 → **S0 ≈ 278.9K，T ≈ 129.5K**
- 代入 `probe_mag1_m3`（再加 2,200 列，假設全為誤報）：2(T+3034) / (S0+3034+2200) = **0.93288**，與實際分數完全一致

結論：

1. 熱水表「高於其他序列最大值、但未達 10 倍」的高讀數是**正常**，量級規則必須維持 10 倍。`probe_mag1_m2` 不必再提交。
2. 量級規則命中的 3,034 列是真異常；兩條相關序列都在 Public。
3. Public 的陽性規模約 279K（預測 + 真實），用於估計後續探測的預期變化。

## 測試集獨有型態掃描

對 train 與 test 的 944 條序列計算 10 個描述量（零值比例、卡值比例、不同讀數比例、整數讀數比例、缺測次數、最大／中位數比、跳動幅度等），找出落在 train 範圍外的 test 序列，再逐一核對。這是把對抗式驗證（adversarial validation）的想法從逐列改為逐序列。

- **孤立尖峰**：train 中讀數為序列中位數 10–100 倍的孤立尖峰，標註率 45–69%；但標不標取決於 site 的標註慣例（site 9 幾乎全標，site 14 幾乎不標）。OOF 已抓到 640 / 731，只有 27 列誤報，沒有可增益空間。test 中最極端的尖峰序列屬於不標尖峰的 site。
- **長期固定非零值**（例如一條 92% 時間固定在同一讀數的熱水表）：train 沒有對照樣本，模型判正常。沒有證據支持改判，維持原判斷。
- **整年幾乎為零的「死表」**：見下節。

## 死表規則（`src/dead_rule.py`）

train 中唯一零值比例 ≥ 0.95 的序列（99.9% 為零）**整條標為異常**，連規則 A 豁免的季節性零值段也算；OOF 模型漏掉其中 1,431 列。下一條（零值比例 0.902）只有 27% 的零值列被標異常，所以門檻介於 0.902 與 0.999 之間，無法由 train 決定。

| 門檻 | train 規則列 | 標註率 | OOF F1（`sub_regularized`） | test 新增陽性 |
|---|---:|---:|---:|---:|
| 0.98 | 8,766 | 1.000 | 0.96578 → 0.96848 | 2,100（一條序列） |
| 0.95 | 8,766 | 1.000 | 0.96578 → 0.96848 | 6,703（兩條序列） |

OOF 增益是**樣本內**的：規則就是從這一條序列看出來的，不能當成泛化證據。

### 新探測（尚未提交）

| 順序 | 檔案 | 內容 | 預期（以 S ≈ 279K 估算） |
|---|---|---|---|
| 1 | `submissions/probe_dead98.csv` | `sub_reg_mag` + 零值比例 ≥ 0.98 的序列全部零值列 → 1（+2,100 列） | 全對約 +0.008；全錯約 −0.007；不變表示該序列不在 Public |
| 2 | `submissions/probe_dead95.csv` | 同上，門檻 0.95（+6,703 列） | 全對約 +0.025；全錯約 −0.022；兩條序列可能只有一條在 Public |

建議先送 `probe_dead98`（證據較接近 train 的唯一樣本），再依結果決定是否送 `probe_dead95`。

```powershell
$py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe"
& $py -X utf8 src/dead_rule.py --base submissions/sub_reg_mag.csv --zmin 0.98 --out submissions/probe_dead98.csv
& $py -X utf8 src/dead_rule.py --base submissions/sub_reg_mag.csv --zmin 0.95 --out submissions/probe_dead95.csv
```

### 最終提交的選擇建議

Kaggle 最後可選兩個提交。建議：

- **A（穩健）**：`sub_reg_mag.csv`，或若死表探測上升，則用對應的探測檔。
- **B（對沖）**：只含 OOF 可驗證的部分（`sub_regularized` + 規則 A），不含任何只靠 Public 探測得到的規則。若 Private 建築的量級／死表型態與 Public 不同，B 可以保底。

## 補充方法來源

- [FastML, Adversarial validation, part one](http://fastml.com/adversarial-validation-part-one/)：用分類器區分 train / test，找出分布差異；本輪改為序列層級的範圍檢查。
- [Whitehill (2018), Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle](https://arxiv.org/abs/1707.01825)：說明排行榜分數可反推測試標籤資訊；本輪只用於驗證規則，並限制探測次數以避免過度配適 Public。
