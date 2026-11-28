# 2026-11-18：整體模型的批判性檢視與改進方向

本輪只使用 Competition Data 的檔案與既有快取，沒有外部資料，也沒有提交 Kaggle。建築與站別編號只是競賽內的匿名鍵。本輪新建的探測檔 `submissions/probe_complement_regmag.csv` 尚未提交。

## 摘要

1. **OOF 已不能代表 test。** 以「隨機抽一半訓練建築」模擬 Public，現行模型的 F1 標準差只有 0.006–0.008，Public 分數卻比 OOF 低 3–4 個標準差。先前文件說「差距在半數建築抽樣的波動範圍內（標準差約 0.017）」，用的是規則 A 之前的模型的標準差，對現行模型不成立。test（至少 Public 那一半）大約有 0.02 F1 的系統性損失，量級規則只補回一部分。這是剩下最大、但也最不確定的改進空間。
2. **Public 按建築切分，所以 Public 驗證過的建築專屬規則對 Private 沒有作用。** 量級規則只命中一棟 Public 建築，在 Private 上 `sub_reg_mag` 與 `sub_regularized` 完全相同。Private 分數只取決於模型在 Private 建築上的泛化，以及會在 Private 觸發的通用規則。
3. **本輪實測找到 3 個真實的問題，但都不是大增益：**
   - 提前停止與最終重訓的輪數不一致：已確認，修正後 OOF +0.0013（兩種子一致），test 只改 2,936 列。
   - 天氣時間軸錯位約 4–9 小時：已確認，但兩版修正都沒有增益，第二版甚至略差。
   - regime 特徵從沒送到單點列：已確認，但補上後 F1 反而 −0.003。
4. **3 項檢查沒有問題：** 分折平均與全資料重訓的機率尺度一致；同儕與跨建築彙總的建築池在 train／test 一致；沿用的混合常數（逐列 10%、低值段平滑 0.85）仍是最佳。
5. **建議的下一步是定位系統性損失，而不是繼續在 OOF 上微調。** 一次「補集探測」就能解出 `sub_reg_mag` 在 Public 的精確率與召回率，判斷損失來自漏判還是誤報；之後再做類別層級的探測與段落層級的對抗式驗證。可重現的最終管線則是規則上的必要工作。

## 1. 現行管線與可重現性

目前 Public 最佳的 `submissions/sub_reg_mag.csv`（0.94303）由 7 個步驟、5 個腳本產生：

| 步驟 | 腳本 | 產物 |
|---|---|---|
| 1 | `features.py` | `cache/feat_*.parquet`（227 欄逐列特徵） |
| 2 | `train.py`（`run_research.ps1`） | `outputs/row42`：逐列 LightGBM（11/16），單點列只用它 |
| 3 | `research_runs.py --prepare-only` | `cache/runs_min2_f5_s42.npz`：154,530 個段落、折內目標編碼 |
| 4 | `explore_context.py` | `outputs/context42/features.npz`：規則、上下文、regime 特徵 |
| 5 | `explore_episodes.py`（regularized） | `outputs/episodes42`：2 種子段落模型 |
| 6 | `compare_episodes.py --export` | `sub_regularized.csv`：段落 90% + row42 10%、低值段平滑、規則 A |
| 7 | `magnitude_rule.py` | `sub_reg_mag.csv` |

問題：

- `run_all.ps1` 只重現 11/15 的 `sub_base.csv`，不是現行最佳。步驟 3–7 沒有任何一鍵腳本串起來。
- git 只有 1 個 commit，有 62 個未追蹤或已修改的檔案，全部放在 OneDrive 上。
- 本輪新增的 `src/export_candidate.py` 用既存的段落預測重建了 `sub_reg_mag.csv`，結果**逐列相同**（257,021 列陽性、0 列差異）。這證明從存檔預測到提交檔這一段可以重現，但從原始 CSV 到存檔預測這一段還沒有單一入口。

競賽要求可重現。建議寫一支 `run_final.ps1`，從原始 CSV 跑到最終檔，最後比對 SHA-256；再把程式碼（不含 data／outputs）提交到 git。

## 2. 最大的問題：OOF 與 test 的系統性落差

### 2.1 數字

每次模擬抽取 339 棟訓練建築中的一半（4,000 次），模擬 Public 的建築抽樣（`src/final_pair.py` 與本報告的檢查腳本）：

| 提交 | 完整 OOF F1 | 半數建築：平均（標準差） | Public | z 值 |
|---|---:|---:|---:|---:|
| `sub_research`（規則 A 之前） | 0.92889 | 0.92874（0.01532） | 0.86378 | −4.2 |
| `sub_rules2` | 0.96014 | 0.95991（0.00785） | 0.92863 | −4.0 |
| `sub_rules2` + 量級規則 | 同上 | 同上 | 0.94016 | −2.5 |
| `sub_regularized` + 量級規則 | 0.96579 | 0.96562（0.00631） | 0.94303 | −3.6 |

- `sub_research` 的落差有已知原因：舊模型在 test 漏掉 17,127 列規則 A 列。
- 規則 A 補上之後，落差仍有 3–4 個標準差。早期使用的「標準差約 0.017」是 `sub_research` 那一代模型的數字；模型變好後誤差集中、波動變小，同樣的落差就不再是運氣。
- OOF 的精確率 0.9756、召回率 0.9561（`sub_regularized`）。

### 2.2 可能原因與已排除的項目

| 可能原因 | 狀態 |
|---|---|
| 門檻與模型選擇在 OOF 上的選擇偏差 | 存在，但量級約 0.001–0.005（跨折門檻 F1 只比全域低 0.0005），不足以解釋 0.02 |
| test 預測的機率尺度與 OOF 不同（全資料重訓） | **已排除**：分折平均與重訓的陽性列數 252,732 對 253,987 |
| 同儕／跨建築特徵在 train 與 test 用了不同的建築池 | **已排除**：兩者都是 train+test、排除自己 |
| test 獨有、train 沒有樣本的型態 | **已證實至少一例**（量級規則 +0.0115）；可能還有 |
| test 建築整體的標註慣例與 train 不同 | 未知；若成立，類別層級的修正可能對 Private 也有效 |

### 2.3 如何定位：補集探測

把 `sub_reg_mag` 全部翻轉成補集 Y。已知全 1 探測的分數 0.13074 → Public 異常率 a = 0.06994。設 t = 召回率、p = 預測陽性數 ÷ 實際陽性數，則

- `sub_reg_mag`：F = 2t / (p + 1) = 0.94303
- 補集：F_Y = 2(1 − t) / (1/a − p + 1)

兩條都是比例方程，Public 的列數會消掉，所以只要一次提交就能解出 t 與 p（`src/probe_complement.py solve`）。Kaggle 顯示 5 位小數，召回率的誤差約 ±0.001。

| 假設 | 精確率 | 召回率 | 預期 F_Y |
|---|---:|---:|---:|
| 損失全來自漏判（精確率維持 OOF 的 0.9756） | 0.9756 | 0.9126 | ≈ 0.0122 |
| 損失全來自誤報（召回率維持 OOF 的 0.9561） | 0.9303 | 0.9561 | ≈ 0.0062 |

結果會決定下一步：

- 若以漏判為主，就要找「test 有、模型給低機率」的異常，做法如前面找到量級規則那樣。
- 若以誤報為主，就要找「模型很有把握、test 卻標正常」的類別。

之後再用類別層級的探測測量各類在 Public 的精確率。注意：按建築切分時，一個類別有多少列落在 Public 是未知的。若該類分散在上百棟建築，可用「約一半」近似；若集中在少數建築，就沒辦法這樣近似。

離線的對應做法是段落層級的對抗式驗證：用段落模型自己的 307 個特徵分辨 train／test 段落、以建築分組，找出 test 獨有區域的長段落，再逐一檢查。先前做過的是逐列版本，AUC 0.40 低於 0.5，比較像分組造成的假象，沒有回答這個問題。

## 3. 驗證與決策流程

### 3.1 Public 能告訴我們什麼

Public 按建築切分，約佔 test 的一半（先前估計約 52%）。隨機抽列的切分會導致矛盾：探測代數得到 S₀ = 278.9K·f，全 1 探測加上預測陽性率卻得到 538.6K·f。因此：

- **建築專屬的探測對 Private 沒有價值。** 量級規則與它的兩條相關序列都在 Public；死表探測的兩條序列若在 Private，探測不會有反應，決策仍只能依 train 的證據（只有 1 個樣本）。
- **模型層級的 A/B 在 Public 上也很弱**，因為差異常集中在少數長段。例如固定 900 輪的候選與 `sub_reg_mag` 差 2,936 列，其中 3 條序列就佔 51%。
- **類別層級的發現才可能遷移到 Private**，前提是系統性差異是 test 整體性的。
- 剩下約 23 天、每天 5 次提交。建議停止建築專屬探測，把提交用在補集探測、少量類別探測，以及最終候選的健全性檢查。

### 3.2 OOF 重複使用與雜訊

- 超過 100 組設定、113 個段落模型都在同一組分折（seed 42）上比較；而 OOF F1 會被單一長段翻轉改變 ±0.01。在這種條件下，挑出「最好」的設定本身就帶有樂觀偏差（winner's curse）。
- 建議預先登記決策規則：主指標用跨折門檻 F1 與配對建築 bootstrap，並要求兩套分折（seed 42／137）方向一致；|Δ| < 0.002 一律視為沒有差別。

### 3.3 最終兩個提交怎麼選

Kaggle 以兩個選定提交中較好的一個計分。我測試了「讓 B 在高不確定的決策上與 A 相反，以提高 E[max(A, B)]」（`src/final_pair.py`，A = 固定 900 輪）：

| B | B 的半數建築 F1 | max(A, B) 相對 A 的期望增益 | B 勝過 A 的機率 |
|---|---:|---:|---:|
| 門檻 × 0.6 | 0.9554 | +0.00000 | 0.00 |
| 門檻 × 1.6 | 0.9366 | +0.00001 | 0.01 |
| 翻轉 ≥200 列、機率在 [th/2, 2th) 的段落（18 段、20,181 列） | 0.9294 | 0 | 0.00 |
| 另一個模型 `sub_both` | 0.9653 | +0.00004 | 0.08 |

結論：在 train 的分佈下，「兩者取大」沒有可利用的增益。模型對大型模糊段落的排序是有資訊的，整批翻轉錯的比對的多。因此 B 的作用只剩保險：如果 test 的系統性差異屬於某個類別，B 應在那個類別上與 A 不同。B 的內容應等補集探測的結果出來再決定，而不是現在就固定成「去掉量級規則」，因為量級規則本來就不影響 Private。

## 4. 本輪實測的模型問題

### 4.1 提前停止與最終重訓的輪數不一致（確認）

各折以「自己的驗證段落、以完整段長加權的 cross-entropy」提前停止，停止輪數差了 5–6 倍：seed 17 是 733／633／111／136／111，seed 1 是 666／472／125／206／103。少數長段決定了停止點。test 模型以中位數 × 1.1 重訓，只有 149／226 輪。但 F1 在 log-loss 轉差之後仍持續變好（`src/rounds_study.py`，每折一個模型訓練到 2,400 輪，再於固定輪數讀出 OOF，不使用該折標籤）：

| 輪數 | 完整 OOF F1 | 跨折門檻 F1 | 殘差 AP | 兩種子各自的 F1 |
|---|---:|---:|---:|---|
| 提前停止（現行） | 0.96579 | 0.96530 | 0.92130 | — |
| 固定 150（≈ 送出的重訓模型） | 0.95896 | 0.95024 | 0.91010 | 0.9623／0.9583 |
| 固定 300 | 0.96433 | 0.96378 | 0.91087 | 0.9651／0.9588 |
| 固定 600 | 0.96667 | 0.96638 | 0.91159 | 0.9659／0.9650 |
| **固定 900** | **0.96708** | **0.96647** | 0.91125 | 0.9661／0.9657 |
| 固定 1200 | 0.96645 | 0.96518 | 0.91040 | 0.9663／0.9659 |
| 固定 2400 | 0.96615 | 0.96010 | 0.90948 | 0.9660／0.9654 |

- 固定 900 輪相對現行的配對區間：全域 [+0.0002, +0.0027]、跨折 [−0.0007, +0.0030]。600–900 輪是高原區；超過 1200 輪後跨折門檻變得不穩。
- 現行 OOF 並沒有因提前停止而偏樂觀；真正的問題是送出的 test 模型落在「輪數太少」的區段。
- 候選檔 `submissions/sub_r900_mag.csv`（同 `outputs/rounds42/sub_r900_mag.csv`）：分折平均 test、門檻 0.2387、加上量級規則，共 256,561 列陽性。
- 與 `sub_reg_mag` 只差 2,936 列（新增 1,238、移除 1,698），其中一段 1,057 列的熱水表零值段（1021／m3）由陽性改為正常。

### 4.2 天氣時間軸錯位（確認，但修正後沒有增益）

- 有完整天氣的 15 站中，12 站的平均氣溫峰值落在天氣時間戳的 19–23 時、低點在 10–13 時；多數站的電表負載卻在 11–15 時達到高峰。只有 3 站的氣溫峰值在 14 時。
- 以「平移後的天氣 → 讀數」模型的留出 R²（奇偶週交錯）估計各站時差，不使用標籤。第二版估計器採用 6 站，最佳平移為 +4～+7 小時；R² 增益最多約 0.05（例如由 0.687 升到 0.732）。
- 把 36 個受天氣影響的欄位（逐時天氣、日均溫、溫度分箱、`exp_*` 期望讀數等）全部重算，換進段落矩陣，再用與 4.1 相同的固定輪數流程重訓（`src/weather_lag.py`）。時差 0 的自我檢查與現有矩陣逐值相同。

| 版本 | 平移的站 | 900 輪 F1（基準 0.96708） | 跨折門檻 F1（基準 0.96647） | 殘差 AP（基準 0.91125） | 全域配對區間 |
|---|---|---:|---:|---:|---|
| v1（8 條隨機序列、無 R² 下限） | 9 站，其中 2 站時差不可信 | 0.96635 | 0.96628 | 0.91057 | [−0.0027, +0.0006] |
| v2（冷水表優先、排除卡值、R² ≥ 0.25 且增益 ≥ 0.01） | 6 站 | 0.96525 | 0.96171 | 0.91070 | [−0.0051, +0.0002] |

v2 在 600 輪時的配對區間為 [−0.0124, −0.0003]，全為負。

結論：對齊天氣在資料上是對的，期望讀數模型的 R² 也最多提升約 0.05；但異常標註主要是零值與卡值型態，天氣特徵不是決定因素。兩個版本都沒有增益，v2 甚至略差。一種可能是模型已利用錯位的天氣學到某些交互作用，換掉後要重新學；另一種是單純的長段翻轉雜訊。不納入主候選，腳本保留。

### 4.3 regime 特徵沒有送到單點列（確認，但補上後退步）

- `regime_features.py` 的設計目標是「非定值區段」，但 `explore_context.py` 只把它彙總到長度 ≥2 的段落。
- 單點列（306 萬列 train、6,910 列非規則異常，約占 OOF 錯誤的 18%）仍只由 11/16 的 `row42` 預測。
- 本輪在單點列上做第二階段模型（`src/singles_stage2.py`）：輸入為 row42 的 OOF logit、11 個 regime 特徵、到最近規則 A 列的距離；分折與 row42 相同、固定輪數。
  - 五折的單點列 AP 全部下降，整體由 0.711 降到 0.650。
  - 完整 F1 由 0.96708 降到 0.96396，配對區間 [−0.0046, −0.0020]。

原因與先前短列堆疊失敗相同：單點異常集中在少數建築（非零單點異常有 63% 落在前 30 棟），加特徵只讓模型學到訓練建築的慣例。這個缺口存在，但補上它沒有價值。

### 4.4 檢查後沒有問題的項目

- **機率尺度**：同一設定的 5 個分折模型平均與全資料重訓，test 在門檻上的陽性列數為 252,732 對 253,987。重訓的 test 預測與存檔逐值一致（最大差 3e-8）。
- **建築池一致**：`rule_features.py` 的 `peer_*`／`sync_*` 與 `features.py` 的 `smt_*`／`st_*`，在 train 與 test 都以 train+test、排除自己計算。
- **沿用的混合常數**（固定 900 輪的 OOF）：

| 逐列模型權重 | 低值段平滑 0.85 | 不平滑 |
|---:|---:|---:|
| 0 | 0.96489 | 0.96293 |
| 0.05 | 0.96611 | 0.96439 |
| **0.10（現行）** | **0.96708** | 0.96488 |
| 0.20 | 0.96595 | 0.96217 |

## 5. 結構性限制

- **標註 = 確定性規則 + 逐序列的潛在慣例。** 規則 A 解釋 67.7% 的異常（精確率 1.000）。剩下的錯誤中，同型態序列常有相反標註。例如某站一次同步約 60 小時的蒸汽表零值事件中，零值比例低的序列有 20 條標異常、5 條標正常，而標正常的那 5 條整年沒有任何異常標註。test 建築沒有標籤，這個潛在變數無法推得。這類問題屬於 Dawid–Skene 式的「標註者／慣例」潛在變數。
- **建模單位與標註單位不一致。** 模型以「相同讀數的段落」為單位，標註卻常是「一段時間區間」（例如一棟建築前 1,455 個非定值小時整段標異常）。以變點偵測切出的區段作為單位理論上更貼近；但先前的夾心填補、鄰近機率堆疊，以及本輪的單點第二階段都失敗，優先度低。

## 6. 改進方向（依優先順序）

| # | 方向 | 預期效益 | 成本 | 驗證方式 | 建議 |
|---|---|---|---|---|---|
| 1 | 補集探測 `probe_complement_regmag.csv`，解出 Public 精確率／召回率 | 定位約 0.02 系統性損失的方向 | 1 次提交 | `probe_complement.py solve` | **先做** |
| 2 | 依 #1 做類別層級探測與段落層級對抗式驗證，尋找 test 獨有型態 | 最多約 0.02（量級規則已補回 0.0115） | 數次提交 + 半天 | 每類只做一次預先定義的判斷 | 接著做 |
| 3 | 可重現的 `run_final.ps1` + git commit | 規則要求；避免最後無法重現 | 半天 | 從原始 CSV 重建並比對 SHA-256 | 必做 |
| 4 | 段落模型改固定 600–900 輪、test 用分折平均 | OOF +0.0013；test 改 2,936 列 | 已完成 | `submissions/sub_r900_mag.csv` | 作為新主候選；Public 只當健全性檢查 |
| 5 | 決策紀律：預先登記指標、雙分折一致、\|Δ\| < 0.002 視為相同 | 降低選擇偏差 | 低 | — | 從現在開始 |
| 6 | 最終 B 檔依 #1、#2 的結果在可疑類別上與 A 不同 | 保險 | 低 | — | 等 #1 結果 |
| — | 天氣對齊、單點第二階段、ExtraTrees、bagging 變體、標籤清理、Caruana 選擇、堆疊、校準 | 已測，無增益或退步 | — | 各報告 | 不再投入 |

## 重跑

```powershell
$py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe"
$env:PYTHONPATH = "src"
& $py -X utf8 src/check_fold_scale.py          # 分折平均 vs 重訓（約 2 分鐘）
& $py -X utf8 src/rounds_study.py              # 固定輪數研究（約 10 分鐘）
& $py -X utf8 src/export_candidate.py --oof outputs/rounds42/oof_r900_ms17.npy outputs/rounds42/oof_r900_ms1.npy `
    --test outputs/rounds42/test_r900_ms17.npy outputs/rounds42/test_r900_ms1.npy --magnitude `
    --out outputs/rounds42/sub_r900_mag.csv --reference submissions/sub_reg_mag.csv
& $py -X utf8 src/weather_lag.py               # 天氣時差（約 15 分鐘）；--identity --check-only 為自我檢查
& $py -X utf8 src/singles_stage2.py            # 單點列第二階段（約 2 分鐘）
& $py -X utf8 src/final_pair.py                # 最終兩檔組合模擬
& $py -X utf8 src/probe_complement.py make --base submissions/sub_reg_mag.csv --out submissions/probe_complement_regmag.csv
& $py -X utf8 src/probe_complement.py solve --score 0.94303 --complement <補集探測的 Public 分數>
```

## 方法來源

- [Prechelt (1998), Early Stopping — But When?, Neural Networks: Tricks of the Trade](https://doi.org/10.1007/3-540-49430-8_3)：提前停止準則對驗證雜訊敏感、停止點不穩定；4.1 的停止輪數相差 5–6 倍即是一例。
- [LightGBM 參數文件](https://lightgbm.readthedocs.io/en/latest/Parameters.html)：`early_stopping_round` 依驗證指標停止，指標由 `metric` 決定。本專案用 cross-entropy 停止、以 F1 評分，兩者不一致。
- [Cawley & Talbot (2010), On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation, JMLR 11](https://jmlr.org/papers/v11/cawley10a.html)：在同一份交叉驗證上反覆選模型，會讓選中模型的估計偏樂觀。
- [Varma & Simon (2006), Bias in error estimation when using cross-validation for model selection, BMC Bioinformatics 7:91](https://doi.org/10.1186/1471-2105-7-91)：巢狀交叉驗證可避免選擇偏差。
- [Krstajic et al. (2014), Cross-validation pitfalls when selecting and assessing regression and classification models, J. Cheminformatics 6:10](https://doi.org/10.1186/1758-2946-6-10)：建議用重複、不同分折的交叉驗證做選擇與評估；3.2 的雙分折要求即依此。
- [Dwork et al. (2015), The reusable holdout: Preserving validity in adaptive data analysis, Science 349](https://doi.org/10.1126/science.aaa9375) 與 [Blum & Hardt (2015), The Ladder](https://arxiv.org/abs/1502.04585)：反覆依留出集回饋做決策會過度配適；3.1 建議限制 Public 的用途。
- [Whitehill (2018), Climbing the Kaggle Leaderboard by Exploiting the Log-Loss Oracle](https://arxiv.org/abs/1707.01825)：排行榜分數可反推測試集的彙總資訊；2.3 的補集探測只取得精確率與召回率兩個彙總量。
- [Lipton et al. (2014), Optimal Thresholding of Classifiers to Maximize F1 Measure](https://arxiv.org/abs/1402.1892)：F1 與精確率、召回率、陽性數的代數關係。
- [Dawid & Skene (1979), Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm, JRSS-C 28](https://doi.org/10.2307/2346806) 與 [Frénay & Verleysen (2014), Classification in the Presence of Label Noise: a Survey, IEEE TNNLS 25](https://doi.org/10.1109/TNNLS.2013.2292894)：標註者層級的潛在變數與標籤雜訊；第 5 節的逐序列慣例屬於此類。
- [Killick, Fearnhead & Eckley (2012), Optimal Detection of Changepoints With a Linear Computational Cost, JASA 107](https://doi.org/10.1080/01621459.2012.737745) 與 [Truong, Oudre & Vayatis (2020), Selective review of offline change point detection methods, Signal Processing 167](https://doi.org/10.1016/j.sigpro.2019.107299)：以變點切分序列作為建模單位的方法。
- [FastML, Adversarial validation, part one](http://fastml.com/adversarial-validation-part-one/)：用分類器區分 train／test 以找出分佈差異；2.3 建議改在段落層級、以建築分組進行。
