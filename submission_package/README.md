# 最終提交重現包：建築電表異常偵測（NTU 115-1 ML，Kaggle）

從 Competition Data 的原始 CSV 重建最終提交 `sub_rep_th34_bc_mag.csv`（Public F1 0.94973）。

| 項目 | 值 |
|---|---|
| 最終檔 | `submissions\sub_rep_th34_bc_mag.csv` |
| 預期 SHA-256 | `0638ea811e533afceca392d05d56e7de703c928e3054ebc338f4b269ce810425` |
| 對應 commit | `12607e3ff52fb9201b82dcb8677dbf303aa3a504`（最終流程的程式之後沒有改動） |
| 評分指標 | binary F1，正類 = 異常 |

本資料夾的程式是從原專案**複製**來的，內容與原檔逐位元相同（`run_final.ps1`、`setup_desktop.ps1`、`requirements-lock.txt` 與 `src\` 的 18 個 `.py`）。方法說明見原專案 `docs/report/Solution說明.md`。

## 內容

| 路徑 | 內容 |
|---|---|
| `run_final.ps1` | 一鍵重現：從 `data\` 到提交檔（已存在的步驟會跳過，可續跑；`-Force` 全部重做） |
| `setup_desktop.ps1` | 建立 Python 3.12 venv、安裝鎖定版本、跑單元測試 |
| `requirements-lock.txt`、`environment.txt` | 套件版本（兩者內容相同；後者是 2026-12-11 的 `pip freeze` 輸出） |
| `src\` | 最終流程用到的程式（見下表） |
| `dataset\README.md` | 要下載哪 5 個檔案、放在哪裡（本包不含資料） |
| `submissions\README.md` | 最終與歷次提交檔的檔名、commit、SHA-256 |
| `notebooks\README.md` | 原專案沒有 notebook 的說明 |

`src\` 的程式與用途：

| 檔案 | 用途 |
|---|---|
| `convert.py` | CSV → parquet |
| `features.py` | 不用標籤的逐列特徵（序列、同建築跨表、同站跨建築、天氣、建築資訊、日曆） |
| `train.py` | 逐列 LightGBM `row42`；也提供建築分折 `make_folds`、目標編碼 `TargetEncoder`、`run_smooth`、`best_f1` |
| `train_runs.py`、`research_runs.py` | 段落矩陣（一段連續相同讀數一個樣本）與分折 42 的 TE（`--prepare-only`） |
| `rule_features.py`、`context_features.py`、`regime_features.py`、`explore_context.py` | 規則 A 與段落層級的規則／上下文／相對型態特徵 |
| `explore_robust.py` | 段落 LightGBM 參數 `params_for` 與資料載入 `Data` |
| `param_audit.py` | 5 套分折的 TE、50 個段落模型（`features`／`te`／`repeat`） |
| `event_rule.py`、`subrun_rules.py`、`magnitude_rule.py` | 規則 B、規則 C、量級規則 |
| `compare_context.py` | `Evaluator.expand`：段落機率展開回列、逐列 10%、低值段平滑、規則 A |
| `export_rep.py` | 50 模型平均 → 規則 B／C、量級規則、閾值 0.34 → 提交檔與 `.json` |
| `test_rules.py`、`test_subrun.py` | 規則 A、B、C 的單元測試（9 個） |

## 執行步驟（Windows PowerShell）

不要在 Git Bash、cmd 或 WSL 執行。

1. **安裝 Python 3.12**（原環境是 3.12.10）：`py install 3.12`，或 python.org 的 3.12.x 安裝檔（勾選 py launcher）。
2. **建立環境**（需連網下載套件，約 5 分鐘）：

   ```powershell
   cd <submission_package 的路徑>
   powershell -ExecutionPolicy Bypass -File .\setup_desktop.ps1
   ```

   會在 `$env:USERPROFILE\venvs\meter` 建立 venv、安裝 `requirements-lock.txt`、跑 9 個單元測試。最後一行應為 `Environment ready: ...`。若要手動安裝：`python -m pip install -r environment.txt`。
3. **放資料**：依 `dataset\README.md` 把 5 個 CSV 放到 `submission_package\data\`。
4. **重現**：

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_final.ps1
   # venv 不在預設位置時：-Py "D:\venvs\meter\Scripts\python.exe"
   ```

5. **核對**：

   ```powershell
   Get-Content .\submissions\sub_rep_th34_bc_mag.json
   ```

   `sha256` 應為 `0638ea811e533afceca392d05d56e7de703c928e3054ebc338f4b269ce810425`，`rows` 3999646，`positives` 253271。若另外把原專案的參考檔複製到 `submissions\reference\sub_rep_th34_bc_mag.csv`，json 會多一段 `vs_reference`，`differ` 應為 0。

## `run_final.ps1` 的步驟

| # | 指令 | 產出 |
|---|---|---|
| 0 | `python -m unittest src/test_rules.py src/test_subrun.py` | 單元測試 |
| 1 | `src/convert.py cache` | `cache\{train,test,building,site}.parquet` |
| 2 | `src/features.py cache` | `cache\feat_{train,test}.parquet` |
| 3 | `src/train.py --cache cache --out outputs/row42 --tag row42 --rounds 2200 --patience 150 --leaves 63 --min-leaf 300` | 逐列模型 OOF 與 test 預測 |
| 4 | `src/research_runs.py --cache cache --seed 42 --prepare-only` | `cache\runs_min2_f5_s42.npz`（段落矩陣、分折 42 的 TE） |
| 5 | `src/param_audit.py features` | `outputs\context42\features.npz` |
| 6 | `src/param_audit.py te --splits 42 137 7 2024 99` | `outputs\param8\te_s*.npz` |
| 7 | `src/param_audit.py repeat` | `outputs\param8\parts\base_s{split}_ms{seed}_k{fold}.npz`（50 個） |
| 8 | `src/export_rep.py --threshold 0.34 --out submissions/sub_rep_th34_bc_mag.csv` | 提交檔與 `.json` |

## Random seeds

全部寫死在程式或 `run_final.ps1` 的參數中，不需要另外設定。

| 用途 | seed | 位置 |
|---|---|---|
| 逐列模型：建築分折、簡單負樣本降採樣（保留 30%）、LightGBM seed | 42 | `src/train.py` `--seed` 預設值 |
| 段落模型：建築分折 | 42、137、7、2024、99 | `src/param_audit.py` `SPLITS` |
| 段落模型：LightGBM seed | 17、1 | `src/param_audit.py` `SEEDS` |

執行緒數也寫死（段落模型 12、逐列模型 16），不要改：改了浮點加總順序可能不同，閾值 ±0.01 內的 426 列可能翻轉。

## 預估時間與資源

| 項目 | 紀錄值 | 來源 |
|---|---|---|
| 完整重跑 | 約 40 分鐘（8 核 16 執行緒筆電；其中逐列模型 9 分鐘、50 個段落模型 23 分鐘） | 原專案 `docs/MIGRATION.md` 第 8 步；`run_final.ps1` 檔頭 |
| 只重新輸出最終檔（中間檔都在） | 約 1 分鐘 | `docs/MIGRATION.md` §3 |
| 峰值記憶體 | 約 11 GB（逐列模型），建議 16 GB 以上並關閉其他大型程式 | `docs/MIGRATION.md` 第 8 步 |
| 磁碟 | 中間檔放在 `cache\`、`outputs\`；原專案這兩處的對應資料夾合計約 4 GB（含其他實驗的檔案） | 2026-12-11 以 `du` 查得 |
| GPU | 不需要 | `docs/MIGRATION.md` 第 6 步 |

重現紀錄：2026-11-26 在原筆電從乾淨資料夾重跑，SHA-256 相同（`run_final.ps1` 檔頭）；2026-12-09 在另一台桌機（AMD Ryzen 7 7700）從原始 CSV 重跑，輸出逐位元相同（原專案 `docs/notes/report.md` §1）。

## 注意

- 只使用 Competition Data 的 5 個檔案，不連網、不上傳任何東西。
- 在已有中間檔的資料夾加 `-Force` 會刪除並重建 `cache\`、`outputs\row42`、`outputs\context42`、`outputs\param8`。
- 若重跑結果差上千列，依序檢查：Python 是否 3.12、`pip freeze` 是否與 `environment.txt` 相同、5 個 CSV 的大小是否與 `dataset\README.md` 一致。
