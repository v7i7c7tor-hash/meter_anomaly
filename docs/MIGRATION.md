# 搬移與交接手冊

更新於 2026-11-27。讀者：要把專案搬到另一台 Windows 電腦的人，以及之後接手改進的人或 Claude Code。

- 目前最佳提交：`submissions\sub_rep_th34_bc_mag.csv`
- Public 分數：**0.94973**
- SHA-256：`0638ea811e533afceca392d05d56e7de703c928e3054ebc338f4b269ce810425`

---

## 0. 先讀：路徑與命令列的約定

本文所有指令都在 **Windows PowerShell** 執行：開始選單搜尋「PowerShell」，或 VS Code 的終端機選 `powershell`。不要在 Git Bash、cmd 或 WSL 執行：`tar`、`Get-FileHash`、`$env:USERPROFILE` 在那些環境的行為不同。

| 代號 | 意思 | 本文使用的實際值 |
|---|---|---|
| 來源資料夾 | 筆電上的專案 | `C:\Users\v7i7c\OneDrive\桌面\meter_anomaly` |
| zip | 打包結果 | `C:\Users\v7i7c\meter_anomaly_transfer.zip` |
| 隨身裝置 | 搬運用外接硬碟 | 假設為 `E:\`（依實際磁碟代號替換） |
| 工作資料夾 | 新電腦上的專案 | `C:\work\meter_anomaly` |
| venv | Python 環境 | `$env:USERPROFILE\venvs\meter`，例如 `C:\Users\<使用者名稱>\venvs\meter` |
| 驗證資料夾 | 完整重現用的暫存資料夾 | `C:\work\meter_verify` |

- `$env:USERPROFILE` 是 PowerShell 的變數，代表目前使用者的家目錄，例如 `C:\Users\alice`；可以直接照抄，不必改寫。
- 第一次執行 `.ps1` 時，Windows 可能拒絕執行腳本。本文一律用 `powershell -ExecutionPolicy Bypass -File <腳本>`，只對這一次執行放寬，不改系統設定。
- 工作資料夾不要放在 OneDrive、桌面同步資料夾或含空白的路徑。cache 和 outputs 有數千個大檔，同步會很慢，也容易鎖檔。

---

## 1. 要不要上傳 git（GitHub）？

**搬移本身不需要。** zip 已包含 `.git`（完整版本歷史）與所有檔案。

| 做法 | 建議 | 理由 |
|---|---|---|
| 在本機 `git commit` 一次 | **建議** | 目前約 150 個檔案尚未提交。先提交，交接後才看得出接手者改了什麼（`git diff`、`git log`）。 |
| 推到 **私人** GitHub 儲存庫，只含程式與文件 | 可選 | 方便多台電腦同步程式碼。必須先在 `.gitignore` 排除 `data/`、`cache/`、`outputs/`、`submissions/*.csv`。 |
| 推到 **公開** 儲存庫，或連資料一起上傳 | **不要** | 競賽資料通常不得再散布；GitHub 單檔上限 100 MB，cache／outputs 也放不上去。 |

**交給另一個人之前，請先確認競賽規則。** 本競賽是個人賽。Kaggle 一般規定，個人賽不得在隊伍之外私下分享程式或資料；若接手者不是你本人、也不在你的隊伍裡，交接可能違規。若只是你自己在另一台電腦、用另一個 Claude Code 帳號接手，就沒有這個問題。

在本機提交的指令（在工作資料夾或來源資料夾執行）：

```powershell
cd C:\work\meter_anomaly
git add -A
git commit -m "Final pipeline: 5-split run-model ensemble, rules A/B/C, threshold 0.34 (Public 0.94973)"
```

`.gitignore` 已排除 `data/`、`cache/`、`outputs/`、`*.npy`、`*.parquet`，這些大檔不會被提交。

---

## 2. 包裡有什麼

`pack_for_desktop.ps1 -Full` 把整個來源資料夾打成一個 zip：4.08 GB，內含 1,658 個檔案，解壓後 8.65 GB。

| 內容 | 大小（解壓後） | 用途 |
|---|---:|---|
| `src\`、`*.ps1`、`docs\`、`README.md` | 2 MB | 程式、腳本、研究報告 |
| `data\` | 0.34 GB | 5 個 Competition Data 原始檔 |
| `cache\` | 3.3 GB | 轉檔、逐列特徵、段落矩陣 |
| `outputs\` | 3.5 GB | 所有訓練結果；最終檔用的 50 個段落模型在 `outputs\param8\parts\` |
| `submissions\` | 1.7 GB | 所有提交檔；`submissions\reference\` 是比對用的最終檔 |
| `.git\` | 0.33 GB | 版本歷史 |
| `docs\claude_memory\` | 很小 | Claude Code 的專案記憶（打包時從使用者資料夾複製進來） |
| `MANIFEST.sha256` | 很小 | 包內每個檔案的 SHA-256，供 `verify_transfer.ps1` 逐檔驗證 |

**不包含 Python 環境（venv）**：venv 內寫死了原電腦的路徑，搬過去無法使用。新電腦用 `setup_desktop.ps1` 依 `requirements-lock.txt` 重建，版本與原電腦完全相同。

---

## 3. 流程總覽

**已在原電腦上演練（2026-11-26）**：zip 解壓到新資料夾後，1,658 個檔案全部通過驗證；`run_final.ps1` 約 1 分鐘輸出最終檔，SHA-256 與原檔相同，0 列差異。

| # | 在哪台 | 做什麼 | 時間 |
|---|---|---|---|
| 1 | 原電腦 | 打包（zip 已做好；來源有改動才需要重做） | 7 分鐘 |
| 2 | — | 複製 zip 到隨身裝置，再複製到新電腦 | 視裝置 |
| 3 | 新電腦 | 核對 zip 的 SHA-256 | 1–2 分鐘 |
| 4 | 新電腦 | 解壓到工作資料夾 | 30 秒 |
| 5 | 新電腦 | 逐檔驗證 | 40 秒 |
| 6 | 新電腦 | 安裝 Python 3.12，建立 venv | 約 5 分鐘（需連網） |
| 7 | 新電腦 | 輸出最終檔並比對 | 約 1 分鐘 |
| 8 | 新電腦 | （建議）在驗證資料夾從原始資料完整重現 | 約 40 分鐘 |
| 9 | 新電腦 | 還原 Claude Code 的記憶 | 1 分鐘 |

---

## 4. 每一步的指令

### 第 1 步：打包（原電腦）

zip 已做好。只有當來源資料夾又有改動（例如新的提交檔或程式修改）時才需要重做：

```powershell
cd "C:\Users\v7i7c\OneDrive\桌面\meter_anomaly"
powershell -ExecutionPolicy Bypass -File .\pack_for_desktop.ps1 -Full
```

最後一行會印出 zip 的路徑、大小與 SHA-256，同時在 zip 旁邊寫出 `meter_anomaly_transfer.zip.sha256`（內容就是這個值）。打包前確認沒有訓練程式還在跑：工作管理員裡沒有 `python.exe`。

### 第 2 步：搬運

```powershell
Copy-Item "C:\Users\v7i7c\meter_anomaly_transfer.zip", "C:\Users\v7i7c\meter_anomaly_transfer.zip.sha256" "E:\"
```

**兩個檔案都要帶**：zip 本身，以及記錄它 SHA-256 的 `.sha256` 小檔。

- zip 超過 4 GB，**FAT32 格式的隨身碟放不下**。要檢查格式，在檔案總管對磁碟按右鍵 →「內容」→「檔案系統」，必須是 exFAT 或 NTFS。
- 也可以用雲端硬碟傳送；不要只靠 OneDrive 同步整個專案資料夾。

在新電腦上把 zip 複製到本機硬碟（隨身裝置上直接解壓較慢）：

```powershell
Copy-Item "E:\meter_anomaly_transfer.zip", "E:\meter_anomaly_transfer.zip.sha256" "$env:USERPROFILE\Downloads\"
```

### 第 3 步：核對 zip（新電腦）

```powershell
$zip = "$env:USERPROFILE\Downloads\meter_anomaly_transfer.zip"
$expected = (Get-Content "$zip.sha256").Split(" ")[0]
$actual = (Get-FileHash $zip -Algorithm SHA256).Hash
if ($actual -eq $expected) { "zip OK" } else { "zip DAMAGED: $actual vs $expected" }
```

要印出 `zip OK`；出現 `zip DAMAGED` 就重新複製。

### 第 4 步：解壓

```powershell
New-Item -ItemType Directory -Force "C:\work\meter_anomaly" | Out-Null
& "$env:SystemRoot\System32\tar.exe" -xf "$env:USERPROFILE\Downloads\meter_anomaly_transfer.zip" -C "C:\work\meter_anomaly"
```

- 這裡寫完整路徑，是為了確定用到 Windows 內建的 tar。若安裝 Git 時選了「把 Unix 工具加入 PATH」，只打 `tar` 會叫到 Git 的版本而失敗。
- Windows 內建的 tar 能處理大於 4 GB 的 zip，比檔案總管的「解壓縮全部」快很多。
- 解壓後應看到 `C:\work\meter_anomaly\README.md`、`src\`、`data\` 等，不要多一層資料夾。

### 第 5 步：逐檔驗證

```powershell
cd "C:\work\meter_anomaly"
powershell -ExecutionPolicy Bypass -File .\verify_transfer.ps1
```

- 最後一行要是 `OK: all 1658 files match MANIFEST.sha256`。
- 若有 `MISSING` 或 `CHANGED`，重做第 4 步；仍失敗就重做第 2 步。
- 有安裝 git 時會一併執行 `git fsck`。它可能印出幾行 `dangling blob ...` 或 `dangling tree ...`，那是 git 尚未清理的暫存物件，不是錯誤。

### 第 6 步：建立 Python 環境

1. 安裝 **Python 3.12**，擇一即可：
   - `py install 3.12`（新電腦已有 Python 安裝管理員時）
   - 從 python.org 下載 Python 3.12.x 的 Windows installer (64-bit)。安裝時勾選「py launcher」。
2. 確認裝好了：

   ```powershell
   py -3.12 --version          # 應顯示 Python 3.12.x
   ```

3. 建立環境：

   ```powershell
   cd "C:\work\meter_anomaly"
   powershell -ExecutionPolicy Bypass -File .\setup_desktop.ps1
   ```

   它會依序：
   - 在 `$env:USERPROFILE\venvs\meter` 建立 venv
   - 安裝 `requirements-lock.txt` 的確切版本
   - 測試套件能否載入（失敗會自動重試 5 次）
   - 執行 9 個單元測試

   最後一行要是 `Environment ready: C:\Users\<使用者名稱>\venvs\meter\Scripts\python.exe`。

- 想把 venv 放在別處，加 `-Venv "D:\venvs\meter"`；之後執行 `run_final.ps1` 時要加 `-Py "D:\venvs\meter\Scripts\python.exe"`。
- 不需要 GPU。`torch` 只有 `src\seq_nn.py` 用到，不在最終流程中，所以沒有放進鎖定清單。

### 第 7 步：輸出最終檔並比對

```powershell
cd "C:\work\meter_anomaly"
powershell -ExecutionPolicy Bypass -File .\run_final.ps1
Get-Content .\submissions\sub_rep_th34_bc_mag.json
```

- 因為 cache 和 outputs 都帶過來了，訓練步驟會被跳過，只重新輸出最終檔。
- 檢查 JSON：`sha256` 應為 `0638ea811e533afceca392d05d56e7de703c928e3054ebc338f4b269ce810425`，`vs_reference.differ` 應為 `0`。
- 這一步確認的是「新電腦的 Python 環境讀得懂這些檔案」，**不是**重新訓練。

### 第 8 步：（建議）完整重現

競賽要求結果可重現，這一步證明新電腦能只靠原始 CSV 做出同一個檔案。**請在驗證資料夾做**，不要在工作資料夾加 `-Force`：`-Force` 會刪掉並重建工作資料夾裡的 cache 和部分 outputs。

```powershell
$src = "C:\work\meter_anomaly"
$t   = "C:\work\meter_verify"
New-Item -ItemType Directory -Force "$t\submissions" | Out-Null
Copy-Item -Recurse "$src\data", "$src\src" $t
Copy-Item "$src\run_final.ps1" $t
Copy-Item -Recurse "$src\submissions\reference" "$t\submissions\"
powershell -ExecutionPolicy Bypass -File "$t\run_final.ps1"
Get-Content "$t\submissions\sub_rep_th34_bc_mag.json"
```

- 原電腦（8 核筆電）實測 40 分鐘：逐列模型 9 分鐘、50 個段落模型 23 分鐘。峰值記憶體約 11 GB，請先關掉瀏覽器等大型程式。
- 成功的標準與第 7 步相同：`differ` 為 0（或見第 6 節）。
- 確認後可以刪除：`Remove-Item -Recurse -Force "C:\work\meter_verify"`。

### 第 9 步：還原 Claude Code 的記憶

Claude Code 的專案記憶不在專案資料夾裡，而在 `$env:USERPROFILE\.claude\projects\<由專案路徑換算的名稱>\memory\`。換算規則是把路徑中的非英數字元換成 `-`，例如 `C:\work\meter_anomaly` 會是類似 `c--work-meter-anomaly` 的名稱（磁碟代號的大小寫可能不同）。打包時已把記憶複製到 `docs\claude_memory\`。

1. 在 VS Code 開啟 `C:\work\meter_anomaly`，啟動 Claude Code 並送出任一訊息，讓它建立專案資料夾。
2. 找出剛建立的資料夾並複製記憶：

   ```powershell
   $p = Get-ChildItem "$env:USERPROFILE\.claude\projects" -Directory |
        Where-Object Name -like "*meter-anomaly" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
   New-Item -ItemType Directory -Force "$($p.FullName)\memory" | Out-Null
   Copy-Item "C:\work\meter_anomaly\docs\claude_memory\*.md" "$($p.FullName)\memory\"
   ```

3. 若接手的是另一個人的 Claude Code，或不想複製記憶，就在第一則訊息請它「先讀 docs/MIGRATION.md 第 7 節、README.md 與 docs/claude_memory/」，效果相同。

---

## 5. 給接手者（人或 Claude Code）的交接摘要

### 5.1 現況

- 任務：建築電表每小時讀數的異常偵測（binary F1）。訓練與測試的建築完全不重疊（訓練是偶數 building_id，測試是奇數），Public 是按建築切分的。
- 最終流程，即 `run_final.ps1`：
  1. 逐列 LightGBM `row42`：佔 10% 權重，另外負責單點列。
  2. 段落模型：連續相同讀數視為一段，一段一個樣本。5 套建築分折（42、137、7、2024、99）× 5 折 × 種子 17／1，共 50 個 LightGBM 模型，固定 900 輪。test 用 50 個模型的平均。
  3. 後處理：低值段平滑 0.15；規則 A（確定性零值段規則，訓練上精確率 1.000）；規則 B（同站同小時事件）；規則 C（卡值段的第一列，依站別慣例）；量級規則（讀數超過同表種其他序列最大值 10 倍）。
  4. 門檻 0.34。
- 誠實的 OOF：5 套分折、固定門檻時平均約 0.958（標準差 0.008）。舊文件中的 0.968 是最幸運的一套分折。
- Public 歷程：0.94303 → 0.94655 → 0.94744（規則 B+C）→ **0.94973**（門檻 0.34）。

### 5.2 採用新改動的規則（已登記，請沿用）

1. 在 5 套分折都比較，報平均與標準差；只在分折 42／137 調過的設定，要在 7／2024／99 重測。
2. 同時報「全部資料」與「排除 1022/m1」的 F1。這條序列有 5,983 列，一條就能讓 F1 變動 0.011。
3. 錯誤變化的序列層級有效樣本數（Kish n_eff）≥ 10，而且去掉增益最大的 2 條序列後不退步。
4. 用同一門檻比較，不要各自取最佳門檻。
5. 用 Public 探測前，先寫下判讀規則；只探測類別層級（涵蓋很多序列）的改動。單一建築的探測對 Private 沒有資訊。

### 5.3 已試過、沒有用的方向（不要重做）

- LightGBM 參數搜尋（18 組）、挑種子、XGBoost／CatBoost／ExtraTrees 混合、Caruana 集成選擇
- 各種標籤衍生特徵（殘差 TE、段型態 TE、規則 A2 重訓）、建築平衡權重、TE 平滑、標籤清理
- 單點列獨立門檻、逐列模型改固定輪數、序列內合併、中斷區塊合併

細節與數字在 `README.md` 和 `docs\research_*.md`（最新是 `research_20261122_params.md`）。

### 5.4 還可以做的方向

1. 用新基準重建 long_neg 類別探測：`src\probe_classes.py make --base submissions\sub_rep_th34_bc_mag.csv --out-dir <資料夾>`，判讀規則見 `docs\research_20261118_inference.md`。
2. 找「列級、跨建築一致」的確定性標註慣例，像規則 B、C 那樣，並以 5.2 的規則驗證。候選：站 2／13 長度 12–47 的零值段判正常（5 套分折都為正，但 n_eff 只有 5–7，尚未採用）。
3. 剩餘錯誤的 65% 在 5 套分折都錯，是逐序列的標註慣例；模型容量或參數處理不了。

### 5.5 競賽規則（必須遵守）

- 只使用 Competition Data 頁的 5 個檔案（`data\`）；**不得使用任何外部資料**（天氣、公開能源資料集等）。
- 不得嘗試辨識建築、站點、設備或資料來源，也不得重建原始資料集；報告中不要把資料歸因到任何具名的外部資料集。
- 公開的理論、方法、工具可用，需註明出處。
- 結果必須可重現：改動最終流程時，要同步更新 `run_final.ps1`，並按第 8 步驗證。
- 每天 5 次提交；截止 **2026-12-11 23:59（台灣時間）**；最終要選 2 個檔案。目前建議 A = `sub_rep_th34_bc_mag.csv`，B = `sub_r900c_bc_mag.csv`。

### 5.6 開發約定（給 Claude Code）

- Python 一律用 venv：`& "$env:USERPROFILE\venvs\meter\Scripts\python.exe" -X utf8 ...`。`-X utf8` 是必要的，因為主控台編碼是 cp950。
- 從工作資料夾根目錄執行，並設定 `$env:PYTHONPATH = "src"`。從 `src\` 內執行會找不到 `cache\`。
- 單元測試：`& $py -m unittest src/test_rules.py src/test_subrun.py`。
- 研究腳本可以續跑：已存在的輸出會跳過。長時間訓練請放到背景，並先確認沒有重複的 `python.exe` 在跑。
- 記憶體約 16 GB 時，逐列模型（約 11 GB）不要與其他訓練同時跑。
- Claude Code 的 Bash 工具是 Git Bash，裡面的 `tar` 是 Git 的版本；打包或解壓請用 PowerShell，或寫明 `C:\Windows\System32\tar.exe`。
- 一律不上傳任何東西；提交到 Kaggle 由人操作。

---

## 6. 結果不完全相同時

- LightGBM 的浮點加總順序可能因 CPU 不同而改變。程式中的執行緒數是固定的（段落模型 12、逐列模型 16），**不要改**，即使新電腦核心數較多。
- 門檻 0.34 附近 ±0.01 內有 426 列；若不同 CPU 造成差異，會集中在這些列。差幾十列以內不影響結論。
- 差上千列時，依序檢查：
  1. 第 5 步的驗證是否為 OK
  2. `& "$env:USERPROFILE\venvs\meter\Scripts\python.exe" -m pip freeze` 的輸出是否與 `requirements-lock.txt` 相同
  3. Python 版本是否為 3.12

## 7. 常見問題

| 狀況 | 處理 |
|---|---|
| 執行 `.ps1` 時出現「因為這個系統上已停用指令碼執行」 | 用本文的 `powershell -ExecutionPolicy Bypass -File ...` 寫法 |
| `py` 不是可辨識的命令 | Python 安裝時沒勾 py launcher；重新安裝並勾選，或用 `setup_desktop.ps1` 前改用完整路徑 |
| 「應用程式控制原則已封鎖此檔案」（DLL 載入失敗） | Smart App Control 的暫時性阻擋，原電腦也發生過，重試即可。**不要關閉 Smart App Control**，關閉後無法再打開。持續發生時，刪除 venv 資料夾後重跑第 6 步 |
| `tar: Cannot connect to C: resolve failed` | 叫到了 Git 的 tar；改用完整路徑 `& "$env:SystemRoot\System32\tar.exe" ...`（第 4 步的寫法） |
| 記憶體不足、電腦變很慢 | 關掉瀏覽器等程式；第 8 步需要約 11 GB |
| 舊研究腳本重算特徵 | 部分舊腳本用「檔案路徑＋修改時間」判斷快取，解壓後會重算一次，結果相同，只是多花時間；`run_final.ps1` 不受影響 |

**新電腦確認一切正常之前，不要刪除原電腦上的專案與 zip。**

## 8. 檔案地圖

| 路徑 | 內容 |
|---|---|
| `run_final.ps1` | 由 `data\` 一鍵重建最終提交（已存在的步驟會跳過；`-Force` 全部重做） |
| `setup_desktop.ps1` | 建立 venv、安裝鎖定版本、測試 |
| `pack_for_desktop.ps1` | 打包（`-Full` 為整個專案）並產生 `MANIFEST.sha256` |
| `verify_transfer.ps1` | 依 `MANIFEST.sha256` 逐檔驗證 |
| `requirements-lock.txt` | 完整鎖定的套件版本（Python 3.12.10） |
| `src\param_audit.py` | 段落特徵、5 套分折的 TE、50 個段落模型 |
| `src\export_rep.py` | 平均預測 → 規則 A／B／C、量級規則、門檻 0.34 → 提交檔 |
| `src\subrun_rules.py`、`src\event_rule.py`、`src\rule_features.py`、`src\magnitude_rule.py` | 各項規則 |
| `submissions\reference\` | 原電腦產生的最終檔，供比對 |
| `docs\research_*.md` | 各輪研究報告；最新是 `research_20261122_params.md` |
| `docs\claude_memory\` | Claude Code 專案記憶的副本 |
| `README.md` | 研究紀錄總覽（最新在最上面） |
