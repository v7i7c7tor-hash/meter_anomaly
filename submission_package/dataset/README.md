# 資料（本資料夾不含資料）

競賽資料不得再散布，所以這裡不放任何資料檔。請從 Kaggle 競賽頁面的 **Competition Data**（Data 分頁）下載下列 5 個檔案，**放到 `submission_package\data\`**（不是本 `dataset\` 資料夾）。`run_final.ps1` 與 `src\convert.py` 寫死讀取 `data\`，缺任何一個檔案會在一開始就停下並提示。

| 檔案 | 大小（bytes） | 欄位 | 用途 |
|---|---:|---|---|
| `training_set.csv` | 141,963,560 | building_id, meter, timestamp, meter_reading, anomaly | 訓練資料與標籤（4,006,232 列） |
| `test_set.csv` | 165,122,173 | row_id, building_id, meter, timestamp, meter_reading | 測試資料（3,999,646 列） |
| `building_data.csv` | 21,298 | site_id, building_id, primary_use, square_feet, year_built, floor_count | 建築屬性 |
| `site_data.csv` | 7,450,075 | site_id, timestamp, air_temperature, cloud_coverage, dew_temperature, precip_depth_1_hr, sea_level_pressure, wind_direction, wind_speed | 站點天氣（只用競賽提供的這份，沒有外部天氣） |
| `sample_submission.csv` | 38,885,365 | row_id, anomaly | 提交格式；`src\export_rep.py` 用它檢查 row_id 是否完全對齊 |

大小是原專案 `data\` 內檔案的實際大小（2026-12-11 查得），可用來確認下載完整。

放好之後的目錄：

```
submission_package\
  data\
    training_set.csv
    test_set.csv
    building_data.csv
    site_data.csv
    sample_submission.csv
  src\
  run_final.ps1
  ...
```

除了這 5 個檔案，流程不使用任何其他資料，也不連網。
