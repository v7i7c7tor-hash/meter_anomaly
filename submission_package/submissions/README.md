# 提交檔清單（只記檔名、commit 與 SHA-256，不複製大檔）

每個提交檔 38,885,365 bytes，太大，不放進本 package。檔案都在原專案的 git 中（「收錄 commit」= 該檔第一次進入 git 的 commit）。

- SHA-256 是 2026-12-11 對原專案磁碟上的檔案計算的（`sha256sum`）。
- 「json 記錄」欄：該檔產生時寫在旁邊 `.json` 的 SHA-256；有記錄的都與現在的檔案相同。沒有 json 的檔案，現在的檔案是否就是當時上傳的位元組，未找到紀錄。
- Public 分數的來源見 `docs/report/實驗紀錄.md` 的對應 id。

## 最終提交

| 檔案 | 收錄 commit | SHA-256 | Public |
|---|---|---|---|
| `submissions/sub_rep_th34_bc_mag.csv`（**最終 A**） | `cae703cbc527f7a0463e75d6b52632044014ad80` | `0638ea811e533afceca392d05d56e7de703c928e3054ebc338f4b269ce810425` | 0.94973 |
| `submissions/probe_rep_th34.csv`（同一個檔案，當時以探測名稱上傳） | 同上 | 同上 | 0.94973 |
| `submissions/reference/sub_rep_th34_bc_mag.csv`（比對用參考副本） | 同上 | 同上 | — |
| `submissions/sub_r900c_bc_mag.csv`（建議的備選 B，閾值 0.2387） | 同上 | `a9ff00929dc2a9108627d48cacfbcce9a1c34b27cfcd3158d8d4da2aa4645c71` | 0.94744 |

最終檔的其他資訊（`submissions/sub_rep_th34_bc_mag.json`）：3,999,646 列、253,271 列判異常、閾值 0.34、50 個段落模型；與參考檔 0 列差異；閾值 ±0.01 內有 426 列。

Kaggle 上實際勾選的 2 個最終提交：未找到紀錄（文件只有建議 A／B，`docs/MIGRATION.md` §5.5）。

## 其他有 Public 分數的提交（時間順序）

| id | 檔案 | 收錄 commit | SHA-256 | json 記錄 | Public |
|---|---|---|---|---|---|
| E007 | `submission.csv`（專案根目錄） | `0782d32` | `b4004bfc9e541c4d5dac0a0ae670766b33cbaa73868050142ae161725573dddb` | 無 json | 0.85875 |
| E008 | `submissions/sub_base.csv` | `cae703c` | `d69e2a9452d355dbf294c945c161723d31d3138f76c2f7c5c61a8cf6c520bd01` | 無 json | 0.86280 |
| E009 | `submissions/sub_th025.csv` | `cae703c` | `8496ca5aa73501b23f41a21afac0e9feb810e48493e6a2f9478db8f18cdfcecb` | 無 json | 0.85690 |
| E009 | `submissions/sub_th065.csv` | `cae703c` | `8a3901bff060cbf46ea6c2957169b5ead21a6b3e36a6e24f51b1cc907e7288f0` | 無 json | 0.83989 |
| E010 | `submissions/sub_gen.csv` | `cae703c` | `18e4c3c67e4e8aaed64e8446bd1f002142d8c1a89e564591ccf4ccee0eb8e109` | 無 json | 0.84893 |
| E011 | `submissions/sub_ens2.csv` | `cae703c` | `0a696a52f7aee7c18a8ba0bd801bdfd624cbb0c6432aadd0f73900f56d8004d6` | 無 json | 0.86248 |
| E012 | `submissions/probe_dead0.csv` | `cae703c` | `6718f66e48bd891489ed009d33d7e514950be90125d595bbb3bde6769212535f` | 無 json | 0.77214 |
| E013 | `submissions/sub_row.csv` | `cae703c` | `c2c7643db7bc5289019c15c5d40416c0e799d76317f1a91fe4474ef37fca9030` | 無 json | 0.85965 |
| E014 | `submissions/probe_all1.csv` | `cae703c` | `f42369b1b42afb013927abb6a7fe9624746d4e32c1de1b0ce2c9f30ec8a6d7dd` | 無 json | 0.13074 |
| E015 | `submissions/sub_research.csv` | `cae703c` | `bad57ead08c20361eb96d05c8a8ca7d798645a607aa10c6fbbbcb57162e87e40` | 相同 | 0.86378 |
| E016 | `submissions/sub_research_extra.csv` | `cae703c` | `5b90e468728b74cae9c8167d980289376f8fb076830be0a08dce76738df185e6` | 相同 | 0.85978 |
| E022 | `submissions/sub_research_ruleA.csv` | `cae703c` | `829a4d3a04df67e10a4af28acf8555f0c0e4af6ac72ecd7465b785488ad2e63d` | 無 json | 0.90600 |
| E023 | `submissions/sub_rules2.csv` | `cae703c` | `0ed2025c4733c8d4612771fc42b656155718033621c83fea16c79f028b90881c` | 相同 | 0.92863 |
| E024 | `submissions/probe_rules2_mag.csv` | `cae703c` | `525976e89b8a222d59e3a91e81b4580d2ec4670b3bb338004314769601415b49` | 無 json | 0.94016 |
| E025 | `submissions/probe_mag1_m3.csv` | `cae703c` | `9d6bc437356ff30384b1efb4203adf1659338f3e727039004cbf258bf58af60a` | 無 json | 0.93288 |
| E027 | `submissions/sub_reg_mag.csv` | `cae703c` | `4d7da49d5fa866d0215ef607466d87fb0fb44f3aa3180e61ced3793aa5305e94` | 無 json | 0.94303 |
| E030 | `submissions/sub_r900c_mag.csv` | `cae703c` | `8b2199728ebc41736aac3680c600f836e5ed4d3be4eec5f6702e3cfa6d897b9d` | 相同 | 0.94655 |
| E033 | `submissions/sub_r900c_bc_mag.csv` | `cae703c` | `a9ff00929dc2a9108627d48cacfbcce9a1c34b27cfcd3158d8d4da2aa4645c71` | 相同 | 0.94744 |

驗證方式（PowerShell，在原專案根目錄）：

```powershell
Get-FileHash submissions\sub_rep_th34_bc_mag.csv -Algorithm SHA256
```
