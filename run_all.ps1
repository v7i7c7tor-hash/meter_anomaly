# End-to-end reproduction of submissions/sub_base.csv (and the threshold probes).
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Py <python.exe> -Cache <dir> -Out <dir>
# Total time on a 16-thread CPU: ~60 minutes. Peak RAM ~11 GB (row-level model).
param(
    [string]$Py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe",
    [string]$Cache = "$env:USERPROFILE\meter_cache",
    [string]$Out = "$env:USERPROFILE\meter_runs"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location (Join-Path $root "src")

# Feature generations: models trained before a feature group existed drop it again,
# which reproduces them exactly (column order of the remaining features is unchanged).
$EXP = "exp_lr,exp_n,exp_pk,res_exp,res_exp168,run_exp_n,run_exp_pk,run_res_exp,lseg_exp_n,lseg_exp_pk"
$LVL = "pk169,pk721,q721,bw720_n,fw720_n,te_smmz,te_smmz_n"
$GEN1 = "$LVL,$EXP"   # features of v2b / R
$GEN2 = $EXP          # features of v4 / R2 / RC

function Run([string[]]$a) {
    & $Py -X utf8 @a
    if ($LASTEXITCODE -ne 0) { throw "failed: $a" }
}

Run @("convert.py", $Cache)
Run @("features.py", $Cache)

# stage 1a: row-level LightGBM (5-fold grouped CV + final model + test predictions)
Run @("train.py", "--cache", $Cache, "--out", "$Out\v2b", "--tag", "v2b", "--drop", $GEN1)
Run @("train.py", "--cache", $Cache, "--out", "$Out\v4", "--tag", "v4", "--drop", $GEN2)

# stage 1b: run-level models (one sample per run of identical readings)
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\R", "--row-oof", "$Out\v2b,v2b", "--tag", "R",
      "--n-seeds", "3", "--alpha", "0.5", "--drop", $GEN1)
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\R2", "--row-oof", "$Out\v4,v4", "--tag", "R2",
      "--n-seeds", "3", "--alpha", "0.5", "--drop", $GEN2)
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\RC", "--row-oof", "$Out\v4,v4", "--tag", "RC",
      "--n-seeds", "2", "--alpha", "0.5", "--model", "cat", "--drop", $GEN2)
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\R3", "--row-oof", "$Out\v4,v4", "--tag", "R3",
      "--n-seeds", "3", "--alpha", "0.5")

# diversity / probe models: without target encoding, and without any site/building identity
$TE = "te_smt,te_smt_n,te_smtz,te_smtz_n,te_st,te_st_n,te_smd,te_smd_n,te_smdz,te_smdz_n,te_sd,te_sd_n,te_smmz,te_smmz_n"
$SITE = "month,doy,s_t0,s_t1,run_doy0,run_doy1,lseg_doy0,lseg_doy1,site_id,year_built,floor_count,use_id,log_sqft," +
        "smt_n,st_n,smt_zero,smt_long,smt_flat,smt_dev,smt_dev169,smt_spk,smt_lrn,st_zero,st_long,st_flat,st_dev," +
        "st_spk,lseg_smt_zero,run_smt_zero,run_st_zero,$TE"
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\RnoTE", "--row-oof", "$Out\v4,v4", "--tag", "RnoTE",
      "--n-seeds", "3", "--alpha", "0.5", "--drop", $TE)
Run @("train_runs.py", "--cache", $Cache, "--out", "$Out\Rgen", "--row-oof", "$Out\v4,v4", "--tag", "Rgen",
      "--n-seeds", "3", "--alpha", "0.5", "--drop", $SITE)

# ensemble + smoothing + electricity-zero rule; base = OOF-optimal threshold, plus two probes
$runs = @("$Out\R,R", "$Out\R2,R2", "$Out\R3,R3", "$Out\RC,RC", "$Out\v2b,v2b")
$common = @("--cache", $Cache, "--lseg-beta", "0.85", "--elec-rule", "--runs") + $runs
New-Item -ItemType Directory -Force (Join-Path $root "submissions") | Out-Null
Run (@("blend.py", "--out", (Join-Path $root "submissions\sub_base.csv")) + $common)
Run (@("blend.py", "--out", (Join-Path $root "submissions\sub_th065.csv"), "--threshold", "0.65") + $common)
Run (@("blend.py", "--out", (Join-Path $root "submissions\sub_th025.csv"), "--threshold", "0.25") + $common)

# structural probes and the more diverse ensemble (recommended)
$c0 = @("--cache", $Cache, "--lseg-beta", "0.85", "--elec-rule", "--runs")
Run (@("blend.py", "--out", (Join-Path $root "submissions\sub_gen.csv")) + $c0 + @("$Out\Rgen,Rgen"))
Run (@("blend.py", "--out", (Join-Path $root "submissions\sub_row.csv")) + $c0 + @("$Out\v2b,v2b", "$Out\v4,v4"))
Run (@("blend.py", "--out", (Join-Path $root "submissions\sub_ens2.csv")) + $c0 + $runs + @("$Out\Rgen,Rgen", "$Out\RnoTE,RnoTE"))

# category-level probe: mostly-zero (>=75% of the year) non-electric series -> normal
Run @("probe_dead.py", "--data", (Join-Path $root "data"), "--base", (Join-Path $root "submissions\sub_ens2.csv"),
      "--out", (Join-Path $root "submissions\probe_dead0.csv"))
