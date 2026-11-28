# Reproduce the 2026-11-16 architecture audit and candidate submission.
param(
    [string]$Py = "$env:USERPROFILE\venvs\meter\Scripts\python.exe",
    [string]$Cache = (Join-Path $PSScriptRoot "cache"),
    [string]$Out = (Join-Path $PSScriptRoot "outputs"),
    [string[]]$Members = @("control", "balanced", "shallow")
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
function Run([string[]]$a) {
    & $Py -X utf8 @a
    if ($LASTEXITCODE -ne 0) { throw "Failed: $a" }
}
Run @("-m", "unittest", "discover", "-s", "src", "-p", "test_*.py")
Run @("src/convert.py", $Cache)
Run @("src/features.py", $Cache)
Run @("src/audit_shift.py", "--cache", $Cache, "--out", "$Out/shift_audit.json")
Run @("src/train.py", "--cache", $Cache, "--out", "$Out/row42", "--tag", "row42",
      "--rounds", "2200", "--patience", "150", "--leaves", "63", "--min-leaf", "300")
$drop = "pk169,pk721,q721,bw720_n,fw720_n,te_smmz,te_smmz_n," +
        "exp_lr,exp_n,exp_pk,res_exp,res_exp168,run_exp_n,run_exp_pk,run_res_exp,lseg_exp_n,lseg_exp_pk"
Run @("src/train.py", "--cache", $Cache, "--out", "$Out/v2b", "--tag", "v2b", "--drop", $drop)
Run @("src/research_runs.py", "--cache", $Cache, "--out", "$Out/research42", "--predict",
      "--configs", "control", "regularized", "length075", "length1", "balanced", "extra", "shallow",
      "structural", "structural075", "xgb")
Run @("src/research_runs.py", "--cache", $Cache, "--out", "$Out/research42", "--predict", "--threads", "4",
      "--configs", "peer", "peer075", "f1stop", "f1struct")
Run @("src/research_runs.py", "--cache", $Cache, "--out", "$Out/research137", "--seed", "137", "--threads", "4",
      "--configs", "control", "length075", "structural", "peer", "balanced", "f1stop")
Run (@("src/evaluate_research.py", "--cache", $Cache, "--research", "$Out/research42",
       "--row", "$Out/v2b", "--row-tag", "v2b", "--out", "submissions/sub_research.csv", "--members") + $Members)
Run @("src/evaluate_research.py", "--cache", $Cache, "--research", "$Out/research42",
      "--row", "$Out/v2b", "--row-tag", "v2b", "--out", "submissions/sub_research_extra.csv", "--members", "extra")
Run @("src/report_research.py", "--result", "submissions/sub_research.json", "--outputs", $Out)

# 2026-11-17: deterministic zero-run rule (rule A) + rule features, 3 configs x 4 model seeds
Run @("src/rule_features.py", "--cache", $Cache, "--verify")
$ruleConfigs = @("rules_feat", "rules_feat_bal", "rules_feat_shallow")
foreach ($ms in 17, 1, 2, 3) {
    Run (@("src/research_runs.py", "--cache", $Cache, "--out", "$Out/rules42", "--predict",
           "--model-seed", "$ms", "--configs") + $ruleConfigs)
}
$ruleMembers = @()
foreach ($c in $ruleConfigs) { $ruleMembers += @($c, "${c}_ms1", "${c}_ms2", "${c}_ms3") }
Run (@("src/evaluate_research.py", "--cache", $Cache, "--research", "$Out/rules42", "--row", "$Out/v2b",
       "--row-tag", "v2b", "--rule", "--out", "submissions/sub_rules.csv", "--members") + $ruleMembers)
Run @("src/probe_magnitude.py", $Cache, "submissions/sub_rules.csv", "submissions/probe_rules_mag.csv")

# 2026-11-17 round 8: XGBoost / CatBoost on the rule features; blend weights 12 LGB : 4 XGB : 2 Cat, row model 10%
Run @("src/research_runs.py", "--cache", $Cache, "--out", "$Out/rules42", "--predict", "--threads", "16",
      "--configs", "rules_xgb", "rules_cat")
$blend = $ruleMembers + @("rules_xgb", "rules_xgb", "rules_xgb", "rules_xgb", "rules_cat", "rules_cat")
Run (@("src/evaluate_research.py", "--cache", $Cache, "--research", "$Out/rules42", "--row", "$Out/v2b",
       "--row-tag", "v2b", "--rule", "--row-weight", "0.1", "--out", "submissions/sub_rules2.csv", "--members") + $blend)
Run @("src/probe_magnitude.py", $Cache, "submissions/sub_rules2.csv", "submissions/probe_rules2_mag.csv")
Push-Location src
Run @("robust_f1.py", "../$Cache", "../submissions/sub_research.oof.npy", "../submissions/sub_rules.oof.npy",
      "../submissions/sub_rules2.oof.npy")
Pop-Location
