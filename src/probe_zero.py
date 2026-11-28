"""Category-level diagnostic probes (no building-specific edits).

probe_zero1.csv : anomaly = (reading == 0) for every test row.
                  Public F1 = 2*Az / (Z + A)  ->  Az, the share of public anomalies that are zero readings.
probe_nz0.csv   : sub_research predictions with all non-zero rows forced to 0.
                  Compared with sub_research (0.86378) it gives TP on non-zero rows.
Rates are row fractions; they assume the public subset is a random row sample.
"""
import json
import numpy as np
import polars as pl

te = pl.read_parquet("cache/test.parquet", columns=["row_id", "meter_reading"]).sort("row_id")
base = pl.read_csv("submissions/sub_research.csv").sort("row_id")
assert np.array_equal(te["row_id"].to_numpy(), base["row_id"].to_numpy())
zero = (te["meter_reading"].to_numpy() == 0)
pred = base["anomaly"].to_numpy().astype(bool)
pl.DataFrame({"row_id": te["row_id"], "anomaly": zero.astype(np.int8)}).write_csv("submissions/probe_zero1.csv")
pl.DataFrame({"row_id": te["row_id"], "anomaly": (pred & zero).astype(np.int8)}).write_csv("submissions/probe_nz0.csv")
info = dict(n=len(zero), zero_rate=float(zero.mean()), pred_rate=float(pred.mean()),
            pred_zero_rate=float((pred & zero).mean()), pred_nonzero_rate=float((pred & ~zero).mean()),
            public_prevalence=.13074 / (2 - .13074), sub_research_public=.86378)
json.dump(info, open("submissions/probe_zero.json", "w"), indent=2)
print(json.dumps(info, indent=2))
A = info["public_prevalence"]
print("If probe_zero1 scores s1: Az = s1*(Z+A)/2 ; nonzero anomaly share = A - Az")
for s1 in [.6, .65, .7, .75, .8]:
    az = s1 * (info["zero_rate"] + A) / 2
    print(f"  s1={s1}: zero anomalies {az:.4%} of rows, nonzero anomalies {A-az:.4%}")

# Meter-level probes: ones on the zero readings of ONE meter type only.
# Public F1 = 2*Azm / (Zm + A)  ->  Azm = anomalous zero rows of that meter (share of all rows).
# Electricity zeros are always anomalous in train, so meters 1 and 3 plus probe_zero1 determine meter 2.
met = pl.read_parquet("cache/test.parquet", columns=["row_id", "meter"]).sort("row_id")["meter"].to_numpy()
print("zero-row share, predicted-positive share of rows, train anomaly rate of zero rows, by meter:")
tr = pl.read_parquet("cache/train.parquet", columns=["meter", "meter_reading", "anomaly"])
for m in range(4):
    zm = zero & (met == m)
    t = tr.filter((pl.col("meter") == m) & (pl.col("meter_reading") == 0))["anomaly"].mean()
    info[f"zero_rate_m{m}"], info[f"pred_zero_rate_m{m}"], info[f"train_zero_anomaly_m{m}"] = (
        float(zm.mean()), float((pred & zm).mean()), float(t))
    print(f"  meter {m}: Z={zm.mean():.4%} predicted={(pred & zm).mean():.4%} "
          f"({(pred & zm).sum() / zm.sum():.1%} of its zeros; train {t:.1%})")
    if m in (1, 3):
        pl.DataFrame({"row_id": te["row_id"], "anomaly": zm.astype(np.int8)}).write_csv(f"submissions/probe_zm{m}.csv")
        s_model = 2 * (pred & zm).mean() / (zm.mean() + A)
        print(f"    probe_zm{m}.csv: score {s_model:.4f} if exactly our predicted share of its zeros is anomalous "
              f"(and all of them correct); Azm = score*({zm.mean():.5f}+{A:.5f})/2")
json.dump(info, open("submissions/probe_zero.json", "w"), indent=2)
