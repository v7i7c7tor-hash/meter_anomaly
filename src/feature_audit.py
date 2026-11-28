"""What does the run model rely on, and does that reliance differ between OOF and test?

Fixed-900-round "regularized" fold models (seed 17, same features / folds as rounds_study.py):
  * gain importance per feature FAMILY and fold (stability across folds);
  * TreeSHAP contributions (LightGBM pred_contrib, logit units) for decision-relevant runs
    (non-rule runs with p >= 0.05): OOF runs from their own fold model, test runs averaged over the
    five fold models;
  * per family, the row-weighted share of positives that are DRIVEN by the family (above the threshold
    only because of its contribution) and of negatives SUPPRESSED by it (below the threshold only because
    of it), on OOF and on test, plus the OOF precision / positive rate of those decisions.
A family whose driven / suppressed share is much larger on test than on OOF is a suspect for the
systematic OOF -> test gap (docs/research_20261118_critique.md).

Competition data only; nothing is uploaded.
"""
import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from context_features import NAMES as CONTEXT_NAMES
from explore_robust import Data, params_for
from regime_features import NAMES as REGIME_NAMES
from rule_features import NAMES as RULE_NAMES
from train_runs import log

CAL = {"hour", "dow", "month", "doy", "is_we", "s_t0", "s_t1", "t_from_start", "t_to_end", "idx", "run_doy0",
       "run_doy1", "lseg_doy0", "lseg_doy1", "z_from_start", "z_to_end"}
META = {"site_id", "year_built", "floor_count", "use_id", "log_sqft", "b_s_nm", "b_has_e"}
XMETER = {"b_nm", "b_ozero", "b_olong", "b_oflat", "e_zero", "e_lrn", "e_runlen", "e_dev25", "e_rz169"}
WEATHER = {"air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr", "sea_level_pressure",
           "wind_speed", "t_day", "t_168", "t_720", "t_720_rel", "t_168_rel", "run_temp", "run_temp_rel",
           "tprof_lr", "tprof_zero", "tprof_n", "s_tcorr", "s_warm_cold", "s_zero_warm", "s_zero_cold", "dev_tprof",
           "tprof_lr_n", "run_tprof_zero", "run_tprof_lr_n", "lseg_temp_rel", "lseg_temp", "exp_lr", "exp_n",
           "exp_pk", "res_exp", "res_exp168", "run_exp_n", "run_exp_pk", "run_res_exp", "lseg_exp_n", "lseg_exp_pk"}
STRUCT = {"is_zero", "flat", "run_len", "run_pos", "run_rpos", "run_frac", "long24", "long6", "run_before",
          "run_after", "low", "glow", "gap_p", "gap_n", "run_bw_max", "run_fw_max", "run_ctx_lvl", "run_ctx_lvl720",
          "run_jump_b", "run_jump_a", "nl_after", "nl_before", "bwz720", "fwz720", "bwz168", "fwz168"}


def family(name):
    if name.startswith("te_"):
        return "target_encoding"
    if name in RULE_NAMES:
        return "rule_A_and_peers"
    if name in CONTEXT_NAMES:
        return "context"
    if name in REGIME_NAMES:
        return "regime"
    if name in CAL:
        return "calendar_position"
    if name in META:
        return "building_site_meta"
    if name in XMETER:
        return "cross_meter"
    if name in WEATHER:
        return "weather_expected"
    if name.startswith(("smt_", "st_")) or name in {"lseg_smt_zero", "run_smt_zero", "run_st_zero"}:
        return "cross_site_labelfree"
    if name.startswith("s_"):
        return "series_stats"
    if name in STRUCT or name.startswith(("run_bw", "run_fw", "lseg_")):
        return "run_zero_structure"
    if name == "meter":
        return "meter"
    return "level_rolling"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/feature_audit42"))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--rounds", type=int, default=900)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--th", type=float, default=0.2387)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    D = Data(args.cache, 42)
    Xt = D.X_test()
    fams = sorted({family(n) for n in D.names})
    fi = np.array([fams.index(family(n)) for n in D.names])
    ra_te = D.feat["rule_te"][:, 0] > 0
    L_te = D.d["len_te"][D.d["sel_te"]].astype(float)
    gain = np.zeros((5, len(fams)))
    oof = np.zeros(len(D.y))
    contrib_oof = {}
    test_p = np.zeros(len(Xt))
    models = []
    for k in range(5):
        X = D.X(D.d["te_folds"][k])
        tr, va = np.where(D.fold != k)[0], np.where(D.fold == k)[0]
        bst = lgb.train(params_for(args.seed, args.threads),
                        lgb.Dataset(X[tr], label=D.y[tr], weight=D.w[tr], feature_name=D.names,
                                    categorical_feature=D.cat, free_raw_data=True), num_boost_round=args.rounds)
        g = bst.feature_importance("gain")
        gain[k] = np.bincount(fi, weights=g, minlength=len(fams)) / g.sum()
        oof[va] = bst.predict(X[va])
        sel = va[(oof[va] >= .05) & ~D.ra[va]]
        c = bst.predict(X[sel], pred_contrib=True)
        contrib_oof.update(dict(zip(sel.tolist(), c)))
        test_p += bst.predict(Xt) / 5
        models.append(bst)
        del X
        gc.collect()
        log(f"fold {k}: {len(sel)} OOF runs explained")
    sel_te = np.where((test_p >= .05) & ~ra_te)[0]
    c_te = np.mean([m.predict(Xt[sel_te], pred_contrib=True) for m in models], axis=0)
    idx_oof = np.array(sorted(contrib_oof))
    c_oof = np.array([contrib_oof[i] for i in idx_oof])
    logit_th = np.log(args.th / (1 - args.th))

    def fam_sum(c):
        return np.stack([c[:, :-1][:, fi == j].sum(axis=1) for j in range(len(fams))], axis=1)

    F_oof, F_te = fam_sum(c_oof), fam_sum(c_te)
    z_oof, z_te = c_oof.sum(axis=1), c_te.sum(axis=1)
    w_oof, w_te = D.L[idx_oof], L_te[sel_te]
    y_oof = D.y[idx_oof]
    pos_oof, pos_te = z_oof >= logit_th, z_te >= logit_th
    report = dict(families=fams, gain_share_mean=gain.mean(axis=0).tolist(), gain_share_min=gain.min(axis=0).tolist(),
                  gain_share_max=gain.max(axis=0).tolist(), rows=dict(oof=float(w_oof.sum()), test=float(w_te.sum())),
                  positive_rows=dict(oof=float(w_oof[pos_oof].sum()), test=float(w_te[pos_te].sum())))
    print(f"explained runs: OOF {len(idx_oof):,} ({w_oof.sum():,.0f} rows), test {len(sel_te):,} ({w_te.sum():,.0f} rows)")
    print(f"positive rows among them: OOF {w_oof[pos_oof].sum():,.0f}, test {w_te[pos_te].sum():,.0f}")
    print(f"{'family':22s} gain% (min-max)   | mean contrib on positives OOF/test | driven% OOF/test (OOF prec) "
          f"| suppressed% OOF/test (OOF pos-rate)")
    fam_rep = {}
    for j, f in enumerate(fams):
        drv_o = pos_oof & (z_oof - F_oof[:, j] < logit_th)
        drv_t = pos_te & (z_te - F_te[:, j] < logit_th)
        sup_o = ~pos_oof & (z_oof - F_oof[:, j] >= logit_th)
        sup_t = ~pos_te & (z_te - F_te[:, j] >= logit_th)
        r = dict(
            gain=gain[:, j].mean(), mean_contrib_pos_oof=np.average(F_oof[pos_oof, j], weights=w_oof[pos_oof]),
            mean_contrib_pos_test=np.average(F_te[pos_te, j], weights=w_te[pos_te]),
            driven_share_oof=w_oof[drv_o].sum() / w_oof[pos_oof].sum(), driven_share_test=w_te[drv_t].sum() / w_te[pos_te].sum(),
            driven_precision_oof=float(np.average(y_oof[drv_o], weights=w_oof[drv_o])) if drv_o.any() else None,
            suppressed_rows_oof=float(w_oof[sup_o].sum()), suppressed_rows_test=float(w_te[sup_t].sum()),
            suppressed_posrate_oof=float(np.average(y_oof[sup_o], weights=w_oof[sup_o])) if sup_o.any() else None)
        fam_rep[f] = r
        print(f"{f:22s} {100 * r['gain']:5.1f} ({100 * gain[:, j].min():4.1f}-{100 * gain[:, j].max():4.1f}) | "
              f"{r['mean_contrib_pos_oof']:+.2f} / {r['mean_contrib_pos_test']:+.2f} | "
              f"{100 * r['driven_share_oof']:4.1f} / {100 * r['driven_share_test']:4.1f} "
              f"({r['driven_precision_oof'] if r['driven_precision_oof'] is None else round(r['driven_precision_oof'], 3)}) | "
              f"{r['suppressed_rows_oof']:8,.0f} / {r['suppressed_rows_test']:8,.0f} "
              f"({r['suppressed_posrate_oof'] if r['suppressed_posrate_oof'] is None else round(r['suppressed_posrate_oof'], 3)})",
              flush=True)
    report["families_detail"] = fam_rep
    # top single features by mean |contribution| on test positives vs OOF positives
    a_o = np.average(np.abs(c_oof[pos_oof, :-1]), axis=0, weights=w_oof[pos_oof])
    a_t = np.average(np.abs(c_te[pos_te, :-1]), axis=0, weights=w_te[pos_te])
    top = np.argsort(-(a_o + a_t))[:25]
    report["top_features"] = [dict(name=D.names[i], family=family(D.names[i]), abs_contrib_pos_oof=float(a_o[i]),
                                   abs_contrib_pos_test=float(a_t[i])) for i in top]
    print("top features by mean |contribution| on positives (OOF / test):")
    print("  " + "; ".join(f"{D.names[i]} {a_o[i]:.2f}/{a_t[i]:.2f}" for i in top))
    (args.out / "audit.json").write_text(json.dumps(report, indent=2, default=float))
    np.save(args.out / "test_p_run.npy", test_p.astype(np.float32))
    np.save(args.out / "oof_p_run.npy", oof.astype(np.float32))


if __name__ == "__main__":
    main()
