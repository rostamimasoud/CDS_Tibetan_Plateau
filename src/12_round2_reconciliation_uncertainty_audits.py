#!/usr/bin/env python3
"""
12_round2_reconciliation_uncertainty_audits.py
Rigorous empirical resolution of ALL Round-2 senior-reviewer comments on node04:
  R1 (Core #1 & #2): Full paired LOSO validation of NEE_raw (=NEE-anchored),
                     Reco_raw - GPP_raw, Legacy reconciled (1:1.4:1.2), Empirical-Diag
                     reconciled, and Full 3x3 Empirical-Covariance GLS reconciled:
                     - Empirical LOSO errors & 3x3 covariance of (NEE, GPP, Reco)
                     - Monthly extended (11-site) & strict (8-site) LOSO
                     - STRICT 12-month complete site-years (n=34 all, n=33 excl. Shuanghu)
                       & >=10-month site-years (n=44 all, n=43 excl. Shuanghu)
                     - Majority-class (all-sink) baseline accuracy, source recall,
                       sink specificity, balanced accuracy, Tanggula & Beiluhe means
                     - 25-yr regional budgets & weight-ratio sensitivity sweep + Wang2026 exclusion
  R2 (Core #3):      Joint empirical error propagation (Law of Total Variance, de-duplicated
                     transfer spread), inter-component covariance sensitivity (rho = -0.3..+0.5),
                     multi-window time-scale uncertainty propagation (1, 5, 10, 25 yr), and
                     explicit multi-scale LOSO 90%/95% PI coverage (monthly, strict 12-mo, >=10-mo).
  R3 (Core #4):      Unified uncalibrated vs empirically LOSO-calibrated (x0.478 & x0.466)
                     GP variance drops AND synchronized total budget SD drops across all 7 kernels
                     and 1/3/5-yr deployment durations.
  R4 (Gap 3.3):      Direct sub-pixel nonlinear aggregation (Jensen's inequality) test on native
                     250 m MOD13Q1 NDVI & 1 km MOD11A2 LST HDF4 tiles across 150 stratified 0.05-deg
                     permafrost grid cells (predict-then-aggregate vs aggregate-then-predict).
  R5 (Gap 3.2):      Exact 21-yr (2001-2021) TPDC QTP Grassland common-valid-mask closure audit
                     explaining Reco - GPP = 29.5 vs -NEP = +37.59 Tg C yr^-1.
  R6 (Gap 3.4):      Chen et al. (2025) exact study-ID (16 studies -> k=15 ER, k=15 NEE) vs
                     unique coordinate-site grouping & temperature-normalization audit.
"""
import os
import glob
import json
import math
import calendar
import warnings
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

REMOTE_ROOT = Path(os.environ.get("QTP_WORK_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = REMOTE_ROOT / "data"
OUT_DIR = REMOTE_ROOT / "outputs"
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(REMOTE_ROOT.parent / "verified")))
RAW = Path(os.environ.get("QTP_RAW_DIR", str(REMOTE_ROOT.parent / "raw")))

spec = importlib.util.spec_from_file_location("v2mod", str(Path(__file__).resolve().parent / "07_v2_full_analysis_validation_and_audits.py"))
v2mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2mod)

H, W = 200, 600
TARGET_TRANSFORM = from_origin(75.0, 38.0, 0.05, 0.05)


def fast_predict_df(model, df_X):
    """Fast deadlock-free prediction for HierarchicalResidualTransferV2."""
    X1 = model._get_X(df_X, model.s1_feats)
    if model.family == "rf":
        model.base_model.n_jobs = 16
        pb = model.base_model.predict(X1)
        if model.resid_model is not None:
            model.resid_model.n_jobs = 16
            return pb + model.shrinkage * model.resid_model.predict(model._get_X(df_X, model.s2_feats))
        return pb
    else:
        pb = model.base_model.predict(X1, num_threads=8)
        if model.resid_model is not None:
            return pb + model.shrinkage * model.resid_model.predict(model._get_X(df_X, model.s2_feats), num_threads=8)
        return pb


def fast_predict_arrays(model, X1, X2):
    """Zero-copy numpy array prediction for fast 25-yr & B=100 bootstrap loops."""
    if model.family == "rf":
        model.base_model.n_jobs = 16
        pb = model.base_model.predict(X1)
        if model.resid_model is not None:
            model.resid_model.n_jobs = 16
            return pb + model.shrinkage * model.resid_model.predict(X2)
        return pb
    else:
        pb = model.base_model.predict(X1, num_threads=8)
        if model.resid_model is not None:
            return pb + model.shrinkage * model.resid_model.predict(X2, num_threads=8)
        return pb


# =============================================================================
# RECONCILIATION OPERATORS (Exact Mass Balance + Non-Negativity)
# =============================================================================
def reconcile_diag(nee_raw, gpp_raw, reco_raw, w_nee, w_gpp, w_reco):
    """Minimum-variance diagonal reconciliation enforcing NEE = Reco - GPP, GPP >= 0, Reco >= 0."""
    nee0 = np.asarray(nee_raw, dtype=np.float64)
    gpp0 = np.maximum(np.asarray(gpp_raw, dtype=np.float64), 0.0)
    rec0 = np.maximum(np.asarray(reco_raw, dtype=np.float64), 0.0)
    delta = (rec0 - gpp0) - nee0
    S = float(w_nee + w_gpp + w_reco)
    nee_r = nee0 + (w_nee / S) * delta
    rec_r = np.maximum(rec0 - (w_reco / S) * delta, 0.0)
    gpp_r = rec_r - nee_r
    neg_gpp = gpp_r < 0.0
    if np.any(neg_gpp):
        gpp_r = np.where(neg_gpp, 0.0, gpp_r)
        if w_nee == 0.0:
            # NEE-anchored: keep NEE_raw exact! If NEE > 0 -> Reco = NEE, GPP = 0; if NEE <= 0 -> impossible if Reco >= 0
            rec_r = np.where(neg_gpp, np.maximum(nee_r, 0.0), rec_r)
            gpp_r = np.where(neg_gpp, np.maximum(rec_r - nee_r, 0.0), gpp_r)
        else:
            rec_pos = np.maximum(0.5 * (nee_r + rec_r), 0.0)
            rec_r = np.where(neg_gpp, rec_pos, rec_r)
            nee_r = np.where(neg_gpp, rec_pos, nee_r)
    return nee_r.astype(np.float32), gpp_r.astype(np.float32), rec_r.astype(np.float32)


def reconcile_nee_anchored(nee_raw, gpp_raw, reco_raw, var_gpp, var_reco):
    """
    NEE-anchored mass-balance closure: keep directly observed NEE_raw strictly invariant,
    and project ONLY partitioned GPP and Reco onto Reco - GPP = NEE_raw with GPP >= 0, Reco >= 0.
    """
    nee_r = np.asarray(nee_raw, dtype=np.float64)
    gpp0 = np.maximum(np.asarray(gpp_raw, dtype=np.float64), 0.0)
    rec0 = np.maximum(np.asarray(reco_raw, dtype=np.float64), 0.0)
    delta = (rec0 - gpp0) - nee_r
    S = float(var_gpp + var_reco)
    rec_r = rec0 - (var_reco / S) * delta
    gpp_r = gpp0 + (var_gpp / S) * delta
    # Enforce Reco >= 0 and GPP >= 0 while keeping Reco - GPP == NEE_raw EXACTLY:
    # Since Reco - GPP = NEE_raw, Reco >= max(0, NEE_raw) guarantees both Reco >= 0 and GPP = Reco - NEE_raw >= 0!
    rec_r = np.maximum(rec_r, np.maximum(0.0, nee_r))
    gpp_r = rec_r - nee_r
    return nee_r.astype(np.float32), gpp_r.astype(np.float32), rec_r.astype(np.float32)


def reconcile_gls_cov(nee_raw, gpp_raw, reco_raw, cov_3x3):
    """
    Full 3x3 GLS minimum-variance reconciliation using empirical error covariance Sigma of [NEE, GPP, Reco].
    Constraint: c^T x = 0 with c = [1, 1, -1]^T  (NEE + GPP - Reco = 0).
    x_rec = x_raw - Sigma c (c^T Sigma c)^(-1) (c^T x_raw).
    """
    nee0 = np.asarray(nee_raw, dtype=np.float64)
    gpp0 = np.maximum(np.asarray(gpp_raw, dtype=np.float64), 0.0)
    rec0 = np.maximum(np.asarray(reco_raw, dtype=np.float64), 0.0)
    c = np.array([1.0, 1.0, -1.0], dtype=np.float64)
    sc = cov_3x3 @ c
    denom = float(c @ sc)
    gain = sc / max(denom, 1e-9)  # [g_nee, g_gpp, g_reco]
    viol = nee0 + gpp0 - rec0  # = -delta
    nee_r = nee0 - gain[0] * viol
    gpp_r = gpp0 - gain[1] * viol
    rec_r = rec0 - gain[2] * viol
    # Enforce non-negativity cleanly if triggered
    bad = (gpp_r < 0.0) | (rec_r < 0.0)
    if np.any(bad):
        rec_b = np.maximum(rec_r, 0.0)
        gpp_b = np.maximum(gpp_r, 0.0)
        # Re-close mass balance on clamped entries
        nee_b = rec_b - gpp_b
        rec_r = np.where(bad, rec_b, rec_r)
        gpp_r = np.where(bad, gpp_b, gpp_r)
        nee_r = np.where(bad, nee_b, nee_r)
    return nee_r.astype(np.float32), gpp_r.astype(np.float32), rec_r.astype(np.float32), gain.tolist()


def annual_metrics_table(df_sy, pred_col):
    """Compute rigorous annual net-budget LOSO metrics including majority baseline & source recall."""
    obs = df_sy["obs_annual_gCm2yr"].values
    pred = df_sy[pred_col].values
    n = len(obs)
    obs_src = obs >= 0.0
    pred_src = pred >= 0.0
    n_src = int(obs_src.sum())
    n_snk = int((~obs_src).sum())
    tp_src = int((obs_src & pred_src).sum())
    tn_snk = int(((~obs_src) & (~pred_src)).sum())
    acc = (tp_src + tn_snk) / n * 100.0
    maj_acc = max(n_src, n_snk) / n * 100.0
    rec_src = (tp_src / n_src * 100.0) if n_src > 0 else float("nan")
    spec_snk = (tn_snk / n_snk * 100.0) if n_snk > 0 else float("nan")
    bal_acc = 0.5 * (rec_src + spec_snk) if n_src > 0 and n_snk > 0 else float("nan")
    tgl = df_sy[df_sy["site_id"] == "QTP_LIU_TGL"]
    blh = df_sy[df_sy["site_id"] == "QTP_BLH_Yun"]
    return {
        "n_site_years": n,
        "n_obs_source": n_src,
        "n_obs_sink": n_snk,
        "RMSE_gCm2yr": round(float(root_mean_squared_error(obs, pred)), 2),
        "MAE_gCm2yr": round(float(mean_absolute_error(obs, pred)), 2),
        "Bias_gCm2yr": round(float(np.mean(pred - obs)), 2),
        "R2": round(float(r2_score(obs, pred)), 4),
        "Pearson_r": round(float(pearsonr(obs, pred).statistic), 4),
        "sign_accuracy_pct": round(float(acc), 1),
        "majority_all_sink_baseline_pct": round(float(maj_acc), 1),
        "accuracy_gain_over_majority_pp": round(float(acc - maj_acc), 1),
        "source_recall_n": f"{tp_src}/{n_src}",
        "source_recall_pct": round(float(rec_src), 1),
        "sink_specificity_pct": round(float(spec_snk), 1),
        "balanced_accuracy_pct": round(float(bal_acc), 1),
        "Tanggula_obs_vs_pred_mean": [round(float(tgl["obs_annual_gCm2yr"].mean()), 1), round(float(tgl[pred_col].mean()), 1)] if len(tgl) else None,
        "Beiluhe_obs_vs_pred_mean": [round(float(blh["obs_annual_gCm2yr"].mean()), 1), round(float(blh[pred_col].mean()), 1)] if len(blh) else None,
    }


# =============================================================================
# PART R1: PAIRED TRIAD LOSO + EMPIRICAL WEIGHTS + STRICT 12-MO + BUDGETS
# =============================================================================
def part_r1_reconciliation_and_annual_loso(df_v2, cube, extra, pf2010_vec_wt, fire_mean, rts_mean):
    print("\n=== [R1] Mass-Balance Reconciliation & Strict 12-Month Annual LOSO Audit ===")
    df_src = df_v2[df_v2["domain"] == "PanArctic_Source"].copy()
    df_brg = df_v2[df_v2["domain"] == "QTP_SFG_Bridge"].copy()
    df_tgt = df_v2[df_v2["domain"] == "QTP_Permafrost_Target"].copy()

    # 1. Document exact NEE vs GPP/Reco coverage asymmetry
    cov_summary = {}
    for dom, g in df_v2.groupby("domain"):
        cov_summary[dom] = {
            "n_NEE": int(g["NEE_gC_m2"].notna().sum()),
            "sites_NEE": int(g.loc[g["NEE_gC_m2"].notna(), "site_id"].nunique()),
            "n_GPP": int(g["GPP_gC_m2"].notna().sum()),
            "sites_GPP": int(g.loc[g["GPP_gC_m2"].notna(), "site_id"].nunique()),
            "n_Reco": int(g["Reco_gC_m2"].notna().sum()),
            "sites_Reco": int(g.loc[g["Reco_gC_m2"].notna(), "site_id"].nunique()),
            "n_triad": int((g["NEE_gC_m2"].notna() & g["GPP_gC_m2"].notna() & g["Reco_gC_m2"].notna()).sum()),
        }
    pf_triad_sites = sorted(df_tgt.loc[df_tgt["GPP_gC_m2"].notna(), "site_id"].unique().tolist())
    pf_nee_only_sites = sorted(set(df_tgt["site_id"].unique()) - set(pf_triad_sites))
    print(f"  Permafrost triad sites (GPP+Reco available, {len(pf_triad_sites)}): {pf_triad_sites}")
    print(f"  Permafrost NEE-only sites (NO GPP/Reco, {len(pf_nee_only_sites)}): {pf_nee_only_sites}")

    # 2. Paired LOSO across ALL 14 QTP partitioned sites (to get empirical LOSO error variance & 3x3 covariance of GPP, Reco, NEE)
    #    AND across ALL 11 permafrost sites (to evaluate all 5 NEE estimators on identical held-out permafrost data!)
    df_qtp_all = pd.concat([df_brg, df_tgt], ignore_index=True)
    triad_qtp_sites = sorted(df_qtp_all.loc[df_qtp_all["GPP_gC_m2"].notna() & df_qtp_all["Reco_gC_m2"].notna(), "site_id"].unique())
    pf_sites = sorted(df_tgt["site_id"].unique())
    all_eval_sites = sorted(set(pf_sites) | set(triad_qtp_sites))

    oof_rows = []
    # Also fit naive Pan-Arctic M0 once for baseline comparison
    m0_rf = v2mod.RandomForestRegressor(n_estimators=220, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=28, random_state=42)
    s_nee = df_src.dropna(subset=["NEE_gC_m2"])
    m0_rf.fit(s_nee[v2mod.BASE_17_V1].values.astype(np.float32), s_nee["NEE_gC_m2"].values.astype(np.float32))

    print(f"  Running paired triad LOSO across {len(all_eval_sites)} QTP sites (11 permafrost + {len(all_eval_sites)-len(pf_sites)} SFG partitioned)...")
    for s in all_eval_sites:
        te = df_qtp_all[df_qtp_all["site_id"] == s].copy()
        tr_b = df_brg[df_brg["site_id"] != s]
        tr_t = df_tgt[df_tgt["site_id"] != s]

        m_nee_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=180).fit(df_src, tr_b, tr_t, "NEE_gC_m2")
        m_nee_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=180).fit(df_src, tr_b, tr_t, "NEE_gC_m2")
        m_gpp_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, tr_b, tr_t, "GPP_gC_m2")
        m_gpp_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, tr_b, tr_t, "GPP_gC_m2")
        m_rec_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, tr_b, tr_t, "Reco_gC_m2")
        m_rec_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, tr_b, tr_t, "Reco_gC_m2")

        p_nee_rf = m_nee_rf.predict(te)
        p_nee_gb = m_nee_gb.predict(te)
        p_nee = 0.5 * (p_nee_rf + p_nee_gb)
        p_gpp = np.maximum(0.5 * (m_gpp_rf.predict(te) + m_gpp_gb.predict(te)), 0.0)
        p_rec = np.maximum(0.5 * (m_rec_rf.predict(te) + m_rec_gb.predict(te)), 0.0)
        p_m0 = m0_rf.predict(te[v2mod.BASE_17_V1].values.astype(np.float32))

        for i in range(len(te)):
            r = te.iloc[i]
            oof_rows.append({
                "site_id": s,
                "domain": r["domain"],
                "subdomain": r["subdomain"],
                "year": int(r["year"]),
                "month": int(r["month"]),
                "obs_NEE": float(r["NEE_gC_m2"]) if pd.notna(r["NEE_gC_m2"]) else np.nan,
                "obs_GPP": float(r["GPP_gC_m2"]) if pd.notna(r["GPP_gC_m2"]) else np.nan,
                "obs_Reco": float(r["Reco_gC_m2"]) if pd.notna(r["Reco_gC_m2"]) else np.nan,
                "pred_NEE_raw": float(p_nee[i]),
                "pred_NEE_rf": float(p_nee_rf[i]),
                "pred_NEE_gb": float(p_nee_gb[i]),
                "pred_GPP_raw": float(p_gpp[i]),
                "pred_Reco_raw": float(p_rec[i]),
                "pred_NEE_diff": float(p_rec[i] - p_gpp[i]),
                "pred_M0": float(p_m0[i]),
            })
    df_oof = pd.DataFrame(oof_rows)

    # 3. Empirical LOSO error variances and 3x3 error covariance matrix for (NEE, GPP, Reco)
    tri_all = df_oof.dropna(subset=["obs_NEE", "obs_GPP", "obs_Reco"]).copy()
    tri_pf = tri_all[tri_all["domain"] == "QTP_Permafrost_Target"].copy()

    def triad_err_stats(sub_df, label):
        e_nee = sub_df["pred_NEE_raw"].values - sub_df["obs_NEE"].values
        e_gpp = sub_df["pred_GPP_raw"].values - sub_df["obs_GPP"].values
        e_rec = sub_df["pred_Reco_raw"].values - sub_df["obs_Reco"].values
        E = np.vstack([e_nee, e_gpp, e_rec])
        cov_m = np.cov(E, ddof=1)
        corr_m = np.corrcoef(E)
        v_nee, v_gpp, v_rec = float(np.mean(e_nee ** 2)), float(np.mean(e_gpp ** 2)), float(np.mean(e_rec ** 2))
        return {
            "subset": label,
            "n_obs": int(len(sub_df)),
            "n_sites": int(sub_df["site_id"].nunique()),
            "RMSE_NEE": round(math.sqrt(v_nee), 3),
            "RMSE_GPP": round(math.sqrt(v_gpp), 3),
            "RMSE_Reco": round(math.sqrt(v_rec), 3),
            "Bias_NEE": round(float(np.mean(e_nee)), 3),
            "Bias_GPP": round(float(np.mean(e_gpp)), 3),
            "Bias_Reco": round(float(np.mean(e_rec)), 3),
            "R2_NEE": round(float(r2_score(sub_df["obs_NEE"], sub_df["pred_NEE_raw"])), 4),
            "R2_GPP": round(float(r2_score(sub_df["obs_GPP"], sub_df["pred_GPP_raw"])), 4),
            "R2_Reco": round(float(r2_score(sub_df["obs_Reco"], sub_df["pred_Reco_raw"])), 4),
            "MSE_ratios_to_NEE": {
                "GPP_to_NEE": round(v_gpp / v_nee, 3),
                "Reco_to_NEE": round(v_rec / v_nee, 3),
            },
            "cov_3x3_NEE_GPP_Reco": [[round(float(x), 2) for x in row] for row in cov_m],
            "corr_3x3_NEE_GPP_Reco": [[round(float(x), 4) for x in row] for row in corr_m],
        }, np.array([v_nee, v_gpp, v_rec], dtype=np.float64), cov_m

    err_qtp14, mse_qtp14, cov_qtp14 = triad_err_stats(tri_all, "All_14_QTP_Partitioned_Sites")
    err_pf4, mse_pf4, cov_pf4 = triad_err_stats(tri_pf, "Permafrost_4_Partitioned_Sites")
    print("  Empirical LOSO triad errors (14 QTP sites):", json.dumps(err_qtp14["MSE_ratios_to_NEE"]), "RMSEs:", err_qtp14["RMSE_NEE"], err_qtp14["RMSE_GPP"], err_qtp14["RMSE_Reco"])
    print("  Empirical LOSO triad errors (4 PF sites):  ", json.dumps(err_pf4["MSE_ratios_to_NEE"]), "RMSEs:", err_pf4["RMSE_NEE"], err_pf4["RMSE_GPP"], err_pf4["RMSE_Reco"])
    print("  Empirical LOSO 3x3 error corr (14 QTP):    ", err_qtp14["corr_3x3_NEE_GPP_Reco"])

    # 4. Apply all 5 reconciliation schemes to EVERY held-out permafrost observation
    pf_oof = df_oof[(df_oof["domain"] == "QTP_Permafrost_Target") & df_oof["obs_NEE"].notna()].copy()
    v_nee_ext = float(root_mean_squared_error(pf_oof["obs_NEE"], pf_oof["pred_NEE_raw"]) ** 2)

    # E0: NEE_raw (= NEE-anchored; exact same NEE, GPP & Reco adjusted to close mass balance!)
    nee_e0, gpp_e0, rec_e0 = reconcile_nee_anchored(pf_oof["pred_NEE_raw"], pf_oof["pred_GPP_raw"], pf_oof["pred_Reco_raw"], mse_qtp14[1], mse_qtp14[2])
    # E1: Reco_raw - GPP_raw
    nee_e1 = pf_oof["pred_NEE_diff"].values
    # E2: Legacy diagonal (1 : 1.4 : 1.2)
    nee_e2, gpp_e2, rec_e2 = reconcile_diag(pf_oof["pred_NEE_raw"], pf_oof["pred_GPP_raw"], pf_oof["pred_Reco_raw"], v_nee_ext, 1.4 * v_nee_ext, 1.2 * v_nee_ext)
    # E3: Empirical LOSO diagonal variance weights (from 14 QTP partitioned sites)
    nee_e3, gpp_e3, rec_e3 = reconcile_diag(pf_oof["pred_NEE_raw"], pf_oof["pred_GPP_raw"], pf_oof["pred_Reco_raw"], mse_qtp14[0], mse_qtp14[1], mse_qtp14[2])
    # E4: Full 3x3 Empirical LOSO covariance GLS projection (from 14 QTP partitioned sites)
    nee_e4, gpp_e4, rec_e4, gls_gains_qtp14 = reconcile_gls_cov(pf_oof["pred_NEE_raw"], pf_oof["pred_GPP_raw"], pf_oof["pred_Reco_raw"], cov_qtp14)
    # E5: Empirical LOSO diagonal from 4 PF sites only (sensitivity)
    nee_e5, _, _ = reconcile_diag(pf_oof["pred_NEE_raw"], pf_oof["pred_GPP_raw"], pf_oof["pred_Reco_raw"], mse_pf4[0], mse_pf4[1], mse_pf4[2])

    pf_oof["E0_NEE_raw_anchored"] = nee_e0
    pf_oof["E1_Reco_minus_GPP"] = nee_e1
    pf_oof["E2_Legacy_1_14_12"] = nee_e2
    pf_oof["E3_Empirical_Diag_14QTP"] = nee_e3
    pf_oof["E4_Empirical_GLS_14QTP"] = nee_e4
    pf_oof["E5_Empirical_Diag_4PF"] = nee_e5
    pf_oof["GPP_anchored"] = gpp_e0
    pf_oof["Reco_anchored"] = rec_e0

    est_cols = [
        "E0_NEE_raw_anchored",
        "E1_Reco_minus_GPP",
        "E2_Legacy_1_14_12",
        "E3_Empirical_Diag_14QTP",
        "E4_Empirical_GLS_14QTP",
        "E5_Empirical_Diag_4PF",
        "pred_M0",
    ]

    # Monthly LOSO comparison (Extended 11 sites & Strict 8 sites)
    monthly_cmp = {"extended_11sites": {}, "strict_8sites": {}}
    str_oof = pf_oof[pf_oof["subdomain"] == "Strict_28_38N_Permafrost"]
    for col in est_cols:
        for lbl, sub in [("extended_11sites", pf_oof), ("strict_8sites", str_oof)]:
            y, yp = sub["obs_NEE"].values, sub[col].values
            monthly_cmp[lbl][col] = {
                "RMSE": round(float(root_mean_squared_error(y, yp)), 3),
                "MAE": round(float(mean_absolute_error(y, yp)), 3),
                "Bias": round(float(np.mean(yp - y)), 3),
                "R2": round(float(r2_score(y, yp)), 4),
            }

    # Annual site-year aggregation (BOTH strict 12-month AND >=10-month, with and without Shuanghu!)
    sy_rows_ge10 = []
    for (sid, yr), g in pf_oof.groupby(["site_id", "year"]):
        nm = int(len(g))
        if nm < 10:
            continue
        scale = 12.0 / nm
        row = {
            "site_id": sid,
            "subdomain": str(g["subdomain"].iloc[0]),
            "year": int(yr),
            "n_months": nm,
            "obs_annual_gCm2yr": round(float(g["obs_NEE"].sum() * scale), 2),
        }
        for col in est_cols:
            row[col] = round(float(g[col].sum() * scale), 2)
        sy_rows_ge10.append(row)
    df_sy_ge10 = pd.DataFrame(sy_rows_ge10).sort_values(["site_id", "year"]).reset_index(drop=True)
    df_sy_ge10.to_csv(OUT_DIR / "v2_round2_annual_loso_all_estimators.csv", index=False)

    df_sy_12 = df_sy_ge10[df_sy_ge10["n_months"] == 12].copy()
    df_sy_12_nosh = df_sy_12[df_sy_12["site_id"] != "QTP_W15_Shuanghu"].copy()
    df_sy_ge10_nosh = df_sy_ge10[df_sy_ge10["site_id"] != "QTP_W15_Shuanghu"].copy()

    annual_cmp = {
        "strict_12mo_all_34": {c: annual_metrics_table(df_sy_12, c) for c in est_cols},
        "strict_12mo_excl_Shuanghu_33": {c: annual_metrics_table(df_sy_12_nosh, c) for c in est_cols},
        "ge10mo_all_44": {c: annual_metrics_table(df_sy_ge10, c) for c in est_cols},
        "ge10mo_excl_Shuanghu_43": {c: annual_metrics_table(df_sy_ge10_nosh, c) for c in est_cols},
    }
    print("\n  [R1] Monthly Extended 11-site LOSO comparison:")
    for c in est_cols[:6]:
        m = monthly_cmp["extended_11sites"][c]
        s12 = annual_cmp["strict_12mo_excl_Shuanghu_33"][c]
        print(f"    {c:26s} | Mo RMSE={m['RMSE']:6.3f} Bias={m['Bias']:+6.2f} R2={m['R2']:.3f} | 12mo(noSh) RMSE={s12['RMSE_gCm2yr']:6.1f} Bias={s12['Bias_gCm2yr']:+6.1f} Acc={s12['sign_accuracy_pct']:4.1f}% (Maj={s12['majority_all_sink_baseline_pct']:4.1f}%) SrcRec={s12['source_recall_n']} ({s12['source_recall_pct']:.1f}%) TGL={s12['Tanggula_obs_vs_pred_mean']}")

    # 5. Full 25-year (2001-2025) regional permafrost budgets across ALL reconciliation estimators & weight sweep!
    print("\n  [R1] Computing 25-year regional budgets across all reconciliation schemes & weight sweep...")
    ice_free_vec = 1.0 - extra["water_ice_vec_frac"]
    pf_mask = (cube["pf2010_frac"] > 0.01) & (ice_free_vec > 0.01)
    r_pf, c_pf = np.where(pf_mask)
    n_pf = len(r_pf)
    w_pf = pf2010_vec_wt[r_pf, c_pf]

    m_nee_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=200).fit(df_src, df_brg, df_tgt, "NEE_gC_m2")
    m_nee_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=200).fit(df_src, df_brg, df_tgt, "NEE_gC_m2")
    m_gpp_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_brg, df_tgt, "GPP_gC_m2")
    m_gpp_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_brg, df_tgt, "GPP_gC_m2")
    m_rec_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_brg, df_tgt, "Reco_gC_m2")
    m_rec_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_brg, df_tgt, "Reco_gC_m2")

    # Also fit forcing swaps & RF/GBDT separately on NEE_raw so we have exact uncertainty components for NEE_raw / NEE-anchored!
    pf_core = cube["pf2010_frac"] >= 0.5
    gdgi_scale = float(cube["grazing_v3_yr"][:20, pf_core].mean() / max(extra["gdgi_yr"][:20, pf_core].mean(), 1e-6))

    yr_series = {k: np.zeros(25) for k in [
        "E0_NEE_raw_anchored", "E1_Reco_minus_GPP", "E2_Legacy_1_14_12",
        "E3_Empirical_Diag_14QTP", "E4_Empirical_GLS_14QTP", "E5_Empirical_Diag_4PF",
        "GPP_raw", "Reco_raw", "GPP_anchored", "Reco_anchored",
        "RF_raw", "GBDT_raw", "alt_cru_raw", "alt_gdgi_raw", "alt_c3s_raw", "nograz_raw",
    ]}
    sweep_ratios = [0.5, 1.0, 1.3, 2.0, 4.0, 10.0]
    for sr in sweep_ratios:
        yr_series[f"sweep_ratio_{sr}"] = np.zeros(25)

    mon_raw_nee = np.zeros((25, 12))
    mon_anc_gpp = np.zeros((25, 12))
    mon_anc_rec = np.zeros((25, 12))

    for y_idx in range(25):
        df_p = v2mod.build_v2_pixel_year_df(cube, extra, y_idx, r_pf, c_pf, mode="primary")
        X1_p = m_nee_rf._get_X(df_p, m_nee_rf.s1_feats)
        X2_p = m_nee_rf._get_X(df_p, m_nee_rf.s2_feats)
        prf = fast_predict_arrays(m_nee_rf, X1_p, X2_p).reshape(12, n_pf)
        pgb = fast_predict_arrays(m_nee_gb, X1_p, X2_p).reshape(12, n_pf)
        praw = 0.5 * (prf + pgb)
        pgpp = np.maximum(0.5 * (fast_predict_arrays(m_gpp_rf, X1_p, X2_p) + fast_predict_arrays(m_gpp_gb, X1_p, X2_p)).reshape(12, n_pf), 0.0)
        prec = np.maximum(0.5 * (fast_predict_arrays(m_rec_rf, X1_p, X2_p) + fast_predict_arrays(m_rec_gb, X1_p, X2_p)).reshape(12, n_pf), 0.0)

        n_e0, g_e0, r_e0 = reconcile_nee_anchored(praw, pgpp, prec, mse_qtp14[1], mse_qtp14[2])
        n_e2, _, _ = reconcile_diag(praw, pgpp, prec, v_nee_ext, 1.4 * v_nee_ext, 1.2 * v_nee_ext)
        n_e3, _, _ = reconcile_diag(praw, pgpp, prec, mse_qtp14[0], mse_qtp14[1], mse_qtp14[2])
        n_e4, _, _, _ = reconcile_gls_cov(praw, pgpp, prec, cov_qtp14)
        n_e5, _, _ = reconcile_diag(praw, pgpp, prec, mse_pf4[0], mse_pf4[1], mse_pf4[2])

        yr_series["E0_NEE_raw_anchored"][y_idx] = float(np.sum(n_e0.sum(axis=0) * w_pf) * 1e-12)
        yr_series["E1_Reco_minus_GPP"][y_idx] = float(np.sum((prec - pgpp).sum(axis=0) * w_pf) * 1e-12)
        yr_series["E2_Legacy_1_14_12"][y_idx] = float(np.sum(n_e2.sum(axis=0) * w_pf) * 1e-12)
        yr_series["E3_Empirical_Diag_14QTP"][y_idx] = float(np.sum(n_e3.sum(axis=0) * w_pf) * 1e-12)
        yr_series["E4_Empirical_GLS_14QTP"][y_idx] = float(np.sum(n_e4.sum(axis=0) * w_pf) * 1e-12)
        yr_series["E5_Empirical_Diag_4PF"][y_idx] = float(np.sum(n_e5.sum(axis=0) * w_pf) * 1e-12)
        yr_series["GPP_raw"][y_idx] = float(np.sum(pgpp.sum(axis=0) * w_pf) * 1e-12)
        yr_series["Reco_raw"][y_idx] = float(np.sum(prec.sum(axis=0) * w_pf) * 1e-12)
        yr_series["GPP_anchored"][y_idx] = float(np.sum(g_e0.sum(axis=0) * w_pf) * 1e-12)
        yr_series["Reco_anchored"][y_idx] = float(np.sum(r_e0.sum(axis=0) * w_pf) * 1e-12)
        yr_series["RF_raw"][y_idx] = float(np.sum(prf.sum(axis=0) * w_pf) * 1e-12)
        yr_series["GBDT_raw"][y_idx] = float(np.sum(pgb.sum(axis=0) * w_pf) * 1e-12)

        for sr in sweep_ratios:
            n_sw, _, _ = reconcile_diag(praw, pgpp, prec, 1.0, sr, sr)
            yr_series[f"sweep_ratio_{sr}"][y_idx] = float(np.sum(n_sw.sum(axis=0) * w_pf) * 1e-12)

        for m_i in range(12):
            mon_raw_nee[y_idx, m_i] = float(np.sum(n_e0[m_i] * w_pf) * 1e-12)
            mon_anc_gpp[y_idx, m_i] = float(np.sum(g_e0[m_i] * w_pf) * 1e-12)
            mon_anc_rec[y_idx, m_i] = float(np.sum(r_e0[m_i] * w_pf) * 1e-12)

        # Forcing & zero-grazing swaps on NEE_raw
        for mode_name, key_out in [("alt_cru_lhgi1", "alt_cru_raw"), ("alt_gdgi", "alt_gdgi_raw"), ("alt_c3s_ft", "alt_c3s_raw"), ("zero_grazing", "nograz_raw")]:
            df_m = v2mod.build_v2_pixel_year_df(cube, extra, y_idx, r_pf, c_pf, mode=mode_name, gdgi_scale=gdgi_scale)
            X1_m = m_nee_rf._get_X(df_m, m_nee_rf.s1_feats)
            X2_m = m_nee_rf._get_X(df_m, m_nee_rf.s2_feats)
            pm = 0.5 * (fast_predict_arrays(m_nee_rf, X1_m, X2_m) + fast_predict_arrays(m_nee_gb, X1_m, X2_m)).reshape(12, n_pf)
            yr_series[key_out][y_idx] = float(np.sum(pm.sum(axis=0) * w_pf) * 1e-12)

        if y_idx == 0 or (y_idx + 1) % 5 == 0:
            print(f"    Predicted regional year {2001 + y_idx}/2025 (E0={yr_series['E0_NEE_raw_anchored'][y_idx]:+.1f}, E2={yr_series['E2_Legacy_1_14_12'][y_idx]:+.1f}, E1={yr_series['E1_Reco_minus_GPP'][y_idx]:+.1f})...")

    budgets_25yr = {}
    for k, arr in yr_series.items():
        budgets_25yr[k] = {
            "mean_2001_2025_NEE_TgC_yr": round(float(arr.mean()), 2),
            "mean_2001_2025_Total_with_Fire_RTS_TgC_yr": round(float(arr.mean() + fire_mean + rts_mean), 2) if k not in ("GPP_raw", "Reco_raw", "GPP_anchored", "Reco_anchored") else None,
            "mean_2001_2010_TgC_yr": round(float(arr[:10].mean()), 2),
            "mean_2016_2025_TgC_yr": round(float(arr[15:].mean()), 2),
            "mean_2021_2025_TgC_yr": round(float(arr[20:].mean()), 2),
            "annual_sd_TgC_yr": round(float(arr.std(ddof=1)), 2),
        }
    print("\n  [R1] 25-year Regional Budgets across Reconciliation Schemes (Tg C yr^-1):")
    for k in ["E0_NEE_raw_anchored", "E1_Reco_minus_GPP", "E2_Legacy_1_14_12", "E3_Empirical_Diag_14QTP", "E4_Empirical_GLS_14QTP", "E5_Empirical_Diag_4PF", "GPP_raw", "Reco_raw", "GPP_anchored", "Reco_anchored", "RF_raw", "GBDT_raw"]:
        print(f"    {k:26s}: {budgets_25yr[k]['mean_2001_2025_NEE_TgC_yr']:+7.2f} (Total: {budgets_25yr[k]['mean_2001_2025_Total_with_Fire_RTS_TgC_yr']})")

    return {
        "coverage_asymmetry": cov_summary,
        "pf_triad_sites": pf_triad_sites,
        "pf_nee_only_sites": pf_nee_only_sites,
        "empirical_triad_LOSO_errors_14QTP": err_qtp14,
        "empirical_triad_LOSO_errors_4PF": err_pf4,
        "gls_gains_14QTP_NEE_GPP_Reco": [round(x, 4) for x in gls_gains_qtp14],
        "monthly_LOSO_comparison": monthly_cmp,
        "annual_LOSO_comparison": annual_cmp,
        "regional_25yr_budgets": budgets_25yr,
        "mon_raw_nee_25x12": [[round(float(x), 3) for x in row] for row in mon_raw_nee],
        "mon_anc_gpp_25x12": [[round(float(x), 3) for x in row] for row in mon_anc_gpp],
        "mon_anc_rec_25x12": [[round(float(x), 3) for x in row] for row in mon_anc_rec],
    }, pf_oof, df_sy_12, df_sy_12_nosh, df_sy_ge10, yr_series, (m_nee_rf, m_nee_gb)


# =============================================================================
# PART R2: JOINT UNCERTAINTY PROPAGATION, COVARIANCE, WINDOWS & COVERAGE
# =============================================================================
def part_r2_joint_uncertainty_covariance_and_coverage(df_v2, cube, extra, pf2010_vec_wt, pf_oof, df_sy_12, df_sy_12_nosh, df_sy_ge10, yr_series, fire_mean, rts_mean):
    print("\n=== [R2] Joint Uncertainty Propagation, Covariance Sensitivity, Multi-Window Scaling & Multi-Scale LOSO Coverage ===")
    ice_free_vec = 1.0 - extra["water_ice_vec_frac"]
    pf_mask = (cube["pf2010_frac"] > 0.01) & (ice_free_vec > 0.01)
    r_pf, c_pf = np.where(pf_mask)
    n_pf = len(r_pf)
    w_pf = pf2010_vec_wt[r_pf, c_pf]
    strat_y = [1, 6, 12, 17, 22]
    pf_strat_dfs = [v2mod.build_v2_pixel_year_df(cube, extra, yi, r_pf, c_pf, mode="primary") for yi in strat_y]
    # Pre-extract float32 numpy matrices once for super-fast B=100 loop!
    _tmp_m = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf")
    pf_strat_XY = [(_tmp_m._get_X(df_sy, _tmp_m.s1_feats), _tmp_m._get_X(df_sy, _tmp_m.s2_feats)) for df_sy in pf_strat_dfs]

    df_src = df_v2[df_v2["domain"] == "PanArctic_Source"].dropna(subset=["NEE_gC_m2"])
    df_brg = df_v2[df_v2["domain"] == "QTP_SFG_Bridge"].dropna(subset=["NEE_gC_m2"])
    df_tgt = df_v2[df_v2["domain"] == "QTP_Permafrost_Target"].dropna(subset=["NEE_gC_m2"])
    s_by = {s: g for s, g in df_src.groupby("site_id")}
    b_by = {s: g for s, g in df_brg.groupby("site_id")}
    t_by = {s: g for s, g in df_tgt.groupby("site_id")}
    s_keys, b_keys, t_keys = sorted(s_by), sorted(b_by), sorted(t_by)

    B = 100
    rng = np.random.default_rng(2028)
    boot_rf = np.zeros(B, dtype=np.float64)
    boot_gb = np.zeros(B, dtype=np.float64)
    boot_ens = np.zeros(B, dtype=np.float64)
    for b in range(B):
        df_sb = pd.concat([s_by[s] for s in rng.choice(s_keys, len(s_keys), replace=True)], ignore_index=True)
        df_bb = pd.concat([b_by[s] for s in rng.choice(b_keys, len(b_keys), replace=True)], ignore_index=True)
        df_tb = pd.concat([t_by[s] for s in rng.choice(t_keys, len(t_keys), replace=True)], ignore_index=True)
        mb_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", random_state=700 + b, n_est=120).fit(df_sb, df_bb, df_tb, "NEE_gC_m2")
        mb_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", random_state=900 + b, n_est=120).fit(df_sb, df_bb, df_tb, "NEE_gC_m2")
        r_vals, g_vals = [], []
        for X1_sy, X2_sy in pf_strat_XY:
            r_vals.append(float(np.sum(fast_predict_arrays(mb_rf, X1_sy, X2_sy).reshape(12, n_pf).sum(axis=0) * w_pf) * 1e-12))
            g_vals.append(float(np.sum(fast_predict_arrays(mb_gb, X1_sy, X2_sy).reshape(12, n_pf).sum(axis=0) * w_pf) * 1e-12))
        boot_rf[b] = np.mean(r_vals)
        boot_gb[b] = np.mean(g_vals)
        boot_ens[b] = 0.5 * (boot_rf[b] + boot_gb[b])
        if b == 0 or (b + 1) % 20 == 0:
            print(f"    B={b+1}/100: SD(ens)={boot_ens[:b+1].std(ddof=1):.2f}, SD(RF)={boot_rf[:b+1].std(ddof=1):.2f}, SD(GBDT)={boot_gb[:b+1].std(ddof=1):.2f}")

    # 1. Exact Law of Total Variance across (bootstrap x model family):
    #    Y | m ~ boot_m, m in {RF, GBDT} with P(m) = 0.5 each
    #    E[Var(Y|M)] = 0.5*(Var(boot_rf) + Var(boot_gb))  [within-family sampling variance]
    #    Var(E[Y|M]) = 0.25*(mean(boot_rf) - mean(boot_gb))^2  [between-family structural variance]
    #    Compare vs Var(0.5*(boot_rf+boot_gb)) + 0.5*(yr_rf - yr_gb)^2 !
    e_var_within = 0.5 * (np.var(boot_rf, ddof=1) + np.var(boot_gb, ddof=1))
    var_between_boot = 0.25 * ((boot_rf.mean() - boot_gb.mean()) ** 2)
    ltv_joint_boot_struct = e_var_within + var_between_boot
    pooled_200 = np.concatenate([boot_rf, boot_gb])
    emp_var_200 = float(np.var(pooled_200, ddof=1))
    r_rf_gb = float(pearsonr(boot_rf, boot_gb).statistic)

    # Compare variance components for BOTH NEE_raw (= NEE-anchored) AND Legacy reconciled (-37.95)!
    v1_wp3 = json.loads((OUT_DIR / "wp3_wp4_budget_and_attribution_summary.json").read_text(encoding="utf-8"))
    v2_comp = json.loads((OUT_DIR / "v2_comprehensive_results.json").read_text(encoding="utf-8"))
    v1_m1 = v1_wp3["model_and_domain_contrasts_TgC_yr"]["M1_Original_RP_CovariateIW_RF"]
    v1_m3 = v1_wp3["model_and_domain_contrasts_TgC_yr"]["M3_Pooled_QTP_RF"]
    v2_hl = v2_comp["part_B_WP3_WP4_WP5_V2_full_data"]["v2_headline_budget_2001_2025"]
    v2_eq7 = v2_comp["part_B_WP3_WP4_WP5_V2_full_data"]["v2_uncertainty_Eq7_expanded"]

    # Components for NEE_raw / NEE-anchored:
    m_raw = float(yr_series["E0_NEE_raw_anchored"].mean() + fire_mean + rts_mean)
    sd_boot_raw = float(np.std(boot_ens, ddof=1))
    sd_struct_raw = float(math.sqrt(0.5 * ((yr_series["RF_raw"].mean() - yr_series["GBDT_raw"].mean()) ** 2)))
    sd_pred_raw = float(math.sqrt(
        (yr_series["E0_NEE_raw_anchored"].mean() - yr_series["alt_cru_raw"].mean()) ** 2
        + (yr_series["E0_NEE_raw_anchored"].mean() - yr_series["alt_gdgi_raw"].mean()) ** 2
        + (yr_series["E0_NEE_raw_anchored"].mean() - yr_series["alt_c3s_raw"].mean()) ** 2
    ))
    # De-duplicated transfer spread: use ensemble mean (NOT separate RF & GBDT again!) vs M1 & M3!
    sd_transfer_dedup = float(np.std([v1_m1, v1_m3, yr_series["E0_NEE_raw_anchored"].mean()], ddof=1))
    sd_transfer_orig_raw = float(np.std([v1_m1, v1_m3, yr_series["RF_raw"].mean(), yr_series["GBDT_raw"].mean()], ddof=1))
    sd_fire = float(v2_eq7["sigma_fire_RTS_TgC_yr"])

    # Also build covariance sensitivity matrix across the 5 SD components (rho_pair = -0.3, 0.0, +0.25, +0.50)
    def cov_sensitivity(mean_val, sds_5):
        sds = np.array(sds_5, dtype=np.float64)
        out_c = {}
        for rho in [-0.30, 0.0, 0.25, 0.50]:
            C = np.full((5, 5), rho, dtype=np.float64)
            np.fill_diagonal(C, 1.0)
            # Disturbance (fire/RTS) is physically independent of tower/model/forcing errors -> keep row/col 4 orthogonal!
            C[4, :4] = 0.0
            C[:4, 4] = 0.0
            v_c = float(sds @ C @ sds)
            sd_c = math.sqrt(max(v_c, 1e-6))
            p_src = float(0.5 * (1.0 + math.erf(mean_val / (sd_c * math.sqrt(2.0)))) * 100.0)
            out_c[f"rho_{rho:+.2f}"] = {
                "sigma_total": round(sd_c, 2),
                "CI90": [round(mean_val - 1.64485 * sd_c, 2), round(mean_val + 1.64485 * sd_c, 2)],
                "P_norm_ge0_pct": round(p_src, 2),
            }
        return out_c

    leg_sds_5 = [
        v2_eq7["sigma_boot_TgC_yr"],
        v2_eq7["sigma_struct_RF_GBDT_TgC_yr"],
        v2_eq7["sigma_transfer_TgC_yr"],
        v2_eq7["sigma_pred_expanded_TgC_yr"],
        sd_fire,
    ]
    raw_sds_5_dedup = [sd_boot_raw, sd_struct_raw, sd_transfer_dedup, sd_pred_raw, sd_fire]
    # Also compute exact joint LTV + de-duplicated other 3 components (zero double-counting!)
    sd_ltv_dedup_raw = math.sqrt(ltv_joint_boot_struct + sd_transfer_dedup ** 2 + sd_pred_raw ** 2 + sd_fire ** 2)
    p_ltv_raw = float(0.5 * (1.0 + math.erf(m_raw / (sd_ltv_dedup_raw * math.sqrt(2.0)))) * 100.0)

    # Also compute exact joint LTV + de-duplicated for Legacy reconciled mean (-37.95)
    sd_transfer_dedup_leg = float(np.std([v1_m1, v1_m3, v2_hl["NEE_mean_TgC_yr"]], ddof=1))
    sd_ltv_dedup_leg = math.sqrt(ltv_joint_boot_struct + sd_transfer_dedup_leg ** 2 + leg_sds_5[3] ** 2 + sd_fire ** 2)
    m_leg = float(v2_hl["Total_Budget_TgC_yr"])
    p_ltv_leg = float(0.5 * (1.0 + math.erf(m_leg / (sd_ltv_dedup_leg * math.sqrt(2.0)))) * 100.0)

    # 2. Multi-window time-scale uncertainty propagation (separating systematic vs autocorrelated IAV!)
    def multi_window_prop(ts_25, sd_sys):
        r1 = float(np.corrcoef(ts_25[:-1], ts_25[1:])[0, 1])
        sd_iav = float(np.std(ts_25, ddof=1))
        wins = {}
        for lbl, sl in [("2001-2025 (25 yr)", slice(0, 25)), ("2001-2010 (10 yr)", slice(0, 10)),
                        ("2016-2025 (10 yr)", slice(15, 25)), ("2021-2025 (5 yr)", slice(20, 25)),
                        ("Single year (1 yr)", slice(24, 25))]:
            sub = ts_25[sl]
            T = len(sub)
            n_eff = max(1.0, T * (1.0 - max(r1, 0.0)) / (1.0 + max(r1, 0.0))) if T > 1 else 1.0
            sd_var_t = sd_iav / math.sqrt(n_eff)
            sd_win = math.sqrt(sd_sys ** 2 + sd_var_t ** 2)
            m_w = float(sub.mean())
            p_w = float(0.5 * (1.0 + math.erf(m_w / (sd_win * math.sqrt(2.0)))) * 100.0)
            wins[lbl] = {
                "mean_TgC_yr": round(m_w, 2),
                "T_yr": T,
                "N_eff": round(n_eff, 2),
                "sigma_sys": round(sd_sys, 2),
                "sigma_IAV_eff": round(sd_var_t, 2),
                "sigma_window_total": round(sd_win, 2),
                "CI90": [round(m_w - 1.64485 * sd_win, 2), round(m_w + 1.64485 * sd_win, 2)],
                "P_norm_ge0_pct": round(p_w, 2),
            }
        return {"lag1_autocorr_r1": round(r1, 3), "annual_IAV_sd": round(sd_iav, 2), "windows": wins}

    ts_raw_tot = yr_series["E0_NEE_raw_anchored"] + fire_mean + rts_mean
    ts_leg_tot = yr_series["E2_Legacy_1_14_12"] + fire_mean + rts_mean
    win_raw = multi_window_prop(ts_raw_tot, sd_ltv_dedup_raw)
    win_leg = multi_window_prop(ts_leg_tot, float(v2_hl["Total_SD_TgC_yr"]))

    # 3. Explicit Multi-Scale Empirical LOSO Prediction-Interval Coverage (Monthly vs Strict 12-mo vs >=10-mo)
    #    Use out-of-fold residuals on other sites (leave-one-site-out SD calibration) for zero leakage!
    def loso_pi_coverage(df_sub, obs_col, pred_col, site_col="site_id"):
        inside90, inside95 = [], []
        for s in df_sub[site_col].unique():
            tr_err = df_sub[df_sub[site_col] != s][obs_col].values - df_sub[df_sub[site_col] != s][pred_col].values
            sd_tr = float(np.std(tr_err, ddof=1))
            te = df_sub[df_sub[site_col] == s]
            abs_e = np.abs(te[obs_col].values - te[pred_col].values)
            inside90.extend((abs_e <= 1.64485 * sd_tr).tolist())
            inside95.extend((abs_e <= 1.95996 * sd_tr).tolist())
        return {
            "n": int(len(inside90)),
            "empirical_90PI_coverage_pct": round(float(np.mean(inside90) * 100.0), 1),
            "empirical_95PI_coverage_pct": round(float(np.mean(inside95) * 100.0), 1),
        }

    coverage_multiscale = {}
    for col in ["E0_NEE_raw_anchored", "E2_Legacy_1_14_12", "E3_Empirical_Diag_14QTP", "E4_Empirical_GLS_14QTP"]:
        coverage_multiscale[col] = {
            "monthly_site_months_n600": loso_pi_coverage(pf_oof, "obs_NEE", col),
            "strict_12mo_site_years_n34": loso_pi_coverage(df_sy_12, "obs_annual_gCm2yr", col),
            "strict_12mo_excl_Shuanghu_n33": loso_pi_coverage(df_sy_12_nosh, "obs_annual_gCm2yr", col),
            "ge10mo_site_years_n44": loso_pi_coverage(df_sy_ge10, "obs_annual_gCm2yr", col),
        }

    out = {
        "bootstrap_B100_NEE_raw": {
            "mean_RF": round(float(boot_rf.mean()), 2),
            "mean_GBDT": round(float(boot_gb.mean()), 2),
            "sd_RF": round(float(boot_rf.std(ddof=1)), 2),
            "sd_GBDT": round(float(boot_gb.std(ddof=1)), 2),
            "sd_ensemble_mean": round(sd_boot_raw, 2),
            "corr_RF_vs_GBDT": round(r_rf_gb, 4),
            "law_of_total_variance_SD_boot_plus_struct": round(math.sqrt(ltv_joint_boot_struct), 2),
            "within_family_sampling_SD": round(math.sqrt(e_var_within), 2),
            "between_family_struct_SD": round(math.sqrt(var_between_boot), 2),
            "empirical_pooled_200_SD": round(math.sqrt(emp_var_200), 2),
        },
        "NEE_raw_anchored_uncertainty": {
            "mean_2001_2025_Total_TgC_yr": round(m_raw, 2),
            "components_5_dedup_SD": {
                "sigma_boot_B100": round(sd_boot_raw, 2),
                "sigma_struct_RF_GBDT": round(sd_struct_raw, 2),
                "sigma_transfer_dedup": round(sd_transfer_dedup, 2),
                "sigma_transfer_orig_with_RF_GB": round(sd_transfer_orig_raw, 2),
                "sigma_pred_expanded": round(sd_pred_raw, 2),
                "sigma_fire_rts": round(sd_fire, 2),
            },
            "joint_LTV_dedup_total_SD": round(sd_ltv_dedup_raw, 2),
            "joint_LTV_dedup_CI90": [round(m_raw - 1.64485 * sd_ltv_dedup_raw, 2), round(m_raw + 1.64485 * sd_ltv_dedup_raw, 2)],
            "joint_LTV_dedup_P_norm_ge0_pct": round(p_ltv_raw, 2),
            "additive_5comp_covariance_sensitivity": cov_sensitivity(m_raw, raw_sds_5_dedup),
        },
        "Legacy_reconciled_uncertainty": {
            "mean_2001_2025_Total_TgC_yr": round(m_leg, 2),
            "sigma_transfer_dedup": round(sd_transfer_dedup_leg, 2),
            "joint_LTV_dedup_total_SD": round(sd_ltv_dedup_leg, 2),
            "joint_LTV_dedup_CI90": [round(m_leg - 1.64485 * sd_ltv_dedup_leg, 2), round(m_leg + 1.64485 * sd_ltv_dedup_leg, 2)],
            "joint_LTV_dedup_P_norm_ge0_pct": round(p_ltv_leg, 2),
            "additive_5comp_covariance_sensitivity": cov_sensitivity(m_leg, leg_sds_5),
        },
        "multi_window_propagation_NEE_raw_anchored": win_raw,
        "multi_window_propagation_Legacy_reconciled": win_leg,
        "empirical_LOSO_coverage_multiscale": coverage_multiscale,
    }
    print("  [R2] NEE_raw (=anchored) LTV-dedup:", out["NEE_raw_anchored_uncertainty"]["mean_2001_2025_Total_TgC_yr"],
          "±", out["NEE_raw_anchored_uncertainty"]["joint_LTV_dedup_total_SD"],
          "90% UI:", out["NEE_raw_anchored_uncertainty"]["joint_LTV_dedup_CI90"],
          "P_norm:", out["NEE_raw_anchored_uncertainty"]["joint_LTV_dedup_P_norm_ge0_pct"])
    print("  [R2] Legacy cov sensitivity rho=0..+0.5:", {k: (v["sigma_total"], v["P_norm_ge0_pct"]) for k, v in out["Legacy_reconciled_uncertainty"]["additive_5comp_covariance_sensitivity"].items()})
    print("  [R2] Multi-scale LOSO coverage (E0 raw/anchored):", coverage_multiscale["E0_NEE_raw_anchored"])
    return out


# =============================================================================
# PART R3: UNIFIED UNCALIBRATED VS LOSO-CALIBRATED TOWER DEPLOYMENT GAINS
# =============================================================================
def part_r3_unified_wp5_calibration(r2_out):
    print("\n=== [R3] Unified Uncalibrated vs Empirically LOSO-Calibrated Tower Deployment Gains ===")
    sens = json.loads((OUT_DIR / "v2_reviewer_sensitivities.json").read_text(encoding="utf-8"))
    ext = json.loads((OUT_DIR / "v2_external_review_complete_audit.json").read_text(encoding="utf-8"))
    v2_comp = json.loads((OUT_DIR / "v2_comprehensive_results.json").read_text(encoding="utf-8"))

    ratio_cal = float(ext["P8_wp5_magnitude_and_duration"]["loso_magnitude_calibration"]["sum_actual_over_sum_pred_ratio"])
    slope_cal = float(ext["P8_wp5_magnitude_and_duration"]["loso_magnitude_calibration"]["ols_slope_actual_on_pred"])

    # Compute boot variance share under BOTH Legacy 5-comp (42.6%) AND NEE-anchored LTV-dedup!
    v2_hl = v2_comp["part_B_WP3_WP4_WP5_V2_full_data"]["v2_headline_budget_2001_2025"]
    v2_eq7 = v2_comp["part_B_WP3_WP4_WP5_V2_full_data"]["v2_uncertainty_Eq7_expanded"]
    share_boot_leg = float((v2_eq7["sigma_boot_TgC_yr"] ** 2) / (v2_hl["Total_SD_TgC_yr"] ** 2))
    sd_within = r2_out["bootstrap_B100_NEE_raw"]["within_family_sampling_SD"]
    sd_ltv_raw = r2_out["NEE_raw_anchored_uncertainty"]["joint_LTV_dedup_total_SD"]
    share_boot_raw = float((sd_within ** 2) / (sd_ltv_raw ** 2))

    def calc_total_sd_drop(gp_var_drop_pct, boot_share):
        f = gp_var_drop_pct / 100.0
        new_tot_var_ratio = (1.0 - boot_share) + boot_share * (1.0 - f)
        return round((1.0 - math.sqrt(max(new_tot_var_ratio, 0.0))) * 100.0, 2)

    rows = []
    # 7 kernels from v2_reviewer_sensitivities.json
    for kd in sens["wp5_v2_extended_diagnostics"]["kernel_sensitivity_envelope"]:
        g1 = float(kd["epistemic_var_red_1tower_pct"])
        g5 = float(kd["epistemic_var_red_5tower_pct"])
        rows.append({
            "config": kd["config"],
            "overlap_pct": kd["rf_gbdt_overlap_pct"],
            "uncal_GP_var_1t_pct": round(g1, 1),
            "uncal_GP_var_5t_pct": round(g5, 1),
            "cal_ratio_GP_var_1t_pct": round(g1 * ratio_cal, 1),
            "cal_ratio_GP_var_5t_pct": round(g5 * ratio_cal, 1),
            "cal_ols_GP_var_1t_pct": round(g1 * slope_cal, 1),
            "cal_ols_GP_var_5t_pct": round(g5 * slope_cal, 1),
            "uncal_total_SD_drop_1t_leg_pct": calc_total_sd_drop(g1, share_boot_leg),
            "uncal_total_SD_drop_5t_leg_pct": calc_total_sd_drop(g5, share_boot_leg),
            "cal_total_SD_drop_1t_leg_pct": calc_total_sd_drop(g1 * ratio_cal, share_boot_leg),
            "cal_total_SD_drop_5t_leg_pct": calc_total_sd_drop(g5 * ratio_cal, share_boot_leg),
            "uncal_total_SD_drop_1t_raw_pct": calc_total_sd_drop(g1, share_boot_raw),
            "uncal_total_SD_drop_5t_raw_pct": calc_total_sd_drop(g5, share_boot_raw),
            "cal_total_SD_drop_1t_raw_pct": calc_total_sd_drop(g1 * ratio_cal, share_boot_raw),
            "cal_total_SD_drop_5t_raw_pct": calc_total_sd_drop(g5 * ratio_cal, share_boot_raw),
        })
    # Duration sensitivity (T = 1, 3, 5 yr)
    for dd in ext["P8_wp5_magnitude_and_duration"]["observation_duration_sensitivity"]:
        g1 = float(dd["epistemic_var_red_1tower_pct"])
        g5 = float(dd["epistemic_var_red_5tower_pct"])
        rows.append({
            "config": f"duration_{int(dd['observation_duration_yr'])}yr",
            "overlap_pct": 96.8,
            "uncal_GP_var_1t_pct": round(g1, 1),
            "uncal_GP_var_5t_pct": round(g5, 1),
            "cal_ratio_GP_var_1t_pct": round(g1 * ratio_cal, 1),
            "cal_ratio_GP_var_5t_pct": round(g5 * ratio_cal, 1),
            "cal_ols_GP_var_1t_pct": round(g1 * slope_cal, 1),
            "cal_ols_GP_var_5t_pct": round(g5 * slope_cal, 1),
            "uncal_total_SD_drop_1t_leg_pct": calc_total_sd_drop(g1, share_boot_leg),
            "uncal_total_SD_drop_5t_leg_pct": calc_total_sd_drop(g5, share_boot_leg),
            "cal_total_SD_drop_1t_leg_pct": calc_total_sd_drop(g1 * ratio_cal, share_boot_leg),
            "cal_total_SD_drop_5t_leg_pct": calc_total_sd_drop(g5 * ratio_cal, share_boot_leg),
            "uncal_total_SD_drop_1t_raw_pct": calc_total_sd_drop(g1, share_boot_raw),
            "uncal_total_SD_drop_5t_raw_pct": calc_total_sd_drop(g5, share_boot_raw),
            "cal_total_SD_drop_1t_raw_pct": calc_total_sd_drop(g1 * ratio_cal, share_boot_raw),
            "cal_total_SD_drop_5t_raw_pct": calc_total_sd_drop(g5 * ratio_cal, share_boot_raw),
        })

    out = {
        "calibration_ratio_actual_over_pred": round(ratio_cal, 4),
        "calibration_ols_slope": round(slope_cal, 4),
        "boot_variance_share_legacy": round(share_boot_leg, 4),
        "boot_variance_share_NEE_anchored_LTV": round(share_boot_raw, 4),
        "unified_table": rows,
    }
    b0 = rows[0]
    print(f"  [R3] Baseline (boot_share_leg={share_boot_leg*100:.1f}%, boot_share_raw={share_boot_raw*100:.1f}%):")
    print(f"       Uncal GP var: 1t={b0['uncal_GP_var_1t_pct']}%, 5t={b0['uncal_GP_var_5t_pct']}% -> Cal (x{ratio_cal:.3f}): 1t={b0['cal_ratio_GP_var_1t_pct']}%, 5t={b0['cal_ratio_GP_var_5t_pct']}%")
    print(f"       Total SD (leg): Uncal 1t={b0['uncal_total_SD_drop_1t_leg_pct']}%, 5t={b0['uncal_total_SD_drop_5t_leg_pct']}% -> Cal: 1t={b0['cal_total_SD_drop_1t_leg_pct']}%, 5t={b0['cal_total_SD_drop_5t_leg_pct']}%")
    print(f"       Total SD (raw): Uncal 1t={b0['uncal_total_SD_drop_1t_raw_pct']}%, 5t={b0['uncal_total_SD_drop_5t_raw_pct']}% -> Cal: 1t={b0['cal_total_SD_drop_1t_raw_pct']}%, 5t={b0['cal_total_SD_drop_5t_raw_pct']}%")
    return out


# =============================================================================
# PART R4: DIRECT SUB-PIXEL NONLINEAR AGGREGATION (JENSEN'S INEQUALITY) TEST
# =============================================================================
def part_r4_direct_subpixel_jensen_test(cube, extra, models_nee):
    print("\n=== [R4] Direct Sub-Pixel Nonlinear Aggregation (Jensen's Inequality) Test on Native MODIS HDF4 Tiles ===")
    from pyhdf.SD import SD, SDC
    from pyproj import Transformer

    m_rf, m_gb = models_nee
    ice_free_vec = 1.0 - extra["water_ice_vec_frac"]
    pf_mask = (cube["pf2010_frac"] >= 0.5) & (ice_free_vec >= 0.8)
    r_all, c_all = np.where(pf_mask)
    tri_all = extra["glo_tri"][r_all, c_all]

    # Stratify 150 0.05-deg permafrost pixels evenly across 5 terrain-ruggedness quintiles!
    rng = np.random.default_rng(2029)
    qs = np.nanpercentile(tri_all, [0, 20, 40, 60, 80, 100])
    sel_idx = []
    for q0, q1 in zip(qs[:-1], qs[1:]):
        cand = np.where((tri_all >= q0) & (tri_all <= q1))[0]
        pick = rng.choice(cand, min(30, len(cand)), replace=False)
        sel_idx.extend(pick.tolist())
    sel_idx = np.array(sel_idx)
    r_sel, c_sel = r_all[sel_idx], c_all[sel_idx]
    n_cells = len(r_sel)

    # Coordinate transformer WGS84 -> MODIS Sinusoidal
    sinu_proj = "+proj=sinu +R=6371007.181 +nadgrids=@null +wktext"
    to_sinu = Transformer.from_crs("EPSG:4326", sinu_proj, always_xy=True)

    # Tile grid constants for MODIS Sinusoidal
    T_SIZE = 1111950.5196666666
    X_MIN_GLOBAL = -20015109.354
    Y_MAX_GLOBAL = 10007554.677

    # Locate 2020 MOD13Q1 (250 m NDVI) & MOD11A2 (1 km LST) HDF4 files
    ndvi_files_2020 = sorted(glob.glob(str(RAW / "MODIS/MOD13Q1/2020/*/*.hdf")) + glob.glob(str(RAW / "MODIS/MOD13Q1/MOD13Q1.A2020*.hdf")) + glob.glob(str(RAW / "MODIS/MOD13Q1/**/*.A2020*.hdf"), recursive=True))
    lst_files_2020 = sorted(glob.glob(str(RAW / "MODIS/MOD11A2/2020/*/*.hdf")) + glob.glob(str(RAW / "MODIS/MOD11A2/MOD11A2.A2020*.hdf")) + glob.glob(str(RAW / "MODIS/MOD11A2/**/*.A2020*.hdf"), recursive=True))
    print(f"  Found 2020 MODIS HDF4 tiles: MOD13Q1={len(ndvi_files_2020)}, MOD11A2={len(lst_files_2020)}")

    # Group files by (month, tile_hv)
    def parse_hdf_map(flist):
        mp = {}
        for fp in flist:
            bn = os.path.basename(fp)
            parts = bn.split(".")
            doy_str = [p for p in parts if p.startswith("A2020")]
            hv_str = [p for p in parts if p.startswith("h") and "v" in p and len(p) == 6]
            if not doy_str or not hv_str:
                continue
            doy = int(doy_str[0][5:8])
            mo = min(12, max(1, int((doy - 1) // 30.4) + 1))
            mp.setdefault((mo, hv_str[0]), []).append(fp)
        return mp

    ndvi_map = parse_hdf_map(ndvi_files_2020)
    lst_map = parse_hdf_map(lst_files_2020)

    # For each of the 150 cells, build a 5x5 sub-grid of 25 sub-pixel centers (0.01 deg ~ 1 km spacing inside the 0.05 deg cell)
    sub_offsets = np.linspace(-0.02, 0.02, 5)
    ox, oy = np.meshgrid(sub_offsets, sub_offsets)
    ox, oy = ox.ravel(), oy.ravel()  # 25 sub-pixels per 0.05-deg cell!

    cell_lons = 75.0 + (c_sel + 0.5) * 0.05
    cell_lats = 38.0 - (r_sel + 0.5) * 0.05
    sub_lons = (cell_lons[:, None] + ox[None, :]).ravel()
    sub_lats = (cell_lats[:, None] + oy[None, :]).ravel()
    sx, sy = to_sinu.transform(sub_lons, sub_lats)
    h_idx = np.floor((sx - X_MIN_GLOBAL) / T_SIZE).astype(int)
    v_idx = np.floor((Y_MAX_GLOBAL - sy) / T_SIZE).astype(int)
    hv_labels = np.array([f"h{h:02d}v{v:02d}" for h, v in zip(h_idx, v_idx)])
    # Row/col inside 4800x4800 (250 m) and 1200x1200 (1 km)
    col_4800 = np.clip(np.floor(((sx - X_MIN_GLOBAL) % T_SIZE) / (T_SIZE / 4800.0)).astype(int), 0, 4799)
    row_4800 = np.clip(np.floor(((Y_MAX_GLOBAL - sy) % T_SIZE) / (T_SIZE / 4800.0)).astype(int), 0, 4799)
    col_1200 = np.clip(col_4800 // 4, 0, 1199)
    row_1200 = np.clip(row_4800 // 4, 0, 1199)

    sub_ndvi = np.full((12, n_cells * 25), np.nan, dtype=np.float32)
    sub_lst = np.full((12, n_cells * 25), np.nan, dtype=np.float32)
    unique_hvs = sorted(set(hv_labels))

    for mo in range(1, 13):
        for hv in unique_hvs:
            idx_hv = np.where(hv_labels == hv)[0]
            # Extract MOD13Q1 250 m NDVI (mean across granules in month)
            fl_n = ndvi_map.get((mo, hv), [])
            if fl_n:
                acc_n = np.zeros(len(idx_hv), dtype=np.float64)
                cnt_n = np.zeros(len(idx_hv), dtype=np.int32)
                for fp in fl_n:
                    try:
                        sd = SD(fp, SDC.READ)
                        arr = sd.select("250m 16 days NDVI").get()
                        vals = arr[row_4800[idx_hv], col_4800[idx_hv]].astype(np.float64) * 0.0001
                        ok = (vals >= -0.2) & (vals <= 1.0)
                        acc_n[ok] += vals[ok]
                        cnt_n[ok] += 1
                        sd.end()
                    except Exception:
                        pass
                sub_ndvi[mo - 1, idx_hv] = np.where(cnt_n > 0, acc_n / np.maximum(cnt_n, 1), np.nan)

            # Extract MOD11A2 1 km daytime LST
            fl_l = lst_map.get((mo, hv), [])
            if fl_l:
                acc_l = np.zeros(len(idx_hv), dtype=np.float64)
                cnt_l = np.zeros(len(idx_hv), dtype=np.int32)
                for fp in fl_l:
                    try:
                        sd = SD(fp, SDC.READ)
                        arr = sd.select("LST_Day_1km").get()
                        vals = arr[row_1200[idx_hv], col_1200[idx_hv]].astype(np.float64) * 0.02
                        ok = (vals >= 200.0) & (vals <= 340.0)
                        acc_l[ok] += vals[ok]
                        cnt_l[ok] += 1
                        sd.end()
                    except Exception:
                        pass
                sub_lst[mo - 1, idx_hv] = np.where(cnt_l > 0, acc_l / np.maximum(cnt_l, 1), np.nan)

    # Reshape to (12, n_cells, 25) and fill isolated NaN sub-pixels with cell-month mean from valid sub-pixels (or 0.05-deg cube)
    y2020_idx = 19  # 2020
    df_coarse = v2mod.build_v2_pixel_year_df(cube, extra, y2020_idx, r_sel, c_sel, mode="primary")
    sub_ndvi = sub_ndvi.reshape(12, n_cells, 25)
    sub_lst = sub_lst.reshape(12, n_cells, 25)

    # Compare 3 ways on the EXACT 150 stratified permafrost cells across all 12 months of 2020:
    # (A) Predict-then-aggregate: E_sub[ f(X_sub) ] using actual 25 sub-pixels of 250 m NDVI & 1 km LST
    # (B) Aggregate-then-predict (matched mean): f( E_sub[X_sub] ) using cell-averaged sub-pixel NDVI & LST
    # (C) Operational 0.05-deg CMG prediction: f( X_CMG_005 )
    ann_sub_then_agg = np.zeros(n_cells, dtype=np.float64)
    ann_agg_then_pred = np.zeros(n_cells, dtype=np.float64)
    ann_cmg_pred = np.zeros(n_cells, dtype=np.float64)
    within_ndvi_sd, within_lst_sd = [], []

    for mo_i in range(12):
        df_m = df_coarse.iloc[mo_i * n_cells:(mo_i + 1) * n_cells].copy().reset_index(drop=True)
        # Fill missing sub-pixels with cell mean or CMG fallback
        cmg_ndvi = df_m["ndvi"].values
        cmg_lst = df_m["lst_day_k"].values
        sn = sub_ndvi[mo_i].copy()
        sl = sub_lst[mo_i].copy()
        for ci in range(n_cells):
            mn = np.nanmean(sn[ci]) if np.isfinite(sn[ci]).any() else cmg_ndvi[ci]
            ml = np.nanmean(sl[ci]) if np.isfinite(sl[ci]).any() else cmg_lst[ci]
            sn[ci] = np.where(np.isfinite(sn[ci]), sn[ci], mn)
            sl[ci] = np.where(np.isfinite(sl[ci]), sl[ci], ml)
            if np.isfinite(sub_ndvi[mo_i, ci]).sum() >= 5:
                within_ndvi_sd.append(float(np.nanstd(sub_ndvi[mo_i, ci])))
            if np.isfinite(sub_lst[mo_i, ci]).sum() >= 5:
                within_lst_sd.append(float(np.nanstd(sub_lst[mo_i, ci])))

        # (C) Operational CMG
        p_cmg = 0.5 * (fast_predict_df(m_rf, df_m) + fast_predict_df(m_gb, df_m))
        ann_cmg_pred += p_cmg

        # (B) Aggregate-then-predict on sub-pixel cell mean
        df_mean = df_m.copy()
        df_mean["ndvi"] = sn.mean(axis=1)
        df_mean["lst_day_k"] = sl.mean(axis=1)
        p_agg = 0.5 * (fast_predict_df(m_rf, df_mean) + fast_predict_df(m_gb, df_mean))
        ann_agg_then_pred += p_agg

        # (A) Predict at all 25 sub-pixels per cell, then average!
        df_rep = df_m.loc[np.repeat(np.arange(n_cells), 25)].copy().reset_index(drop=True)
        df_rep["ndvi"] = sn.ravel()
        df_rep["lst_day_k"] = sl.ravel()
        p_sub = 0.5 * (fast_predict_df(m_rf, df_rep) + fast_predict_df(m_gb, df_rep)).reshape(n_cells, 25).mean(axis=1)
        ann_sub_then_agg += p_sub

    jensen_diff = ann_sub_then_agg - ann_agg_then_pred  # pure nonlinear Jensen aggregation bias!
    total_scale_diff = ann_sub_then_agg - ann_cmg_pred  # Jensen + CMG vs HDF4 retrieval mean difference!
    pf_area_tg = 1.005069  # 1.005e6 km2 -> 1 g C m^-2 yr^-1 ~ 1.005 Tg C yr^-1

    out = {
        "n_stratified_005deg_cells": int(n_cells),
        "subpixels_per_cell": 25,
        "year_tested": 2020,
        "valid_subpixel_coverage_pct": {
            "MOD13Q1_250m_NDVI": round(float(np.isfinite(sub_ndvi).mean() * 100.0), 1),
            "MOD11A2_1km_LST": round(float(np.isfinite(sub_lst).mean() * 100.0), 1),
        },
        "mean_within_005deg_cell_SD": {
            "NDVI_250m_SD": round(float(np.mean(within_ndvi_sd)), 4),
            "LST_1km_SD_K": round(float(np.mean(within_lst_sd)), 2),
        },
        "mean_annual_NEE_gCm2yr": {
            "A_subpixel_predict_then_aggregate": round(float(ann_sub_then_agg.mean()), 2),
            "B_aggregate_then_predict_same_mean": round(float(ann_agg_then_pred.mean()), 2),
            "C_operational_005deg_CMG": round(float(ann_cmg_pred.mean()), 2),
        },
        "pure_Jensen_nonlinear_bias_A_minus_B": {
            "mean_gCm2yr": round(float(jensen_diff.mean()), 2),
            "median_gCm2yr": round(float(np.median(jensen_diff)), 2),
            "p05_p95_gCm2yr": [round(float(np.percentile(jensen_diff, 5)), 2), round(float(np.percentile(jensen_diff, 95)), 2)],
            "RMSE_gCm2yr": round(float(np.sqrt(np.mean(jensen_diff ** 2))), 2),
            "implied_regional_TgC_yr": round(float(jensen_diff.mean() * pf_area_tg), 2),
        },
        "total_subpixel_vs_CMG_A_minus_C": {
            "mean_gCm2yr": round(float(total_scale_diff.mean()), 2),
            "RMSE_gCm2yr": round(float(np.sqrt(np.mean(total_scale_diff ** 2))), 2),
            "implied_regional_TgC_yr": round(float(total_scale_diff.mean() * pf_area_tg), 2),
        },
    }
    print("  [R4] Sub-pixel Jensen nonlinear test:", json.dumps(out, indent=2))
    return out


# =============================================================================
# PART R5: TPDC QTP GRASSLAND 21-YEAR COMMON-VALID-MASK CLOSURE AUDIT
# =============================================================================
def part_r5_qtp_grassland_closure(cube, pf2010_vec_wt):
    print("\n=== [R5] TPDC QTP Grassland 21-Year Common-Valid-Mask Closure Audit ===")
    pf_wt_v1 = cube["pixel_area_m2"] * cube["pf2010_frac"] * (1.0 - cube["water_ice_frac"])
    res_ind = {"NEE": [], "GPP": [], "RECO": []}
    res_com = {"NEE": [], "GPP": [], "RECO": []}
    res_com_vec = {"NEE": [], "GPP": [], "RECO": []}
    max_abs_closure_err = 0.0

    for yr in range(2001, 2022):
        base_d = (VERIFIED / "05_环境驱动与区域基线" / "高原草地碳通量2020") if yr == 2020 else (VERIFIED / "05_环境驱动与区域基线" / "高原草地碳通量_2001-2021")
        arrs = {}
        for v in ["NEP", "GPP", "RECO"]:
            p = base_d / f"{v}_QTP_GRASSLAND_{yr}.tif"
            with rasterio.open(p) as src:
                dst = np.full((H, W), np.nan, dtype=np.float32)
                reproject(source=rasterio.band(src, 1), destination=dst, src_transform=src.transform, src_crs=src.crs,
                          dst_transform=TARGET_TRANSFORM, dst_crs="EPSG:4326", src_nodata=-9999.0, dst_nodata=np.nan, resampling=Resampling.average)
                arrs[v] = dst
        m_com = np.isfinite(arrs["NEP"]) & np.isfinite(arrs["GPP"]) & np.isfinite(arrs["RECO"]) & \
                (arrs["NEP"] > -2000) & (arrs["NEP"] < 3000) & (arrs["GPP"] > -2000) & (arrs["GPP"] < 3000) & (arrs["RECO"] > -2000) & (arrs["RECO"] < 3000)

        for v_src, v_out, sign in [("NEP", "NEE", -1.0), ("GPP", "GPP", 1.0), ("RECO", "RECO", 1.0)]:
            a_ind = np.where((arrs[v_src] > -2000) & (arrs[v_src] < 3000) & np.isfinite(arrs[v_src]), arrs[v_src], 0.0)
            a_com = np.where(m_com, arrs[v_src], 0.0)
            res_ind[v_out].append(float(sign * np.sum(a_ind * pf_wt_v1) * 1e-12))
            res_com[v_out].append(float(sign * np.sum(a_com * pf_wt_v1) * 1e-12))
            res_com_vec[v_out].append(float(sign * np.sum(a_com * pf2010_vec_wt) * 1e-12))
        err_yr = abs(res_com["NEE"][-1] - (res_com["RECO"][-1] - res_com["GPP"][-1]))
        max_abs_closure_err = max(max_abs_closure_err, err_yr)

    out = {
        "years": "2001-2021 (n=21)",
        "individual_masks_MCD12Q1_legacy": {k: round(float(np.mean(v)), 2) for k, v in res_ind.items()},
        "common_valid_intersection_MCD12Q1": {k: round(float(np.mean(v)), 2) for k, v in res_com.items()},
        "common_valid_intersection_250m_VecMask": {k: round(float(np.mean(v)), 2) for k, v in res_com_vec.items()},
        "common_valid_2002_2021_MCD12Q1": {k: round(float(np.mean(v[1:])), 2) for k, v in res_com.items()},
        "extra_GPP_on_RECO_NEP_nodata_pixels_TgC_yr": round(float(np.mean(res_ind["GPP"]) - np.mean(res_com["GPP"])), 2),
        "max_annual_closure_error_common_mask_TgC_yr": round(float(max_abs_closure_err), 6),
    }
    print("  [R5] TPDC QTP Grassland closure audit:", json.dumps(out, indent=2))
    return out


# =============================================================================
# PART R6: CHEN ET AL. (2025) STUDY VS LOCATION GROUPING & FORMULA AUDIT
# =============================================================================
def part_r6_chen2025_unit_audit():
    print("\n=== [R6] Chen et al. (2025) Independent Study vs Unique Location Audit ===")
    ch = pd.read_csv(VERIFIED / "01_高原通量/高寒草甸草原箱法样地/Chen_研究区85条温控对照碳交换汇总.csv")
    ch["dt"] = pd.to_numeric(ch["Warming size"], errors="coerce")
    ch["er_ck"] = pd.to_numeric(ch["ER_CK-mean"], errors="coerce")
    ch["er_t"] = pd.to_numeric(ch["ER_T-mean"], errors="coerce")
    ch["nee_ck"] = pd.to_numeric(ch["NEE_CK-mean"], errors="coerce")
    ch["nee_t"] = pd.to_numeric(ch["NEE_T-mean"], errors="coerce")
    ch["er_pct_per_C"] = np.where((ch["er_ck"] > 0) & (ch["dt"] > 0), (ch["er_t"] - ch["er_ck"]) / ch["er_ck"] * 100.0 / ch["dt"], np.nan)
    ch["dnee_raw"] = ch["nee_t"] - ch["nee_ck"]
    ch["coord_key"] = ch["latitude"].round(2).astype(str) + "_" + ch["longitude"].round(2).astype(str)

    # Check exact study count, ER-only & NEE-only studies, and coordinate-clustered grouping!
    study_ids = sorted(ch["No."].unique().tolist())
    er_only = [int(k) for k, g in ch.groupby("No.") if g["er_pct_per_C"].notna().any() and not g["dnee_raw"].notna().any()]
    nee_only = [int(k) for k, g in ch.groupby("No.") if g["dnee_raw"].notna().any() and not g["er_pct_per_C"].notna().any()]

    # Aggregate by exact unique (lat, lon) coordinate
    loc_er, loc_nee_pos, loc_flip = [], [], []
    for ck, g in ch.groupby(["latitude", "longitude"]):
        if g["er_pct_per_C"].notna().any():
            loc_er.append(float(g["er_pct_per_C"].mean()))
        if g["dnee_raw"].notna().any():
            loc_nee_pos.append(bool(g["dnee_raw"].mean() > 0))
            loc_flip.append(bool((g["nee_ck"].mean() < 0) and (g["nee_t"].mean() > 0)))
    loc_er = np.array(loc_er)
    rng = np.random.default_rng(42)
    b_loc = [float(np.mean(rng.choice(loc_er, len(loc_er), replace=True))) for _ in range(5000)]

    out = {
        "n_total_studies_No": int(len(study_ids)),
        "n_unique_lat_lon_coords": int(ch[["latitude", "longitude"]].drop_duplicates().shape[0]),
        "study_with_ER_only_no_NEE": er_only,
        "study_with_NEE_only_no_ER": nee_only,
        "formula_ER_pct_per_C": "[(ER_warm - ER_ctrl) / ER_ctrl * 100%] / delta_T, computed per treatment-year row (ER_ctrl > 0, delta_T > 0), then averaged per independent unit",
        "by_unique_coordinate_site": {
            "k_ER_coords": int(len(loc_er)),
            "mean_ER_pct_per_C": round(float(loc_er.mean()), 2),
            "median_ER_pct_per_C": round(float(np.median(loc_er)), 2),
            "boot_95ci_ER": [round(float(np.percentile(b_loc, 2.5)), 2), round(float(np.percentile(b_loc, 97.5)), 2)],
            "pct_coords_ER_increased": round(float((loc_er > 0).mean() * 100.0), 1),
            "k_NEE_coords": int(len(loc_nee_pos)),
            "n_coords_shifted_toward_emission": int(sum(loc_nee_pos)),
            "pct_coords_shifted_toward_emission": round(float(np.mean(loc_nee_pos) * 100.0), 1),
            "n_coords_flipped_sink_to_source": int(sum(loc_flip)),
        },
    }
    print("  [R6] Chen 2025 unit audit:", json.dumps(out, indent=2))
    return out


def main():
    df_v2 = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")
    print("[INIT] Loading spatial cubes into RAM (dict(np.load))...")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    v2_comp = json.loads((OUT_DIR / "v2_comprehensive_results.json").read_text(encoding="utf-8"))
    v2_hl = v2_comp["part_B_WP3_WP4_WP5_V2_full_data"]["v2_headline_budget_2001_2025"]
    fire_mean = float(v2_hl["Fire_GFED_TgC_yr"])
    rts_mean = float(v2_hl["RTS_TgC_yr"])
    pf2010_vec_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * (1.0 - extra["water_ice_vec_frac"])

    r1, pf_oof, df_sy_12, df_sy_12_nosh, df_sy_ge10, yr_series, models_nee = part_r1_reconciliation_and_annual_loso(
        df_v2, cube, extra, pf2010_vec_wt, fire_mean, rts_mean
    )
    r2 = part_r2_joint_uncertainty_covariance_and_coverage(
        df_v2, cube, extra, pf2010_vec_wt, pf_oof, df_sy_12, df_sy_12_nosh, df_sy_ge10, yr_series, fire_mean, rts_mean
    )
    r3 = part_r3_unified_wp5_calibration(r2)
    r4 = part_r4_direct_subpixel_jensen_test(cube, extra, models_nee)
    r5 = part_r5_qtp_grassland_closure(cube, pf2010_vec_wt)
    r6 = part_r6_chen2025_unit_audit()

    summary = {
        "R1_reconciliation_and_annual_loso": r1,
        "R2_joint_uncertainty_covariance_and_coverage": r2,
        "R3_unified_wp5_calibration": r3,
        "R4_direct_subpixel_jensen_test": r4,
        "R5_qtp_grassland_closure": r5,
        "R6_chen2025_unit_audit": r6,
    }
    out_path = OUT_DIR / "v2_round2_complete_audit.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Round-2 complete empirical audit -> {out_path}")


if __name__ == "__main__":
    main()
