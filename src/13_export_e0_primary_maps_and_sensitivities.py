#!/usr/bin/env python3
"""
13_export_e0_primary_maps_and_sensitivities.py
Computes 100% internally consistent NEE-anchored (E0) primary maps, annual time series,
seasonal climatology, mask/AOA/SFG/ERA5/scale-shift/grazing sensitivities, MCD12Q2
phenology correlations, cross-product common-window statistics, LTV de-duplicated
uncertainties, and synchronized uncalibrated/calibrated WP5 gains on node04.
"""
import os
import json
import math
import calendar
import warnings
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, theilslopes, kendalltau
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

REMOTE_ROOT = Path(os.environ.get("QTP_WORK_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = REMOTE_ROOT / "data"
OUT_DIR = REMOTE_ROOT / "outputs"
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(REMOTE_ROOT.parent / "verified")))

spec = importlib.util.spec_from_file_location("v2mod", str(Path(__file__).resolve().parent / "07_v2_full_analysis_validation_and_audits.py"))
v2mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2mod)

spec12 = importlib.util.spec_from_file_location("r2mod", str(Path(__file__).resolve().parent / "12_round2_reconciliation_uncertainty_audits.py"))
r2mod = importlib.util.module_from_spec(spec12)
spec12.loader.exec_module(r2mod)

H, W = 200, 600


def prewhitened_mk(y_arr):
    y = np.asarray(y_arr, dtype=np.float64)
    t = np.arange(len(y), dtype=np.float64)
    sl = float(theilslopes(y, t).slope)
    det = y - sl * t
    r1 = float(np.clip(np.corrcoef(det[:-1], det[1:])[0, 1], -0.85, 0.85)) if np.std(det) > 1e-12 else 0.0
    bl = (det[1:] - r1 * det[:-1]) + sl * t[1:]
    tau, pv = kendalltau(t[1:], bl)
    return {"slope_per_yr": round(sl, 4), "mk_tau": round(float(tau), 4), "mk_p": round(float(pv), 4)}


def pettitt_test(y_arr):
    y = np.asarray(y_arr, dtype=np.float64)
    n = len(y)
    U = np.zeros(n - 1)
    for k in range(1, n):
        s = 0.0
        for i in range(k):
            s += np.sum(np.sign(y[k:] - y[i]))
        U[k - 1] = s
    k_star = int(np.argmax(np.abs(U))) + 1
    K = float(np.max(np.abs(U)))
    p_approx = float(min(1.0, 2.0 * math.exp((-6.0 * K * K) / (n ** 3 + n ** 2))))
    return {
        "change_year": int(2001 + k_star),
        "mean_before": round(float(y[:k_star].mean()), 2),
        "mean_after": round(float(y[k_star:].mean()), 2),
        "p_approx": round(p_approx, 4),
    }


def main():
    print("[E0-EXPORT] Loading cubes into RAM...")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    aoa = dict(np.load(DATA_DIR / "wp2_extrapolation_and_aoa.npz"))
    v2_maps_old = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))
    df_v2 = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")

    r2 = json.loads((OUT_DIR / "v2_round2_complete_audit.json").read_text(encoding="utf-8"))
    v2_comp = json.loads((OUT_DIR / "v2_comprehensive_results.json").read_text(encoding="utf-8"))
    v1_wp3 = json.loads((OUT_DIR / "wp3_wp4_budget_and_attribution_summary.json").read_text(encoding="utf-8"))
    df_liu5 = pd.read_csv(OUT_DIR / "v2_liu5_ensemble_annual_2002_2022.csv")
    df_v2_ann_old = pd.read_csv(OUT_DIR / "v2_annual_permafrost_budget_2001_2025.csv")

    # Empirical LOSO variances for GPP and Reco from R1 (14 QTP partitioned sites)
    e14 = r2["R1_reconciliation_and_annual_loso"]["empirical_triad_LOSO_errors_14QTP"]
    var_gpp_emp = float(e14["RMSE_GPP"] ** 2)
    var_rec_emp = float(e14["RMSE_Reco"] ** 2)

    area_m2 = cube["pixel_area_m2"]
    ice_free_vec = 1.0 - extra["water_ice_vec_frac"]
    ice_free_v1 = 1.0 - cube["water_ice_frac"]
    pf2010_vec_wt = area_m2 * cube["pf2010_frac"] * ice_free_vec
    pf2010_v1_wt = area_m2 * cube["pf2010_frac"] * ice_free_v1
    pf2020_vec_wt = area_m2 * cube["pf2020_frac"] * ice_free_vec
    sfg2010_vec_wt = area_m2 * cube["sfg2010_frac"] * ice_free_vec
    aoa_in_wt = pf2010_vec_wt * (aoa["resolution_km"] < 50).astype(np.float32)

    # Fit primary RF + GBDT models on full harmonized QTP + Pan-Arctic DB
    df_src = df_v2[df_v2["domain"] == "PanArctic_Source"].copy()
    df_brg = df_v2[df_v2["domain"] == "QTP_SFG_Bridge"].copy()
    df_tgt = df_v2[df_v2["domain"] == "QTP_Permafrost_Target"].copy()

    print("[E0-EXPORT] Fitting primary NEE, GPP, Reco RF+GBDT models...")
    m_nee_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=200).fit(df_src, df_brg, df_tgt, "NEE_gC_m2")
    m_nee_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=200).fit(df_src, df_brg, df_tgt, "NEE_gC_m2")
    m_gpp_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_brg, df_tgt, "GPP_gC_m2")
    m_gpp_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_brg, df_tgt, "GPP_gC_m2")
    m_rec_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_brg, df_tgt, "Reco_gC_m2")
    m_rec_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_brg, df_tgt, "Reco_gC_m2")

    # Fit ERA5 winter active-layer OLS & train-predict seasonal OLS calibrations (exactly as in src/10!)
    df_al = pd.read_csv(OUT_DIR / "v2_active_layer_vs_era5_audit.csv")
    df_al_w = df_al[df_al["month"].isin([10, 11, 12, 1, 2, 3, 4])].dropna(subset=["era5_stl1_C", "obs_gt10cm_C"])
    ols_era5 = LinearRegression().fit(df_al_w[["era5_stl1_C"]].values, df_al_w["obs_gt10cm_C"].values)
    era5_slope, era5_int = float(ols_era5.coef_[0]), float(ols_era5.intercept_)

    df_qtp = df_v2[df_v2["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"])].copy()
    cal_models = {}
    for season_k, mos in [("warm", [5, 6, 7, 8, 9]), ("cold", [10, 11, 12, 1, 2, 3, 4])]:
        sub_s = df_qtp[df_qtp["month"].isin(mos)]
        cal_models[season_k] = {}
        for c_cmg, c_hi in [("ndvi", "ndvi_hires"), ("lst_day_k", "lst_day_hires"), ("snow_pct", "snow_hires")]:
            ok = sub_s[[c_cmg, c_hi]].dropna()
            lr = LinearRegression().fit(ok[[c_cmg]].values, ok[c_hi].values)
            cal_models[season_k][c_cmg] = (float(lr.coef_[0]), float(lr.intercept_))

    # Predict over ALL terrestrial QTP land pixels (permafrost + SFG) for 25 years!
    land_mask = ((cube["pf2010_frac"] > 0.01) | (cube["sfg2010_frac"] > 0.01)) & (ice_free_vec > 0.01)
    r_land, c_land = np.where(land_mask)
    n_land = len(r_land)
    w_pf = pf2010_vec_wt[r_land, c_land]
    w_pf_v1 = pf2010_v1_wt[r_land, c_land]
    w_pf20 = pf2020_vec_wt[r_land, c_land]
    w_aoa = aoa_in_wt[r_land, c_land]
    w_sfg = sfg2010_vec_wt[r_land, c_land]

    mean_nee_e0 = np.zeros((H, W), dtype=np.float64)
    mean_gpp_e0 = np.zeros((H, W), dtype=np.float64)
    mean_rec_e0 = np.zeros((H, W), dtype=np.float64)
    mean_dgraz_e0 = np.zeros((H, W), dtype=np.float64)

    mon_e0_nee = np.zeros((25, 12), dtype=np.float64)
    mon_e0_gpp = np.zeros((25, 12), dtype=np.float64)
    mon_e0_rec = np.zeros((25, 12), dtype=np.float64)

    yr_e0_pf2010 = np.zeros(25)
    yr_e0_pf2010_v1 = np.zeros(25)
    yr_e0_pf2020 = np.zeros(25)
    yr_e0_aoa = np.zeros(25)
    yr_e0_sfg = np.zeros(25)
    yr_e0_era5_cal = np.zeros(25)
    yr_e0_era5_unif = np.zeros(25)
    yr_e0_era5_ngs = np.zeros(25)
    yr_e0_scale_ols = np.zeros(25)
    yr_e0_nograz = np.zeros(25)

    # Pre-index feature positions for instant in-place numpy mutations!
    s1_f, s2_f = m_nee_rf.s1_feats, m_nee_rf.s2_feats
    def idx_in(lst, col):
        return lst.index(col) if col in lst else None

    i1_tsoil = idx_in(s1_f, "tsoil_k"); i2_tsoil = idx_in(s2_f, "tsoil_k")
    i1_ndvi = idx_in(s1_f, "ndvi_hires"); i2_ndvi = idx_in(s2_f, "ndvi_hires")
    i1_lst = idx_in(s1_f, "lst_day_hires"); i2_lst = idx_in(s2_f, "lst_day_hires")
    i1_snow = idx_in(s1_f, "snow_hires"); i2_snow = idx_in(s2_f, "snow_hires")
    i2_graz = idx_in(s2_f, "grazing_lhgi")
    assert all(x is not None for x in [i1_tsoil, i2_tsoil, i1_ndvi, i2_ndvi, i1_lst, i2_lst, i1_snow, i2_snow, i2_graz]), f"Missing feat idx: {s1_f} {s2_f}"

    print(f"[E0-EXPORT] Predicting 25 years across {n_land:,} QTP terrestrial pixels...")
    for y_idx in range(25):
        df_p = v2mod.build_v2_pixel_year_df(cube, extra, y_idx, r_land, c_land, mode="primary")
        X1 = m_nee_rf._get_X(df_p, s1_f)
        X2 = m_nee_rf._get_X(df_p, s2_f)

        praw = 0.5 * (r2mod.fast_predict_arrays(m_nee_rf, X1, X2) + r2mod.fast_predict_arrays(m_nee_gb, X1, X2)).reshape(12, n_land)
        pgpp = np.maximum(0.5 * (r2mod.fast_predict_arrays(m_gpp_rf, X1, X2) + r2mod.fast_predict_arrays(m_gpp_gb, X1, X2)).reshape(12, n_land), 0.0)
        prec = np.maximum(0.5 * (r2mod.fast_predict_arrays(m_rec_rf, X1, X2) + r2mod.fast_predict_arrays(m_rec_gb, X1, X2)).reshape(12, n_land), 0.0)

        nee_e0, gpp_e0, rec_e0 = r2mod.reconcile_nee_anchored(praw, pgpp, prec, var_gpp_emp, var_rec_emp)
        ann_n = nee_e0.sum(axis=0)
        mean_nee_e0[r_land, c_land] += ann_n / 25.0
        mean_gpp_e0[r_land, c_land] += gpp_e0.sum(axis=0) / 25.0
        mean_rec_e0[r_land, c_land] += rec_e0.sum(axis=0) / 25.0

        yr_e0_pf2010[y_idx] = float(np.sum(ann_n * w_pf) * 1e-12)
        yr_e0_pf2010_v1[y_idx] = float(np.sum(ann_n * w_pf_v1) * 1e-12)
        yr_e0_pf2020[y_idx] = float(np.sum(ann_n * w_pf20) * 1e-12)
        yr_e0_aoa[y_idx] = float(np.sum(ann_n * w_aoa) * 1e-12)
        yr_e0_sfg[y_idx] = float(np.sum(ann_n * w_sfg) * 1e-12)

        for m_i in range(12):
            mon_e0_nee[y_idx, m_i] = float(np.sum(nee_e0[m_i] * w_pf) * 1e-12)
            mon_e0_gpp[y_idx, m_i] = float(np.sum(gpp_e0[m_i] * w_pf) * 1e-12)
            mon_e0_rec[y_idx, m_i] = float(np.sum(rec_e0[m_i] * w_pf) * 1e-12)

        # Zero-grazing counterfactual (exact in-place mutation)
        X2_ng = X2.copy()
        X2_ng[:, i2_graz] = 0.0
        p_ng = 0.5 * (r2mod.fast_predict_arrays(m_nee_rf, X1, X2_ng) + r2mod.fast_predict_arrays(m_nee_gb, X1, X2_ng)).reshape(12, n_land)
        yr_e0_nograz[y_idx] = float(np.sum(p_ng.sum(axis=0) * w_pf) * 1e-12)
        mean_dgraz_e0[r_land, c_land] += (ann_n - p_ng.sum(axis=0)) / 25.0

        # ERA5 winter OLS calibration (Oct-Apr) & uniform +1.99 K
        mos_vec = np.repeat(np.arange(1, 13), n_land)
        is_ngs = np.isin(mos_vec, [10, 11, 12, 1, 2, 3, 4])
        X1_ec, X2_ec = X1.copy(), X2.copy()
        ts_c = X1_ec[is_ngs, i1_tsoil] - 273.15
        ts_cal_k = (era5_slope * ts_c + era5_int) + 273.15
        X1_ec[is_ngs, i1_tsoil] = ts_cal_k
        X2_ec[is_ngs, i2_tsoil] = ts_cal_k
        p_ec = 0.5 * (r2mod.fast_predict_arrays(m_nee_rf, X1_ec, X2_ec) + r2mod.fast_predict_arrays(m_nee_gb, X1_ec, X2_ec)).reshape(12, n_land)
        yr_e0_era5_cal[y_idx] = float(np.sum(p_ec.sum(axis=0) * w_pf) * 1e-12)
        yr_e0_era5_ngs[y_idx] = float(np.sum(p_ec[[0, 1, 2, 3, 9, 10, 11]].sum(axis=0) * w_pf) * 1e-12)

        X1_eu, X2_eu = X1.copy(), X2.copy()
        X1_eu[is_ngs, i1_tsoil] += 1.99
        X2_eu[is_ngs, i2_tsoil] += 1.99
        p_eu = 0.5 * (r2mod.fast_predict_arrays(m_nee_rf, X1_eu, X2_eu) + r2mod.fast_predict_arrays(m_nee_gb, X1_eu, X2_eu)).reshape(12, n_land)
        yr_e0_era5_unif[y_idx] = float(np.sum(p_eu.sum(axis=0) * w_pf) * 1e-12)

        # Seasonal OLS CMG-to-sub-km grid calibration
        X1_sc, X2_sc = X1.copy(), X2.copy()
        for season_k, mask_s in [("warm", ~is_ngs), ("cold", is_ngs)]:
            for col_c, i1c, i2c, lo, hi in [
                ("ndvi", i1_ndvi, i2_ndvi, -0.2, 1.0),
                ("lst_day_k", i1_lst, i2_lst, 200.0, 340.0),
                ("snow_pct", i1_snow, i2_snow, 0.0, 100.0),
            ]:
                sl_c, in_c = cal_models[season_k][col_c]
                vals = np.clip(sl_c * X1_sc[mask_s, i1c] + in_c, lo, hi)
                X1_sc[mask_s, i1c] = vals
                X2_sc[mask_s, i2c] = vals
        p_sc = 0.5 * (r2mod.fast_predict_arrays(m_nee_rf, X1_sc, X2_sc) + r2mod.fast_predict_arrays(m_nee_gb, X1_sc, X2_sc)).reshape(12, n_land)
        yr_e0_scale_ols[y_idx] = float(np.sum(p_sc.sum(axis=0) * w_pf) * 1e-12)

        if (y_idx + 1) % 5 == 0:
            print(f"  Year {2001+y_idx}/2025 done (E0={yr_e0_pf2010[y_idx]:+.2f}, SFG={yr_e0_sfg[y_idx]:+.1f})")

    fire_ts = df_v2_ann_old["Fire_GFED_TgC"].values
    rts_ts = df_v2_ann_old["RTS_TgC"].values
    fire_mean = float(fire_ts.mean())
    rts_mean = float(rts_ts.mean())
    tot_e0_ts = yr_e0_pf2010 + fire_ts + rts_ts

    # 2x2 Net Grazing x Diurnal Freeze-Thaw Factorial on E0 mean_nee_e0!
    pf_core = (cube["pf2010_frac"] >= 0.25) & (ice_free_vec > 0.1)
    g_map = cube["grazing_v3_yr"].mean(axis=0)[pf_core]
    nd_map = cube["ndvi"].mean(axis=0)[pf_core]
    ft_map = cube["ft_diurnal_frac"].mean(axis=0)[pf_core]
    n_map = mean_nee_e0[pf_core]
    ok_f = np.isfinite(g_map) & np.isfinite(nd_map) & np.isfinite(ft_map) & np.isfinite(n_map)
    g_resid = g_map[ok_f] - LinearRegression().fit(nd_map[ok_f].reshape(-1, 1), g_map[ok_f]).predict(nd_map[ok_f].reshape(-1, 1))
    ft_v, n_v = ft_map[ok_f], n_map[ok_f]
    gm, fm = np.median(g_resid), np.median(ft_v)
    fac_e0 = {
        "low_grazResid_low_FT_gCm2yr": round(float(n_v[(g_resid <= gm) & (ft_v <= fm)].mean()), 2),
        "low_grazResid_high_FT_gCm2yr": round(float(n_v[(g_resid <= gm) & (ft_v > fm)].mean()), 2),
        "high_grazResid_low_FT_gCm2yr": round(float(n_v[(g_resid > gm) & (ft_v <= fm)].mean()), 2),
        "high_grazResid_high_FT_gCm2yr": round(float(n_v[(g_resid > gm) & (ft_v > fm)].mean()), 2),
    }

    # Exact LTV de-duplicated uncertainty with FULL-SAMPLE RF vs GBDT structural spread (12.14 Tg C yr^-1)!
    r2_u = r2["R2_joint_uncertainty_covariance_and_coverage"]
    sd_within = float(r2_u["bootstrap_B100_NEE_raw"]["within_family_sampling_SD"])  # 23.34
    rf_raw_m = float(r2["R1_reconciliation_and_annual_loso"]["regional_25yr_budgets"]["RF_raw"]["mean_2001_2025_NEE_TgC_yr"])
    gb_raw_m = float(r2["R1_reconciliation_and_annual_loso"]["regional_25yr_budgets"]["GBDT_raw"]["mean_2001_2025_NEE_TgC_yr"])
    sd_struct_ltv = float(0.5 * abs(rf_raw_m - gb_raw_m))  # exact 2-model mixture SD = 12.14
    sd_struct_halfdiff = float(math.sqrt(0.5) * abs(rf_raw_m - gb_raw_m))  # 17.16
    sd_transfer_dedup = float(r2_u["NEE_raw_anchored_uncertainty"]["components_5_dedup_SD"]["sigma_transfer_dedup"])  # 22.00
    sd_pred = float(r2_u["NEE_raw_anchored_uncertainty"]["components_5_dedup_SD"]["sigma_pred_expanded"])  # 8.75
    sd_fire = float(r2_u["NEE_raw_anchored_uncertainty"]["components_5_dedup_SD"]["sigma_fire_rts"])  # 0.14

    var_ltv_full = sd_within ** 2 + sd_struct_ltv ** 2 + sd_transfer_dedup ** 2 + sd_pred ** 2 + sd_fire ** 2
    sd_ltv_full = math.sqrt(var_ltv_full)
    m_e0 = float(tot_e0_ts.mean())
    p_e0_ltv = float(0.5 * (1.0 + math.erf(m_e0 / (sd_ltv_full * math.sqrt(2.0)))) * 100.0)

    # Covariance sensitivity on exact LTV components [within_sampling, struct_ltv, transfer_dedup, pred, fire]
    sds_ltv = np.array([sd_within, sd_struct_ltv, sd_transfer_dedup, sd_pred, sd_fire], dtype=np.float64)
    cov_sens_e0 = {}
    for rho in [-0.30, 0.0, 0.25, 0.50]:
        C = np.full((5, 5), rho); np.fill_diagonal(C, 1.0); C[4, :4] = 0.0; C[:4, 4] = 0.0
        sd_c = math.sqrt(max(float(sds_ltv @ C @ sds_ltv), 1e-6))
        p_c = float(0.5 * (1.0 + math.erf(m_e0 / (sd_c * math.sqrt(2.0)))) * 100.0)
        cov_sens_e0[f"rho_{rho:+.2f}"] = {
            "sigma_total": round(sd_c, 2),
            "CI90": [round(m_e0 - 1.64485 * sd_c, 2), round(m_e0 + 1.64485 * sd_c, 2)],
            "P_norm_ge0_pct": round(p_c, 2),
        }

    # Multi-window propagation for E0 using exact sd_ltv_full as systematic SD
    r1_lag = float(np.corrcoef(tot_e0_ts[:-1], tot_e0_ts[1:])[0, 1])
    sd_iav = float(np.std(tot_e0_ts, ddof=1))
    win_e0 = {}
    for lbl, sl in [("2001-2025", slice(0, 25)), ("2001-2010", slice(0, 10)), ("2016-2025", slice(15, 25)), ("2021-2025", slice(20, 25))]:
        sub = tot_e0_ts[sl]
        T = len(sub)
        n_eff = max(1.0, T * (1.0 - max(r1_lag, 0.0)) / (1.0 + max(r1_lag, 0.0)))
        sd_iav_eff = sd_iav / math.sqrt(n_eff)
        sd_w = math.sqrt(sd_ltv_full ** 2 + sd_iav_eff ** 2)
        mw = float(sub.mean())
        pw = float(0.5 * (1.0 + math.erf(mw / (sd_w * math.sqrt(2.0)))) * 100.0)
        win_e0[lbl] = {
            "mean_TgC_yr": round(mw, 2),
            "sigma_sys": round(sd_ltv_full, 2),
            "sigma_IAV_eff": round(sd_iav_eff, 2),
            "sigma_total": round(sd_w, 2),
            "CI90": [round(mw - 1.64485 * sd_w, 2), round(mw + 1.64485 * sd_w, 2)],
            "P_norm_ge0_pct": round(pw, 2),
        }
    ann_p_range = [
        round(float(0.5 * (1.0 + math.erf(v / (math.sqrt(sd_ltv_full ** 2 + sd_iav ** 2) * math.sqrt(2.0)))) * 100.0), 1)
        for v in tot_e0_ts
    ]

    # Synchronized WP5 uncalibrated vs LOSO-calibrated total SD drop under exact LTV boot share!
    boot_share_ltv = float((sd_within ** 2) / var_ltv_full)
    ratio_cal = float(r2["R3_unified_wp5_calibration"]["calibration_ratio_actual_over_pred"])  # 0.478
    slope_cal = float(r2["R3_unified_wp5_calibration"]["calibration_ols_slope"])  # 0.466

    def sd_drop(gp_pct):
        f = gp_pct / 100.0
        return round((1.0 - math.sqrt(max((1.0 - boot_share_ltv) + boot_share_ltv * (1.0 - f), 0.0))) * 100.0, 2)

    wp5_sync = []
    for row in r2["R3_unified_wp5_calibration"]["unified_table"]:
        g1, g5 = row["uncal_GP_var_1t_pct"], row["uncal_GP_var_5t_pct"]
        wp5_sync.append({
            "config": row["config"],
            "overlap_pct": row["overlap_pct"],
            "uncal_GP_1t_pct": g1,
            "uncal_GP_5t_pct": g5,
            "cal_GP_1t_pct": round(g1 * ratio_cal, 1),
            "cal_GP_5t_pct": round(g5 * ratio_cal, 1),
            "uncal_TotSD_1t_pct": sd_drop(g1),
            "uncal_TotSD_5t_pct": sd_drop(g5),
            "cal_TotSD_1t_pct": sd_drop(g1 * ratio_cal),
            "cal_TotSD_5t_pct": sd_drop(g5 * ratio_cal),
        })

    # MCD12Q2 phenology correlations with E0 NEE
    pf_w_norm = pf2010_vec_wt / float(pf2010_vec_wt.sum())
    sos_ts = np.array([float(np.sum(extra["sos_yr"][y] * pf_w_norm)) for y in range(25)])
    eos_ts = np.array([float(np.sum(extra["eos_yr"][y] * pf_w_norm)) for y in range(25)])
    gsl_ts = np.array([float(np.sum(extra["gsl_yr"][y] * pf_w_norm)) for y in range(25)])

    # Cross-product common-window correlations with E0!
    val = v1_wp3["independent_validation_Sec6_7"]
    e0_02_21 = tot_e0_ts[1:21]
    e0_10_19 = tot_e0_ts[9:19]
    e0_mon_clim = mon_e0_nee.mean(axis=0)
    cross_prod_e0 = {
        "Primary_E0_2002_2021_mean": round(float(e0_02_21.mean()), 2),
        "Primary_E0_2002_2021_sd": round(float(e0_02_21.std(ddof=1)), 2),
        "Primary_E0_2010_2019_mean": round(float(e0_10_19.mean()), 2),
        "Liu5_2002_2021_IAV_r": round(float(pearsonr(e0_02_21, df_liu5["Ensemble5_Mean_TgC"].values[:20]).statistic), 3),
        "Liu5_2010_2019_IAV_r": round(float(pearsonr(e0_10_19, df_liu5["Ensemble5_Mean_TgC"].values[8:18]).statistic), 3),
        "TPG_NEE_2002_2021_IAV_r": round(float(pearsonr(e0_02_21, val["TPG_NEE_v1_2001_2023"]["annual_series_2001_2023_TgC_yr"][1:21]).statistic), 3),
        "TPG_NEE_2010_2019_IAV_r": round(float(pearsonr(e0_10_19, val["TPG_NEE_v1_2001_2023"]["annual_series_2001_2023_TgC_yr"][9:19]).statistic), 3),
        "TPG_NEE_seasonal_r": round(float(pearsonr(e0_mon_clim, val["TPG_NEE_v1_2001_2023"]["monthly_climatology_TgC_mo"]).statistic), 3),
        "FLUXCOMX_2002_2021_IAV_r": round(float(pearsonr(e0_02_21, val["FLUXCOM_X_2001_2021"]["NEE_annual_series_2001_2021_TgC_yr"][1:21]).statistic), 3),
        "FLUXCOMX_2010_2019_IAV_r": round(float(pearsonr(e0_10_19, val["FLUXCOM_X_2001_2021"]["NEE_annual_series_2001_2021_TgC_yr"][9:19]).statistic), 3),
        "FLUXCOMX_seasonal_r": round(float(pearsonr(e0_mon_clim, val["FLUXCOM_X_2001_2021"]["monthly_climatology_TgC_mo"]).statistic), 3),
        "QTP_Grassland_2002_2021_IAV_r": round(float(pearsonr(e0_02_21, val["QTP_Grassland_Benchmark_2001_2021"]["NEE_annual_series_2001_2021_TgC_yr"][1:21]).statistic), 3),
        "QTP_Grassland_2010_2019_IAV_r": round(float(pearsonr(e0_10_19, val["QTP_Grassland_Benchmark_2001_2021"]["NEE_annual_series_2001_2021_TgC_yr"][9:19]).statistic), 3),
        "CAMS_2002_2021_IAV_r": round(float(pearsonr(e0_02_21, val["CAMS_v25r1_2001_2025"]["posterior_annual_series_TgC_yr"][1:21]).statistic), 3),
        "CAMS_2010_2019_IAV_r": round(float(pearsonr(e0_10_19, val["CAMS_v25r1_2001_2025"]["posterior_annual_series_TgC_yr"][9:19]).statistic), 3),
        "CAMS_seasonal_r": round(float(pearsonr(e0_mon_clim, val["CAMS_v25r1_2001_2025"]["posterior_monthly_climatology_TgC_mo"]).statistic), 3),
        "GCAS_2010_2019_IAV_r": round(float(pearsonr(e0_10_19, val["GCAS2021_2010_2019"]["annual_series_2010_2019_TgC_yr"]).statistic), 3),
        "GCAS_seasonal_r": round(float(pearsonr(e0_mon_clim, val["GCAS2021_2010_2019"]["monthly_climatology_TgC_mo"]).statistic), 3),
    }

    # Seasonal stats for E0
    ngs = mon_e0_nee[:, [0, 1, 2, 3, 9, 10, 11]].sum(axis=1)
    shd = mon_e0_nee[:, [4, 8]].sum(axis=1)
    smr = mon_e0_nee[:, [5, 6, 7]].sum(axis=1)
    v_ann = float(np.var(yr_e0_pf2010, ddof=1))

    # Save enriched spatial maps npz (preserving all prior arrays + adding E0 arrays!)
    v2_maps_old["mean_nee_e0_anchored_gCm2yr"] = mean_nee_e0.astype(np.float32)
    v2_maps_old["mean_gpp_e0_anchored_gCm2yr"] = mean_gpp_e0.astype(np.float32)
    v2_maps_old["mean_rec_e0_anchored_gCm2yr"] = mean_rec_e0.astype(np.float32)
    v2_maps_old["delta_grazing_e0_gCm2yr"] = mean_dgraz_e0.astype(np.float32)
    v2_maps_old["mon_pf_nee_e0"] = mon_e0_nee.astype(np.float32)
    v2_maps_old["mon_pf_gpp_e0"] = mon_e0_gpp.astype(np.float32)
    v2_maps_old["mon_pf_rec_e0"] = mon_e0_rec.astype(np.float32)
    np.savez_compressed(DATA_DIR / "v2_spatial_maps.npz", **v2_maps_old)

    # Save E0 annual CSV
    df_e0_ann = pd.DataFrame({
        "year": np.arange(2001, 2026),
        "NEE_E0_anchored_TgC": np.round(yr_e0_pf2010, 3),
        "GPP_E0_anchored_TgC": np.round(mon_e0_gpp.sum(axis=1), 3),
        "Reco_E0_anchored_TgC": np.round(mon_e0_rec.sum(axis=1), 3),
        "Fire_GFED_TgC": np.round(fire_ts, 4),
        "RTS_Thaw_TgC": np.round(rts_ts, 4),
        "Total_E0_Budget_TgC": np.round(tot_e0_ts, 3),
        "Zero_Grazing_E0_TgC": np.round(yr_e0_nograz + fire_ts + rts_ts, 3),
        "Legacy_3way_Budget_TgC": np.round(df_v2_ann_old["Total_V2_Budget_TgC"].values, 3),
        "GSL_Days": np.round(gsl_ts, 2),
    })
    df_e0_ann.to_csv(OUT_DIR / "v2_e0_primary_annual_budget_2001_2025.csv", index=False)

    # Save complete E0 primary summary JSON
    out = {
        "headline_E0_primary_2001_2025": {
            "NEE_anchored_TgC_yr": round(float(yr_e0_pf2010.mean()), 2),
            "GPP_anchored_TgC_yr": round(float(mon_e0_gpp.sum(axis=1).mean()), 2),
            "Reco_anchored_TgC_yr": round(float(mon_e0_rec.sum(axis=1).mean()), 2),
            "mass_balance_err_TgC_yr": round(float(abs(yr_e0_pf2010.mean() - (mon_e0_rec.sum(axis=1).mean() - mon_e0_gpp.sum(axis=1).mean()))), 6),
            "Fire_GFED_TgC_yr": round(fire_mean, 4),
            "RTS_TgC_yr": round(rts_mean, 4),
            "Total_Budget_TgC_yr": round(m_e0, 2),
            "areal_mean_NEE_gCm2yr": round(float(yr_e0_pf2010.mean() / (pf2010_vec_wt.sum() * 1e-12)), 2),
            "LTV_dedup_sigma_sys_TgC_yr": round(sd_ltv_full, 2),
            "LTV_dedup_CI90_TgC_yr": [round(m_e0 - 1.64485 * sd_ltv_full, 2), round(m_e0 + 1.64485 * sd_ltv_full, 2)],
            "LTV_dedup_P_norm_ge0_pct": round(p_e0_ltv, 2),
            "components_LTV_dedup": {
                "sigma_within_family_boot_B100": round(sd_within, 2),
                "sigma_between_family_RF_GBDT_LTV": round(sd_struct_ltv, 2),
                "sigma_transfer_dedup": round(sd_transfer_dedup, 2),
                "sigma_pred_expanded": round(sd_pred, 2),
                "sigma_fire_rts": round(sd_fire, 2),
                "variance_shares_pct": {
                    "boot_within_pct": round(sd_within ** 2 / var_ltv_full * 100.0, 2),
                    "struct_LTV_pct": round(sd_struct_ltv ** 2 / var_ltv_full * 100.0, 2),
                    "transfer_dedup_pct": round(sd_transfer_dedup ** 2 / var_ltv_full * 100.0, 2),
                    "pred_expanded_pct": round(sd_pred ** 2 / var_ltv_full * 100.0, 2),
                    "fire_rts_pct": round(sd_fire ** 2 / var_ltv_full * 100.0, 4),
                },
            },
            "covariance_sensitivity_LTV": cov_sens_e0,
        },
        "multi_window_and_breakpoints_E0": {
            "lag1_autocorr_r1": round(r1_lag, 3),
            "annual_IAV_sd": round(sd_iav, 2),
            "windows": win_e0,
            "annual_P_norm_min_max_pct": [min(ann_p_range), max(ann_p_range)],
            "pettitt_test": pettitt_test(tot_e0_ts),
            "slope_pre2010_TgC_yr2": round(float(theilslopes(tot_e0_ts[:10], np.arange(10)).slope), 2),
            "slope_post2010_TgC_yr2": round(float(theilslopes(tot_e0_ts[9:], np.arange(16)).slope), 2),
        },
        "sensitivities_E0_TgC_yr": {
            "Primary_E0_pf2010_vec": round(m_e0, 2),
            "pf2010_MCD12Q1_v1_mask": round(float(yr_e0_pf2010_v1.mean() + fire_mean + rts_mean), 2),
            "Degraded_pf2020_vec_mask": round(float(yr_e0_pf2020.mean() + fire_mean + rts_mean), 2),
            "AOA_supported_only": round(float(yr_e0_aoa.mean() + fire_mean + rts_mean), 2),
            "SFG_2010_vec_mask": round(float(yr_e0_sfg.mean()), 2),
            "Zero_grazing_E0": round(float(yr_e0_nograz.mean() + fire_mean + rts_mean), 2),
            "Grazing_effect_Obs_minus_Zero": round(float(yr_e0_pf2010.mean() - yr_e0_nograz.mean()), 2),
            "ERA5_winter_OLS_calibrated": round(float(yr_e0_era5_cal.mean() + fire_mean + rts_mean), 2),
            "ERA5_winter_OLS_delta": round(float(yr_e0_era5_cal.mean() - yr_e0_pf2010.mean()), 2),
            "ERA5_winter_OLS_OctApr_release": round(float(yr_e0_era5_ngs.mean()), 2),
            "ERA5_winter_uniform_plus199K": round(float(yr_e0_era5_unif.mean() + fire_mean + rts_mean), 2),
            "ERA5_winter_uniform_delta": round(float(yr_e0_era5_unif.mean() - yr_e0_pf2010.mean()), 2),
            "TrainPredict_seasonal_OLS_calibrated": round(float(yr_e0_scale_ols.mean() + fire_mean + rts_mean), 2),
            "TrainPredict_seasonal_OLS_delta": round(float(yr_e0_scale_ols.mean() - yr_e0_pf2010.mean()), 2),
        },
        "seasonal_and_phenology_E0": {
            "Oct_Apr_mean_TgC_yr": round(float(ngs.mean()), 2),
            "Oct_Apr_pct_of_Summer_uptake": round(float(abs(ngs.mean() / smr.mean()) * 100.0), 1),
            "Oct_Apr_trend": prewhitened_mk(ngs),
            "May_Sep_mean_TgC_yr": round(float(shd.mean()), 2),
            "Jun_Aug_mean_TgC_yr": round(float(smr.mean()), 2),
            "cov_share_Oct_Apr_pct": round(float(np.cov(yr_e0_pf2010, ngs, ddof=1)[0, 1] / v_ann * 100.0), 2),
            "cov_share_Shoulder_pct": round(float(np.cov(yr_e0_pf2010, shd, ddof=1)[0, 1] / v_ann * 100.0), 2),
            "cov_share_Summer_pct": round(float(np.cov(yr_e0_pf2010, smr, ddof=1)[0, 1] / v_ann * 100.0), 2),
            "R2_Oct_Apr_pct": round(float(pearsonr(yr_e0_pf2010, ngs).statistic ** 2 * 100.0), 1),
            "R2_Shoulder_pct": round(float(pearsonr(yr_e0_pf2010, shd).statistic ** 2 * 100.0), 1),
            "R2_Summer_pct": round(float(pearsonr(yr_e0_pf2010, smr).statistic ** 2 * 100.0), 1),
            "corr_SOS_vs_May_NEE": round(float(pearsonr(sos_ts, mon_e0_nee[:, 4]).statistic), 3),
            "corr_EOS_vs_Sep_NEE": round(float(pearsonr(eos_ts, mon_e0_nee[:, 8]).statistic), 3),
            "corr_GSL_vs_Annual_NEE": round(float(pearsonr(gsl_ts, yr_e0_pf2010).statistic), 3),
            "grazing_x_ft_factorial_E0": fac_e0,
        },
        "cross_product_common_windows_E0": cross_prod_e0,
        "wp5_synchronized_LTV_calibration": {
            "boot_within_variance_share_pct": round(boot_share_ltv * 100.0, 2),
            "loso_calibration_ratio": round(ratio_cal, 4),
            "loso_calibration_ols_slope": round(slope_cal, 4),
            "table": wp5_sync,
        },
    }
    p_out = OUT_DIR / "v2_e0_primary_complete_summary.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[E0-EXPORT] Summary:")
    print(json.dumps(out["headline_E0_primary_2001_2025"], indent=2))
    print(json.dumps(out["sensitivities_E0_TgC_yr"], indent=2))
    print(json.dumps(out["seasonal_and_phenology_E0"], indent=2))
    print(json.dumps(out["cross_product_common_windows_E0"], indent=2))
    print("[E0-EXPORT] WP5 baseline:", wp5_sync[0])
    print("[DONE] Saved:", p_out)


if __name__ == "__main__":
    main()
