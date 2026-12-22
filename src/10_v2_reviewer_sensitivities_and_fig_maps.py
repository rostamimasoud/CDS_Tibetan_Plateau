#!/usr/bin/env python3
"""
10_v2_reviewer_sensitivities_and_fig_maps.py
Runs three high-priority reviewer-proof sensitivity analyses on node04 AND exports
complete V2 2D/monthly arrays so Main Figs. 2-6 are 100% V2-consistent:
  1. Factor-by-factor V1 -> V2 budget ablation (Vector Mask / Sub-km Footprints / 8 Extra Features)
     + Train-Predict Scale-Shift Bias-Correction Sensitivity (mean offset & seasonal OLS calibration).
  2. ERA5-Land Oct-Apr -1.99 C winter soil-temperature cold-bias correction counterfactual
     (uniform +1.99 C & active-layer OLS calibrated).
  3. WP5-V2 Bayesian Observation-Priority full 2D maps, negative control, LOSO calibration,
     AND 7-configuration GP kernel sensitivity envelope (lengthscale, mixing weight, obs noise,
     plus epistemic vs total 5-component budget SD reduction).
  4. Missing V2 monthly/spatial arrays (mon_pf_nee/gpp/rec, delta_grazing_v2, 2x2 factorial,
     V2 AOA-supported budget, V2 annual CI90, Qilian annual flux units) for 100% unified Figs. 2-6.
"""
import os
import json
import math
import calendar
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

import importlib.util

warnings.filterwarnings("ignore")

REMOTE_ROOT = Path(os.environ.get("QTP_WORK_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = REMOTE_ROOT / "data"
OUT_DIR = REMOTE_ROOT / "outputs"
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(REMOTE_ROOT.parent / "verified")))

# Import exact model classes & helpers from 07_v2 so there is ZERO algorithmic drift
spec = importlib.util.spec_from_file_location("v2mod", str(Path(__file__).resolve().parent / "07_v2_full_analysis_validation_and_audits.py"))
v2mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2mod)

H, W = 200, 600
YEARS = np.arange(2001, 2026)


def compute_site_annual_flux_table(df_v2):
    """Unify all QTP permafrost tower flux summaries into g C m^-2 yr^-1 (strictly 12x seasonal-balanced)."""
    tgt = df_v2[(df_v2["domain"] == "QTP_Permafrost_Target") & df_v2["NEE_gC_m2"].notna()].copy()
    rows = []
    for sid, g in tgt.groupby("site_id"):
        # Compute monthly climatology first (1..12) so partial years do not bias annual sum!
        mc = g.groupby("month")["NEE_gC_m2"].mean()
        n_distinct_mo = len(mc)
        ann_clim = float(mc.sum()) if n_distinct_mo == 12 else float(g["NEE_gC_m2"].mean() * 12.0)
        rows.append({
            "site_id": sid,
            "subdomain": g["subdomain"].iloc[0],
            "lat": round(float(g["lat"].iloc[0]), 3),
            "lon": round(float(g["lon"].iloc[0]), 3),
            "n_months": int(len(g)),
            "n_distinct_calendar_months": int(n_distinct_mo),
            "mean_monthly_NEE_gCm2mo": round(float(g["NEE_gC_m2"].mean()), 2),
            "annual_NEE_gCm2yr": round(ann_clim, 1),
        })
    return sorted(rows, key=lambda r: r["annual_NEE_gCm2yr"])


def build_df_with_mods(cube, extra, y_idx, r_idx, c_idx,
                       mode="primary", lst_shift_k=0.0, ndvi_shift=0.0,
                       scale_cal=None, tsoil_win_shift_k=0.0, tsoil_win_ols=None):
    df = v2mod.build_v2_pixel_year_df(cube, extra, y_idx, r_idx, c_idx, mode=mode)
    if lst_shift_k != 0.0:
        df["lst_day_k"] = df["lst_day_k"] + lst_shift_k
    if ndvi_shift != 0.0:
        df["ndvi"] = np.clip(df["ndvi"] + ndvi_shift, -0.2, 1.0)
    if scale_cal is not None:
        is_warm = df["month"].isin([5, 6, 7, 8, 9]).values
        for col, cdict in scale_cal.items():
            vals = df[col].values.astype(np.float64)
            out = vals.copy()
            for season_key, mask_s in [("warm", is_warm), ("cold", ~is_warm)]:
                a, b = cdict[season_key]
                out[mask_s] = a + b * vals[mask_s]
            if col == "ndvi":
                out = np.clip(out, -0.2, 1.0)
            elif col == "snow_pct":
                out = np.clip(out, 0.0, 100.0)
            df[col] = out.astype(np.float32)
    if tsoil_win_shift_k != 0.0:
        is_win = df["month"].isin([10, 11, 12, 1, 2, 3, 4]).values
        df.loc[is_win, "tsoil_k"] = df.loc[is_win, "tsoil_k"] + tsoil_win_shift_k
    if tsoil_win_ols is not None:
        a_c, b_c = tsoil_win_ols
        is_win = df["month"].isin([10, 11, 12, 1, 2, 3, 4]).values
        t_c = df.loc[is_win, "tsoil_k"].values - 273.15
        df.loc[is_win, "tsoil_k"] = (a_c + b_c * t_c + 273.15).astype(np.float32)
    return df


def main():
    print("=== [10] Running Reviewer-Proof Sensitivities & Exporting Unified V2 Figure Arrays ===")
    df_v2 = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    v2_maps = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))
    aoa = dict(np.load(DATA_DIR / "wp2_extrapolation_and_aoa.npz"))
    v2_res = json.loads((OUT_DIR / "v2_comprehensive_results.json").read_text(encoding="utf-8"))
    df_al = pd.read_csv(OUT_DIR / "v2_active_layer_vs_era5_audit.csv")

    area_m2 = cube["pixel_area_m2"]
    ice_free_v1 = 1.0 - cube["water_ice_frac"]
    ice_free_vec = 1.0 - extra["water_ice_vec_frac"]
    pf2010_v1_wt = area_m2 * cube["pf2010_frac"] * ice_free_v1
    pf2010_vec_wt = area_m2 * cube["pf2010_frac"] * ice_free_vec
    pf2020_vec_wt = area_m2 * cube["pf2020_frac"] * ice_free_vec
    sfg2010_vec_wt = area_m2 * cube["sfg2010_frac"] * ice_free_vec

    land_mask = ((cube["pf2010_frac"] > 0.01) | (cube["sfg2010_frac"] > 0.01)) & (ice_free_vec > 0.01)
    r_land, c_land = np.where(land_mask)
    n_land = len(r_land)
    w_pf_land = pf2010_vec_wt[r_land, c_land]
    w_pf_v1_land = pf2010_v1_wt[r_land, c_land]
    w_pf_aoa_land = w_pf_land * (aoa["aoa_bridged"][r_land, c_land] > 0.5)
    pf_area_tg = float(pf2010_vec_wt.sum() * 1e-12)

    df_src = df_v2[df_v2["domain"] == "PanArctic_Source"].copy()
    df_bridge = df_v2[df_v2["domain"] == "QTP_SFG_Bridge"].copy()
    df_tgt = df_v2[df_v2["domain"] == "QTP_Permafrost_Target"].copy()

    # 0. Site annual flux table (unifying units to g C m^-2 yr^-1!)
    site_annual_table = compute_site_annual_flux_table(df_v2)
    print("[0] Permafrost site annual flux table (g C m^-2 yr^-1):")
    for r in site_annual_table:
        print("   ", r)

    # Fit seasonal linear scale-calibration models (hires = a + b * cmg) across all 2,100 QTP site-months
    qtp_all = df_v2[df_v2["domain"].isin(["QTP_SFG_Bridge", "QTP_Permafrost_Target"])].copy()
    scale_cal = {}
    for cmg_c, hi_c in [("ndvi", "ndvi_hires"), ("lst_day_k", "lst_day_hires"), ("snow_pct", "snow_hires")]:
        scale_cal[cmg_c] = {}
        for skey, mlist in [("warm", [5, 6, 7, 8, 9]), ("cold", [10, 11, 12, 1, 2, 3, 4])]:
            sub = qtp_all[qtp_all["month"].isin(mlist)][[cmg_c, hi_c]].dropna()
            reg = LinearRegression().fit(sub[[cmg_c]].values, sub[hi_c].values)
            scale_cal[cmg_c][skey] = (float(reg.intercept_), float(reg.coef_[0]))
    print("[1a] Seasonal CMG -> Footprint OLS calibration:", json.dumps(scale_cal, indent=2))

    # Fit active-layer winter OLS calibration (obs_gt10cm = a + b * era5_stl1) across Oct-Apr
    al_win = df_al[df_al["month"].isin([10, 11, 12, 1, 2, 3, 4])][["era5_stl1_C", "obs_gt10cm_C"]].dropna()
    reg_al = LinearRegression().fit(al_win[["era5_stl1_C"]].values, al_win["obs_gt10cm_C"].values)
    tsoil_win_ols = (float(reg_al.intercept_), float(reg_al.coef_[0]))
    print(f"[2a] Active-layer Oct-Apr OLS calibration: obs = {tsoil_win_ols[0]:+.3f} + {tsoil_win_ols[1]:.3f} * era5 (n={len(al_win)})")

    # Fit exact models for Factor Ablation:
    #   (A0/A1) Coarse 5 km 20-var RF+GBDT
    #   (A2)    Sub-km 250m-1km 20-var RF+GBDT
    #   (A3)    Full 28-var 250m-1km RF+GBDT (primary V2) + GPP/Reco for exact reconciliation!
    print("[1-2] Fitting Factor-Ablation & Primary V2 models (RF + GBDT)...")
    m_c5_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V1, v2mod.STAGE2_20_V1, family="rf", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")
    m_c5_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V1, v2mod.STAGE2_20_V1, family="gbdt", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")

    m_hr20_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_20_HIRES, family="rf", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")
    m_hr20_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_20_HIRES, family="gbdt", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")

    m_v2_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")
    m_v2_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")
    m_gpp_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_bridge, df_tgt, "GPP_gC_m2")
    m_gpp_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_bridge, df_tgt, "GPP_gC_m2")
    m_rec_rf = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_bridge, df_tgt, "Reco_gC_m2")
    m_rec_gb = v2mod.HierarchicalResidualTransferV2(v2mod.BASE_17_V2_HIRES, v2mod.STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_bridge, df_tgt, "Reco_gC_m2")

    # Also naive Pan-Arctic M0 on exact vector mask for Fig 3b/c consistency!
    from sklearn.ensemble import RandomForestRegressor
    df_s_cl = df_src.dropna(subset=["NEE_gC_m2"]).copy()
    m0_rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features="sqrt", n_jobs=-1, random_state=42)
    m0_rf.fit(np.nan_to_num(df_s_cl[v2mod.BASE_17_V1].values, nan=0.0), df_s_cl["NEE_gC_m2"].values)

    var_nee_loso = float(v2_res["part_A_WP2_V2_hires_and_ABCFlux_v2"]["loso_extended_11sites"]["V2_M4_M5_Ensemble"]["RMSE"] ** 2)
    fire_mean = float(v2_res["part_B_WP3_WP4_WP5_V2_full_data"]["v2_headline_budget_2001_2025"]["Fire_GFED_TgC_yr"])
    rts_mean = float(v2_res["part_B_WP3_WP4_WP5_V2_full_data"]["v2_headline_budget_2001_2025"]["RTS_TgC_yr"])
    sd_tot = float(v2_res["part_B_WP3_WP4_WP5_V2_full_data"]["v2_headline_budget_2001_2025"]["Total_SD_TgC_yr"])

    # Run all 25 years for exact consistency!
    mon_pf_nee = np.zeros((25, 12), dtype=np.float64)
    mon_pf_gpp = np.zeros((25, 12), dtype=np.float64)
    mon_pf_rec = np.zeros((25, 12), dtype=np.float64)
    mon_pf_win_bias199 = np.zeros((25, 12), dtype=np.float64)
    mon_pf_win_ols = np.zeros((25, 12), dtype=np.float64)

    yr_c5_v1mask, yr_c5_vecmask = np.zeros(25), np.zeros(25)
    yr_hr20_vecmask, yr_v2_raw_vecmask, yr_v2_rec_vecmask = np.zeros(25), np.zeros(25), np.zeros(25)
    yr_v2_aoa, yr_m0_vecmask = np.zeros(25), np.zeros(25)
    yr_scale_mean_shift, yr_scale_ols = np.zeros(25), np.zeros(25)
    yr_win_bias199, yr_win_ols = np.zeros(25), np.zeros(25)

    ann_graz_diff = np.zeros((H, W), dtype=np.float64)

    for y_idx in range(25):
        df_p = build_df_with_mods(cube, extra, y_idx, r_land, c_land, mode="primary")
        df_ng = build_df_with_mods(cube, extra, y_idx, r_land, c_land, mode="zero_grazing")
        df_s1 = build_df_with_mods(cube, extra, y_idx, r_land, c_land, mode="primary", lst_shift_k=+1.477, ndvi_shift=-0.0209)
        df_s2 = build_df_with_mods(cube, extra, y_idx, r_land, c_land, mode="primary", scale_cal=scale_cal)
        df_w1 = build_df_with_mods(cube, extra, y_idx, r_land, c_land, mode="primary", tsoil_win_shift_k=+1.99)
        df_w2 = build_df_with_mods(cube, extra, y_idx, r_land, c_land, mode="primary", tsoil_win_ols=tsoil_win_ols)

        # Primary V2 RF+GBDT + mass-balance reconciliation
        prf = m_v2_rf.predict(df_p).reshape(12, n_land)
        pgb = m_v2_gb.predict(df_p).reshape(12, n_land)
        praw = 0.5 * (prf + pgb)
        pgpp = 0.5 * (m_gpp_rf.predict(df_p) + m_gpp_gb.predict(df_p)).reshape(12, n_land)
        prec = 0.5 * (m_rec_rf.predict(df_p) + m_rec_gb.predict(df_p)).reshape(12, n_land)
        nee_r, gpp_r, rec_r = v2mod.reconcile_flux_triad(praw, pgpp, prec, var_nee=var_nee_loso, var_gpp=var_nee_loso * 1.4, var_reco=var_nee_loso * 1.2)
        shift = nee_r - praw

        # Zero-grazing map (V2!)
        p_ng = 0.5 * (m_v2_rf.predict(df_ng) + m_v2_gb.predict(df_ng)).reshape(12, n_land) + shift
        ann_graz_diff[r_land, c_land] += (nee_r - p_ng).sum(axis=0) / 25.0

        # Factor ablation models (raw + same reconciliation convention via raw comparison AND shift check)
        p_c5 = 0.5 * (m_c5_rf.predict(df_p) + m_c5_gb.predict(df_p)).reshape(12, n_land)
        p_hr20 = 0.5 * (m_hr20_rf.predict(df_p) + m_hr20_gb.predict(df_p)).reshape(12, n_land)
        p_m0 = m0_rf.predict(np.nan_to_num(df_p[v2mod.BASE_17_V1].values, nan=0.0)).reshape(12, n_land)

        # Scale-shift calibrated predictions (with same reconciliation shift)
        p_s1 = 0.5 * (m_v2_rf.predict(df_s1) + m_v2_gb.predict(df_s1)).reshape(12, n_land) + shift
        p_s2 = 0.5 * (m_v2_rf.predict(df_s2) + m_v2_gb.predict(df_s2)).reshape(12, n_land) + shift

        # ERA5 winter +1.99 C & OLS calibrated predictions (re-reconciled with GPP/Reco under shifted tsoil!)
        pw1_raw = 0.5 * (m_v2_rf.predict(df_w1) + m_v2_gb.predict(df_w1)).reshape(12, n_land)
        pw1_gpp = 0.5 * (m_gpp_rf.predict(df_w1) + m_gpp_gb.predict(df_w1)).reshape(12, n_land)
        pw1_rec = 0.5 * (m_rec_rf.predict(df_w1) + m_rec_gb.predict(df_w1)).reshape(12, n_land)
        pw1, _, _ = v2mod.reconcile_flux_triad(pw1_raw, pw1_gpp, pw1_rec, var_nee=var_nee_loso, var_gpp=var_nee_loso * 1.4, var_reco=var_nee_loso * 1.2)

        pw2_raw = 0.5 * (m_v2_rf.predict(df_w2) + m_v2_gb.predict(df_w2)).reshape(12, n_land)
        pw2_gpp = 0.5 * (m_gpp_rf.predict(df_w2) + m_gpp_gb.predict(df_w2)).reshape(12, n_land)
        pw2_rec = 0.5 * (m_rec_rf.predict(df_w2) + m_rec_gb.predict(df_w2)).reshape(12, n_land)
        pw2, _, _ = v2mod.reconcile_flux_triad(pw2_raw, pw2_gpp, pw2_rec, var_nee=var_nee_loso, var_gpp=var_nee_loso * 1.4, var_reco=var_nee_loso * 1.2)

        yr_c5_v1mask[y_idx] = float(np.sum(p_c5.sum(axis=0) * w_pf_v1_land) * 1e-12)
        yr_c5_vecmask[y_idx] = float(np.sum(p_c5.sum(axis=0) * w_pf_land) * 1e-12)
        yr_hr20_vecmask[y_idx] = float(np.sum(p_hr20.sum(axis=0) * w_pf_land) * 1e-12)
        yr_v2_raw_vecmask[y_idx] = float(np.sum(praw.sum(axis=0) * w_pf_land) * 1e-12)
        yr_v2_rec_vecmask[y_idx] = float(np.sum(nee_r.sum(axis=0) * w_pf_land) * 1e-12)
        yr_v2_aoa[y_idx] = float(np.sum(nee_r.sum(axis=0) * w_pf_aoa_land) * 1e-12)
        yr_m0_vecmask[y_idx] = float(np.sum(p_m0.sum(axis=0) * w_pf_land) * 1e-12)
        yr_scale_mean_shift[y_idx] = float(np.sum(p_s1.sum(axis=0) * w_pf_land) * 1e-12)
        yr_scale_ols[y_idx] = float(np.sum(p_s2.sum(axis=0) * w_pf_land) * 1e-12)
        yr_win_bias199[y_idx] = float(np.sum(pw1.sum(axis=0) * w_pf_land) * 1e-12)
        yr_win_ols[y_idx] = float(np.sum(pw2.sum(axis=0) * w_pf_land) * 1e-12)

        for m_i in range(12):
            mon_pf_nee[y_idx, m_i] = float(np.sum(nee_r[m_i] * w_pf_land) * 1e-12)
            mon_pf_gpp[y_idx, m_i] = float(np.sum(gpp_r[m_i] * w_pf_land) * 1e-12)
            mon_pf_rec[y_idx, m_i] = float(np.sum(rec_r[m_i] * w_pf_land) * 1e-12)
            mon_pf_win_bias199[y_idx, m_i] = float(np.sum(pw1[m_i] * w_pf_land) * 1e-12)
            mon_pf_win_ols[y_idx, m_i] = float(np.sum(pw2[m_i] * w_pf_land) * 1e-12)

    # Seasonal univariate R^2 for V2 (for Fig 4b!)
    yr_nee = mon_pf_nee.sum(axis=1)
    s_ngs = mon_pf_nee[:, [0, 1, 2, 3, 9, 10, 11]].sum(axis=1)
    s_shd = mon_pf_nee[:, [4, 8]].sum(axis=1)
    s_sum = mon_pf_nee[:, [5, 6, 7]].sum(axis=1)
    v2_univar_r2 = {
        "R2_Oct_Apr_NEE": round(float(pearsonr(s_ngs, yr_nee).statistic ** 2), 4),
        "R2_May_Sep_Shoulder_NEE": round(float(pearsonr(s_shd, yr_nee).statistic ** 2), 4),
        "R2_Jun_Aug_Summer_NEE": round(float(pearsonr(s_sum, yr_nee).statistic ** 2), 4),
    }

    # V2 2x2 Net Grazing Residual x Diurnal Freeze-Thaw Factorial (for Fig 4d!)
    pf_core = (cube["pf2010_frac"] >= 0.25) & (ice_free_vec > 0.1)
    mean_nee_v2 = v2_maps["mean_nee_v2_gCm2yr"]
    graz_m = cube["grazing_v3_yr"].mean(axis=0)
    ft_d_m = cube["ft_diurnal_frac"].mean(axis=0)
    # Orthogonalize grazing against climate + NDVI inside permafrost core
    X_orth = np.column_stack([
        cube["tair_k"].mean(axis=0)[pf_core],
        cube["ndvi"].mean(axis=0)[pf_core],
        cube["precip_mm"].mean(axis=0)[pf_core] if "precip_mm" in cube else cube["swvl1"].mean(axis=0)[pf_core],
        cube["cti"][pf_core],
    ])
    X_orth = np.nan_to_num(X_orth, nan=0.0)
    g_core = np.nan_to_num(graz_m[pf_core], nan=0.0)
    g_res = g_core - LinearRegression().fit(X_orth, g_core).predict(X_orth)
    ft_core = np.nan_to_num(ft_d_m[pf_core], nan=0.0)
    n_core = mean_nee_v2[pf_core]
    g_med, ft_med = np.median(g_res), np.median(ft_core)
    v2_factorial = {
        "low_grazResid_low_FT_gCm2yr": round(float(np.nanmean(n_core[(g_res <= g_med) & (ft_core <= ft_med)])), 2),
        "low_grazResid_high_FT_gCm2yr": round(float(np.nanmean(n_core[(g_res <= g_med) & (ft_core > ft_med)])), 2),
        "high_grazResid_low_FT_gCm2yr": round(float(np.nanmean(n_core[(g_res > g_med) & (ft_core <= ft_med)])), 2),
        "high_grazResid_high_FT_gCm2yr": round(float(np.nanmean(n_core[(g_res > g_med) & (ft_core > ft_med)])), 2),
    }

    # Summarize Factor Ablation & Scale-Shift & ERA5 Winter Bias Correction!
    ablation = {
        "step0_coarse_5km_20var_MCD12Q1_raw_NEE_TgC_yr": round(float(yr_c5_v1mask.mean()), 2),
        "step1_coarse_5km_20var_VectorMask_raw_NEE_TgC_yr": round(float(yr_c5_vecmask.mean()), 2),
        "step2_hires_250m_1km_20var_VectorMask_raw_NEE_TgC_yr": round(float(yr_hr20_vecmask.mean()), 2),
        "step3_full_28var_VectorMask_raw_NEE_TgC_yr": round(float(yr_v2_raw_vecmask.mean()), 2),
        "step3b_full_28var_VectorMask_reconciled_NEE_TgC_yr": round(float(yr_v2_rec_vecmask.mean()), 2),
        "delta_vector_mask_TgC_yr": round(float(yr_c5_vecmask.mean() - yr_c5_v1mask.mean()), 2),
        "delta_hires_footprints_only_TgC_yr": round(float(yr_hr20_vecmask.mean() - yr_c5_vecmask.mean()), 2),
        "delta_extra_8_physical_features_TgC_yr": round(float(yr_v2_raw_vecmask.mean() - yr_hr20_vecmask.mean()), 2),
        "delta_mass_balance_reconciliation_TgC_yr": round(float(yr_v2_rec_vecmask.mean() - yr_v2_raw_vecmask.mean()), 2),
        "train_predict_scale_shift_mean_offset_NEE_TgC_yr": round(float(yr_scale_mean_shift.mean()), 2),
        "train_predict_scale_shift_mean_offset_diff_TgC_yr": round(float(yr_scale_mean_shift.mean() - yr_v2_rec_vecmask.mean()), 2),
        "train_predict_scale_shift_seasonal_OLS_NEE_TgC_yr": round(float(yr_scale_ols.mean()), 2),
        "train_predict_scale_shift_seasonal_OLS_diff_TgC_yr": round(float(yr_scale_ols.mean() - yr_v2_rec_vecmask.mean()), 2),
        "v2_AOA_supported_NEE_TgC_yr": round(float(yr_v2_aoa.mean()), 2),
        "M0_naive_arctic_VectorMask_NEE_TgC_yr": round(float(yr_m0_vecmask.mean()), 2),
    }

    win_ngs_base = float(s_ngs.mean())
    win_ngs_199 = float(mon_pf_win_bias199[:, [0, 1, 2, 3, 9, 10, 11]].sum(axis=1).mean())
    win_ngs_ols = float(mon_pf_win_ols[:, [0, 1, 2, 3, 9, 10, 11]].sum(axis=1).mean())
    tot_199 = float(yr_win_bias199.mean() + fire_mean + rts_mean)
    tot_ols = float(yr_win_ols.mean() + fire_mean + rts_mean)
    p_src_199 = float(0.5 * (1.0 + math.erf(tot_199 / (sd_tot * math.sqrt(2.0)))) * 100.0)
    p_src_ols = float(0.5 * (1.0 + math.erf(tot_ols / (sd_tot * math.sqrt(2.0)))) * 100.0)

    era5_win_audit = {
        "baseline_Oct_Apr_NEE_TgC_yr": round(win_ngs_base, 2),
        "uniform_plus1p99C_Oct_Apr_NEE_TgC_yr": round(win_ngs_199, 2),
        "uniform_plus1p99C_delta_Oct_Apr_TgC_yr": round(win_ngs_199 - win_ngs_base, 2),
        "uniform_plus1p99C_Total_Budget_TgC_yr": round(tot_199, 2),
        "uniform_plus1p99C_delta_Annual_TgC_yr": round(tot_199 - (float(yr_v2_rec_vecmask.mean()) + fire_mean + rts_mean), 2),
        "uniform_plus1p99C_P_source_pct": round(p_src_199, 2),
        "ols_calibrated_Oct_Apr_NEE_TgC_yr": round(win_ngs_ols, 2),
        "ols_calibrated_delta_Oct_Apr_TgC_yr": round(win_ngs_ols - win_ngs_base, 2),
        "ols_calibrated_Total_Budget_TgC_yr": round(tot_ols, 2),
        "ols_calibrated_delta_Annual_TgC_yr": round(tot_ols - (float(yr_v2_rec_vecmask.mean()) + fire_mean + rts_mean), 2),
        "ols_calibrated_P_source_pct": round(p_src_ols, 2),
        "active_layer_OLS_intercept_C": round(tsoil_win_ols[0], 3),
        "active_layer_OLS_slope": round(tsoil_win_ols[1], 3),
    }
    print("[1] Factor Ablation & Scale-Shift:", json.dumps(ablation, indent=2))
    print("[2] ERA5 Winter Cold-Bias Counterfactual:", json.dumps(era5_win_audit, indent=2))
    print("[4] V2 Seasonal Univariate R2:", v2_univar_r2, "Factorial:", v2_factorial)

    # =========================================================================
    # 3. WP5-V2 Full Maps, Negative Control, LOSO Calibration & 7-Config Kernel Sensitivity!
    # =========================================================================
    print("[3] Running WP5-V2 Full Maps, LOSO Calibration & 7-Config GP Kernel Sensitivity...")
    FAC = 5
    Hc, Wc = H // FAC, W // FAC
    def bmean(a, wt=None):
        ar = a.reshape(Hc, FAC, Wc, FAC)
        if wt is None:
            return np.nanmean(ar, axis=(1, 3))
        wr = wt.reshape(Hc, FAC, Wc, FAC)
        ws = np.sum(wr, axis=(1, 3))
        return np.where(ws > 0, np.sum(ar * wr, axis=(1, 3)) / np.maximum(ws, 1e-12), 0.0)

    pf_area_c = pf2010_vec_wt.reshape(Hc, FAC, Wc, FAC).sum(axis=(1, 3))
    lats_c = cube["lats"].reshape(Hc, FAC).mean(axis=1)
    lons_c = cube["lons"].reshape(Wc, FAC).mean(axis=1)
    lat_gc, lon_gc = np.meshgrid(lats_c, lons_c, indexing="ij")
    rc_idx, cc_idx = np.where(pf_area_c > 25e6)
    area_tg_vec = pf_area_c[rc_idx, cc_idx] * 1e-12
    coords_cand = np.column_stack([lat_gc[rc_idx, cc_idx], lon_gc[rc_idx, cc_idx]])

    v2_cov_cols = [
        "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1", "snow_hires", "ndvi_hires",
        "lst_day_hires", "cti", "pct_nontree_hires", "pct_nonveg_hires", "soil_ph_x10", "soc_t_ha",
        "uio_pex", "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi",
        "sos_doy", "eos_doy", "deep_soc_ratio", "clay_0_30", "sand_0_30", "glo90_tri", "merit_log10_upa"
    ]
    X_cand = np.nan_to_num(np.column_stack([
        bmean(cube["srad_wm2"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["vpd_kpa"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["tair_k"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["tsoil_k"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["swvl1"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["snow_modis_pct"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["ndvi"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["lst_day_k"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["cti"])[rc_idx, cc_idx],
        bmean(cube["pct_nontree_yr"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["pct_nonveg_yr"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["soil_ph_x10"])[rc_idx, cc_idx],
        bmean(cube["soc_t_ha"])[rc_idx, cc_idx],
        bmean(cube["uio_pex_prob"])[rc_idx, cc_idx],
        bmean(cube["alt_yr"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["ft_thaw_frac"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["ft_diurnal_frac"].mean(axis=0))[rc_idx, cc_idx],
        bmean(cube["grazing_v3_yr"].mean(axis=0))[rc_idx, cc_idx],
        bmean(extra["sos_yr"].mean(axis=0))[rc_idx, cc_idx],
        bmean(extra["eos_yr"].mean(axis=0))[rc_idx, cc_idx],
        bmean(extra["deep_soc_ratio"])[rc_idx, cc_idx],
        bmean(extra["clay_0_30"])[rc_idx, cc_idx],
        bmean(extra["sand_0_30"])[rc_idx, cc_idx],
        bmean(extra["glo_tri"])[rc_idx, cc_idx],
        bmean(extra["merit_log10_upa"])[rc_idx, cc_idx],
    ]), nan=0.0)

    df_qtp_s = df_v2[df_v2["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"]) & df_v2["NEE_gC_m2"].notna()]
    site_df = df_qtp_s.groupby(["site_id", "domain", "subdomain", "lat", "lon"])[v2_cov_cols].mean().reset_index()
    X_obs = np.nan_to_num(site_df[v2_cov_cols].values, nan=0.0)
    coords_obs = site_df[["lat", "lon"]].values
    sc = StandardScaler().fit(np.vstack([X_cand, X_obs]))
    Z_cand, Z_obs = sc.transform(X_cand), sc.transform(X_obs)

    di_c = bmean(aoa["di_bridged"])[rc_idx, cc_idx]
    soc_c = np.clip(bmean(cube["soc_t_ha"])[rc_idx, cc_idx], 10.0, 400.0)
    extrap_mult = (1.0 + 0.85 * np.maximum(di_c - 0.5, 0.0)) * np.sqrt(soc_c / float(np.median(soc_c)))
    sig_rf = np.maximum(bmean(v2_maps["sigma_boot_rf_v2"], pf2010_vec_wt)[rc_idx, cc_idx], 8.0) * extrap_mult
    sig_gb = np.maximum(bmean(v2_maps["sigma_boot_gb_v2"], pf2010_vec_wt)[rc_idx, cc_idx], 8.0) * extrap_mult

    # Precompute pairwise distance matrices once!
    dcc = cdist(Z_cand, Z_cand)
    lr = np.radians(coords_cand[:, 0])[:, None]
    dgeo_cc = np.hypot((coords_cand[:, 0][:, None] - coords_cand[:, 0][None, :]) * 111.32,
                       (coords_cand[:, 1][:, None] - coords_cand[:, 1][None, :]) * 111.32 * np.cos(0.5 * (lr + lr.T)))
    dco = cdist(Z_cand, Z_obs)
    dgeo_co = np.hypot((coords_cand[:, 0][:, None] - coords_obs[:, 0][None, :]) * 111.32,
                       (coords_cand[:, 1][:, None] - coords_obs[:, 1][None, :]) * 111.32 * np.cos(0.5 * (lr + np.radians(coords_obs[:, 0])[None, :])))
    doo = cdist(Z_obs, Z_obs)
    lro = np.radians(coords_obs[:, 0])[:, None]
    dgeo_oo = np.hypot((coords_obs[:, 0][:, None] - coords_obs[:, 0][None, :]) * 111.32,
                       (coords_obs[:, 1][:, None] - coords_obs[:, 1][None, :]) * 111.32 * np.cos(0.5 * (lro + lro.T)))
    nearest_cand_for_obs = np.argmin(dgeo_co, axis=0)

    pf_obs = site_df[site_df["domain"] == "QTP_Permafrost_Target"]
    min_d_pf = np.full(len(rc_idx), np.inf)
    for _, sr in pf_obs.iterrows():
        dk = np.hypot((coords_cand[:, 0] - sr["lat"]) * 111.32, (coords_cand[:, 1] - sr["lon"]) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
        min_d_pf = np.minimum(min_d_pf, dk)

    boot_share = float(v2_res["part_B_WP3_WP4_WP5_V2_full_data"]["v2_uncertainty_Eq7_expanded"]["variance_shares_pct"]["boot_pct"]) / 100.0

    def run_wp5_config(l_cov=2.6, l_geo=420.0, w_cov=0.65, sig_obs=16.0, obs_keep_mask=None):
        w_geo = 1.0 - w_cov
        Rcc = w_cov * ((1.0 + dcc / l_cov) * np.exp(-dcc / l_cov)) + w_geo * np.exp(-dgeo_cc / l_geo)
        if obs_keep_mask is None:
            obs_keep_mask = np.ones(len(Z_obs), dtype=bool)
        idx_o = np.where(obs_keep_mask)[0]
        Rco = w_cov * ((1.0 + dco[:, idx_o] / l_cov) * np.exp(-dco[:, idx_o] / l_cov)) + w_geo * np.exp(-dgeo_co[:, idx_o] / l_geo)
        Roo = w_cov * ((1.0 + doo[np.ix_(idx_o, idx_o)] / l_cov) * np.exp(-doo[np.ix_(idx_o, idx_o)] / l_cov)) + w_geo * np.exp(-dgeo_oo[np.ix_(idx_o, idx_o)] / l_geo)

        def build_kp(svec):
            K0 = (svec[:, None] * svec[None, :]) * Rcc
            sobs = svec[nearest_cand_for_obs[idx_o]]
            Kco = (svec[:, None] * sobs[None, :]) * Rco
            Koo = (sobs[:, None] * sobs[None, :]) * Roo + np.eye(len(idx_o)) * (sig_obs ** 2)
            Kp = K0 - Kco @ np.linalg.solve(Koo, Kco.T)
            Kp = 0.5 * (Kp + Kp.T)
            np.fill_diagonal(Kp, np.maximum(np.diag(Kp), 1e-4))
            return Kp

        def mred(Kp):
            tv = float(area_tg_vec @ Kp @ area_tg_vec)
            cb = Kp @ area_tg_vec
            dv = (cb ** 2) / (np.diag(Kp) + sig_obs ** 2)
            return dv, np.clip(dv / max(tv, 1e-12) * 100.0, 0.0, 99.9), tv

        K_rf, K_gb = build_kp(sig_rf), build_kp(sig_gb)
        _, pvr_rf, _ = mred(K_rf)
        _, pvr_gb, _ = mred(K_gb)
        K_ens = 0.5 * (K_rf + K_gb)
        dv_ens, pvr_ens, init_v = mred(K_ens)
        return K_rf, K_gb, K_ens, pvr_rf, pvr_gb, pvr_ens, init_v

    # Baseline V2 maps & sequential 5-tower network
    K_rf, K_gb, K_ens, pvr_rf, pvr_gb, pvr_ens, init_v = run_wp5_config(2.6, 420.0, 0.65, 16.0)
    t10_rf = pvr_rf >= np.percentile(pvr_rf, 90)
    t10_gb = pvr_gb >= np.percentile(pvr_gb, 90)
    ov_base = float(np.sum(t10_rf & t10_gb) / max(np.sum(t10_rf), 1) * 100.0)
    rho_base = float(spearmanr(pvr_rf, pvr_gb).statistic)
    t10_ens = pvr_ens >= np.percentile(pvr_ens, 90)
    extrap_enrich = float(np.mean(di_c[t10_ens]) / max(np.mean(di_c), 1e-6))

    # Negative control (low-SOC well-supported cells: bottom 30% SOC & DI < median)
    nc_mask = (soc_c <= np.percentile(soc_c, 30)) & (di_c <= np.median(di_c))
    pctiles = pd.Series(pvr_ens).rank(pct=True).values * 100.0
    v2_neg_ctrl = {
        "n_negative_control_cells": int(nc_mask.sum()),
        "mean_priority_percentile": round(float(pctiles[nc_mask].mean()), 1),
        "share_falling_in_top_decile_pct": round(float(np.mean(t10_ens[nc_mask]) * 100.0), 2),
    }

    # V2 LOSO variance-reduction calibration across all 11 existing permafrost towers!
    loso_cal_rows = []
    pf_site_indices = site_df.index[site_df["domain"] == "QTP_Permafrost_Target"].tolist()
    for s_idx in pf_site_indices:
        keep = np.ones(len(Z_obs), dtype=bool)
        keep[s_idx] = False
        _, _, K_drop, _, _, _, tv_drop = run_wp5_config(2.6, 420.0, 0.65, 16.0, obs_keep_mask=keep)
        cand_i = int(nearest_cand_for_obs[s_idx])
        cb = K_drop @ area_tg_vec
        pred_dv = float((cb[cand_i] ** 2) / (K_drop[cand_i, cand_i] + 16.0 ** 2))
        actual_dv = max(float(tv_drop - init_v), 0.0)
        loso_cal_rows.append({
            "site_id": site_df.loc[s_idx, "site_id"],
            "subdomain": site_df.loc[s_idx, "subdomain"],
            "lat": round(float(site_df.loc[s_idx, "lat"]), 3),
            "lon": round(float(site_df.loc[s_idx, "lon"]), 3),
            "predicted_dVar_Tg2": round(pred_dv, 3),
            "actual_posterior_dVar_Tg2": round(actual_dv, 3),
            "empirical_var_red_pct": round(float(actual_dv / max(tv_drop, 1e-9) * 100.0), 2),
        })
    df_loso_cal_v2 = pd.DataFrame(loso_cal_rows)
    df_loso_cal_v2.to_csv(OUT_DIR / "v2_wp5_loso_calibration.csv", index=False)
    v2_loso_cal_summary = {
        "spearman_rho": round(float(spearmanr(df_loso_cal_v2["predicted_dVar_Tg2"], df_loso_cal_v2["actual_posterior_dVar_Tg2"]).statistic), 4),
        "pearson_r": round(float(pearsonr(df_loso_cal_v2["predicted_dVar_Tg2"], df_loso_cal_v2["actual_posterior_dVar_Tg2"]).statistic), 4),
        "top_existing_tower": df_loso_cal_v2.sort_values("actual_posterior_dVar_Tg2", ascending=False).iloc[0].to_dict(),
    }

    # Kernel sensitivity envelope across 7 configurations!
    configs = [
        ("Baseline (l_cov=2.6, l_geo=420km, w=0.65, sig=16)", 2.6, 420.0, 0.65, 16.0),
        ("Short lengthscale 0.5x (1.3, 210km)", 1.3, 210.0, 0.65, 16.0),
        ("Very short lengthscale 0.35x (0.91, 147km)", 0.91, 147.0, 0.65, 16.0),
        ("Long lengthscale 1.5x (3.9, 630km)", 3.9, 630.0, 0.65, 16.0),
        ("Equal cov/geo weights (w=0.50/0.50)", 2.6, 420.0, 0.50, 16.0),
        ("Covariate-heavy weights (w=0.80/0.20)", 2.6, 420.0, 0.80, 16.0),
        ("2x obs noise (sig_obs=32)", 2.6, 420.0, 0.65, 32.0),
    ]
    kernel_sens = []
    base_lat1, base_lon1 = None, None
    for cname, lc, lg, wc, so in configs:
        kr, kg, ke, pr, pg, pe, iv = run_wp5_config(lc, lg, wc, so)
        ov = float(np.sum((pr >= np.percentile(pr, 90)) & (pg >= np.percentile(pg, 90))) / max(np.sum(pr >= np.percentile(pr, 90)), 1) * 100.0)
        K_s = ke.copy()
        chosen, cums = set(), []
        lat1, lon1 = None, None
        for step in range(1, 6):
            cb = K_s @ area_tg_vec
            dv = (cb ** 2) / (np.diag(K_s) + so ** 2)
            vm = min_d_pf >= 100.0
            for pi in chosen:
                dk = np.hypot((coords_cand[:, 0] - coords_cand[pi, 0]) * 111.32,
                              (coords_cand[:, 1] - coords_cand[pi, 1]) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
                vm &= (dk >= 120.0)
            bi = int(np.argmax(np.where(vm, dv, -1.0)))
            if step == 1:
                lat1, lon1 = float(coords_cand[bi, 0]), float(coords_cand[bi, 1])
                if base_lat1 is None:
                    base_lat1, base_lon1 = lat1, lon1
            chosen.add(bi)
            kc = K_s[:, bi]
            K_s = K_s - np.outer(kc, kc) / float(K_s[bi, bi] + so ** 2)
            nv = float(area_tg_vec @ K_s @ area_tg_vec)
            cums.append((1.0 - nv / iv) * 100.0)
        dist_from_base = float(np.hypot((lat1 - base_lat1) * 111.32, (lon1 - base_lon1) * 111.32 * np.cos(np.radians(0.5 * (lat1 + base_lat1)))))
        # Effective reduction in TOTAL 5-component budget SD if epistemic boot share (42.6% of total var) drops by cums[k]!
        tot_sd_red_1 = (1.0 - math.sqrt(1.0 - boot_share * (cums[0] / 100.0))) * 100.0
        tot_sd_red_5 = (1.0 - math.sqrt(1.0 - boot_share * (cums[4] / 100.0))) * 100.0
        kernel_sens.append({
            "config": cname,
            "site1_lat": round(lat1, 3),
            "site1_lon": round(lon1, 3),
            "site1_shift_from_baseline_km": round(dist_from_base, 1),
            "rf_gbdt_overlap_pct": round(ov, 1),
            "epistemic_var_red_1tower_pct": round(cums[0], 1),
            "epistemic_var_red_5tower_pct": round(cums[4], 1),
            "epistemic_sd_red_1tower_pct": round((1.0 - math.sqrt(1.0 - cums[0] / 100.0)) * 100.0, 1),
            "epistemic_sd_red_5tower_pct": round((1.0 - math.sqrt(1.0 - cums[4] / 100.0)) * 100.0, 1),
            "total_5comp_sd_red_1tower_pct": round(tot_sd_red_1, 1),
            "total_5comp_sd_red_5tower_pct": round(tot_sd_red_5, 1),
        })
    print("[3] WP5 Kernel Sensitivity Envelope:")
    for ks in kernel_sens:
        print("   ", ks)

    # Upsample V2 WP5 priority maps back to 0.05 deg (200 x 600) for Fig. 6!
    map_rf_025 = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_gb_025 = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_ens_025 = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_rf_025[rc_idx, cc_idx] = pvr_rf
    map_gb_025[rc_idx, cc_idx] = pvr_gb
    map_ens_025[rc_idx, cc_idx] = pvr_ens

    pf_vis_mask = (cube["pf2010_frac"] >= 0.15) & (ice_free_vec > 0.1)
    p_rf_005 = np.where(pf_vis_mask, np.repeat(np.repeat(map_rf_025, FAC, axis=0), FAC, axis=1), np.nan)
    p_gb_005 = np.where(pf_vis_mask, np.repeat(np.repeat(map_gb_025, FAC, axis=0), FAC, axis=1), np.nan)
    p_ens_005 = np.where(pf_vis_mask, np.repeat(np.repeat(map_ens_025, FAC, axis=0), FAC, axis=1), np.nan)

    # Save enriched V2 spatial maps npz (preserving all original keys + adding unified Fig 3/4/5/6 keys!)
    v2_maps_out = dict(v2_maps)
    v2_maps_out.update({
        "mon_pf_nee_v2": mon_pf_nee.astype(np.float32),
        "mon_pf_gpp_v2": mon_pf_gpp.astype(np.float32),
        "mon_pf_rec_v2": mon_pf_rec.astype(np.float32),
        "delta_grazing_v2_gCm2yr": ann_graz_diff.astype(np.float32),
        "yr_m0_vecmask_TgC": yr_m0_vecmask.astype(np.float32),
        "map_rf_v2_025": map_rf_025,
        "map_gb_v2_025": map_gb_025,
        "map_ens_v2_025": map_ens_025,
        "priority_rf_v2_005": p_rf_005.astype(np.float32),
        "priority_gb_v2_005": p_gb_005.astype(np.float32),
        "priority_ens_v2_005": p_ens_005.astype(np.float32),
    })
    np.savez_compressed(DATA_DIR / "v2_spatial_maps.npz", **v2_maps_out)

    out_payload = {
        "site_annual_flux_table_gCm2yr": site_annual_table,
        "factor_ablation_and_scale_shift": ablation,
        "seasonal_cmg_to_hires_ols_params": scale_cal,
        "era5_winter_cold_bias_counterfactual": era5_win_audit,
        "v2_seasonal_univariate_R2": v2_univar_r2,
        "v2_grazing_x_ft_factorial": v2_factorial,
        "wp5_v2_extended_diagnostics": {
            "top_decile_overlap_pct": round(ov_base, 2),
            "full_grid_spearman_rho": round(rho_base, 4),
            "extrapolation_di_enrichment": round(extrap_enrich, 2),
            "negative_control": v2_neg_ctrl,
            "loso_calibration": v2_loso_cal_summary,
            "kernel_sensitivity_envelope": kernel_sens,
        },
    }
    (OUT_DIR / "v2_reviewer_sensitivities.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print("=== [10] DONE! Saved outputs/v2_reviewer_sensitivities.json, v2_wp5_loso_calibration.csv, and enriched v2_spatial_maps.npz ===")


if __name__ == "__main__":
    main()
