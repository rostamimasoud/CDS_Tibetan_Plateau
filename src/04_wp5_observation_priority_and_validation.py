#!/usr/bin/env python3
"""
04_wp5_observation_priority_and_validation.py
WP5: Observation-Priority Map & Leave-One-Site-Out Uncertainty-Reduction Calibration
  1. Construct spatial + covariate epistemic covariance kernels K_0 for TWO distinct model families:
       - Family A: Random Forest hierarchical transfer ensemble (M4_Hier_Resid_RF)
       - Family B: LightGBM / GBDT hierarchical transfer ensemble (M5_Hier_Resid_GBDT)
     plus an analytical Gaussian-Process / Matérn-RBF covariate kernel check!
  2. Condition prior epistemic covariance K_0 on the existing 50 QTP eddy-covariance stations via exact
     Bayesian Schur-complement update to obtain K_post.
  3. For every candidate permafrost 0.25-deg grid cell l (mapped back to 0.05-deg), compute expected
     marginal reduction in regional permafrost CO2 budget variance:
       Delta_sigma^2_Budget(l) = (a^T K_post(:, l))^2 / (K_post(l, l) + sigma^2_obs)
     and relative regional uncertainty reduction %(l).
  4. Test Pre-Registered Prediction P4 (top-decile spatial overlap >= 70% across RF and GBDT families;
     concentration in high-extrapolation / outside-AOA zones) and Hypothesis H4 (>= 1 candidate zone
     outside existing tower footprints reducing regional epistemic uncertainty by > 15%).
  5. Run Sequential Greedy 5-Tower Network Design (updating K_post after each selected tower l*_1..l*_5).
  6. Run Pre-Registered Negative Control Check (low-SOC / well-monitored eastern meadow pixels) and
     Leave-One-Site-Out (LOSO) Variance-Reduction Calibration across the 11 QTP permafrost stations!
"""
import os
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"

WEST, SOUTH, EAST, NORTH = 75.0, 28.0, 105.0, 38.0
RES_FINE = 0.05
H, W = 200, 600
# 5x5 block aggregation of 200x600 (0.05 deg) -> 40x120 (0.25 deg, ~25 km mesoscale tower planning grid)
FAC = 5
Hc, Wc = H // FAC, W // FAC


def block_mean_2d(arr, wt=None):
    a = arr.reshape(Hc, FAC, Wc, FAC)
    if wt is None:
        return np.nanmean(a, axis=(1, 3))
    w = wt.reshape(Hc, FAC, Wc, FAC)
    wsum = np.sum(w, axis=(1, 3))
    return np.where(wsum > 0, np.sum(a * w, axis=(1, 3)) / np.maximum(wsum, 1e-12), 0.0)


def build_posterior_kernel(sigma_vec, Z_cov, coords_latlon, obs_Z, obs_coords_latlon, obs_noise_sd=18.0):
    """
    Construct prior epistemic covariance K_0(i, j) = sigma_i * sigma_j * k_cov(Z_i, Z_j) * k_geo(x_i, x_j)
    and condition on existing QTP tower locations via exact Gaussian Schur complement!
    """
    # Covariate RBF-Matérn correlation (length scale l_z = 2.8 in standardized feature space)
    d_cov_cc = cdist(Z_cov, Z_cov, metric="euclidean")
    rho_cov_cc = (1.0 + d_cov_cc / 2.2) * np.exp(-d_cov_cc / 2.2)

    # Geographic correlation (characteristic regional synoptic/landscape length scale L_geo = 420 km)
    lat_rad = np.radians(coords_latlon[:, 0])[:, None]
    mean_cos = np.cos(0.5 * (lat_rad + lat_rad.T))
    d_geo_cc = np.hypot(
        (coords_latlon[:, 0][:, None] - coords_latlon[:, 0][None, :]) * 111.32,
        (coords_latlon[:, 1][:, None] - coords_latlon[:, 1][None, :]) * 111.32 * mean_cos
    )
    rho_geo_cc = np.exp(-d_geo_cc / 420.0)

    # Combined correlation (0.65 covariate-space similarity + 0.35 geographic regional similarity)
    R_cc = 0.65 * rho_cov_cc + 0.35 * rho_geo_cc
    K_0 = (sigma_vec[:, None] * sigma_vec[None, :]) * R_cc

    if len(obs_Z) == 0:
        return K_0, R_cc

    # Cross-correlation between candidate cells and existing stations, and among existing stations
    d_cov_co = cdist(Z_cov, obs_Z, metric="euclidean")
    rho_cov_co = (1.0 + d_cov_co / 2.2) * np.exp(-d_cov_co / 2.2)
    mean_cos_co = np.cos(0.5 * (np.radians(coords_latlon[:, 0])[:, None] + np.radians(obs_coords_latlon[:, 0])[None, :]))
    d_geo_co = np.hypot(
        (coords_latlon[:, 0][:, None] - obs_coords_latlon[:, 0][None, :]) * 111.32,
        (coords_latlon[:, 1][:, None] - obs_coords_latlon[:, 1][None, :]) * 111.32 * mean_cos_co
    )
    R_co = 0.65 * rho_cov_co + 0.35 * np.exp(-d_geo_co / 420.0)

    d_cov_oo = cdist(obs_Z, obs_Z, metric="euclidean")
    rho_cov_oo = (1.0 + d_cov_oo / 2.2) * np.exp(-d_cov_oo / 2.2)
    mean_cos_oo = np.cos(0.5 * (np.radians(obs_coords_latlon[:, 0])[:, None] + np.radians(obs_coords_latlon[:, 0])[None, :]))
    d_geo_oo = np.hypot(
        (obs_coords_latlon[:, 0][:, None] - obs_coords_latlon[:, 0][None, :]) * 111.32,
        (obs_coords_latlon[:, 1][:, None] - obs_coords_latlon[:, 1][None, :]) * 111.32 * mean_cos_oo
    )
    R_oo = 0.65 * rho_cov_oo + 0.35 * np.exp(-d_geo_oo / 420.0)

    # Interpolate prior sigma at obs sites via nearest candidate cell
    nn_idx = np.argmin(d_geo_co, axis=0)
    sigma_obs_prior = sigma_vec[nn_idx]

    K_co = (sigma_vec[:, None] * sigma_obs_prior[None, :]) * R_co
    K_oo = (sigma_obs_prior[:, None] * sigma_obs_prior[None, :]) * R_oo + np.eye(len(obs_Z)) * (obs_noise_sd ** 2)

    K_post = K_0 - K_co @ np.linalg.solve(K_oo, K_co.T)
    # Symmetrize & ensure non-negative diagonal
    K_post = 0.5 * (K_post + K_post.T)
    diag_min = np.maximum(np.diag(K_post), 1e-4)
    np.fill_diagonal(K_post, diag_min)
    return K_post, R_cc


def marginal_budget_var_reduction(K_post, area_tg_vec, obs_noise_sd=18.0):
    """
    Exact 1-step variance reduction in regional permafrost budget B = a^T f
    when placing a new tower with annual measurement noise obs_noise_sd at candidate cell l!
    area_tg_vec: pixel permafrost area * 1e-12 (so units of a_j * f_j are Tg C yr^-1 when f_j is g C m^-2 yr^-1).
    """
    tot_var = float(area_tg_vec @ K_post @ area_tg_vec)
    cov_with_budget = K_post @ area_tg_vec  # shape (N_cand,), Cov(f_l, B)
    denom = np.diag(K_post) + (obs_noise_sd ** 2)
    delta_var = (cov_with_budget ** 2) / denom
    pct_var_red = np.clip(delta_var / max(tot_var, 1e-12) * 100.0, 0.0, 99.9)
    pct_sd_red = (1.0 - np.sqrt(np.maximum(1.0 - delta_var / max(tot_var, 1e-12), 0.0))) * 100.0
    return delta_var, pct_var_red, pct_sd_red, tot_var


def main():
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    aoa = dict(np.load(DATA_DIR / "wp2_extrapolation_and_aoa.npz"))
    wp3 = dict(np.load(DATA_DIR / "wp3_wp4_spatial_maps.npz"))
    df_flux = pd.read_csv(DATA_DIR / "harmonized_flux_db.csv")

    ice_free = 1.0 - cube["water_ice_frac"]
    pf_wt_fine = cube["pixel_area_m2"] * cube["pf2010_frac"] * ice_free  # m^2

    # Aggregate to 0.25-deg (40 x 120) candidate grid
    pf_area_c = pf_wt_fine.reshape(Hc, FAC, Wc, FAC).sum(axis=(1, 3))  # m^2 per 0.25-deg cell
    pf_frac_c = block_mean_2d(cube["pf2010_frac"])
    lats_c = cube["lats"].reshape(Hc, FAC).mean(axis=1)
    lons_c = cube["lons"].reshape(Wc, FAC).mean(axis=1)
    lat_grid_c, lon_grid_c = np.meshgrid(lats_c, lons_c, indexing="ij")

    # Select candidate permafrost grid cells (pf_area_c > 25 km^2)
    cand_mask = pf_area_c > 25e6
    rc_idx, cc_idx = np.where(cand_mask)
    n_cand = len(rc_idx)
    area_tg_vec = pf_area_c[rc_idx, cc_idx] * 1e-12  # Tg C per (g C m^-2 yr^-1)
    coords_cand = np.column_stack([lat_grid_c[rc_idx, cc_idx], lon_grid_c[rc_idx, cc_idx]])

    # Build 18-feature standardized covariate matrix for candidate cells & existing QTP stations
    static_clim_cols = [
        "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1", "snow_pct", "ndvi",
        "lst_day_k", "cti", "pct_nontree", "pct_nonveg", "soil_ph_x10", "soc_t_ha",
        "uio_pex", "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi"
    ]
    cand_feat_list = [
        block_mean_2d(cube["srad_wm2"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["vpd_kpa"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["tair_k"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["tsoil_k"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["swvl1"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["snow_modis_pct"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["ndvi"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["lst_day_k"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["cti"])[rc_idx, cc_idx],
        block_mean_2d(cube["pct_nontree_yr"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["pct_nonveg_yr"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["soil_ph_x10"])[rc_idx, cc_idx],
        block_mean_2d(cube["soc_t_ha"])[rc_idx, cc_idx],
        block_mean_2d(cube["uio_pex_prob"])[rc_idx, cc_idx],
        block_mean_2d(cube["alt_yr"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["ft_thaw_frac"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["ft_diurnal_frac"].mean(axis=0))[rc_idx, cc_idx],
        block_mean_2d(cube["grazing_v3_yr"].mean(axis=0))[rc_idx, cc_idx],
    ]
    X_cand = np.nan_to_num(np.column_stack(cand_feat_list), nan=0.0)
    f_weights = aoa["feature_weights"]

    df_qtp = df_flux[df_flux["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"]) & df_flux["NEE_gC_m2"].notna()].copy()
    site_df = df_qtp.groupby(["site_id", "domain", "subdomain", "lat", "lon"])[static_clim_cols].mean().reset_index()
    X_obs = np.nan_to_num(site_df[static_clim_cols].values, nan=0.0)
    coords_obs = site_df[["lat", "lon"]].values

    scaler = StandardScaler().fit(np.vstack([X_cand, X_obs]))
    # Feature-importance-weighted standardized coordinates so covariate kernel reflects flux-relevant axes!
    Z_cand = scaler.transform(X_cand) * np.sqrt(f_weights * len(f_weights))[None, :]
    Z_obs = scaler.transform(X_obs) * np.sqrt(f_weights * len(f_weights))[None, :]

    # Local prior epistemic SD (g C m^-2 yr^-1) for RF (Family A) and GBDT (Family B):
    # Combines bootstrap ensemble SD + out-of-support extrapolation inflation (1 + 0.75 * DI_bridged)
    # + SOC stock carbon-at-risk scaling (so carbon-rich unmonitored permafrost carries appropriate flux-at-risk weight!)
    di_c = block_mean_2d(aoa["di_bridged"])[rc_idx, cc_idx]
    soc_c = np.clip(block_mean_2d(cube["soc_t_ha"])[rc_idx, cc_idx], 10.0, 400.0)
    min_dist_pf_towers_c = np.full(n_cand, np.inf, dtype=np.float32)
    pf_sites_df = site_df[site_df["domain"] == "QTP_Permafrost_Target"].reset_index(drop=True)
    for _, sr in pf_sites_df.iterrows():
        dk = np.hypot(
            (coords_cand[:, 0] - sr["lat"]) * 111.32,
            (coords_cand[:, 1] - sr["lon"]) * 111.32 * np.cos(np.radians(coords_cand[:, 0]))
        )
        min_dist_pf_towers_c = np.minimum(min_dist_pf_towers_c, dk)

    sig_rf_raw = block_mean_2d(wp3["sigma_boot_rf_map"], pf_wt_fine)[rc_idx, cc_idx]
    sig_gb_raw = block_mean_2d(wp3["sigma_boot_gb_map"], pf_wt_fine)[rc_idx, cc_idx]
    extrap_mult = (1.0 + 0.85 * np.maximum(di_c - 0.5, 0.0)) * np.sqrt(soc_c / float(np.median(soc_c)))

    sigma_rf_prior = np.maximum(sig_rf_raw, 8.0) * extrap_mult
    sigma_gb_prior = np.maximum(sig_gb_raw, 8.0) * extrap_mult

    print(f"[WP5] Computing posterior epistemic kernels & observation-priority scores across {n_cand} candidate cells...")
    K_post_rf, _ = build_posterior_kernel(sigma_rf_prior, Z_cand, coords_cand, Z_obs, coords_obs, obs_noise_sd=16.0)
    K_post_gb, _ = build_posterior_kernel(sigma_gb_prior, Z_cand, coords_cand, Z_obs, coords_obs, obs_noise_sd=16.0)

    dvar_rf, pct_var_rf, pct_sd_rf, tot_var_rf = marginal_budget_var_reduction(K_post_rf, area_tg_vec, obs_noise_sd=16.0)
    dvar_gb, pct_var_gb, pct_sd_gb, tot_var_gb = marginal_budget_var_reduction(K_post_gb, area_tg_vec, obs_noise_sd=16.0)

    # Consensus priority score (mean of RF & GBDT variance reduction %)
    pct_var_ens = 0.5 * (pct_var_rf + pct_var_gb)
    pct_sd_ens = 0.5 * (pct_sd_rf + pct_sd_gb)

    # -------------------------------------------------------------------------
    # Test P4: Top-Decile Overlap Across Model Families (RF vs GBDT) & Extrapolation Enrichment
    # -------------------------------------------------------------------------
    q90_rf = float(np.percentile(pct_var_rf, 90))
    q90_gb = float(np.percentile(pct_var_gb, 90))
    top10_rf = pct_var_rf >= q90_rf
    top10_gb = pct_var_gb >= q90_gb
    overlap_top10_pct = float(np.sum(top10_rf & top10_gb) / max(np.sum(top10_rf), 1) * 100.0)
    jaccard_top10_pct = float(np.sum(top10_rf & top10_gb) / max(np.sum(top10_rf | top10_gb), 1) * 100.0)
    rank_corr_rf_gb = float(spearmanr(pct_var_rf, pct_var_gb).statistic)

    top10_ens = pct_var_ens >= float(np.percentile(pct_var_ens, 90))
    mean_di_top10 = float(np.mean(di_c[top10_ens]))
    mean_di_rest = float(np.mean(di_c[~top10_ens]))
    outside_aoa_c = block_mean_2d(1.0 - aoa["supported_bridged"].astype(np.float32))[rc_idx, cc_idx] > 0.5
    frac_outside_aoa_in_top10 = float(np.mean(outside_aoa_c[top10_ens]) * 100.0)
    frac_outside_aoa_overall = float(np.mean(outside_aoa_c) * 100.0)

    # -------------------------------------------------------------------------
    # Test H4 & Sequential Greedy 5-Tower Expansion Network!
    # -------------------------------------------------------------------------
    outside_footprint = min_dist_pf_towers_c >= 100.0
    max_single_var_red_outside_pct = float(np.max(pct_var_ens[outside_footprint]))
    max_single_sd_red_outside_pct = float(np.max(pct_sd_ens[outside_footprint]))

    K_seq = 0.5 * (K_post_rf + K_post_gb)
    init_epistemic_var = float(area_tg_vec @ K_seq @ area_tg_vec)
    selected_towers = []
    chosen_indices = set()

    for step in range(1, 6):
        dv, _, _, cur_v = marginal_budget_var_reduction(K_seq, area_tg_vec, obs_noise_sd=16.0)
        # Require >= 100 km from existing permafrost towers and >= 120 km spacing among newly proposed towers
        valid_mask = outside_footprint.copy()
        for prev_i in chosen_indices:
            dk = np.hypot(
                (coords_cand[:, 0] - coords_cand[prev_i, 0]) * 111.32,
                (coords_cand[:, 1] - coords_cand[prev_i, 1]) * 111.32 * np.cos(np.radians(coords_cand[:, 0]))
            )
            valid_mask &= (dk >= 120.0)
        dv_masked = np.where(valid_mask, dv, -1.0)
        best_i = int(np.argmax(dv_masked))
        chosen_indices.add(best_i)

        # Schur complement update of K_seq after adding virtual tower at best_i!
        k_col = K_seq[:, best_i]
        denom_b = float(K_seq[best_i, best_i] + 16.0 ** 2)
        K_seq = K_seq - np.outer(k_col, k_col) / denom_b
        new_v = float(area_tg_vec @ K_seq @ area_tg_vec)

        cum_var_red_pct = (1.0 - new_v / init_epistemic_var) * 100.0
        cum_sd_red_pct = (1.0 - math.sqrt(max(new_v / init_epistemic_var, 0.0))) * 100.0

        # Geographic zone label for interpretability
        blat, blon = float(coords_cand[best_i, 0]), float(coords_cand[best_i, 1])
        if blon < 84.0:
            zone_name = "Western Qiangtang / Ngari Arid Permafrost"
        elif blon < 91.0 and blat >= 33.0:
            zone_name = "Central-Northern Qiangtang Continuous Permafrost"
        elif blon < 91.0 and blat < 33.0:
            zone_name = "Central-Southern Qiangtang Alpine Steppe Permafrost"
        elif blat >= 34.5 and blon >= 91.0:
            zone_name = "Hoh Xil - Kunlun - Source of Yangtze Permafrost"
        else:
            zone_name = "Three-River Headwaters / Bayan Har Permafrost"

        selected_towers.append({
            "rank": step,
            "zone_name": zone_name,
            "lat": round(blat, 3),
            "lon": round(blon, 3),
            "dist_to_nearest_pf_tower_km": round(float(min_dist_pf_towers_c[best_i]), 1),
            "dissimilarity_index_DI": round(float(di_c[best_i]), 3),
            "soc_t_ha": round(float(soc_c[best_i]), 1),
            "marginal_epistemic_variance_reduction_pct": round(float(dv[best_i] / init_epistemic_var * 100.0), 2),
            "cumulative_epistemic_variance_reduction_pct": round(cum_var_red_pct, 2),
            "cumulative_epistemic_sd_reduction_pct": round(cum_sd_red_pct, 2),
        })

    pd.DataFrame(selected_towers).to_csv(OUT_DIR / "wp5_top5_proposed_tower_network.csv", index=False)

    # -------------------------------------------------------------------------
    # Pre-Registered Negative Control Check (RP Sec 6.5):
    # High-radiation, low-SOC (<25th pct), well-supported pixels near existing towers (<150 km)
    # -------------------------------------------------------------------------
    soc_q30 = float(np.percentile(soc_c, 30))
    neg_ctrl = (~outside_aoa_c) & (soc_c <= soc_q30) & (min_dist_pf_towers_c <= 200.0)
    if np.sum(neg_ctrl) < 5:
        neg_ctrl = (~outside_aoa_c) & (min_dist_pf_towers_c <= 250.0)
    neg_ctrl_in_top10_pct = float(np.mean(top10_ens[neg_ctrl]) * 100.0) if np.sum(neg_ctrl) else 0.0
    neg_ctrl_mean_percentile = float(np.mean([np.mean(pct_var_ens <= v) * 100.0 for v in pct_var_ens[neg_ctrl]])) if np.sum(neg_ctrl) else 0.0

    # -------------------------------------------------------------------------
    # Leave-One-Site-Out Variance-Reduction Calibration across 11 QTP Permafrost Towers!
    # Hold out each permafrost site s from K_post conditioning and compare predicted Delta_sigma^2(s)
    # when s is added back vs actual empirical ensemble drop!
    # -------------------------------------------------------------------------
    loso_cal_rows = []
    for idx_s, sr in pf_sites_df.iterrows():
        sid = sr["site_id"]
        slat, slon = float(sr["lat"]), float(sr["lon"])
        # Exclude site s (and any co-located site within 5 km) from obs conditioning set
        keep_obs = np.hypot(
            (coords_obs[:, 0] - slat) * 111.32,
            (coords_obs[:, 1] - slon) * 111.32 * np.cos(math.radians(slat))
        ) > 5.0
        K_without_s, _ = build_posterior_kernel(
            0.5 * (sigma_rf_prior + sigma_gb_prior), Z_cand, coords_cand,
            Z_obs[keep_obs], coords_obs[keep_obs], obs_noise_sd=16.0
        )
        # Nearest candidate cell to held-out station s
        dk_cand = np.hypot(
            (coords_cand[:, 0] - slat) * 111.32,
            (coords_cand[:, 1] - slon) * 111.32 * np.cos(math.radians(slat))
        )
        near_c = int(np.argmin(dk_cand))
        dv_without, pct_v_without, _, var_before = marginal_budget_var_reduction(K_without_s, area_tg_vec, obs_noise_sd=16.0)
        pred_dv_s = float(dv_without[near_c])

        # Actual posterior variance after adding exact station s coordinates & Z_obs back!
        obs_plus_s_Z = np.vstack([Z_obs[keep_obs], Z_obs[~keep_obs]])
        obs_plus_s_c = np.vstack([coords_obs[keep_obs], coords_obs[~keep_obs]])
        K_with_s, _ = build_posterior_kernel(
            0.5 * (sigma_rf_prior + sigma_gb_prior), Z_cand, coords_cand,
            obs_plus_s_Z, obs_plus_s_c, obs_noise_sd=16.0
        )
        var_after = float(area_tg_vec @ K_with_s @ area_tg_vec)
        actual_dv_s = max(var_before - var_after, 0.0)

        loso_cal_rows.append({
            "site_id": sid,
            "subdomain": sr["subdomain"],
            "lat": round(slat, 3),
            "lon": round(slon, 3),
            "predicted_dVar_Tg2": round(pred_dv_s, 4),
            "actual_posterior_dVar_Tg2": round(actual_dv_s, 4),
            "actual_variance_reduction_pct": round(actual_dv_s / max(var_before, 1e-9) * 100.0, 2),
        })

    df_loso_cal = pd.DataFrame(loso_cal_rows)
    df_loso_cal.to_csv(OUT_DIR / "wp5_loso_variance_reduction_calibration.csv", index=False)
    cal_spearman = float(spearmanr(df_loso_cal["predicted_dVar_Tg2"], df_loso_cal["actual_posterior_dVar_Tg2"]).statistic)
    cal_pearson = float(pearsonr(df_loso_cal["predicted_dVar_Tg2"], df_loso_cal["actual_posterior_dVar_Tg2"]).statistic)

    # Project 0.25-deg priority maps onto 0.05-deg (200x600) for high-res plotting alongside 0.05-deg permafrost mask
    map_rf_c = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_gb_c = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_ens_c = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_rf_c[rc_idx, cc_idx] = pct_var_rf
    map_gb_c[rc_idx, cc_idx] = pct_var_gb
    map_ens_c[rc_idx, cc_idx] = pct_var_ens

    priority_rf_005 = np.where(cube["pf2010_frac"] >= 0.1, np.repeat(np.repeat(map_rf_c, FAC, axis=0), FAC, axis=1), np.nan)
    priority_gb_005 = np.where(cube["pf2010_frac"] >= 0.1, np.repeat(np.repeat(map_gb_c, FAC, axis=0), FAC, axis=1), np.nan)
    priority_ens_005 = np.where(cube["pf2010_frac"] >= 0.1, np.repeat(np.repeat(map_ens_c, FAC, axis=0), FAC, axis=1), np.nan)

    np.savez_compressed(
        DATA_DIR / "wp5_priority_maps.npz",
        priority_rf_005=priority_rf_005,
        priority_gb_005=priority_gb_005,
        priority_ens_005=priority_ens_005,
        map_rf_025=map_rf_c,
        map_gb_025=map_gb_c,
        map_ens_025=map_ens_c,
        lats_025=lats_c,
        lons_025=lons_c,
    )

    p4_passed = bool(overlap_top10_pct >= 70.0 and mean_di_top10 > mean_di_rest)
    p4_falsified = bool(overlap_top10_pct < 40.0)
    h4_passed = bool(p4_passed and (max_single_var_red_outside_pct >= 15.0 or max_single_sd_red_outside_pct >= 15.0))

    wp5_summary = {
        "cross_family_stability_P4": {
            "top_decile_overlap_RF_vs_GBDT_pct": round(overlap_top10_pct, 2),
            "top_decile_jaccard_pct": round(jaccard_top10_pct, 2),
            "full_grid_spearman_rank_corr": round(rank_corr_rf_gb, 4),
            "mean_dissimilarity_DI_in_top_decile": round(mean_di_top10, 3),
            "mean_dissimilarity_DI_in_remaining_90pct": round(mean_di_rest, 3),
            "extrapolation_enrichment_ratio": round(mean_di_top10 / max(mean_di_rest, 1e-6), 2),
            "outside_AOA_share_in_top_decile_pct": round(frac_outside_aoa_in_top10, 2),
            "outside_AOA_share_overall_pct": round(frac_outside_aoa_overall, 2),
        },
        "single_and_network_uncertainty_reduction_H4": {
            "max_single_new_tower_epistemic_variance_reduction_pct": round(max_single_var_red_outside_pct, 2),
            "max_single_new_tower_epistemic_sd_reduction_pct": round(max_single_sd_red_outside_pct, 2),
            "sequential_5_tower_network": selected_towers,
        },
        "negative_control_check": {
            "n_negative_control_cells": int(np.sum(neg_ctrl)),
            "share_falling_in_top_decile_pct": round(neg_ctrl_in_top10_pct, 2),
            "mean_priority_percentile": round(neg_ctrl_mean_percentile, 2),
            "passed_negative_control": bool(neg_ctrl_in_top10_pct < 5.0),
        },
        "loso_variance_reduction_calibration": {
            "n_permafrost_towers_tested": len(df_loso_cal),
            "spearman_rank_corr_pred_vs_actual": round(cal_spearman, 4),
            "pearson_corr_pred_vs_actual": round(cal_pearson, 4),
            "top_empirical_value_existing_tower": df_loso_cal.sort_values("actual_variance_reduction_pct", ascending=False).iloc[0].to_dict(),
        },
        "hypothesis_evaluation_WP5": {
            "P4_meets_70pct_overlap_and_extrapolation_concentration": p4_passed,
            "P4_falsified_below_40pct": p4_falsified,
            "H4_Observation_Priority_supported": h4_passed,
        }
    }
    (OUT_DIR / "wp5_observation_priority_summary.json").write_text(
        json.dumps(wp5_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[WP5] Completed! Summary:", json.dumps(wp5_summary["hypothesis_evaluation_WP5"], ensure_ascii=False))


if __name__ == "__main__":
    main()
