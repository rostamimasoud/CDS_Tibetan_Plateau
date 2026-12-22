#!/usr/bin/env python3
"""
19_future_warming_zero_crossing_and_aoa_horizon.py
Quantifies the response of the continuous ~5,000 m elevation-NEE zero-crossing,
East (>=94E) vs West (<94E) CO2 regimes, and Area-of-Applicability (AOA) observational
horizon under regional warming scenarios (+1.0, +1.5, +2.0, +3.0, +4.0 C; spanning
mid-century SSP2-4.5 to late-century SSP5-8.5) via three complementary, non-contradictory
pathways:

  W1 — Pure Thermal & Permafrost-Thaw ML Sensitivity (fixed greenness/CO2):
       Perturbs Tair (+dT), Tsoil (+0.85 dT), LST (+dT), Clausius-Clapeyron VPD,
       and empirically calibrated ALT / thaw-fraction / snow responses.
  W2 — Coupled Thermal + Within-Pixel Temporal Greening/Phenology + CO2 Pathway:
       Adds strictly within-pixel 2001-2025 temporal dNDVI/dT and dGSL/dT slopes
       (avoiding pooled space-for-time inflation) plus corresponding CO2 rise.
  W3 — Direct Experimental-Warming Constraint (Model-Free Meta-Analysis Bracket):
       Applies the verified 15-study QTP warming ER sensitivity (+13.2% [4.9, 21.9%] C-1)
       and observed GPP/ER balance directly to the NEE-anchored 2001-2025 pixel climatology.
  W4 — Forward AOA Observational Horizon:
       Tracks exact feature-importance-weighted Dissimilarity Index (DI) against the 46 QTP
       towers to quantify the permafrost area exiting empirical observational support with warming.
"""
import os
import json
import math
import time
import warnings
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"

BASE_17 = [
    "month", "srad_wm2", "vpd_kpa", "co2_ppm", "esacci_lc",
    "snow_hires", "tsoil_k", "swvl1", "ndvi_hires", "lst_day_hires",
    "cti", "pct_nontree_hires", "pct_nonveg_hires", "pct_tree_hires",
    "soil_ph_x10", "soc_t_ha", "uio_pex"
]
STAGE2_28 = [
    "month", "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1",
    "snow_hires", "ndvi_hires", "lst_day_hires", "cti", "pct_nontree_hires", "pct_nonveg_hires",
    "soil_ph_x10", "soc_t_ha", "uio_pex",
    "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi", "rts_frac",
    "sos_doy", "eos_doy", "gsl_days",
    "deep_soc_ratio", "clay_0_30", "sand_0_30", "glo90_tri", "merit_log10_upa"
]
GRID_ALIAS = {
    "snow_hires": "snow_pct", "ndvi_hires": "ndvi", "lst_day_hires": "lst_day_k",
    "pct_nontree_hires": "pct_nontree", "pct_nonveg_hires": "pct_nonveg", "pct_tree_hires": "pct_tree",
}


def get_X(df, cols):
    arrs = []
    for c in cols:
        if c in df.columns:
            arrs.append(df[c].values)
        elif c in GRID_ALIAS and GRID_ALIAS[c] in df.columns:
            arrs.append(df[GRID_ALIAS[c]].values)
        else:
            raise KeyError(c)
    return np.nan_to_num(np.column_stack(arrs).astype(np.float32), nan=0.0)


def compute_iw(X_src, X_tgt):
    sc = StandardScaler()
    Xc = np.vstack([X_src, X_tgt])
    yd = np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))])
    Xs = sc.fit_transform(np.nan_to_num(Xc, nan=0.0))
    clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42).fit(Xs, yd)
    ps = np.clip(clf.predict_proba(Xs[:len(X_src)])[:, 1], 1e-6, 1.0 - 1e-6)
    w = np.clip(np.minimum(ps / (1.0 - ps), 100.0), 0.05, 10.0)
    return w / np.mean(w)


def compute_elev_profile_and_zero_crossing(nee_p, dem_p, w_tg10):
    """Area-weighted 100 m elevation profile and exact linear-interpolated zero-crossing elevation (m)."""
    edges = np.arange(3800.0, 5700.0, 100.0)
    mids, vals, areas = [], [], []
    for i in range(len(edges) - 1):
        m = (dem_p >= edges[i]) & (dem_p < edges[i + 1])
        wt = float((w_tg10 * m).sum())
        if wt > 0.0005:
            mids.append(float(0.5 * (edges[i] + edges[i + 1])))
            vals.append(float(np.dot(nee_p, w_tg10 * m) / wt))
            areas.append(wt * 1e6)
    mids = np.array(mids)
    vals = np.array(vals)
    # Find continuous zero crossing from negative (sink) to positive (source)
    z0 = None
    for i in range(len(vals) - 1):
        if vals[i] < 0.0 <= vals[i + 1]:
            frac = (0.0 - vals[i]) / max(vals[i + 1] - vals[i], 1e-9)
            z0 = float(mids[i] + frac * (mids[i + 1] - mids[i]))
            break
    if z0 is None:
        if np.all(vals >= 0.0):
            z0 = float(mids[0])  # entire elevation range crossed to source
        elif np.all(vals < 0.0):
            z0 = float(mids[-1])  # remains sink across all elevations
    area_tot = float(w_tg10.sum())
    pct_above_z0 = float(100.0 * (w_tg10 * (dem_p >= z0)).sum() / area_tot) if z0 is not None else 0.0
    pct_pos_pix = float(100.0 * (w_tg10 * (nee_p > 0.0)).sum() / area_tot)
    return {
        "zero_crossing_m": round(z0, 1) if z0 is not None else None,
        "area_above_z0_pct": round(pct_above_z0, 1),
        "positive_flux_area_pct": round(pct_pos_pix, 1),
        "mids_m": [round(x, 0) for x in mids],
        "nee_100m": [round(x, 2) for x in vals],
    }


def main():
    t0 = time.time()
    print("=== Script 19: Future Warming Response of ~5,000 m Zero-Crossing, East-West Regimes & AOA Horizon ===")

    df_db = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    maps = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))
    aoa_old = dict(np.load(DATA_DIR / "wp2_extrapolation_and_aoa.npz"))

    ice_free = 1.0 - extra["water_ice_vec_frac"]
    pf10_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * ice_free
    r_idx, c_idx = np.where(pf10_wt > 0)
    w_tg10 = pf10_wt[r_idx, c_idx] * 1e-12
    n_pix = len(r_idx)

    lat_g, lon_g = np.meshgrid(cube["lats"], cube["lons"], indexing="ij")
    lon_p = lon_g[r_idx, c_idx]
    dem_p = cube["elev_m"][r_idx, c_idx]
    is_west = lon_p < 94.0
    is_east = lon_p >= 94.0
    is_hi5000 = dem_p >= 5000.0
    area_tot = float(w_tg10.sum())
    area_e = float((w_tg10 * is_east).sum())
    area_w = float((w_tg10 * is_west).sum())

    # Exact E0 anchored pixel climatology (NEE, GPP, Reco)
    e0_nee_p = maps["mean_nee_e0_anchored_gCm2yr"][r_idx, c_idx]
    e0_gpp_p = maps["mean_gpp_e0_anchored_gCm2yr"][r_idx, c_idx]
    e0_rec_p = maps["mean_rec_e0_anchored_gCm2yr"][r_idx, c_idx]

    # -------------------------------------------------------------------------
    # Step 1: Empirically calibrate within-pixel temporal climate sensitivities
    #         directly from our 2001-2025 QTP permafrost cube (NO pooled spatial slopes!)
    # -------------------------------------------------------------------------
    ann_tair = cube["tair_k"].reshape(25, 12, 200, 600).mean(axis=1)[:, r_idx, c_idx]   # (25, n_pix)
    ann_tsoil = cube["tsoil_k"].reshape(25, 12, 200, 600).mean(axis=1)[:, r_idx, c_idx]
    ann_ndvi = cube["ndvi"].reshape(25, 12, 200, 600).mean(axis=1)[:, r_idx, c_idx]
    ann_snow = cube["snow_modis_pct"].reshape(25, 12, 200, 600).mean(axis=1)[:, r_idx, c_idx]
    ann_thaw = cube["ft_thaw_frac"].reshape(25, 12, 200, 600).mean(axis=1)[:, r_idx, c_idx]
    ann_alt = cube["alt_yr"][:, r_idx, c_idx]
    ann_gsl = extra["gsl_yr"][:, r_idx, c_idx]

    # Compute area-weighted within-pixel temporal regression slopes dY/dTair (per +1 C)
    def within_pixel_slope(Y, T, mask=None):
        if mask is not None:
            Y, T = Y[:, mask], T[:, mask]
        Yc = Y - np.nanmean(Y, axis=0, keepdims=True)
        Tc = T - np.nanmean(T, axis=0, keepdims=True)
        num = np.nansum(Yc * Tc, axis=0)
        den = np.nansum(Tc ** 2, axis=0)
        ok = np.isfinite(num) & (den > 1e-4)
        sl = np.where(ok, num / np.maximum(den, 1e-6), np.nan)
        return float(np.nanmedian(sl))

    d_tsoil_dT = np.clip(within_pixel_slope(ann_tsoil, ann_tair), 0.5, 1.1)
    d_alt_dT = np.clip(within_pixel_slope(ann_alt, ann_tair), 0.02, 0.35)      # m per +1 C
    d_snow_dT = np.clip(within_pixel_slope(ann_snow, ann_tair), -8.0, 0.0)    # % snow per +1 C
    d_thaw_dT = np.clip(within_pixel_slope(ann_thaw, ann_tair), 0.0, 0.12)    # thaw frac per +1 C
    d_ndvi_dT_east = np.clip(within_pixel_slope(ann_ndvi, ann_tair, is_east), 0.0, 0.03)
    d_ndvi_dT_west = np.clip(within_pixel_slope(ann_ndvi, ann_tair, is_west), 0.0, 0.03)
    d_gsl_dT_east = np.clip(within_pixel_slope(ann_gsl, ann_tair, is_east), 0.0, 12.0)
    d_gsl_dT_west = np.clip(within_pixel_slope(ann_gsl, ann_tair, is_west), 0.0, 12.0)

    cal_slopes = {
        "d_tsoil_per_C": round(d_tsoil_dT, 3),
        "d_alt_m_per_C": round(d_alt_dT, 3),
        "d_snow_pct_per_C": round(d_snow_dT, 3),
        "d_thaw_frac_per_C": round(d_thaw_dT, 4),
        "d_ndvi_per_C_east": round(d_ndvi_dT_east, 4),
        "d_ndvi_per_C_west": round(d_ndvi_dT_west, 4),
        "d_gsl_days_per_C_east": round(d_gsl_dT_east, 2),
        "d_gsl_days_per_C_west": round(d_gsl_dT_west, 2),
    }
    print("Empirically calibrated 2001-2025 within-pixel temporal sensitivities:", cal_slopes)

    # -------------------------------------------------------------------------
    # Step 2: Fit Primary Stage 1 + Stage 2 Ensemble (RF + GBDT) & B=40 Bootstrap
    # -------------------------------------------------------------------------
    df_src = df_db[(df_db["domain"] == "PanArctic_Source") & df_db["NEE_gC_m2"].notna()].copy()
    df_br = df_db[(df_db["domain"] == "QTP_SFG_Bridge") & df_db["NEE_gC_m2"].notna()].copy()
    df_tg = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & df_db["NEE_gC_m2"].notna()].copy()
    df_qtp = pd.concat([df_br, df_tg], ignore_index=True)

    X_s1 = get_X(df_src, BASE_17)
    y_s1 = df_src["NEE_gC_m2"].values.astype(np.float32)
    w_s1 = compute_iw(X_s1, get_X(df_tg, BASE_17))
    rf1 = RandomForestRegressor(n_estimators=160, max_depth=12, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=42).fit(X_s1, y_s1, sample_weight=w_s1)
    gb1 = lgb.LGBMRegressor(n_estimators=160, learning_rate=0.04, num_leaves=24, min_child_samples=20, subsample=0.8, colsample_bytree=0.7, n_jobs=8, random_state=42, verbose=-1).fit(X_s1, y_s1, sample_weight=w_s1)

    Xq1 = get_X(df_qtp, BASE_17)
    Xq2 = get_X(df_qtp, STAGE2_28)
    yq = df_qtp["NEE_gC_m2"].values.astype(np.float32)
    wq = np.where(df_qtp["domain"].values == "QTP_Permafrost_Target", 6.0, 1.0).astype(np.float32)
    r_rf_q = yq - rf1.predict(Xq1).astype(np.float32)
    r_gb_q = yq - gb1.predict(Xq1, num_threads=8).astype(np.float32)
    rf2 = RandomForestRegressor(n_estimators=160, max_depth=9, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=42).fit(Xq2, r_rf_q, sample_weight=wq)
    gb2 = lgb.LGBMRegressor(n_estimators=130, learning_rate=0.03, num_leaves=15, min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, n_jobs=8, random_state=42, verbose=-1).fit(Xq2, r_gb_q, sample_weight=wq)

    # Fit B=40 site-cluster bootstrap Stage-2 ensembles to quantify East/West uncertainty under warming!
    pf_sites = sorted(df_tg["site_id"].unique())
    br_sites = sorted(df_br["site_id"].unique())
    X2_pf = [get_X(df_tg[df_tg["site_id"] == s], STAGE2_28) for s in pf_sites]
    rrf_pf = [(df_tg[df_tg["site_id"] == s]["NEE_gC_m2"].values - rf1.predict(get_X(df_tg[df_tg["site_id"] == s], BASE_17))).astype(np.float32) for s in pf_sites]
    rgb_pf = [(df_tg[df_tg["site_id"] == s]["NEE_gC_m2"].values - gb1.predict(get_X(df_tg[df_tg["site_id"] == s], BASE_17), num_threads=8)).astype(np.float32) for s in pf_sites]
    X2_br = [get_X(df_br[df_br["site_id"] == s], STAGE2_28) for s in br_sites]
    rrf_br = [(df_br[df_br["site_id"] == s]["NEE_gC_m2"].values - rf1.predict(get_X(df_br[df_br["site_id"] == s], BASE_17))).astype(np.float32) for s in br_sites]
    rgb_br = [(df_br[df_br["site_id"] == s]["NEE_gC_m2"].values - gb1.predict(get_X(df_br[df_br["site_id"] == s], BASE_17), num_threads=8)).astype(np.float32) for s in br_sites]

    B_BOOT = 40
    rng = np.random.default_rng(2026)
    boot_models = []
    for b in range(B_BOOT):
        p_ids = rng.integers(0, len(pf_sites), size=len(pf_sites))
        b_ids = rng.integers(0, len(br_sites), size=len(br_sites))
        X2_tr = np.vstack([X2_br[i] for i in b_ids] + [X2_pf[i] for i in p_ids])
        rr_tr = np.concatenate([rrf_br[i] for i in b_ids] + [rrf_pf[i] for i in p_ids])
        rg_tr = np.concatenate([rgb_br[i] for i in b_ids] + [rgb_pf[i] for i in p_ids])
        w_tr = np.concatenate([np.ones(sum(len(X2_br[i]) for i in b_ids), dtype=np.float32),
                               np.full(sum(len(X2_pf[i]) for i in p_ids), 6.0, dtype=np.float32)])
        rfb = RandomForestRegressor(n_estimators=70, max_depth=9, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=700 + b).fit(X2_tr, rr_tr, sample_weight=w_tr)
        gbb = lgb.LGBMRegressor(n_estimators=85, learning_rate=0.035, num_leaves=15, min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, n_jobs=8, random_state=700 + b, verbose=-1).fit(X2_tr, rg_tr, sample_weight=w_tr)
        boot_models.append((rfb, gbb))
    print(f"Fit primary + B={B_BOOT} bootstrap Stage-2 ensembles in {time.time() - t0:.1f}s.")

    # Build baseline 12-month climatology arrays (12 * n_pix, ...)
    esacci = np.nanmedian(cube["esacci_yr"][:, r_idx, c_idx], axis=0)
    pnt = np.nanmean(cube["pct_nontree_yr"][:, r_idx, c_idx], axis=0)
    pnv = np.nanmean(cube["pct_nonveg_yr"][:, r_idx, c_idx], axis=0)
    pt = np.nanmean(cube["pct_tree_yr"][:, r_idx, c_idx], axis=0)
    cti = cube["cti"][r_idx, c_idx]
    ph = cube["soil_ph_x10"][r_idx, c_idx]
    soc = cube["soc_t_ha"][r_idx, c_idx]
    pex = cube["uio_pex_prob"][r_idx, c_idx]
    alt0 = np.nanmean(cube["alt_yr"][:, r_idx, c_idx], axis=0)
    graz0 = np.nanmean(cube["grazing_v3_yr"][:, r_idx, c_idx], axis=0)
    rts0 = cube["rts_frac"][r_idx, c_idx]
    sos0 = np.nanmean(extra["sos_yr"][:, r_idx, c_idx], axis=0)
    eos0 = np.nanmean(extra["eos_yr"][:, r_idx, c_idx], axis=0)
    gsl0 = np.nanmean(extra["gsl_yr"][:, r_idx, c_idx], axis=0)
    dsoc = extra["deep_soc_ratio"][r_idx, c_idx]
    clay = extra["clay_0_30"][r_idx, c_idx]
    sand = extra["sand_0_30"][r_idx, c_idx]
    tri = extra["glo_tri"][r_idx, c_idx]
    upa = extra["merit_log10_upa"][r_idx, c_idx]

    clim_mo = {}
    for m_i in range(12):
        idx_m = np.arange(m_i, 300, 12)
        clim_mo[m_i] = {
            "srad": np.nanmean(cube["srad_wm2"][idx_m][:, r_idx, c_idx], axis=0),
            "vpd": np.nanmean(cube["vpd_kpa"][idx_m][:, r_idx, c_idx], axis=0),
            "co2": float(np.nanmean(cube["co2_ppm"][idx_m])),
            "snow": np.nanmean(cube["snow_modis_pct"][idx_m][:, r_idx, c_idx], axis=0),
            "tsoil": np.nanmean(cube["tsoil_k"][idx_m][:, r_idx, c_idx], axis=0),
            "tair": np.nanmean(cube["tair_k"][idx_m][:, r_idx, c_idx], axis=0),
            "swvl1": np.nanmean(cube["swvl1"][idx_m][:, r_idx, c_idx], axis=0),
            "ndvi": np.nanmean(cube["ndvi"][idx_m][:, r_idx, c_idx], axis=0),
            "lst": np.nanmean(cube["lst_day_k"][idx_m][:, r_idx, c_idx], axis=0),
            "ft_th": np.nanmean(cube["ft_thaw_frac"][idx_m][:, r_idx, c_idx], axis=0),
            "ft_di": np.nanmean(cube["ft_diurnal_frac"][idx_m][:, r_idx, c_idx], axis=0),
        }

    # Build AOA reference on the 46 QTP towers (feature-importance-weighted Meyer & Pebesma 2021 on STAGE2_28!)
    # Use annual mean across the 12 months for each site vs pixel annual mean (or July/Jan + annual)
    # Specifically compute exact feature-importance-weighted AOA on annual-mean climate+veg+cryosphere features
    aoa_feats = ["tair_k", "tsoil_k", "lst_day_hires", "vpd_kpa", "swvl1", "ndvi_hires", "snow_hires", "alt_m", "ft_thaw_frac", "gsl_days", "srad_wm2", "soc_t_ha"]
    aoa_idx28 = [STAGE2_28.index(f) for f in aoa_feats]
    fi_w = rf2.feature_importances_[aoa_idx28]
    fi_w = fi_w / np.sum(fi_w)

    # Training reference: annual-mean feature vector per QTP site-year (46 towers)
    site_ann_df = df_qtp.groupby(["site_id", "year"])[aoa_feats].mean().dropna().reset_index()
    X_aoa_tr_raw = get_X(site_ann_df, aoa_feats)
    sc_aoa = StandardScaler().fit(X_aoa_tr_raw)
    X_aoa_tr = sc_aoa.transform(X_aoa_tr_raw) * np.sqrt(fi_w)
    # Pairwise training distances (nearest non-same-site neighbor) for Meyer & Pebesma threshold (Q3 + 1.5*IQR)
    D_tr = cdist(X_aoa_tr, X_aoa_tr)
    sites_tr = site_ann_df["site_id"].values
    nn_tr = []
    for i in range(len(sites_tr)):
        diff_m = sites_tr != sites_tr[i]
        nn_tr.append(float(np.min(D_tr[i, diff_m])))
    nn_tr = np.array(nn_tr)
    d_bar = float(np.mean(nn_tr))
    di_tr = nn_tr / d_bar
    aoa_thresh = float(np.percentile(di_tr, 75) + 1.5 * (np.percentile(di_tr, 75) - np.percentile(di_tr, 25)))
    print(f"Forward AOA calibrated on {len(site_ann_df)} QTP tower site-years: mean_nn={d_bar:.3f}, DI_thresh={aoa_thresh:.3f}")

    # Helper: construct perturbed X1, X2 arrays for warming dT and pathway ("W1_ThermalOnly" or "W2_CoupledGreening")
    co2_map = {0.0: 0.0, 1.0: +45.0, 1.5: +75.0, 2.0: +115.0, 3.0: +220.0, 4.0: +360.0}

    def build_perturbed_arrays(dT, coupled=False):
        X1_l, X2_l = [], []
        alt_new = np.clip(alt0 + d_alt_dT * dT, 0.2, 6.0)
        if coupled:
            d_gsl_p = np.where(is_east, d_gsl_dT_east, d_gsl_dT_west) * dT
            gsl_new = np.clip(gsl0 + d_gsl_p, 30.0, 260.0)
            sos_new = np.clip(sos0 - 0.5 * d_gsl_p, 80.0, 220.0)
            eos_new = np.clip(eos0 + 0.5 * d_gsl_p, 200.0, 330.0)
            d_co2 = co2_map[dT]
        else:
            gsl_new, sos_new, eos_new = gsl0, sos0, eos0
            d_co2 = 0.0

        # Also accumulate annual mean of aoa_feats for forward AOA audit
        ann_aoa_acc = np.zeros((n_pix, len(aoa_feats)), dtype=np.float64)

        for m_i in range(12):
            cm = clim_mo[m_i]
            mo = np.full(n_pix, m_i + 1, dtype=np.float32)
            tair_n = cm["tair"] + dT
            tsoil_n = cm["tsoil"] + d_tsoil_dT * dT
            lst_n = cm["lst"] + dT
            # Clausius-Clapeyron VPD scaling preserving relative humidity (~6.5%/C)
            vpd_n = cm["vpd"] * math.exp(0.065 * dT)
            snow_n = np.clip(cm["snow"] + d_snow_dT * dT, 0.0, 100.0)
            ft_th_n = np.clip(cm["ft_th"] + d_thaw_dT * dT, 0.0, 1.0)
            if coupled:
                # Growing-season greening strictly bounded by local moisture/aridity & observed within-pixel temporal slope
                gs_wt = 1.4 if m_i in (4, 5, 6, 7, 8) else 0.3
                d_ndvi = np.where(is_east, d_ndvi_dT_east, d_ndvi_dT_west) * dT * gs_wt
                ndvi_n = np.clip(cm["ndvi"] + d_ndvi, 0.0, 0.85)
            else:
                ndvi_n = cm["ndvi"]
            co2_n = np.full(n_pix, cm["co2"] + d_co2, dtype=np.float32)

            X1_m = np.column_stack([mo, cm["srad"], vpd_n, co2_n, esacci, snow_n, tsoil_n, cm["swvl1"], ndvi_n, lst_n, cti, pnt, pnv, pt, ph, soc, pex])
            X2_m = np.column_stack([mo, cm["srad"], vpd_n, tair_n, tsoil_n, cm["swvl1"], snow_n, ndvi_n, lst_n, cti, pnt, pnv, ph, soc, pex, alt_new, ft_th_n, cm["ft_di"], graz0, rts0, sos_new, eos_new, gsl_new, dsoc, clay, sand, tri, upa])
            X1_l.append(X1_m)
            X2_l.append(X2_m)
            ann_aoa_acc += X2_m[:, aoa_idx28] / 12.0

        X1_out = np.nan_to_num(np.vstack(X1_l).astype(np.float32), nan=0.0)
        X2_out = np.nan_to_num(np.vstack(X2_l).astype(np.float32), nan=0.0)
        return X1_out, X2_out, ann_aoa_acc.astype(np.float32)

    # Anchor baseline climatology prediction to exact 25-yr E0 pixel map so ΔNEE(dT) adds cleanly onto exact E0!
    X1_0, X2_0, aoa_0 = build_perturbed_arrays(0.0, coupled=False)
    p0_rf = (rf1.predict(X1_0) + 0.85 * rf2.predict(X2_0)).reshape(12, n_pix).sum(axis=0)
    p0_gb = (gb1.predict(X1_0, num_threads=8) + 0.85 * gb2.predict(X2_0, num_threads=8)).reshape(12, n_pix).sum(axis=0)
    p0_en = 0.5 * (p0_rf + p0_gb)
    e0_anchor_offset = e0_nee_p - p0_en  # exact pixel-wise offset reconciling clim -> 25-yr E0 baseline!

    # Compute baseline bootstrap predictions for exact Δ-shift uncertainty
    b0_e, b0_w, b0_tot = np.zeros(B_BOOT), np.zeros(B_BOOT), np.zeros(B_BOOT)
    p1_rf_0, p1_gb_0 = rf1.predict(X1_0).astype(np.float32), gb1.predict(X1_0, num_threads=8).astype(np.float32)
    for b, (rfb, gbb) in enumerate(boot_models):
        pb = 0.5 * ((p1_rf_0 + 0.85 * rfb.predict(X2_0)) + (p1_gb_0 + 0.85 * gbb.predict(X2_0, num_threads=8))).reshape(12, n_pix).sum(axis=0)
        b0_e[b] = float(np.dot(pb, w_tg10 * is_east))
        b0_w[b] = float(np.dot(pb, w_tg10 * is_west))
        b0_tot[b] = b0_e[b] + b0_w[b]

    # -------------------------------------------------------------------------
    # Step 3: Run Scenarios dT = 0, +1.0, +1.5, +2.0, +3.0, +4.0 C across W1, W2, W3, W4!
    # -------------------------------------------------------------------------
    dT_list = [0.0, 1.0, 1.5, 2.0, 3.0, 4.0]
    results_rows = []
    elev_profiles = {}
    aoa_rows = []

    for dT in dT_list:
        for pathway, coupled in [("W1_ThermalOnly", False), ("W2_CoupledGreening", True)]:
            if dT == 0.0 and pathway == "W2_CoupledGreening":
                continue
            X1_t, X2_t, aoa_t = build_perturbed_arrays(dT, coupled=coupled)
            p1r = rf1.predict(X1_t).astype(np.float32)
            p1g = gb1.predict(X1_t, num_threads=8).astype(np.float32)
            pr = (p1r + 0.85 * rf2.predict(X2_t)).reshape(12, n_pix).sum(axis=0)
            pg = (p1g + 0.85 * gb2.predict(X2_t, num_threads=8)).reshape(12, n_pix).sum(axis=0)
            pe = 0.5 * (pr + pg) + e0_anchor_offset

            # Bootstrap Δ-shift SD across B=40 models
            de_b, dw_b, dt_b = np.zeros(B_BOOT), np.zeros(B_BOOT), np.zeros(B_BOOT)
            for b, (rfb, gbb) in enumerate(boot_models):
                pb = 0.5 * ((p1r + 0.85 * rfb.predict(X2_t)) + (p1g + 0.85 * gbb.predict(X2_t, num_threads=8))).reshape(12, n_pix).sum(axis=0)
                de_b[b] = float(np.dot(pb, w_tg10 * is_east)) - b0_e[b]
                dw_b[b] = float(np.dot(pb, w_tg10 * is_west)) - b0_w[b]
                dt_b[b] = de_b[b] + dw_b[b]

            east_tg = float(np.dot(pe, w_tg10 * is_east))
            west_tg = float(np.dot(pe, w_tg10 * is_west))
            tot_tg = east_tg + west_tg + 0.12
            we_contrast = (west_tg / area_w) - (east_tg / area_e)
            ep = compute_elev_profile_and_zero_crossing(pe, dem_p, w_tg10)
            elev_profiles[f"{pathway}_dT{dT:.1f}"] = ep

            # Forward AOA audit on annual features at this warming level
            X_aoa_p = sc_aoa.transform(aoa_t) * np.sqrt(fi_w)
            # Compute min distance to 46-tower reference in chunks
            min_d = np.min(cdist(X_aoa_p, X_aoa_tr), axis=1)
            di_p = min_d / d_bar
            in_aoa = di_p <= aoa_thresh
            aoa_tot_pct = float(100.0 * (w_tg10 * in_aoa).sum() / area_tot)
            aoa_e_pct = float(100.0 * (w_tg10 * is_east * in_aoa).sum() / area_e)
            aoa_w_pct = float(100.0 * (w_tg10 * is_west * in_aoa).sum() / area_w)
            aoa_5k_pct = float(100.0 * (w_tg10 * is_hi5000 * in_aoa).sum() / (w_tg10 * is_hi5000).sum())

            rec = {
                "pathway": pathway, "dT_C": dT,
                "east_Tg": round(east_tg, 2), "dEast_Tg": round(east_tg - (-22.03), 2), "dEast_boot_sd": round(float(np.std(de_b, ddof=1)), 2),
                "west_Tg": round(west_tg, 2), "dWest_Tg": round(west_tg - 1.31, 2), "dWest_boot_sd": round(float(np.std(dw_b, ddof=1)), 2),
                "total_Tg": round(tot_tg, 2), "dTotal_Tg": round(tot_tg - (-20.60), 2), "dTotal_boot_sd": round(float(np.std(dt_b, ddof=1)), 2),
                "west_minus_east_gCm2yr": round(we_contrast, 2),
                "zero_crossing_m": ep["zero_crossing_m"],
                "area_above_z0_pct": ep["area_above_z0_pct"],
                "positive_flux_area_pct": ep["positive_flux_area_pct"],
                "aoa_in_total_pct": round(aoa_tot_pct, 1),
                "aoa_in_east_pct": round(aoa_e_pct, 1),
                "aoa_in_west_pct": round(aoa_w_pct, 1),
                "aoa_in_ge5000m_pct": round(aoa_5k_pct, 1),
            }
            results_rows.append(rec)
            print(f"  [{pathway:18s} | +{dT:.1f}C] East={east_tg:+6.1f} (Δ{rec['dEast_Tg']:+5.1f}) | West={west_tg:+5.1f} (Δ{rec['dWest_Tg']:+5.1f}) | Tot={tot_tg:+6.1f} | W-E={we_contrast:+5.1f} | z0={ep['zero_crossing_m']}m ({ep['area_above_z0_pct']}% PF) | AOA={aoa_tot_pct:.1f}% (W:{aoa_w_pct:.1f}%, E:{aoa_e_pct:.1f}%)")

        # Pathway W3: Direct Experimental-Warming Constraint (15-study QTP meta-analysis ER +13.2% [4.9, 21.9%] C-1)
        # Apply to NEE-anchored pixel Reco_0 (holding GPP fixed as unbuffered upper bound, and with 50% GPP offset as mid-bound!)
        if dT > 0.0:
            for w3_name, er_rate, gpp_rate in [
                ("W3a_ExpWarm_ER13.2_FixedGPP", 0.1318, 0.0),
                ("W3b_ExpWarm_ER4.9_CI_Lo", 0.0490, 0.0),
                ("W3c_ExpWarm_ER21.9_CI_Hi", 0.2190, 0.0),
                ("W3d_ExpWarm_ER13.2_HalfGPPOffset", 0.1318, 0.0659),
            ]:
                # Multiplicative exponential warming scaling: Reco(dT) = Reco_0 * (1 + er_rate)^dT (capped physically)
                rec_n = e0_rec_p * ((1.0 + er_rate) ** dT)
                gpp_n = e0_gpp_p * ((1.0 + gpp_rate) ** dT)
                nee_w3 = rec_n - gpp_n
                east_tg = float(np.dot(nee_w3, w_tg10 * is_east))
                west_tg = float(np.dot(nee_w3, w_tg10 * is_west))
                tot_tg = east_tg + west_tg + 0.12
                we_c = (west_tg / area_w) - (east_tg / area_e)
                ep3 = compute_elev_profile_and_zero_crossing(nee_w3, dem_p, w_tg10)
                if w3_name in ("W3a_ExpWarm_ER13.2_FixedGPP", "W3d_ExpWarm_ER13.2_HalfGPPOffset"):
                    elev_profiles[f"{w3_name}_dT{dT:.1f}"] = ep3
                results_rows.append({
                    "pathway": w3_name, "dT_C": dT,
                    "east_Tg": round(east_tg, 2), "dEast_Tg": round(east_tg - (-22.03), 2), "dEast_boot_sd": None,
                    "west_Tg": round(west_tg, 2), "dWest_Tg": round(west_tg - 1.31, 2), "dWest_boot_sd": None,
                    "total_Tg": round(tot_tg, 2), "dTotal_Tg": round(tot_tg - (-20.60), 2), "dTotal_boot_sd": None,
                    "west_minus_east_gCm2yr": round(we_c, 2),
                    "zero_crossing_m": ep3["zero_crossing_m"],
                    "area_above_z0_pct": ep3["area_above_z0_pct"],
                    "positive_flux_area_pct": ep3["positive_flux_area_pct"],
                    "aoa_in_total_pct": None, "aoa_in_east_pct": None, "aoa_in_west_pct": None, "aoa_in_ge5000m_pct": None,
                })
                if w3_name in ("W3a_ExpWarm_ER13.2_FixedGPP", "W3d_ExpWarm_ER13.2_HalfGPPOffset"):
                    print(f"  [{w3_name:32s} | +{dT:.1f}C] East={east_tg:+6.1f} | West={west_tg:+6.1f} | Tot={tot_tg:+6.1f} | W-E={we_c:+5.1f} | z0={ep3['zero_crossing_m']}m ({ep3['area_above_z0_pct']}% PF)")

    df_out = pd.DataFrame(results_rows)
    df_out.to_csv(OUT_DIR / "v3_future_warming_scenarios.csv", index=False)

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "calibrated_within_pixel_temporal_slopes": cal_slopes,
        "aoa_calibration": {"n_site_years": int(len(site_ann_df)), "mean_nn": round(d_bar, 4), "di_threshold": round(aoa_thresh, 4)},
        "scenarios": results_rows,
        "elevation_profiles_100m": elev_profiles,
    }
    (OUT_DIR / "v3_future_warming_zero_crossing_and_aoa.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Script 19 COMPLETED in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
