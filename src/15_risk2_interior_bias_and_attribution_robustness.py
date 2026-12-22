#!/usr/bin/env python3
"""
15_risk2_interior_bias_and_attribution_robustness.py
Directly addresses the critical peer-review vulnerability ("Risk #2"):
  Given 0/10 held-out strict 12-month source-year recall (and disputed Wang et al. 2026 units):
    PART 1 — Interior Unmonitored Permafrost Sink-Bias Stress Tests:
      * Quantify empirical held-out LOSO residuals (obs - pred) separately for
        interior continuous permafrost stations (Tanggula, Beiluhe, TGLW, Tuotuohe; excl. Shuanghu)
        vs northeastern/eastern marginal permafrost stations (CN-Dsh, CN-You, CN-Jng, SL, XYH, MD).
      * Quantify exact regional NEE budget shifts under four transparent counterfactuals applied
        to unmonitored western-central interior permafrost:
          - Domain D1: Unmonitored interior (>150 km from existing PF towers & lon < 94E)
          - Domain D2: Full western-central interior permafrost belt (lon < 94E, lat <= 37N)
          - S1: Beiluhe-like carbon-neutral interior (0 g C m-2 yr-1)
          - S2: Beiluhe post-2016 warming/emission regime (+11.74 g C m-2 yr-1)
          - S3: Empirical interior LOSO bias correction (adding mean interior obs-pred residual)
          - S4: Tanggula-like interior net-source extreme (+59.1 g C m-2 yr-1)
      * Check where each counterfactual lands relative to the published 90% LTV interval [-79.29, +38.08].

    PART 2 — Cross-Model & Clean-35 (Excl. Wang2026) Process-Attribution Robustness Matrix:
      * Independently evaluate ALL core process-attribution metrics across 2001-2025 on the exact
        250 m vector permafrost mask for FOUR distinct model/data variants:
          1. Primary_E0_Ensemble (RF+GBDT, all 46 towers)
          2. RF_Only_Family (100% Random Forest, all 46 towers)
          3. GBDT_Only_Family (100% LightGBM GBDT, all 46 towers)
          4. Clean35_Excl_Wang2026 (RF+GBDT, 35 towers excluding all 11 Wang et al. 2026 sites!)
      * Compare identically: 25-yr & sub-period budgets, Oct-Apr release & % offset of summer uptake,
        Oct-Apr trend p-value, seasonal IAV covariance shares (Summer / Shoulders / Oct-Apr -> H2 check!),
        MCD12Q2 phenology correlations (GSL vs Annual, SOS vs May, EOS vs Sep),
        Grazing removal effect (Obs - Zero_Grazing), and 2x2 Grazing x Diurnal Freeze-Thaw shift!
"""
import os
import json
import time
import warnings
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, theilslopes, kendalltau
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"

H, W = 200, 600
YEARS = np.arange(2001, 2026, dtype=np.int32)

BASE_17_V2_HIRES = [
    "month", "srad_wm2", "vpd_kpa", "co2_ppm", "esacci_lc",
    "snow_hires", "tsoil_k", "swvl1", "ndvi_hires", "lst_day_hires",
    "cti", "pct_nontree_hires", "pct_nonveg_hires", "pct_tree_hires",
    "soil_ph_x10", "soc_t_ha", "uio_pex"
]

STAGE2_28_V2 = [
    "month", "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1",
    "snow_hires", "ndvi_hires", "lst_day_hires", "cti", "pct_nontree_hires", "pct_nonveg_hires",
    "soil_ph_x10", "soc_t_ha", "uio_pex",
    "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi", "rts_frac",
    "sos_doy", "eos_doy", "gsl_days",
    "deep_soc_ratio", "clay_0_30", "sand_0_30", "glo90_tri", "merit_log10_upa"
]

GRID_ALIAS_MAP = {
    "snow_hires": "snow_pct",
    "ndvi_hires": "ndvi",
    "lst_day_hires": "lst_day_k",
    "pct_nontree_hires": "pct_nontree",
    "pct_nonveg_hires": "pct_nonveg",
    "pct_tree_hires": "pct_tree",
}


def get_X(df, cols):
    arrs = []
    for c in cols:
        if c in df.columns:
            arrs.append(df[c].values)
        elif c in GRID_ALIAS_MAP and GRID_ALIAS_MAP[c] in df.columns:
            arrs.append(df[GRID_ALIAS_MAP[c]].values)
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


def fit_hier_pair(df_src, df_bridge, df_tgt, random_state=42):
    """Exact hyperparameter match to src/07 & src/13 HierarchicalResidualTransferV2 (n_est=160)."""
    X_s1 = get_X(df_src, BASE_17_V2_HIRES)
    y_s1 = df_src["NEE_gC_m2"].values.astype(np.float32)
    w_s1 = compute_iw(X_s1, get_X(df_tgt, BASE_17_V2_HIRES))

    rf1 = RandomForestRegressor(
        n_estimators=160, max_depth=12, min_samples_leaf=6,
        max_features=0.5, n_jobs=24, random_state=random_state
    ).fit(X_s1, y_s1, sample_weight=w_s1)
    gb1 = lgb.LGBMRegressor(
        n_estimators=160, learning_rate=0.04, num_leaves=24,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
        n_jobs=8, random_state=random_state, verbose=-1
    ).fit(X_s1, y_s1, sample_weight=w_s1)

    df_q = pd.concat([df_bridge, df_tgt], ignore_index=True)
    Xq1 = get_X(df_q, BASE_17_V2_HIRES)
    Xq2 = get_X(df_q, STAGE2_28_V2)
    wq = np.where(df_q["domain"].values == "QTP_Permafrost_Target", 6.0, 1.0).astype(np.float32)
    yq = df_q["NEE_gC_m2"].values.astype(np.float32)

    r_rf = yq - rf1.predict(Xq1).astype(np.float32)
    r_gb = yq - gb1.predict(Xq1, num_threads=8).astype(np.float32)

    rf2 = RandomForestRegressor(
        n_estimators=160, max_depth=9, min_samples_leaf=6,
        max_features=0.5, n_jobs=24, random_state=random_state
    ).fit(Xq2, r_rf, sample_weight=wq)
    gb2 = lgb.LGBMRegressor(
        n_estimators=130, learning_rate=0.03, num_leaves=15,
        min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0,
        subsample=0.8, colsample_bytree=0.7,
        n_jobs=8, random_state=random_state, verbose=-1
    ).fit(Xq2, r_gb, sample_weight=wq)
    return (rf1, rf2), (gb1, gb2)


def prewhitened_mk(y):
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    slope = float(theilslopes(y, x).slope)
    detr = y - slope * x
    r1 = float(np.corrcoef(detr[:-1], detr[1:])[0, 1]) if len(y) > 3 else 0.0
    pw = (detr[1:] - r1 * detr[:-1]) + slope * x[1:]
    tau, p = kendalltau(x[1:], pw)
    return {"slope_per_yr": round(slope, 4), "mk_tau": round(float(tau), 4), "mk_p": round(float(p), 4)}


def build_year_arrays(cube, extra, y_idx, r_idx, c_idx, zero_grazing=False):
    n_pix = len(r_idx)
    t0 = y_idx * 12
    X1_list, X2_list = [], []
    graz_yr = np.zeros(n_pix, dtype=np.float32) if zero_grazing else cube["grazing_v3_yr"][y_idx, r_idx, c_idx]
    esacci = cube["esacci_yr"][y_idx, r_idx, c_idx]
    pnt = cube["pct_nontree_yr"][y_idx, r_idx, c_idx]
    pnv = cube["pct_nonveg_yr"][y_idx, r_idx, c_idx]
    pt = cube["pct_tree_yr"][y_idx, r_idx, c_idx]
    cti = cube["cti"][r_idx, c_idx]
    ph = cube["soil_ph_x10"][r_idx, c_idx]
    soc = cube["soc_t_ha"][r_idx, c_idx]
    pex = cube["uio_pex_prob"][r_idx, c_idx]
    alt = cube["alt_yr"][y_idx, r_idx, c_idx]
    rts = cube["rts_frac"][r_idx, c_idx]
    sos = extra["sos_yr"][y_idx, r_idx, c_idx]
    eos = extra["eos_yr"][y_idx, r_idx, c_idx]
    gsl = extra["gsl_yr"][y_idx, r_idx, c_idx]
    dsoc = extra["deep_soc_ratio"][r_idx, c_idx]
    clay = extra["clay_0_30"][r_idx, c_idx]
    sand = extra["sand_0_30"][r_idx, c_idx]
    tri = extra["glo_tri"][r_idx, c_idx]
    upa = extra["merit_log10_upa"][r_idx, c_idx]

    for m_i in range(12):
        t = t0 + m_i
        mo = np.full(n_pix, m_i + 1, dtype=np.float32)
        srad = cube["srad_wm2"][t, r_idx, c_idx]
        vpd = cube["vpd_kpa"][t, r_idx, c_idx]
        co2 = np.full(n_pix, cube["co2_ppm"][t], dtype=np.float32)
        snow = cube["snow_modis_pct"][t, r_idx, c_idx]
        tsoil = cube["tsoil_k"][t, r_idx, c_idx]
        tair = cube["tair_k"][t, r_idx, c_idx]
        swvl1 = cube["swvl1"][t, r_idx, c_idx]
        ndvi = cube["ndvi"][t, r_idx, c_idx]
        lst = cube["lst_day_k"][t, r_idx, c_idx]
        ft_th = cube["ft_thaw_frac"][t, r_idx, c_idx]
        ft_di = cube["ft_diurnal_frac"][t, r_idx, c_idx]

        X1_list.append(np.column_stack([mo, srad, vpd, co2, esacci, snow, tsoil, swvl1, ndvi, lst, cti, pnt, pnv, pt, ph, soc, pex]))
        X2_list.append(np.column_stack([mo, srad, vpd, tair, tsoil, swvl1, snow, ndvi, lst, cti, pnt, pnv, ph, soc, pex, alt, ft_th, ft_di, graz_yr, rts, sos, eos, gsl, dsoc, clay, sand, tri, upa]))

    X1 = np.nan_to_num(np.vstack(X1_list).astype(np.float32), nan=0.0)
    X2 = np.nan_to_num(np.vstack(X2_list).astype(np.float32), nan=0.0)
    return X1, X2


def evaluate_part1_interior_bias_stress(df_db, df_oof, cube, extra, maps):
    print("[Part 1] Computing Empirical Interior vs Margin LOSO Residuals & Unmonitored Interior Counterfactuals...")
    # Empirical LOSO residual stratification across interior vs marginal permafrost stations (excluding disputed Shuanghu)
    interior_sites = {"QTP_LIU_TGL", "QTP_LIU_TGLW", "QTP_LIU_TTL", "QTP_BLH_Yun"}
    margin_sites = {"QTP_CN-Dsh", "QTP_CN-You", "QTP_CN-Jng", "QTP_LIU_SL", "QTP_LIU_XYH", "QTP_LIU_MD"}

    oof = df_oof[df_oof["subset"] == "extended"].copy()
    oof = oof[oof["site_id"] != "QTP_W15_Shuanghu"].copy()
    oof["resid_obs_minus_pred"] = oof["obs"] - oof["V2_M4_M5_Ensemble"]

    # Monthly residuals
    int_m = oof[oof["site_id"].isin(interior_sites)]
    mar_m = oof[oof["site_id"].isin(margin_sites)]
    int_mo_bias = float(int_m["resid_obs_minus_pred"].mean())  # positive means obs > pred (model under-predicts release / over-predicts sink!)
    mar_mo_bias = float(mar_m["resid_obs_minus_pred"].mean())

    # Strict 12-month annual residuals (zero scaling) directly from synchronized Round-2 E0 annual LOSO table!
    df_ann_loso = pd.read_csv(OUT_DIR / "v2_round2_annual_loso_all_estimators.csv")
    adf = df_ann_loso[(df_ann_loso["n_months"] == 12) & (df_ann_loso["site_id"] != "QTP_W15_Shuanghu")].copy()
    adf["zone"] = np.where(adf["site_id"].isin(interior_sites), "Interior", "Margin")
    adf["obs_ann"] = adf["obs_annual_gCm2yr"]
    adf["pred_ann"] = adf["E0_NEE_raw_anchored"]
    adf["obs_minus_pred"] = adf["obs_ann"] - adf["pred_ann"]
    int_a = adf[adf["zone"] == "Interior"]
    mar_a = adf[adf["zone"] == "Margin"]
    int_ann_bias = float(int_a["obs_minus_pred"].mean())
    int_ann_med_bias = float(int_a["obs_minus_pred"].median())
    mar_ann_bias = float(mar_a["obs_minus_pred"].mean())

    # Site-level mean annual residual for interior sites
    site_means = int_a.groupby("site_id")[["obs_ann", "pred_ann", "obs_minus_pred"]].mean().round(2).to_dict(orient="index")
    print(f"  Empirical Interior LOSO (n={len(int_a)} 12-mo site-yrs across {int_a['site_id'].nunique()} sites): "
          f"mean obs-pred = {int_ann_bias:+.2f} g C m-2 yr-1 (median {int_ann_med_bias:+.2f}); "
          f"Margin (n={len(mar_a)}): {mar_ann_bias:+.2f} g C m-2 yr-1")
    print(f"  Monthly interior obs-pred = {int_mo_bias:+.2f} g C m-2 mo-1 ({int_mo_bias*12:+.1f} annualized); margin = {mar_mo_bias:+.2f}")

    # Build spatial masks for unmonitored / western-central interior permafrost on 250 m vector mask
    ice_free = 1.0 - extra["water_ice_vec_frac"]
    pf_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * ice_free
    pf_mask = pf_wt > 0
    nee_e0 = maps["mean_nee_e0_anchored_gCm2yr"]
    base_nee_tg = float(np.sum(np.where(pf_mask & np.isfinite(nee_e0), nee_e0 * pf_wt, 0.0)) * 1e-12)
    fire_rts_tg = 0.0485 + 0.0683  # +0.1168 Tg C yr-1
    base_tot_tg = base_nee_tg + fire_rts_tg

    lat_g, lon_g = np.meshgrid(cube["lats"], cube["lons"], indexing="ij")
    df_pf_sites = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & (df_db["site_id"] != "QTP_W15_Shuanghu")].groupby("site_id")[["lat", "lon"]].first()
    min_dist_km = np.full((H, W), np.inf, dtype=np.float64)
    for _, sr in df_pf_sites.iterrows():
        dk = np.hypot((lat_g - sr["lat"]) * 111.32, (lon_g - sr["lon"]) * 111.32 * np.cos(np.radians(lat_g)))
        min_dist_km = np.minimum(min_dist_km, dk)

    ndvi_m = cube["ndvi"].mean(axis=0)

    # Three objective interior domains:
    # D1: Unmonitored Western-Central Interior (>150 km from verified PF towers & lon < 94E)
    d1_mask = pf_mask & (min_dist_km >= 150.0) & (lon_g < 94.0)
    # D2: Full Western-Central Continuous Interior Belt (lon < 94E & lat <= 37N)
    d2_mask = pf_mask & (lon_g < 94.0) & (lat_g <= 37.0)
    # D3: Unmonitored Arid Interior Steppe (>150 km from verified PF towers & NDVI < 0.15)
    d3_mask = pf_mask & (min_dist_km >= 150.0) & (ndvi_m < 0.15)

    ui_lo, ui_hi = -79.29, 38.08
    scenarios_out = {}
    for dname, dmask in [
        ("D1_Unmonitored_Interior_gt150km_W94E", d1_mask),
        ("D2_Full_WesternCentral_Interior_W94E", d2_mask),
        ("D3_Unmonitored_Arid_Steppe_gt150km_NDVIlt015", d3_mask),
    ]:
        w_d = pf_wt * dmask
        area_km2 = float(w_d.sum() * 1e-6)
        area_pct = float(w_d.sum() / pf_wt.sum() * 100.0)
        cur_mean = float(np.sum(np.where(dmask & np.isfinite(nee_e0), nee_e0 * pf_wt, 0.0)) / max(w_d.sum(), 1e-12))
        cur_tg = float(np.sum(np.where(dmask & np.isfinite(nee_e0), nee_e0 * pf_wt, 0.0)) * 1e-12)

        def eval_replace(target_flux_gCm2yr):
            new_tg = base_tot_tg - cur_tg + (target_flux_gCm2yr * w_d.sum() * 1e-12)
            return {
                "new_regional_budget_TgC_yr": round(new_tg, 2),
                "delta_vs_primary_TgC_yr": round(new_tg - base_tot_tg, 2),
                "inside_published_90pct_UI": bool(ui_lo <= new_tg <= ui_hi),
            }

        def eval_shift(add_bias_gCm2yr):
            new_tg = base_tot_tg + (add_bias_gCm2yr * w_d.sum() * 1e-12)
            return {
                "new_regional_budget_TgC_yr": round(new_tg, 2),
                "delta_vs_primary_TgC_yr": round(new_tg - base_tot_tg, 2),
                "inside_published_90pct_UI": bool(ui_lo <= new_tg <= ui_hi),
            }

        scenarios_out[dname] = {
            "area_1e3_km2": round(area_km2 * 1e-3, 1),
            "pf_area_share_pct": round(area_pct, 1),
            "current_E0_mean_NEE_gCm2yr": round(cur_mean, 2),
            "current_E0_budget_TgC_yr": round(cur_tg, 2),
            "S1_Beiluhe_Neutral_0": eval_replace(0.0),
            "S2_Beiluhe_Post2016_plus11p74": eval_replace(11.74),
            "S3_Empirical_Interior_MonthlyBias_Shift": eval_shift(int_mo_bias * 12.0),
            "S3b_Empirical_Interior_12moMedianBias_Shift": eval_shift(int_ann_med_bias),
            "S3c_Empirical_Interior_12moMeanBias_Shift": eval_shift(int_ann_bias),
            "S4_Tanggula_Extreme_plus59p1": eval_replace(59.1),
        }
        s = scenarios_out[dname]
        print(f"  [{dname}] area={s['area_1e3_km2']}k km2 ({s['pf_area_share_pct']}% PF), cur E0={s['current_E0_mean_NEE_gCm2yr']} g/m2/yr ({s['current_E0_budget_TgC_yr']} Tg):")
        print(f"    S1 Neutral(0): {s['S1_Beiluhe_Neutral_0']['new_regional_budget_TgC_yr']:+.2f} Tg | "
              f"S2 BLH16-20(+11.7): {s['S2_Beiluhe_Post2016_plus11p74']['new_regional_budget_TgC_yr']:+.2f} Tg | "
              f"S3 MoBias({int_mo_bias*12:+.1f}): {s['S3_Empirical_Interior_MonthlyBias_Shift']['new_regional_budget_TgC_yr']:+.2f} Tg | "
              f"S4 TGL(+59.1): {s['S4_Tanggula_Extreme_plus59p1']['new_regional_budget_TgC_yr']:+.2f} Tg")

    return {
        "primary_E0_total_budget_TgC_yr": round(base_tot_tg, 2),
        "published_90pct_LTV_UI_TgC_yr": [ui_lo, ui_hi],
        "empirical_loso_residuals_excl_shuanghu": {
            "interior_n_months": int(len(int_m)),
            "interior_monthly_obs_minus_pred": round(int_mo_bias, 2),
            "interior_monthly_annualized_obs_minus_pred": round(int_mo_bias * 12.0, 2),
            "margin_n_months": int(len(mar_m)),
            "margin_monthly_obs_minus_pred": round(mar_mo_bias, 2),
            "interior_strict12_n_siteyears": int(len(int_a)),
            "interior_strict12_mean_obs_minus_pred": round(int_ann_bias, 2),
            "interior_strict12_median_obs_minus_pred": round(int_ann_med_bias, 2),
            "margin_strict12_n_siteyears": int(len(mar_a)),
            "margin_strict12_mean_obs_minus_pred": round(mar_ann_bias, 2),
            "interior_site_means_strict12": site_means,
        },
        "counterfactual_stress_tests": scenarios_out,
    }


def evaluate_part2_attribution_robustness(df_db, cube, extra):
    print("\n[Part 2] Running Cross-Model (RF vs GBDT) & Clean-35 (Excl. Wang2026) Process-Attribution Robustness...")
    t0 = time.time()
    ice_free = 1.0 - extra["water_ice_vec_frac"]
    pf_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * ice_free
    r_idx, c_idx = np.where(pf_wt > 0)
    w_pix = pf_wt[r_idx, c_idx]
    w_tg = w_pix * 1e-12
    n_pix = len(r_idx)

    # Fit Full-46 (RF, GBDT) and Clean-35 (Excl. all 11 Wang2026 stations)
    df_src = df_db[(df_db["domain"] == "PanArctic_Source") & df_db["NEE_gC_m2"].notna()].copy()
    df_br_46 = df_db[(df_db["domain"] == "QTP_SFG_Bridge") & df_db["NEE_gC_m2"].notna()].copy()
    df_tg_46 = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & df_db["NEE_gC_m2"].notna()].copy()

    df_br_35 = df_br_46[(df_br_46["source_network"] != "Wang2026_TPOBS15") & (~df_br_46["site_id"].str.startswith("QTP_W15_"))].copy()
    df_tg_35 = df_tg_46[(df_tg_46["source_network"] != "Wang2026_TPOBS15") & (~df_tg_46["site_id"].str.startswith("QTP_W15_"))].copy()
    print(f"  Full-46 QTP: {df_tg_46['site_id'].nunique()} PF + {df_br_46['site_id'].nunique()} SFG | "
          f"Clean-35 (Excl. all 11 Wang2026): {df_tg_35['site_id'].nunique()} PF + {df_br_35['site_id'].nunique()} SFG")

    (rf1_46, rf2_46), (gb1_46, gb2_46) = fit_hier_pair(df_src, df_br_46, df_tg_46, random_state=42)
    (rf1_35, rf2_35), (gb1_35, gb2_35) = fit_hier_pair(df_src, df_br_35, df_tg_35, random_state=42)
    print(f"  Models fitted in {time.time()-t0:.1f}s. Running 25-yr full 0.05-deg inference (Obs & Zero-Grazing)...")

    variants = ["Primary_Ens46", "RF_Only_46", "GBDT_Only_46", "Clean35_ExclWang2026"]
    mon_tg = {v: np.zeros((25, 12), dtype=np.float64) for v in variants}
    zero_graz_ann_tg = {v: np.zeros(25, dtype=np.float64) for v in variants}
    mean_pix_nee = {v: np.zeros(n_pix, dtype=np.float64) for v in variants}

    sos_ts = np.zeros(25, dtype=np.float64)
    eos_ts = np.zeros(25, dtype=np.float64)
    gsl_ts = np.zeros(25, dtype=np.float64)

    for y_idx in range(25):
        for arr_yr, ts_out in [(extra["sos_yr"][y_idx, r_idx, c_idx], sos_ts),
                               (extra["eos_yr"][y_idx, r_idx, c_idx], eos_ts),
                               (extra["gsl_yr"][y_idx, r_idx, c_idx], gsl_ts)]:
            ok = np.isfinite(arr_yr) & (arr_yr > 0)
            ts_out[y_idx] = float(np.sum(arr_yr[ok] * w_pix[ok]) / max(np.sum(w_pix[ok]), 1e-12))

        X1, X2 = build_year_arrays(cube, extra, y_idx, r_idx, c_idx, zero_grazing=False)
        r2_rf46 = rf2_46.predict(X2)
        r2_gb46 = gb2_46.predict(X2, num_threads=8)
        r2_rf35 = rf2_35.predict(X2)
        r2_gb35 = gb2_35.predict(X2, num_threads=8)

        p_rf46 = (rf1_46.predict(X1) + 0.85 * r2_rf46).reshape(12, n_pix)
        p_gb46 = (gb1_46.predict(X1, num_threads=8) + 0.85 * r2_gb46).reshape(12, n_pix)
        p_e46 = 0.5 * (p_rf46 + p_gb46)

        p_rf35 = (rf1_35.predict(X1) + 0.85 * r2_rf35).reshape(12, n_pix)
        p_gb35 = (gb1_35.predict(X1, num_threads=8) + 0.85 * r2_gb35).reshape(12, n_pix)
        p_c35 = 0.5 * (p_rf35 + p_gb35)

        for v, pm in [("Primary_Ens46", p_e46), ("RF_Only_46", p_rf46), ("GBDT_Only_46", p_gb46), ("Clean35_ExclWang2026", p_c35)]:
            mon_tg[v][y_idx] = pm @ w_tg
            mean_pix_nee[v] += pm.sum(axis=0) / 25.0

        # Zero-grazing counterfactual (only grazing_lhgi col idx 18 in X2 set to 0!)
        X2_zg = X2.copy()
        X2_zg[:, 18] = 0.0
        d_rf46 = 0.85 * (rf2_46.predict(X2_zg) - r2_rf46).reshape(12, n_pix)
        d_gb46 = 0.85 * (gb2_46.predict(X2_zg, num_threads=8) - r2_gb46).reshape(12, n_pix)
        d_rf35 = 0.85 * (rf2_35.predict(X2_zg) - r2_rf35).reshape(12, n_pix)
        d_gb35 = 0.85 * (gb2_35.predict(X2_zg, num_threads=8) - r2_gb35).reshape(12, n_pix)

        zero_graz_ann_tg["Primary_Ens46"][y_idx] = float(mon_tg["Primary_Ens46"][y_idx].sum() + 0.5 * ((d_rf46 + d_gb46) @ w_tg).sum())
        zero_graz_ann_tg["RF_Only_46"][y_idx] = float(mon_tg["RF_Only_46"][y_idx].sum() + (d_rf46 @ w_tg).sum())
        zero_graz_ann_tg["GBDT_Only_46"][y_idx] = float(mon_tg["GBDT_Only_46"][y_idx].sum() + (d_gb46 @ w_tg).sum())
        zero_graz_ann_tg["Clean35_ExclWang2026"][y_idx] = float(mon_tg["Clean35_ExclWang2026"][y_idx].sum() + 0.5 * ((d_rf35 + d_gb35) @ w_tg).sum())

    # 2x2 Grazing Residual x Diurnal Freeze-Thaw static strata (exact same definition as src/13)
    graz_res_m = cube["grazing_resid_yr"].mean(axis=0)[r_idx, c_idx]
    ft_di_m = cube["ft_diurnal_frac"].mean(axis=0)[r_idx, c_idx]
    q_gr = float(np.nanmedian(graz_res_m))
    q_ft = float(np.nanmedian(ft_di_m))
    hi_gr_lo_ft = (graz_res_m >= q_gr) & (ft_di_m < q_ft)
    hi_gr_hi_ft = (graz_res_m >= q_gr) & (ft_di_m >= q_ft)
    lo_gr_lo_ft = (graz_res_m < q_gr) & (ft_di_m < q_ft)
    lo_gr_hi_ft = (graz_res_m < q_gr) & (ft_di_m >= q_ft)

    def wmean_p(vals, mask):
        return float(np.sum(vals[mask] * w_pix[mask]) / max(np.sum(w_pix[mask]), 1e-12))

    # Summarize all 4 variants identically
    summary_rows = []
    summary_dict = {}
    fire_rts = 0.0485 + 0.0683
    for v in variants:
        m = mon_tg[v]
        ann = m.sum(axis=1)
        oct_apr = m[:, [0, 1, 2, 3, 9, 10, 11]].sum(axis=1)
        shd = m[:, [4, 8]].sum(axis=1)
        jun_aug = m[:, [5, 6, 7]].sum(axis=1)
        var_ann = float(np.var(ann, ddof=1))
        cov_sum = float(np.cov(jun_aug, ann, ddof=1)[0, 1] / max(var_ann, 1e-12) * 100.0)
        cov_shd = float(np.cov(shd, ann, ddof=1)[0, 1] / max(var_ann, 1e-12) * 100.0)
        cov_ngs = float(np.cov(oct_apr, ann, ddof=1)[0, 1] / max(var_ann, 1e-12) * 100.0)
        oct_apr_tr = prewhitened_mk(oct_apr)
        graz_eff = float(np.mean(ann - zero_graz_ann_tg[v]))

        r_gsl = float(pearsonr(gsl_ts, ann).statistic)
        r_sos_may = float(pearsonr(sos_ts, m[:, 4]).statistic)
        r_eos_sep = float(pearsonr(eos_ts, m[:, 8]).statistic)

        mp = mean_pix_nee[v]
        ft_shift_hi_gr = wmean_p(mp, hi_gr_hi_ft) - wmean_p(mp, hi_gr_lo_ft)
        ft_shift_lo_gr = wmean_p(mp, lo_gr_hi_ft) - wmean_p(mp, lo_gr_lo_ft)

        rec = {
            "variant": v,
            "mean_NEE_2001_2025_TgC_yr": round(float(np.mean(ann)), 2),
            "mean_Total_2001_2025_TgC_yr": round(float(np.mean(ann) + fire_rts), 2),
            "mean_2001_2010_TgC_yr": round(float(np.mean(ann[:10]) + fire_rts), 2),
            "mean_2016_2025_TgC_yr": round(float(np.mean(ann[15:]) + fire_rts), 2),
            "mean_2021_2025_TgC_yr": round(float(np.mean(ann[20:]) + fire_rts), 2),
            "OctApr_mean_TgC_yr": round(float(np.mean(oct_apr)), 2),
            "JunAug_mean_TgC_yr": round(float(np.mean(jun_aug)), 2),
            "OctApr_offset_pct_of_Summer": round(float(np.mean(oct_apr) / max(abs(np.mean(jun_aug)), 1e-6) * 100.0), 1),
            "OctApr_trend_p": oct_apr_tr["mk_p"],
            "IAV_cov_Summer_pct": round(cov_sum, 1),
            "IAV_cov_Shoulder_pct": round(cov_shd, 1),
            "IAV_cov_OctApr_pct": round(cov_ngs, 1),
            "H2_falsified_Summer_gt_2x_OctApr": bool(cov_sum > 2.0 * abs(cov_ngs)),
            "r_GSL_vs_Annual_NEE": round(r_gsl, 3),
            "r_SOS_vs_May_NEE": round(r_sos_may, 3),
            "r_EOS_vs_Sep_NEE": round(r_eos_sep, 3),
            "Grazing_effect_Obs_minus_Zero_TgC_yr": round(graz_eff, 2),
            "FT_shift_under_HighGraz_gCm2yr": round(ft_shift_hi_gr, 2),
            "FT_shift_under_LowGraz_gCm2yr": round(ft_shift_lo_gr, 2),
        }
        summary_rows.append(rec)
        summary_dict[v] = rec
        print(f"  [{v}] Tot={rec['mean_Total_2001_2025_TgC_yr']:+.2f} Tg | OctApr={rec['OctApr_mean_TgC_yr']:+.1f} ({rec['OctApr_offset_pct_of_Summer']}% of sum) | "
              f"IAV Sum/Shd/NGS={rec['IAV_cov_Summer_pct']}/{rec['IAV_cov_Shoulder_pct']}/{rec['IAV_cov_OctApr_pct']}% | "
              f"r(GSL)={rec['r_GSL_vs_Annual_NEE']:+.2f}, r(SOS)={rec['r_SOS_vs_May_NEE']:+.2f}, r(EOS)={rec['r_EOS_vs_Sep_NEE']:+.2f} | "
              f"Graz={rec['Grazing_effect_Obs_minus_Zero_TgC_yr']:+.2f} Tg | FT_hiGraz={rec['FT_shift_under_HighGraz_gCm2yr']:+.1f}")

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "v2_risk2_attribution_robustness.csv", index=False)
    print(f"  [Part 2] Completed in {time.time()-t0:.1f}s.")
    return summary_dict


def main():
    t_s = time.time()
    print("=== Risk #2 Stress Test: Interior Bias Counterfactuals & Process-Attribution Robustness ===")
    df_db = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")
    df_oof = pd.read_csv(OUT_DIR / "v2_wp2_loso_predictions.csv")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    maps = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))

    p1 = evaluate_part1_interior_bias_stress(df_db, df_oof, cube, extra, maps)
    p2 = evaluate_part2_attribution_robustness(df_db, cube, extra)

    out = {
        "runtime_sec": round(time.time() - t_s, 1),
        "part1_interior_sink_bias_stress_tests": p1,
        "part2_cross_model_and_clean35_attribution_robustness": p2,
    }
    out_p = OUT_DIR / "v2_risk2_interior_bias_and_attribution.json"
    out_p.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\n=== ALL RISK #2 ANALYSES COMPLETED in {time.time()-t_s:.1f}s -> {out_p} ===")


if __name__ == "__main__":
    main()
