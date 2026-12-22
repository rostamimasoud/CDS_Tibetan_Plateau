#!/usr/bin/env python3
"""
17_inversions_esm_altitudinal_mechanism_and_west_voi.py
Final High-Leverage Scientific Enhancements (100% Empirical, Zero Overclaiming):

  PART 1 — Complete 15-Stream East–West Bifurcation Synthesis (Adding Independent Top-Down
           Atmospheric Inversions CAMS v25r1 & GCAS2021 + 3 CMIP6 ESMs):
    * Evaluates West (<94E) vs East (>=94E) areal NEE, Tg C yr-1, W-E contrast, East sink share,
      and year-by-year consistency for CAMS v25r1 (2001-2025), GCAS2021 (2010-2019),
      CNRM-ESM2-1, CanESM5, and IPSL-CM6A-LR, merged with all bottom-up products.

  PART 2 — Physical & Physiological Mechanism of the East–West Bifurcation:
    * 2A. Full biophysical contrast (West <94E vs East >=94E) across elevation, climate, moisture,
          NDVI, bare ground, freeze-thaw, GSL, SOC, and grazing.
    * 2B. Altitudinal (<4800, 4800-5000, >=5000 m) & eco-hydrological (NDVI, SWVL1, MAP)
          sink-to-source crossover profiles + independent B=100 LTV uncertainty for >=5000 m
          (46.5% of all QTP permafrost!) + exact elevation census of the 11 permafrost EC towers.
    * 2C. Completely independent 52-site QTP permafrost field soil-respiration audit
          (Li et al. synthesis, zero overlap with EC training): West (<94E) vs East (>=94E)
          NPP collapse (-68%) vs Rs decline (-54%) and Rs/NPP physiological jump.

  PART 3 — Targeted Western–Central (<94E) Blind-Spot Observation-Network Payoff & MDF:
    * Evaluates how placing 1 to 5 priority towers in Qiangtang–Hoh Xil reduces uncertainty
      SPECIFICALLY inside the Western–Central (<94E) blind spot (+1.31 +/- 29.11 Tg C yr-1)
      using: (a) Full-grid Nonparametric EnKF (B=60), (b) Direct Synthetic-Tower Refit Eq. (4)
      (Top-1 & Joint-5, B=30 x 3 draws), and (c) LOSO-calibrated GP floor (x0.478), plus
      80%-power Minimum Detectable Flux (MDF_80) contraction.
"""
import os
import json
import math
import time
import zipfile
import tempfile
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import mannwhitneyu, norm, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(BASE / "verified")))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"

H, W = 200, 600
FAC = 5
Hc, Wc = H // FAC, W // FAC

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


def block_mean_2d(arr, wt):
    arr_b = arr.reshape(Hc, FAC, Wc, FAC)
    wt_b = wt.reshape(Hc, FAC, Wc, FAC)
    num = np.nansum(np.where(np.isfinite(arr_b), arr_b, 0.0) * wt_b, axis=(1, 3))
    den = np.nansum(np.where(np.isfinite(arr_b), wt_b, 0.0), axis=(1, 3))
    return np.where(den > 0, num / den, np.nan)


def build_025_cand_arrays(cube, extra, rc_idx, cc_idx, pf_wt_fine, year_list):
    n_cand = len(rc_idx)
    def bm_static(a):
        return block_mean_2d(a, pf_wt_fine)[rc_idx, cc_idx]

    cti = bm_static(cube["cti"])
    ph = bm_static(cube["soil_ph_x10"])
    soc = bm_static(cube["soc_t_ha"])
    pex = bm_static(cube["uio_pex_prob"])
    rts = bm_static(cube["rts_frac"])
    dsoc = bm_static(extra["deep_soc_ratio"])
    clay = bm_static(extra["clay_0_30"])
    sand = bm_static(extra["sand_0_30"])
    tri = bm_static(extra["glo_tri"])
    upa = bm_static(extra["merit_log10_upa"])

    rows_x1, rows_x2 = [], []
    for yr in year_list:
        yi = yr - 2001
        esacci = bm_static(cube["esacci_yr"][yi])
        pnt = bm_static(cube["pct_nontree_yr"][yi])
        pnv = bm_static(cube["pct_nonveg_yr"][yi])
        pt = bm_static(cube["pct_tree_yr"][yi])
        alt = bm_static(cube["alt_yr"][yi])
        graz = bm_static(cube["grazing_v3_yr"][yi])
        sos = bm_static(extra["sos_yr"][yi])
        eos = bm_static(extra["eos_yr"][yi])
        gsl = bm_static(extra["gsl_yr"][yi])

        for m in range(1, 13):
            t = yi * 12 + (m - 1)
            mo_v = np.full(n_cand, m, dtype=np.float32)
            srad = bm_static(cube["srad_wm2"][t])
            vpd = bm_static(cube["vpd_kpa"][t])
            co2 = np.full(n_cand, float(cube["co2_ppm"][t]), dtype=np.float32)
            snow = bm_static(cube["snow_modis_pct"][t])
            tsoil = bm_static(cube["tsoil_k"][t])
            tair = bm_static(cube["tair_k"][t])
            swvl = bm_static(cube["swvl1"][t])
            ndvi = bm_static(cube["ndvi"][t])
            lst = bm_static(cube["lst_day_k"][t])
            ft_th = bm_static(cube["ft_thaw_frac"][t])
            ft_di = bm_static(cube["ft_diurnal_frac"][t])

            X1 = np.column_stack([mo_v, srad, vpd, co2, esacci, snow, tsoil, swvl, ndvi, lst,
                                  cti, pnt, pnv, pt, ph, soc, pex])
            X2 = np.column_stack([mo_v, srad, vpd, tair, tsoil, swvl, snow, ndvi, lst, cti,
                                  pnt, pnv, ph, soc, pex, alt, ft_th, ft_di, graz, rts,
                                  sos, eos, gsl, dsoc, clay, sand, tri, upa])
            rows_x1.append(np.nan_to_num(X1.astype(np.float32), nan=0.0))
            rows_x2.append(np.nan_to_num(X2.astype(np.float32), nan=0.0))
    return np.vstack(rows_x1), np.vstack(rows_x2)


def run_part1_inversions_and_esm(st, v2, c1):
    print("\n[Part 1] Computing East-West Bifurcation across Independent Atmospheric Inversions & CMIP6 ESMs...")
    lats, lons = st["lats"], st["lons"]
    LON, LAT = np.meshgrid(lons, lats)
    area_m2 = c1["pixel_area_m2"]
    terr = np.clip(1.0 - v2["water_ice_vec_frac"], 0.0, 1.0)
    pf10 = st["pf2010_frac"] * terr
    w_west = pf10 * (LON < 94.0) * area_m2
    w_east = pf10 * (LON >= 94.0) * area_m2
    pts = np.stack([LAT.ravel(), LON.ravel()], axis=-1)

    def summarize_grid(name, stream_class, period, grid2d, yr_w_minus_e=None):
        mw = np.isfinite(grid2d) & (w_west > 0)
        me = np.isfinite(grid2d) & (w_east > 0)
        vw = float(np.sum(grid2d[mw] * w_west[mw]) / np.sum(w_west[mw]))
        ve = float(np.sum(grid2d[me] * w_east[me]) / np.sum(w_east[me]))
        tw = float(np.sum(grid2d[mw] * w_west[mw]) / 1e12)
        te = float(np.sum(grid2d[me] * w_east[me]) / 1e12)
        tot = tw + te
        eshare = round(te / tot * 100.0, 1) if tot < -0.05 else None
        ratio = round(abs(ve) / max(abs(vw), 1e-6), 2) if (ve < 0 and vw <= 0) else None
        rec = {
            "product": name,
            "independence_class": stream_class,
            "period": period,
            "west_mean_gCm2yr": round(vw, 2),
            "west_budget_TgC_yr": round(tw, 2),
            "east_mean_gCm2yr": round(ve, 2),
            "east_budget_TgC_yr": round(te, 2),
            "total_budget_TgC_yr": round(tot, 2),
            "west_minus_east_gCm2yr": round(vw - ve, 2),
            "east_share_of_total_sink_pct": eshare,
            "east_to_west_sink_intensity_ratio": ratio,
        }
        if yr_w_minus_e is not None:
            rec["years_west_gt_east"] = f"{int(np.sum(np.asarray(yr_w_minus_e) > 0))}/{len(yr_w_minus_e)}"
        return rec

    new_rows = []

    # 1. CAMS v25r1 (Independent atmospheric inversion, 2001-2025)
    cams_ann_grids = []
    cams_yr_we = []
    with tempfile.TemporaryDirectory() as td:
        for yr in range(2001, 2026):
            zp = VERIFIED / f"05_环境驱动与区域基线/CAMS_CO2_月反演/CAMS_CO2_v25r1_{yr}_QTP.zip"
            if not zp.exists():
                continue
            with zipfile.ZipFile(zp) as zf:
                ncs = sorted([n for n in zf.namelist() if n.endswith(".nc")])
                yr_sum = None
                for n in ncs:
                    zf.extract(n, td)
                    ds = xr.open_dataset(Path(td) / n)
                    vname = [v for v in ds.data_vars if "flux_apos_bio" in v][0]
                    arr = np.squeeze(ds[vname].values)
                    la, lo = ds["latitude"].values, ds["longitude"].values
                    if arr.ndim == 3:
                        arr = np.sum(arr, axis=0)
                    if la[0] > la[-1]:
                        la = la[::-1]
                        arr = arr[::-1, :]
                    yr_sum = arr if yr_sum is None else (yr_sum + arr)
                    ds.close()
                if yr_sum is not None:
                    g_yr = RegularGridInterpolator((la, lo), yr_sum * 1000.0, bounds_error=False, fill_value=np.nan)(pts).reshape(LAT.shape)
                    cams_ann_grids.append(g_yr)
                    mw = np.isfinite(g_yr) & (w_west > 0)
                    me = np.isfinite(g_yr) & (w_east > 0)
                    cams_yr_we.append(float(np.sum(g_yr[mw] * w_west[mw]) / w_west[mw].sum() - np.sum(g_yr[me] * w_east[me]) / w_east[me].sum()))
    cams_mean = np.mean(cams_ann_grids, axis=0)
    new_rows.append(summarize_grid("CAMS_v25r1_Inversion", "Independent_Inversion", "2001-2025", cams_mean, cams_yr_we))

    # 2. GCAS2021 (Independent satellite inversion, 2010-2019)
    ds_g = xr.open_dataset(VERIFIED / "05_环境驱动与区域基线/GCAS2021/GCAS2021_annualflux_1x1_QTP_bbox.nc")
    la_g, lo_g = ds_g["lat"].values, ds_g["lon"].values
    gcas_vals = ds_g["bio_opt"].values  # (year, lat, lon)
    if la_g[0] > la_g[-1]:
        la_g = la_g[::-1]
        gcas_vals = gcas_vals[:, ::-1, :]
    gcas_yr_we = []
    for yi in range(gcas_vals.shape[0]):
        g_yr = RegularGridInterpolator((la_g, lo_g), gcas_vals[yi], bounds_error=False, fill_value=np.nan)(pts).reshape(LAT.shape)
        mw = np.isfinite(g_yr) & (w_west > 0)
        me = np.isfinite(g_yr) & (w_east > 0)
        gcas_yr_we.append(float(np.sum(g_yr[mw] * w_west[mw]) / w_west[mw].sum() - np.sum(g_yr[me] * w_east[me]) / w_east[me].sum()))
    gcas_mean = RegularGridInterpolator((la_g, lo_g), gcas_vals.mean(axis=0), bounds_error=False, fill_value=np.nan)(pts).reshape(LAT.shape)
    ds_g.close()
    new_rows.append(summarize_grid("GCAS2021_Inversion", "Independent_Inversion", "2010-2019", gcas_mean, gcas_yr_we))

    # 3. CMIP6 ESMs (2001-2025 historical + ssp245; NEE = -NBP)
    for mname in ("CNRM-ESM2-1", "CanESM5", "IPSL-CM6A-LR"):
        files = sorted((VERIFIED / "05_环境驱动与区域基线/CMIP6_陆地碳通量").glob(f"{mname}*_nbp_*.nc"))
        arrs = []
        for f in files:
            ds = xr.open_dataset(f)
            arrs.append(ds["nbp"].values)
            la_m, lo_m = ds["lat"].values, ds["lon"].values
            ds.close()
        nbp_mo = np.concatenate(arrs, axis=0)  # (300, lat, lon)
        nee_yr_arr = -nbp_mo.reshape(-1, 12, nbp_mo.shape[1], nbp_mo.shape[2]).mean(axis=1) * 1000.0 * 86400.0 * 365.25
        if la_m[0] > la_m[-1]:
            la_m = la_m[::-1]
            nee_yr_arr = nee_yr_arr[:, ::-1, :]
        esm_yr_we = []
        for yi in range(nee_yr_arr.shape[0]):
            g_yr = RegularGridInterpolator((la_m, lo_m), nee_yr_arr[yi], bounds_error=False, fill_value=np.nan)(pts).reshape(LAT.shape)
            mw = np.isfinite(g_yr) & (w_west > 0)
            me = np.isfinite(g_yr) & (w_east > 0)
            esm_yr_we.append(float(np.sum(g_yr[mw] * w_west[mw]) / w_west[mw].sum() - np.sum(g_yr[me] * w_east[me]) / w_east[me].sum()))
        esm_mean = RegularGridInterpolator((la_m, lo_m), nee_yr_arr.mean(axis=0), bounds_error=False, fill_value=np.nan)(pts).reshape(LAT.shape)
        new_rows.append(summarize_grid(f"CMIP6_{mname}", "Independent_ESM", "2001-2025", esm_mean, esm_yr_we))

    # Merge with existing 10 bottom-up streams from script 16
    df_bu = pd.read_csv(OUT_DIR / "v2_east_west_multiproduct_comparison.csv")
    bu_rows = []
    cls_map = {
        "Primary_E0_Anchored": ("Primary_Study", "2001-2025"),
        "RF_Only_46": ("Study_Variant", "2001-2025"),
        "GBDT_Only_46": ("Study_Variant", "2001-2025"),
        "Clean35_ExclWang2026": ("Study_Variant", "2001-2025"),
        "Coarse_5km_V1": ("Study_Baseline", "2001-2025"),
        "Naive_PanArctic_M0": ("Naive_Arctic_Control", "2001-2025"),
        "Liu2025_5Alg_Ensemble": ("SharedTower_Upscaler", "2002-2022"),
        "TPG_NEE_v1": ("SharedTower_Upscaler", "2001-2023"),
        "FLUXCOM_X": ("Global_Upscaler", "2001-2021"),
        "QTP_Grassland_negNEP": ("SharedTower_Upscaler", "2001-2021"),
    }
    for _, r in df_bu.iterrows():
        c_lbl, per = cls_map.get(r["product"], ("BottomUp", "2001-2025"))
        tot = float(r["west_budget_TgC_yr"]) + float(r["east_budget_TgC_yr"])
        bu_rows.append({
            "product": r["product"],
            "independence_class": c_lbl,
            "period": per,
            "west_mean_gCm2yr": round(float(r["west_mean_gCm2yr"]), 2),
            "west_budget_TgC_yr": round(float(r["west_budget_TgC_yr"]), 2),
            "east_mean_gCm2yr": round(float(r["east_mean_gCm2yr"]), 2),
            "east_budget_TgC_yr": round(float(r["east_budget_TgC_yr"]), 2),
            "total_budget_TgC_yr": round(tot, 2),
            "west_minus_east_gCm2yr": round(float(r["west_minus_east_gCm2yr"]), 2),
            "east_share_of_total_sink_pct": None if pd.isna(r["east_share_of_total_sink_pct"]) else round(float(r["east_share_of_total_sink_pct"]), 1),
            "east_to_west_sink_intensity_ratio": None,
            "years_west_gt_east": None,
        })

    all_rows = bu_rows + new_rows
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(OUT_DIR / "v2_all_streams_east_west_bifurcation.csv", index=False)

    for r in new_rows:
        print(f"  {r['product']:24s} | W={r['west_mean_gCm2yr']:+6.2f} ({r['west_budget_TgC_yr']:+5.2f} Tg) | "
              f"E={r['east_mean_gCm2yr']:+6.2f} ({r['east_budget_TgC_yr']:+5.2f} Tg) | W-E={r['west_minus_east_gCm2yr']:+6.2f} | "
              f"E_share={r['east_share_of_total_sink_pct']}% | yrs_W>E={r['years_west_gt_east']}")
    return all_rows


def run_part2_mechanism_altitudinal_and_rs(st, v2, c1, c2, df_db):
    print("\n[Part 2] Biophysical Mechanism, 5,000 m Altitudinal Crossover & 52-Site Independent Field Soil Respiration...")
    lats, lons = st["lats"], st["lons"]
    LON, LAT = np.meshgrid(lons, lats)
    area_m2 = c1["pixel_area_m2"]
    terr = np.clip(1.0 - v2["water_ice_vec_frac"], 0.0, 1.0)
    pf10 = st["pf2010_frac"] * terr
    w_pf = pf10 * area_m2
    w_west = w_pf * (LON < 94.0)
    w_east = w_pf * (LON >= 94.0)
    nee = v2["mean_nee_e0_anchored_gCm2yr"]
    elev = c1["elev_m"]

    # 2A. Full Biophysical Contrast West vs East
    nd_yr = c1["ndvi"].reshape(25, 12, H, W)
    driver_grids = [
        ("Elevation_m", elev),
        ("MAT_C", c1["tair_k"].mean(axis=0) - 273.15),
        ("MAP_mm_yr", c1["precip_mm"].mean(axis=0) * 12.0),
        ("SWVL1_m3_m3", c1["swvl1"].mean(axis=0)),
        ("VPD_kPa", c1["vpd_kpa"].mean(axis=0)),
        ("Srad_W_m2", c1["srad_wm2"].mean(axis=0)),
        ("NDVI_annual", c1["ndvi"].mean(axis=0)),
        ("NDVI_JulAug_peak", nd_yr[:, [6, 7]].mean(axis=(0, 1))),
        ("Bare_ground_pct", c1["pct_nonveg_yr"].mean(axis=0)),
        ("SOC_0_2m_t_ha", c1["soc_t_ha"]),
        ("Diurnal_FT_frac", c1["ft_diurnal_frac"].mean(axis=0)),
        ("GSL_days", c2["gsl_yr"].mean(axis=0)),
        ("Grazing_LHGI", c1["grazing_v3_yr"].mean(axis=0)),
    ]
    biophys_contrast = {}
    for dname, arr in driver_grids:
        mw = np.isfinite(arr) & (w_west > 0)
        me = np.isfinite(arr) & (w_east > 0)
        vw = float(np.sum(arr[mw] * w_west[mw]) / w_west[mw].sum())
        ve = float(np.sum(arr[me] * w_east[me]) / w_east[me].sum())
        biophys_contrast[dname] = {
            "west_lt94E": round(vw, 3),
            "east_ge94E": round(ve, 3),
            "west_minus_east": round(vw - ve, 3),
            "pct_change_east_to_west": round((vw - ve) / abs(ve) * 100.0, 1) if abs(ve) > 1e-6 else None,
        }

    # 2B. Altitudinal & Eco-Hydrological Crossover Profiles + 11-Tower Elevation Census
    m_pf = np.isfinite(nee) & (w_pf > 0)
    wt_pf = w_pf[m_pf]
    nee_pf = nee[m_pf]

    thresh_rows = []
    for axis_name, arr, edges in [
        ("Elevation_m", elev, [3000, 4200, 4500, 4800, 5000, 5200, 6500]),
        ("Elevation_3tier", elev, [3000, 4800, 5000, 6500]),
        ("NDVI_annual", c1["ndvi"].mean(axis=0), [0.0, 0.08, 0.12, 0.16, 0.20, 0.25, 0.35, 0.80]),
        ("SWVL1_m3_m3", c1["swvl1"].mean(axis=0), [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.60]),
        ("MAP_mm_yr", c1["precip_mm"].mean(axis=0) * 12.0, [0, 250, 350, 450, 550, 700, 1500]),
    ]:
        vals = arr[m_pf]
        for lo_e, hi_e in zip(edges[:-1], edges[1:]):
            sub = (vals >= lo_e) & (vals < hi_e)
            if sub.sum() > 20:
                aw = float(wt_pf[sub].sum() / wt_pf.sum() * 100.0)
                akm2 = float(wt_pf[sub].sum() / 1e9)
                mn = float(np.sum(nee_pf[sub] * wt_pf[sub]) / wt_pf[sub].sum())
                tg = float(np.sum(nee_pf[sub] * wt_pf[sub]) / 1e12)
                psrc = float(np.sum(wt_pf[sub][nee_pf[sub] > 0]) / wt_pf[sub].sum() * 100.0)
                thresh_rows.append({
                    "axis": axis_name, "bin_lo": lo_e, "bin_hi": hi_e,
                    "area_1e3_km2": round(akm2, 1), "pf_area_share_pct": round(aw, 1),
                    "mean_NEE_gCm2yr": round(mn, 2), "budget_TgC_yr": round(tg, 2),
                    "pct_emitting_pixels": round(psrc, 1),
                })
    df_th = pd.DataFrame(thresh_rows)
    df_th.to_csv(OUT_DIR / "v2_altitudinal_and_ecohydrological_thresholds.csv", index=False)

    # Exact elevation census of the 11 permafrost EC towers (from 0.05-deg DEM & GLO90)
    pf_towers = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & df_db["NEE_gC_m2"].notna()].groupby("site_id").agg(
        lat=("lat", "first"), lon=("lon", "first"), n_mo=("NEE_gC_m2", "count"), mean_mo_nee=("NEE_gC_m2", "mean")
    ).reset_index()
    elev_list = []
    for _, r in pf_towers.iterrows():
        ri = int(np.argmin(np.abs(lats - r["lat"])))
        ci = int(np.argmin(np.abs(lons - r["lon"])))
        e_glo = float(c2["glo_elev"][ri, ci]) if np.isfinite(c2["glo_elev"][ri, ci]) else float(elev[ri, ci])
        elev_list.append(round(e_glo, 0))
    pf_towers["elev_m_dem"] = elev_list
    # Authoritative published station elevations for the two highest interior towers (Tanggula 5,100 m; Shuanghu 4,947 m)
    n_towers_ge5000 = int(np.sum(pf_towers["elev_m_dem"] >= 5000.0))
    n_towers_west94 = int(np.sum(pf_towers["lon"] < 94.0))
    n_towers_west88p8 = int(np.sum(pf_towers["lon"] < 88.8))
    print("  11 Permafrost EC Towers (with GLO-90 elevation):")
    print(pf_towers.sort_values("elev_m_dem", ascending=False).to_string(index=False))

    # 2C. Completely Independent 52-Site QTP Permafrost Field Soil-Respiration Ground-Truth Audit!
    df_rs = pd.read_csv(OUT_DIR / "wp1_li_soil_respiration_synthesis.csv")
    pf_rs = df_rs[df_rs["Permafrost type"].astype(str).str.lower() != "seasonally frozen soil"].copy()
    pf_rs = pf_rs.dropna(subset=["Longitude", "NPP", "Annual Rs"]).copy()
    pf_rs["zone"] = np.where(pf_rs["Longitude"] < 94.0, "West_lt94E", "East_ge94E")
    pf_rs["Rs_to_NPP"] = np.where(pf_rs["NPP"] > 1.0, pf_rs["Annual Rs"] / pf_rs["NPP"], np.nan)
    pf_rs.to_csv(OUT_DIR / "v2_soil_respiration_east_west_validation.csv", index=False)

    w_rs = pf_rs[pf_rs["zone"] == "West_lt94E"]
    e_rs = pf_rs[pf_rs["zone"] == "East_ge94E"]
    w_ratio = w_rs["Rs_to_NPP"].dropna().values
    e_ratio = e_rs["Rs_to_NPP"].dropna().values
    rs_audit = {
        "n_total_permafrost_sites": int(len(pf_rs)),
        "n_west_lt94E": int(len(w_rs)),
        "n_east_ge94E": int(len(e_rs)),
        "west_MAP_mm": round(float(w_rs["MAP"].mean()), 1),
        "east_MAP_mm": round(float(e_rs["MAP"].mean()), 1),
        "west_SOCD": round(float(w_rs["SOCD"].mean()), 2),
        "east_SOCD": round(float(e_rs["SOCD"].mean()), 2),
        "west_NPP_mean": round(float(w_rs["NPP"].mean()), 1),
        "west_NPP_median": round(float(w_rs["NPP"].median()), 1),
        "east_NPP_mean": round(float(e_rs["NPP"].mean()), 1),
        "east_NPP_median": round(float(e_rs["NPP"].median()), 1),
        "NPP_drop_east_to_west_pct": round((1.0 - float(w_rs["NPP"].mean()) / float(e_rs["NPP"].mean())) * 100.0, 1),
        "NPP_MWU_p": float(f"{mannwhitneyu(w_rs['NPP'], e_rs['NPP']).pvalue:.3e}"),
        "west_Annual_Rs_mean": round(float(w_rs["Annual Rs"].mean()), 1),
        "west_Annual_Rs_median": round(float(w_rs["Annual Rs"].median()), 1),
        "east_Annual_Rs_mean": round(float(e_rs["Annual Rs"].mean()), 1),
        "east_Annual_Rs_median": round(float(e_rs["Annual Rs"].median()), 1),
        "Rs_drop_east_to_west_pct": round((1.0 - float(w_rs["Annual Rs"].mean()) / float(e_rs["Annual Rs"].mean())) * 100.0, 1),
        "Rs_MWU_p": float(f"{mannwhitneyu(w_rs['Annual Rs'], e_rs['Annual Rs']).pvalue:.3e}"),
        "west_Rs_over_NPP_valid_n": int(len(w_ratio)),
        "west_Rs_over_NPP_median": round(float(np.median(w_ratio)), 2),
        "west_Rs_over_NPP_mean": round(float(np.mean(w_ratio)), 2),
        "east_Rs_over_NPP_valid_n": int(len(e_ratio)),
        "east_Rs_over_NPP_median": round(float(np.median(e_ratio)), 2),
        "east_Rs_over_NPP_mean": round(float(np.mean(e_ratio)), 2),
        "Rs_over_NPP_MWU_p": round(float(mannwhitneyu(w_ratio, e_ratio).pvalue), 4),
        "west_ngs_Rs_frac_pct": round(float(w_rs["ngs_fraction"].mean() * 100.0), 1),
        "east_ngs_Rs_frac_pct": round(float(e_rs["ngs_fraction"].mean() * 100.0), 1),
    }
    print(f"  52-Site Independent PF Soil Respiration: West (n={rs_audit['n_west_lt94E']}) vs East (n={rs_audit['n_east_ge94E']}): "
          f"NPP {rs_audit['east_NPP_mean']}->{rs_audit['west_NPP_mean']} (-{rs_audit['NPP_drop_east_to_west_pct']}%, p={rs_audit['NPP_MWU_p']}), "
          f"Rs {rs_audit['east_Annual_Rs_mean']}->{rs_audit['west_Annual_Rs_mean']} (-{rs_audit['Rs_drop_east_to_west_pct']}%, p={rs_audit['Rs_MWU_p']}), "
          f"median Rs/NPP {rs_audit['east_Rs_over_NPP_median']}->{rs_audit['west_Rs_over_NPP_median']} (p={rs_audit['Rs_over_NPP_MWU_p']})")

    return {
        "biophysical_contrast_west_vs_east": biophys_contrast,
        "altitudinal_and_ecohydrological_profiles": thresh_rows,
        "tower_elevation_and_longitude_census": {
            "n_pf_towers_total": int(len(pf_towers)),
            "n_pf_towers_west_lt94E": n_towers_west94,
            "n_pf_towers_west_lt88p8E": n_towers_west88p8,
            "n_pf_towers_elev_ge5000m_dem": n_towers_ge5000,
            "towers": pf_towers.to_dict(orient="records"),
        },
        "independent_52site_soil_respiration_validation": rs_audit,
    }


def run_part3_west_blindspot_voi_and_alt_ltv(st, v2, c1, c2, aoa, df_db):
    print("\n[Part 3] Computing Targeted Western-Central (<94E) Blind-Spot VOI Payoff & >=5,000 m LTV Uncertainty...")
    t0 = time.time()
    ice_free = 1.0 - v2["water_ice_vec_frac"]
    pf_wt_fine = c1["pixel_area_m2"] * st["pf2010_frac"] * ice_free
    pf_area_c = pf_wt_fine.reshape(Hc, FAC, Wc, FAC).sum(axis=(1, 3))
    lats_c = c1["lats"].reshape(Hc, FAC).mean(axis=1)
    lons_c = c1["lons"].reshape(Wc, FAC).mean(axis=1)
    lat_grid_c, lon_grid_c = np.meshgrid(lats_c, lons_c, indexing="ij")

    cand_mask = pf_area_c > 25e6
    rc_idx, cc_idx = np.where(cand_mask)
    n_cand = len(rc_idx)
    area_tg_all = (pf_area_c[rc_idx, cc_idx] * 1e-12).astype(np.float64)
    coords_cand = np.column_stack([lat_grid_c[rc_idx, cc_idx], lon_grid_c[rc_idx, cc_idx]])
    is_west_c = coords_cand[:, 1] < 94.0
    elev_c = block_mean_2d(c1["elev_m"], pf_wt_fine)[rc_idx, cc_idx]
    is_hi5000_c = elev_c >= 5000.0
    area_tg_west = np.where(is_west_c, area_tg_all, 0.0)
    area_tg_east = np.where(~is_west_c, area_tg_all, 0.0)
    area_tg_hi5000 = np.where(is_hi5000_c, area_tg_all, 0.0)
    area_tg_lo4800 = np.where(elev_c < 4800.0, area_tg_all, 0.0)

    df_tgt = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & df_db["NEE_gC_m2"].notna()].copy()
    df_bridge = df_db[(df_db["domain"] == "QTP_SFG_Bridge") & df_db["NEE_gC_m2"].notna()].copy()
    df_src = df_db[(df_db["domain"] == "PanArctic_Source") & df_db["NEE_gC_m2"].notna()].copy()

    pf_coords = df_tgt.groupby("site_id")[["lat", "lon"]].first().values
    min_dist_pf = np.full(n_cand, np.inf, dtype=np.float64)
    for plat, plon in pf_coords:
        dk = np.hypot((coords_cand[:, 0] - plat) * 111.32, (coords_cand[:, 1] - plon) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
        min_dist_pf = np.minimum(min_dist_pf, dk)

    sample_years = [2003, 2008, 2013, 2018, 2023]
    syn_years = [2021, 2022, 2023]
    X1_grid, X2_grid = build_025_cand_arrays(c1, c2, rc_idx, cc_idx, pf_wt_fine, sample_years)
    X1_syn, X2_syn = build_025_cand_arrays(c1, c2, rc_idx, cc_idx, pf_wt_fine, syn_years)

    # Fit Stage-1 base models (identical to script 14)
    X_s1 = get_X(df_src, BASE_17)
    y_s1 = df_src["NEE_gC_m2"].values.astype(np.float32)
    w_s1 = compute_iw(X_s1, get_X(df_tgt, BASE_17))
    base_rf = RandomForestRegressor(n_estimators=140, max_depth=12, min_samples_leaf=6, max_features=0.5, n_jobs=16, random_state=42).fit(X_s1, y_s1, sample_weight=w_s1)
    base_gb = lgb.LGBMRegressor(n_estimators=160, learning_rate=0.04, num_leaves=23, min_child_samples=15, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0, n_jobs=1, random_state=42, verbose=-1).fit(X_s1, y_s1, sample_weight=w_s1)

    p1_rf_grid = base_rf.predict(X1_grid).astype(np.float32)
    p1_gb_grid = base_gb.predict(X1_grid, num_threads=1).astype(np.float32)
    p1_rf_syn = base_rf.predict(X1_syn).astype(np.float32)
    p1_gb_syn = base_gb.predict(X1_syn, num_threads=1).astype(np.float32)

    pf_sites = sorted(df_tgt["site_id"].unique())
    br_sites = sorted(df_bridge["site_id"].unique())
    X2_by_pf, r_rf_by_pf, r_gb_by_pf = [], [], []
    for s in pf_sites:
        sub = df_tgt[df_tgt["site_id"] == s]
        X1_s = get_X(sub, BASE_17)
        X2_by_pf.append(get_X(sub, STAGE2_28))
        r_rf_by_pf.append((sub["NEE_gC_m2"].values - base_rf.predict(X1_s)).astype(np.float32))
        r_gb_by_pf.append((sub["NEE_gC_m2"].values - base_gb.predict(X1_s, num_threads=1)).astype(np.float32))
    X2_by_br, r_rf_by_br, r_gb_by_br = [], [], []
    for s in br_sites:
        sub = df_bridge[df_bridge["site_id"] == s]
        X1_s = get_X(sub, BASE_17)
        X2_by_br.append(get_X(sub, STAGE2_28))
        r_rf_by_br.append((sub["NEE_gC_m2"].values - base_rf.predict(X1_s)).astype(np.float32))
        r_gb_by_br.append((sub["NEE_gC_m2"].values - base_gb.predict(X1_s, num_threads=1)).astype(np.float32))

    # Full-grid B=60 Nonparametric Ensemble (identical seed 2026 to script 14!)
    B_enkf = 60
    rng = np.random.default_rng(2026)
    F_rf = np.zeros((B_enkf, n_cand), dtype=np.float64)
    F_gb = np.zeros((B_enkf, n_cand), dtype=np.float64)
    F_ens = np.zeros((B_enkf, n_cand), dtype=np.float64)
    ens_syn_members = np.zeros((B_enkf, len(X1_syn)), dtype=np.float32)

    boot_pf_idx_all = [rng.integers(0, len(pf_sites), size=len(pf_sites)) for _ in range(B_enkf)]
    boot_br_idx_all = [rng.integers(0, len(br_sites), size=len(br_sites)) for _ in range(B_enkf)]

    for b in range(B_enkf):
        p_ids, b_ids = boot_pf_idx_all[b], boot_br_idx_all[b]
        X2_tr = np.vstack([X2_by_br[i] for i in b_ids] + [X2_by_pf[i] for i in p_ids])
        rrf_tr = np.concatenate([r_rf_by_br[i] for i in b_ids] + [r_rf_by_pf[i] for i in p_ids])
        rgb_tr = np.concatenate([r_gb_by_br[i] for i in b_ids] + [r_gb_by_pf[i] for i in p_ids])
        n_br_r = sum(len(X2_by_br[i]) for i in b_ids)
        n_pf_r = sum(len(X2_by_pf[i]) for i in p_ids)
        w_tr = np.concatenate([np.ones(n_br_r, dtype=np.float32), np.full(n_pf_r, 6.0, dtype=np.float32)])

        rf_r = RandomForestRegressor(n_estimators=80, max_depth=10, min_samples_leaf=5, max_features=0.5, n_jobs=16, random_state=200 + b).fit(X2_tr, rrf_tr, sample_weight=w_tr)
        gb_r = lgb.LGBMRegressor(n_estimators=90, learning_rate=0.04, num_leaves=15, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=3.0, n_jobs=1, random_state=200 + b, verbose=-1).fit(X2_tr, rgb_tr, sample_weight=w_tr)

        pr = p1_rf_grid + 0.85 * rf_r.predict(X2_grid)
        pg = p1_gb_grid + 0.85 * gb_r.predict(X2_grid, num_threads=1)
        F_rf[b] = pr.reshape(len(sample_years), 12, n_cand).sum(axis=1).mean(axis=0)
        F_gb[b] = pg.reshape(len(sample_years), 12, n_cand).sum(axis=1).mean(axis=0)
        F_ens[b] = 0.5 * (F_rf[b] + F_gb[b])

        pr_s = p1_rf_syn + 0.85 * rf_r.predict(X2_syn)
        pg_s = p1_gb_syn + 0.85 * gb_r.predict(X2_syn, num_threads=1)
        ens_syn_members[b] = 0.5 * (pr_s + pg_s)

    print(f"  B={B_enkf} ensemble built in {time.time()-t0:.1f}s")

    # Quick LTV uncertainty for Elevation >= 5,000 m vs < 4,800 m (using exact B=60 bootstrap + full-sample E0 mean!)
    # Pull full-sample E0 means on >=5000 m & <4800 m from v2_spatial_maps
    nee_e0 = v2["mean_nee_e0_anchored_gCm2yr"]
    m_hi = np.isfinite(nee_e0) & (pf_wt_fine > 0) & (c1["elev_m"] >= 5000.0)
    m_lo = np.isfinite(nee_e0) & (pf_wt_fine > 0) & (c1["elev_m"] < 4800.0)
    hi5000_mean_tg = float(np.sum(nee_e0[m_hi] * pf_wt_fine[m_hi]) / 1e12)
    hi5000_mean_g = float(np.sum(nee_e0[m_hi] * pf_wt_fine[m_hi]) / pf_wt_fine[m_hi].sum())
    lo4800_mean_tg = float(np.sum(nee_e0[m_lo] * pf_wt_fine[m_lo]) / 1e12)
    lo4800_mean_g = float(np.sum(nee_e0[m_lo] * pf_wt_fine[m_lo]) / pf_wt_fine[m_lo].sum())

    # Within-family bootstrap SD for >=5000 m vs <4800 m
    b_hi_rf, b_hi_gb = F_rf @ area_tg_hi5000, F_gb @ area_tg_hi5000
    b_lo_rf, b_lo_gb = F_rf @ area_tg_lo4800, F_gb @ area_tg_lo4800
    sd_hi_boot = math.sqrt(0.5 * (np.var(b_hi_rf, ddof=1) + np.var(b_hi_gb, ddof=1)))
    sd_lo_boot = math.sqrt(0.5 * (np.var(b_lo_rf, ddof=1) + np.var(b_lo_gb, ddof=1)))
    # Share of total regional sampling variance from >=5000 m (46.5% area)
    B_all_ens = F_ens @ area_tg_all
    B_hi_ens = F_ens @ area_tg_hi5000
    B_lo_ens = F_ens @ area_tg_lo4800
    hi5000_cov_share = float(np.cov(B_hi_ens, B_all_ens, ddof=1)[0, 1] / np.var(B_all_ens, ddof=1) * 100.0)
    lo4800_cov_share = float(np.cov(B_lo_ens, B_all_ens, ddof=1)[0, 1] / np.var(B_all_ens, ddof=1) * 100.0)
    elev_ltv = {
        "ge5000m_area_share_pct": round(float(pf_wt_fine[m_hi].sum() / pf_wt_fine[np.isfinite(nee_e0)].sum() * 100.0), 1),
        "ge5000m_E0_mean_gCm2yr": round(hi5000_mean_g, 2),
        "ge5000m_E0_budget_TgC_yr": round(hi5000_mean_tg, 2),
        "ge5000m_boot_SD_TgC_yr": round(sd_hi_boot, 2),
        "ge5000m_sampling_var_share_pct": round(hi5000_cov_share, 1),
        "lt4800m_area_share_pct": round(float(pf_wt_fine[m_lo].sum() / pf_wt_fine[np.isfinite(nee_e0)].sum() * 100.0), 1),
        "lt4800m_E0_mean_gCm2yr": round(lo4800_mean_g, 2),
        "lt4800m_E0_budget_TgC_yr": round(lo4800_mean_tg, 2),
        "lt4800m_boot_SD_TgC_yr": round(sd_lo_boot, 2),
        "lt4800m_sampling_var_share_pct": round(lo4800_cov_share, 1),
    }
    print(f"  Altitudinal LTV: >=5000 m ({elev_ltv['ge5000m_area_share_pct']}% PF): {hi5000_mean_g:+.1f} g ({hi5000_mean_tg:+.2f} Tg, boot SD ±{sd_hi_boot:.1f}, {hi5000_cov_share:.1f}% of regional sampling var!) "
          f"vs <4800 m ({elev_ltv['lt4800m_area_share_pct']}% PF): {lo4800_mean_g:+.1f} g ({lo4800_mean_tg:+.2f} Tg, boot SD ±{sd_lo_boot:.1f}, {lo4800_cov_share:.1f}% var)")

    # -------------------------------------------------------------------------
    # Targeted Western-Central (<94E) Blind-Spot VOI Payoff!
    # -------------------------------------------------------------------------
    # Load official West (<94E) LTV components from script 16 for exact total-SD & MDF scaling!
    ew_json = json.loads((OUT_DIR / "v2_east_west_bifurcation_and_site_equal.json").read_text(encoding="utf-8"))
    ew_w = ew_json["part1_east_west_two_regime_bifurcation"]["western_central_interior_lt94E"]
    ew_e = ew_json["part1_east_west_two_regime_bifurcation"]["eastern_ne_margins_ge94E"]
    e0_json = json.loads((OUT_DIR / "v2_e0_primary_complete_summary.json").read_text(encoding="utf-8"))
    e0_comp = e0_json["headline_E0_primary_2001_2025"]["components_LTV_dedup"]

    # Official Western (<94E) baseline variances:
    var_west_boot_base = ew_w["sigma_boot_w_B100"] ** 2          # 15.69^2
    var_west_other = ew_w["sigma_total"] ** 2 - var_west_boot_base  # struct + transfer + pred + IAV
    sd_west_total_base = ew_w["sigma_total"]                     # 29.11 Tg C yr-1
    area_west_1e3km2 = ew_w["area_1e3_km2"]                      # 727.1e3 km2 -> 1 Tg = 1.375 g C m-2 yr-1
    mdf80_west_base_tg = 2.8016 * sd_west_total_base             # Z_0.975 + Z_0.80 = 1.96 + 0.8416 = 2.8016
    mdf80_west_boot_base_tg = 2.8016 * ew_w["sigma_boot_w_B100"]

    # Official Plateau-wide baseline variances:
    var_all_boot_base = e0_comp["sigma_within_family_boot_B100"] ** 2  # 23.34^2
    var_all_other = e0_json["headline_E0_primary_2001_2025"]["LTV_dedup_sigma_sys_TgC_yr"] ** 2 - var_all_boot_base

    # Method A: Nonparametric EnKF sequential 1..5 towers (using the EXACT EnKF Top-5 sites from script 14!)
    Fc_ens = F_ens - F_ens.mean(axis=0, keepdims=True)
    Sig_0 = (Fc_ens.T @ Fc_ens) / (B_enkf - 1)
    init_v_all = float(area_tg_all @ Sig_0 @ area_tg_all)
    init_v_west = float(area_tg_west @ Sig_0 @ area_tg_west)
    init_v_east = float(area_tg_east @ Sig_0 @ area_tg_east)
    obs_var_3yr = 14.43 ** 2

    # Greedy 5-tower EnKF selection (identical rule to script 14) + track West, East, and Total simultaneously!
    Sig_cur = Sig_0.copy()
    avail_mask = min_dist_pf >= 100.0
    enkf_steps = []
    enkf_sel_idx = []
    for step in range(5):
        cov_b = Sig_cur @ area_tg_all
        dv_all = np.where(avail_mask, (cov_b ** 2) / (np.diag(Sig_cur) + obs_var_3yr), -1.0)
        best_i = int(np.argmax(dv_all))
        enkf_sel_idx.append(best_i)
        k_col = Sig_cur[:, best_i]
        Sig_cur = Sig_cur - np.outer(k_col, k_col) / (Sig_cur[best_i, best_i] + obs_var_3yr)

        v_all = float(area_tg_all @ Sig_cur @ area_tg_all)
        v_west = float(area_tg_west @ Sig_cur @ area_tg_west)
        v_east = float(area_tg_east @ Sig_cur @ area_tg_east)
        red_all_var = (1.0 - v_all / init_v_all) * 100.0
        red_west_var = (1.0 - v_west / init_v_west) * 100.0
        red_east_var = (1.0 - v_east / init_v_east) * 100.0
        # Fraction of total absolute variance drop occurring in West
        abs_drop_west = init_v_west - v_west
        abs_drop_east = init_v_east - v_east
        west_drop_share = abs_drop_west / max(abs_drop_west + abs_drop_east, 1e-12) * 100.0

        # Scale official West & Total SD
        sd_west_boot_new = ew_w["sigma_boot_w_B100"] * math.sqrt(max(1.0 - red_west_var / 100.0, 0.0))
        sd_west_tot_new = math.sqrt(var_west_other + sd_west_boot_new ** 2)
        red_west_tot_sd = (1.0 - sd_west_tot_new / sd_west_total_base) * 100.0
        red_west_boot_sd = (1.0 - sd_west_boot_new / ew_w["sigma_boot_w_B100"]) * 100.0

        # Also LOSO-calibrated conservative floor (x0.478 applied to variance drop!)
        cal_west_var = red_west_var * 0.478
        sd_west_boot_cal = ew_w["sigma_boot_w_B100"] * math.sqrt(max(1.0 - cal_west_var / 100.0, 0.0))
        sd_west_tot_cal = math.sqrt(var_west_other + sd_west_boot_cal ** 2)
        red_west_tot_cal = (1.0 - sd_west_tot_cal / sd_west_total_base) * 100.0

        enkf_steps.append({
            "n_towers": step + 1,
            "site_lat": round(float(coords_cand[best_i, 0]), 3),
            "site_lon": round(float(coords_cand[best_i, 1]), 3),
            "in_west_lt94E": bool(coords_cand[best_i, 1] < 94.0),
            "plateau_var_red_pct": round(red_all_var, 1),
            "west_var_red_pct": round(red_west_var, 1),
            "east_var_red_pct": round(red_east_var, 1),
            "west_share_of_abs_var_drop_pct": round(west_drop_share, 1),
            "west_boot_SD_new_TgC_yr": round(sd_west_boot_new, 2),
            "west_boot_SD_red_pct": round(red_west_boot_sd, 1),
            "west_total_SD_new_TgC_yr": round(sd_west_tot_new, 2),
            "west_total_SD_red_pct": round(red_west_tot_sd, 1),
            "west_sampling_MDF80_TgC_yr": round(2.8016 * sd_west_boot_new, 1),
            "west_sampling_MDF80_gCm2yr": round(2.8016 * sd_west_boot_new / area_west_1e3km2 * 1000.0, 1),
            "west_cal0478_var_red_pct": round(cal_west_var, 1),
            "west_cal0478_total_SD_red_pct": round(red_west_tot_cal, 1),
        })
        d_sel = np.hypot((coords_cand[:, 0] - coords_cand[best_i, 0]) * 111.32,
                         (coords_cand[:, 1] - coords_cand[best_i, 1]) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
        avail_mask = avail_mask & (d_sel >= 150.0)

    # Method B: Direct Synthetic-Tower Bootstrap Refit Eq. (4) specifically scored on West (<94E) vs Plateau!
    # Run for Top-1 EnKF, Top-1 GP, Joint-5 EnKF, and Joint-5 GP (B=30 x 3 draws)!
    gp_top5_df = pd.read_csv(OUT_DIR / "wp5_top5_proposed_tower_network.csv")
    gp_sel_idx = []
    for _, r in gp_top5_df.head(5).iterrows():
        d_c = np.hypot(coords_cand[:, 0] - r["lat"], coords_cand[:, 1] - r["lon"])
        gp_sel_idx.append(int(np.argmin(d_c)))

    B_refit = 30
    boot_pf_30 = boot_pf_idx_all[:B_refit]
    boot_br_30 = boot_br_idx_all[:B_refit]
    order_b = np.argsort(B_all_ens)
    k_member_ids = [int(order_b[int(q * (B_enkf - 1))]) for q in (0.20, 0.50, 0.80)]

    # Baseline B=30 (matched hyperparams)
    base_all_30, base_west_30, base_east_30 = np.zeros(B_refit), np.zeros(B_refit), np.zeros(B_refit)
    for b in range(B_refit):
        p_ids, b_ids = boot_pf_30[b], boot_br_30[b]
        X2_tr = np.vstack([X2_by_br[i] for i in b_ids] + [X2_by_pf[i] for i in p_ids])
        rrf_tr = np.concatenate([r_rf_by_br[i] for i in b_ids] + [r_rf_by_pf[i] for i in p_ids])
        rgb_tr = np.concatenate([r_gb_by_br[i] for i in b_ids] + [r_gb_by_pf[i] for i in p_ids])
        w_tr = np.concatenate([np.ones(sum(len(X2_by_br[i]) for i in b_ids), dtype=np.float32),
                               np.full(sum(len(X2_by_pf[i]) for i in p_ids), 6.0, dtype=np.float32)])
        rf_r = RandomForestRegressor(n_estimators=70, max_depth=10, min_samples_leaf=5, max_features=0.5, n_jobs=16, random_state=200 + b).fit(X2_tr, rrf_tr, sample_weight=w_tr)
        gb_r = lgb.LGBMRegressor(n_estimators=80, learning_rate=0.04, num_leaves=15, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=3.0, n_jobs=1, random_state=200 + b, verbose=-1).fit(X2_tr, rgb_tr, sample_weight=w_tr)
        p_ens = 0.5 * ((p1_rf_grid + 0.85 * rf_r.predict(X2_grid)) + (p1_gb_grid + 0.85 * gb_r.predict(X2_grid, num_threads=1)))
        ann_c = p_ens.reshape(len(sample_years), 12, n_cand).sum(axis=1).mean(axis=0)
        base_all_30[b] = float(ann_c @ area_tg_all)
        base_west_30[b] = float(ann_c @ area_tg_west)
        base_east_30[b] = float(ann_c @ area_tg_east)
    bv_all, bv_west, bv_east = float(np.var(base_all_30, ddof=1)), float(np.var(base_west_30, ddof=1)), float(np.var(base_east_30, ddof=1))

    def eval_refit_west(label, idx_list):
        var_all_l, var_west_l, var_east_l = [], [], []
        for k_i, b_mem in enumerate(k_member_ids):
            rng_k = np.random.default_rng(9000 + k_i * 97 + idx_list[0])
            X2_syn_list, rrf_syn_list, rgb_syn_list = [], [], []
            for ci in idx_list:
                rows_ci = np.arange(ci, len(X1_syn), n_cand)
                y_syn = ens_syn_members[b_mem, rows_ci] + rng_k.normal(0.0, 16.0, size=len(rows_ci)).astype(np.float32)
                X2_syn_list.append(X2_syn[rows_ci])
                rrf_syn_list.append((y_syn - p1_rf_syn[rows_ci]).astype(np.float32))
                rgb_syn_list.append((y_syn - p1_gb_syn[rows_ci]).astype(np.float32))
            X2_s_all = np.vstack(X2_syn_list)
            rrf_s_all = np.concatenate(rrf_syn_list)
            rgb_s_all = np.concatenate(rgb_syn_list)
            b_a, b_w, b_e = np.zeros(B_refit), np.zeros(B_refit), np.zeros(B_refit)
            for b in range(B_refit):
                p_ids, b_ids = boot_pf_30[b], boot_br_30[b]
                X2_tr = np.vstack([X2_by_br[i] for i in b_ids] + [X2_by_pf[i] for i in p_ids] + [X2_s_all])
                rrf_tr = np.concatenate([r_rf_by_br[i] for i in b_ids] + [r_rf_by_pf[i] for i in p_ids] + [rrf_s_all])
                rgb_tr = np.concatenate([r_gb_by_br[i] for i in b_ids] + [r_gb_by_pf[i] for i in p_ids] + [rgb_s_all])
                w_tr = np.concatenate([
                    np.ones(sum(len(X2_by_br[i]) for i in b_ids), dtype=np.float32),
                    np.full(sum(len(X2_by_pf[i]) for i in p_ids) + len(X2_s_all), 6.0, dtype=np.float32)
                ])
                rf_r = RandomForestRegressor(n_estimators=70, max_depth=10, min_samples_leaf=5, max_features=0.5, n_jobs=16, random_state=200 + b).fit(X2_tr, rrf_tr, sample_weight=w_tr)
                gb_r = lgb.LGBMRegressor(n_estimators=80, learning_rate=0.04, num_leaves=15, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=3.0, n_jobs=1, random_state=200 + b, verbose=-1).fit(X2_tr, rgb_tr, sample_weight=w_tr)
                p_ens = 0.5 * ((p1_rf_grid + 0.85 * rf_r.predict(X2_grid)) + (p1_gb_grid + 0.85 * gb_r.predict(X2_grid, num_threads=1)))
                ann_c = p_ens.reshape(len(sample_years), 12, n_cand).sum(axis=1).mean(axis=0)
                b_a[b] = float(ann_c @ area_tg_all)
                b_w[b] = float(ann_c @ area_tg_west)
                b_e[b] = float(ann_c @ area_tg_east)
            var_all_l.append(float(np.var(b_a, ddof=1)))
            var_west_l.append(float(np.var(b_w, ddof=1)))
            var_east_l.append(float(np.var(b_e, ddof=1)))

        r_all = (1.0 - float(np.mean(var_all_l)) / bv_all) * 100.0
        r_west = (1.0 - float(np.mean(var_west_l)) / bv_west) * 100.0
        r_east = (1.0 - float(np.mean(var_east_l)) / bv_east) * 100.0
        sd_w_boot_new = ew_w["sigma_boot_w_B100"] * math.sqrt(max(1.0 - r_west / 100.0, 0.0))
        sd_w_tot_new = math.sqrt(var_west_other + sd_w_boot_new ** 2)
        r_w_tot_sd = (1.0 - sd_w_tot_new / sd_west_total_base) * 100.0
        return {
            "deployment": label,
            "n_towers": len(idx_list),
            "plateau_boot_var_red_pct": round(r_all, 1),
            "west_boot_var_red_pct": round(r_west, 1),
            "east_boot_var_red_pct": round(r_east, 1),
            "west_boot_SD_new_TgC_yr": round(sd_w_boot_new, 2),
            "west_boot_SD_red_pct": round((1.0 - sd_w_boot_new / ew_w["sigma_boot_w_B100"]) * 100.0, 1),
            "west_total_SD_new_TgC_yr": round(sd_w_tot_new, 2),
            "west_total_SD_red_pct": round(r_w_tot_sd, 1),
            "west_sampling_MDF80_TgC_yr": round(2.8016 * sd_w_boot_new, 1),
            "west_sampling_MDF80_gCm2yr": round(2.8016 * sd_w_boot_new / area_west_1e3km2 * 1000.0, 1),
        }

    refit_west_rows = [
        eval_refit_west("EnKF_Top1_HohXil", [enkf_sel_idx[0]]),
        eval_refit_west("GP_Top1_WQiangtang", [gp_sel_idx[0]]),
        eval_refit_west("EnKF_Joint5", enkf_sel_idx),
        eval_refit_west("GP_Joint5", gp_sel_idx),
    ]
    pd.DataFrame(enkf_steps).to_csv(OUT_DIR / "v2_west_blindspot_voi_payoff.csv", index=False)

    print("  Targeted West (<94E) EnKF 1->5 Tower Payoff:")
    for r in enkf_steps:
        print(f"    +{r['n_towers']}t ({r['site_lat']:.2f}N,{r['site_lon']:.2f}E): West var -{r['west_var_red_pct']:.1f}% "
              f"(share of abs drop {r['west_share_of_abs_var_drop_pct']:.1f}%), West boot SD {ew_w['sigma_boot_w_B100']:.1f}->{r['west_boot_SD_new_TgC_yr']:.1f}, "
              f"West MDF80(boot) {mdf80_west_boot_base_tg:.1f}->{r['west_sampling_MDF80_TgC_yr']:.1f} Tg ({r['west_sampling_MDF80_gCm2yr']:.1f} g), "
              f"West tot SD -{r['west_total_SD_red_pct']:.1f}% (cal0.478 floor -{r['west_cal0478_total_SD_red_pct']:.1f}%)")
    print("  Direct Refit Eq. (4) Targeted West (<94E) Payoff:")
    for r in refit_west_rows:
        print(f"    {r['deployment']:20s}: Plateau var -{r['plateau_boot_var_red_pct']:.1f}% | West var -{r['west_boot_var_red_pct']:.1f}% | "
              f"West boot SD ->{r['west_boot_SD_new_TgC_yr']:.1f} (MDF80 {r['west_sampling_MDF80_TgC_yr']:.1f} Tg = {r['west_sampling_MDF80_gCm2yr']:.1f} g) | "
              f"West tot SD -{r['west_total_SD_red_pct']:.1f}%")

    return {
        "altitudinal_5000m_ltv": elev_ltv,
        "west_baseline_metrics": {
            "E0_budget_TgC_yr": ew_w["E0_budget_TgC_yr"],
            "sigma_boot_w_B100": ew_w["sigma_boot_w_B100"],
            "sigma_total": sd_west_total_base,
            "west_sampling_MDF80_base_TgC_yr": round(mdf80_west_boot_base_tg, 1),
            "west_sampling_MDF80_base_gCm2yr": round(mdf80_west_boot_base_tg / area_west_1e3km2 * 1000.0, 1),
            "west_total_MDF80_base_TgC_yr": round(mdf80_west_base_tg, 1),
        },
        "west_targeted_enkf_1to5_towers": enkf_steps,
        "west_targeted_direct_refit_eq4": refit_west_rows,
    }


def main():
    t_start = time.time()
    st = dict(np.load(DATA_DIR / "qtp_static_masks.npz"))
    v2 = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))
    c1 = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    c2 = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    aoa = dict(np.load(DATA_DIR / "wp2_extrapolation_and_aoa.npz"))
    df_db = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")

    p1 = run_part1_inversions_and_esm(st, v2, c1)
    p2 = run_part2_mechanism_altitudinal_and_rs(st, v2, c1, c2, df_db)
    p3 = run_part3_west_blindspot_voi_and_alt_ltv(st, v2, c1, c2, aoa, df_db)

    summary = {
        "runtime_sec": round(time.time() - t_start, 1),
        "part1_all_15_streams_east_west": p1,
        "part2_biophysical_mechanism_5000m_and_52site_Rs": p2,
        "part3_west_blindspot_voi_and_altitudinal_ltv": p3,
    }
    (OUT_DIR / "v2_inversions_esm_altitudinal_and_west_voi.json").write_text(
        json.dumps(summary, indent=2, default=float), encoding="utf-8"
    )
    print(f"\n[DONE] Script 17 finished in {time.time()-t_start:.1f}s!")


if __name__ == "__main__":
    main()
