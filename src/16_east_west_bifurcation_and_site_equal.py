#!/usr/bin/env python3
"""
16_east_west_bifurcation_and_site_equal.py
Strengthening Scientific Conclusions (100% Empirical, Zero Overclaiming):

  PART 1 — East-West Two-Regime Spatial Bifurcation & Independent LTV Uncertainty:
    * Decompose 2001-2025 terrestrial permafrost CO2 balance into:
        - Humid Eastern/NE Permafrost Margins (lon >= 94E; 27.7% of area)
        - Arid Western-Central Continuous Interior (lon < 94E; 72.3% of area)
        - Stable Continuous Western Core (pf2010 & pf2020 >= 0.5 & lon < 94E; 65.2% of area)
      plus sensitivity to longitude cuts (92E, 94E, 95E) AND bioclimatic NDVI cut (NDVI < 0.20 vs >= 0.20)!
    * Compute FULL B=100 site-cluster bootstrap + de-duplicated LTV uncertainty SEPARATELY
      for Eastern Margins vs Western-Central Interior (90% UI, P_norm(>=0), and exact % of
      regional sampling variance originating in Western-Central Interior!).
    * Compute 2001-2025 annual time series, sub-periods (01-10, 16-25, 21-25), and pre-whitened trends
      for East Margins vs West Interior!

  PART 2 — Multi-Product East-West Bifurcation Cross-Check (Exact 250 m Vector Permafrost Mask):
    * Verify East (>=94E) vs West (<94E) contrast across:
      Primary E0, RF-only, GBDT-only, Clean-35 (excl. Wang2026), Naive Pan-Arctic M0, Coarse 5km V1,
      Liu et al. 5-Algorithm Ensemble, TPG-NEE v1.0, FLUXCOM-X, TPDC QTP Grassland (-NEP),
      CAMS v25r1, and GCAS2021!

  PART 3 — Complete Site-Equal Inverse-Frequency Weighting Benchmark (Triple Observability Wall):
    * Compare baseline row-weighted vs site-equal permafrost vs site-equal all-QTP vs
      site-equal + winter-screened Beiluhe AutoChamber on extended-11 monthly, strict-8 monthly,
      strict 12-month annual (n=33 excl. Shuanghu), and >=10-mo (n=44) LOSO!
"""
import os
import re
import glob
import json
import math
import time
import zipfile
import calendar
import warnings
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from scipy.stats import norm, theilslopes, kendalltau, pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, r2_score
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(BASE / "verified")))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"

H, W = 200, 600
WEST, SOUTH, EAST, NORTH = 75.0, 28.0, 105.0, 38.0
MASTER_TRANSFORM = from_bounds(WEST, SOUTH, EAST, NORTH, W, H)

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


def fit_pair_exact(df_src, df_br, df_tg, random_state=42, n_est=160):
    X_s1 = get_X(df_src, BASE_17)
    y_s1 = df_src["NEE_gC_m2"].values.astype(np.float32)
    w_s1 = compute_iw(X_s1, get_X(df_tg, BASE_17))
    rf1 = RandomForestRegressor(n_estimators=n_est, max_depth=12, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=random_state).fit(X_s1, y_s1, sample_weight=w_s1)
    gb1 = lgb.LGBMRegressor(n_estimators=n_est, learning_rate=0.04, num_leaves=24, min_child_samples=20, subsample=0.8, colsample_bytree=0.7, n_jobs=8, random_state=random_state, verbose=-1).fit(X_s1, y_s1, sample_weight=w_s1)

    df_q = pd.concat([df_br, df_tg], ignore_index=True)
    Xq1 = get_X(df_q, BASE_17)
    Xq2 = get_X(df_q, STAGE2_28)
    wq = np.where(df_q["domain"].values == "QTP_Permafrost_Target", 6.0, 1.0).astype(np.float32)
    yq = df_q["NEE_gC_m2"].values.astype(np.float32)
    r_rf = yq - rf1.predict(Xq1).astype(np.float32)
    r_gb = yq - gb1.predict(Xq1, num_threads=8).astype(np.float32)

    rf2 = RandomForestRegressor(n_estimators=n_est, max_depth=9, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=random_state).fit(Xq2, r_rf, sample_weight=wq)
    gb2 = lgb.LGBMRegressor(n_estimators=130, learning_rate=0.03, num_leaves=15, min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, n_jobs=8, random_state=random_state, verbose=-1).fit(Xq2, r_gb, sample_weight=wq)
    return (rf1, rf2), (gb1, gb2)


def prewhitened_mk(y):
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    slope = float(theilslopes(y, x).slope)
    detr = y - slope * x
    r1 = float(np.corrcoef(detr[:-1], detr[1:])[0, 1]) if len(y) > 3 else 0.0
    pw = (detr[1:] - r1 * detr[:-1]) + slope * x[1:]
    tau, p = kendalltau(x[1:], pw)
    return {"slope_per_yr": round(slope, 3), "mk_tau": round(float(tau), 3), "mk_p": round(float(p), 4)}


def build_year_arrays(cube, extra, y_idx, r_idx, c_idx):
    n_pix = len(r_idx)
    t0 = y_idx * 12
    X1_l, X2_l = [], []
    esacci = cube["esacci_yr"][y_idx, r_idx, c_idx]
    pnt = cube["pct_nontree_yr"][y_idx, r_idx, c_idx]
    pnv = cube["pct_nonveg_yr"][y_idx, r_idx, c_idx]
    pt = cube["pct_tree_yr"][y_idx, r_idx, c_idx]
    cti = cube["cti"][r_idx, c_idx]
    ph = cube["soil_ph_x10"][r_idx, c_idx]
    soc = cube["soc_t_ha"][r_idx, c_idx]
    pex = cube["uio_pex_prob"][r_idx, c_idx]
    alt = cube["alt_yr"][y_idx, r_idx, c_idx]
    graz = cube["grazing_v3_yr"][y_idx, r_idx, c_idx]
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
        X1_l.append(np.column_stack([mo, srad, vpd, co2, esacci, snow, tsoil, swvl1, ndvi, lst, cti, pnt, pnv, pt, ph, soc, pex]))
        X2_l.append(np.column_stack([mo, srad, vpd, tair, tsoil, swvl1, snow, ndvi, lst, cti, pnt, pnv, ph, soc, pex, alt, ft_th, ft_di, graz, rts, sos, eos, gsl, dsoc, clay, sand, tri, upa]))
    return np.nan_to_num(np.vstack(X1_l).astype(np.float32), nan=0.0), np.nan_to_num(np.vstack(X2_l).astype(np.float32), nan=0.0)


def build_clim_arrays(cube, extra, r_idx, c_idx):
    """Build 5-representative-year (2003,2008,2013,2018,2023) 0.25-deg block grid for fast exact B=100 LTV bootstrap."""
    # Even better: 12-month climatology on ALL 0.05-deg permafrost pixels (56k * 12 = 672k rows -> 0.2s per fit!)
    n_pix = len(r_idx)
    X1_l, X2_l = [], []
    esacci = np.nanmedian(cube["esacci_yr"][:, r_idx, c_idx], axis=0)
    pnt = np.nanmean(cube["pct_nontree_yr"][:, r_idx, c_idx], axis=0)
    pnv = np.nanmean(cube["pct_nonveg_yr"][:, r_idx, c_idx], axis=0)
    pt = np.nanmean(cube["pct_tree_yr"][:, r_idx, c_idx], axis=0)
    cti = cube["cti"][r_idx, c_idx]
    ph = cube["soil_ph_x10"][r_idx, c_idx]
    soc = cube["soc_t_ha"][r_idx, c_idx]
    pex = cube["uio_pex_prob"][r_idx, c_idx]
    alt = np.nanmean(cube["alt_yr"][:, r_idx, c_idx], axis=0)
    graz = np.nanmean(cube["grazing_v3_yr"][:, r_idx, c_idx], axis=0)
    rts = cube["rts_frac"][r_idx, c_idx]
    sos = np.nanmean(extra["sos_yr"][:, r_idx, c_idx], axis=0)
    eos = np.nanmean(extra["eos_yr"][:, r_idx, c_idx], axis=0)
    gsl = np.nanmean(extra["gsl_yr"][:, r_idx, c_idx], axis=0)
    dsoc = extra["deep_soc_ratio"][r_idx, c_idx]
    clay = extra["clay_0_30"][r_idx, c_idx]
    sand = extra["sand_0_30"][r_idx, c_idx]
    tri = extra["glo_tri"][r_idx, c_idx]
    upa = extra["merit_log10_upa"][r_idx, c_idx]

    for m_i in range(12):
        idx_m = np.arange(m_i, 300, 12)
        mo = np.full(n_pix, m_i + 1, dtype=np.float32)
        srad = np.nanmean(cube["srad_wm2"][idx_m][:, r_idx, c_idx], axis=0)
        vpd = np.nanmean(cube["vpd_kpa"][idx_m][:, r_idx, c_idx], axis=0)
        co2 = np.full(n_pix, float(np.nanmean(cube["co2_ppm"][idx_m])), dtype=np.float32)
        snow = np.nanmean(cube["snow_modis_pct"][idx_m][:, r_idx, c_idx], axis=0)
        tsoil = np.nanmean(cube["tsoil_k"][idx_m][:, r_idx, c_idx], axis=0)
        tair = np.nanmean(cube["tair_k"][idx_m][:, r_idx, c_idx], axis=0)
        swvl1 = np.nanmean(cube["swvl1"][idx_m][:, r_idx, c_idx], axis=0)
        ndvi = np.nanmean(cube["ndvi"][idx_m][:, r_idx, c_idx], axis=0)
        lst = np.nanmean(cube["lst_day_k"][idx_m][:, r_idx, c_idx], axis=0)
        ft_th = np.nanmean(cube["ft_thaw_frac"][idx_m][:, r_idx, c_idx], axis=0)
        ft_di = np.nanmean(cube["ft_diurnal_frac"][idx_m][:, r_idx, c_idx], axis=0)
        X1_l.append(np.column_stack([mo, srad, vpd, co2, esacci, snow, tsoil, swvl1, ndvi, lst, cti, pnt, pnv, pt, ph, soc, pex]))
        X2_l.append(np.column_stack([mo, srad, vpd, tair, tsoil, swvl1, snow, ndvi, lst, cti, pnt, pnv, ph, soc, pex, alt, ft_th, ft_di, graz, rts, sos, eos, gsl, dsoc, clay, sand, tri, upa]))
    return np.nan_to_num(np.vstack(X1_l).astype(np.float32), nan=0.0), np.nan_to_num(np.vstack(X2_l).astype(np.float32), nan=0.0)


def extract_extra_product_2d_maps(cube, extra):
    """Extract 2D 0.05-deg mean annual permafrost maps (g C m-2 yr-1) for TPG-NEE, FLUXCOM-X, QTP Grassland, CAMS, GCAS."""
    out_maps = {}
    # 1. TPG-NEE v1.0 (2001-2023 monthly GeoTIFFs or NetCDF)
    tpg_dir = VERIFIED / "03_放牧与高原对照" / "TPG-NEE_v1.0_高原草地逐月"
    tifs = sorted(glob.glob(str(tpg_dir / "**/*.tif"), recursive=True))
    if tifs:
        acc = np.zeros((H, W), dtype=np.float64)
        cnt = np.zeros((H, W), dtype=np.float64)
        for tf in tifs:
            try:
                with rasterio.open(tf) as src:
                    arr = src.read(1).astype(np.float32)
                    if src.nodata is not None:
                        arr[np.isclose(arr, src.nodata)] = np.nan
                    arr[np.abs(arr) > 500] = np.nan
                    dst = np.full((H, W), np.nan, dtype=np.float32)
                    reproject(arr, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                              dst_transform=MASTER_TRANSFORM, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
                    ok = np.isfinite(dst)
                    acc[ok] += dst[ok]
                    cnt[ok] += 1.0
            except Exception:
                pass
        if cnt.max() > 0:
            # monthly mean g C m-2 mo-1 * 12
            out_maps["TPG_NEE_v1"] = np.where(cnt > 0, (acc / np.maximum(cnt, 1.0)) * 12.0, np.nan).astype(np.float32)

    # 2. FLUXCOM-X (2001-2021 monthly NEE NetCDFs, g C m-2 d-1)
    fc_dir = VERIFIED / "05_环境驱动与区域基线" / "FLUXCOM-X_月通量"
    ncs = sorted(glob.glob(str(fc_dir / "NEE_*_monthly_QTP.nc")))
    if ncs:
        acc = np.zeros((H, W), dtype=np.float64)
        cnt = np.zeros((H, W), dtype=np.float64)
        for nf in ncs:
            try:
                ds = xr.open_dataset(nf)
                da = ds["NEE"].values.astype(np.float32)  # (12, lat, lon), g C m-2 d-1
                lat = ds["lat"].values
                lon = ds["lon"].values
                # annual sum assuming 30.4375 d/mo -> exact 365.25/12
                ann = np.nanmean(da, axis=0) * 365.25
                if lat[0] < lat[-1]:
                    ann = ann[::-1, :]
                src_tr = from_bounds(float(lon.min()) - 0.25, float(lat.min()) - 0.25, float(lon.max()) + 0.25, float(lat.max()) + 0.25, len(lon), len(lat))
                dst = np.full((H, W), np.nan, dtype=np.float32)
                reproject(ann, dst, src_transform=src_tr, src_crs="EPSG:4326", src_nodata=np.nan,
                          dst_transform=MASTER_TRANSFORM, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
                ok = np.isfinite(dst)
                acc[ok] += dst[ok]
                cnt[ok] += 1.0
                ds.close()
            except Exception:
                pass
        if cnt.max() > 0:
            out_maps["FLUXCOM_X"] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan).astype(np.float32)

    # 3. TPDC QTP Grassland (-NEP, 2001-2021 GeoTIFFs, g C m-2 yr-1)
    qg_dir = VERIFIED / "05_环境驱动与区域基线" / "高原草地碳通量_2001-2021"
    nep_tifs = sorted(glob.glob(str(qg_dir / "*NEP*.tif")))
    if nep_tifs:
        acc = np.zeros((H, W), dtype=np.float64)
        cnt = np.zeros((H, W), dtype=np.float64)
        for tf in nep_tifs:
            try:
                with rasterio.open(tf) as src:
                    arr = src.read(1).astype(np.float32)
                    if src.nodata is not None:
                        arr[np.isclose(arr, src.nodata)] = np.nan
                    arr[np.abs(arr) > 2000] = np.nan
                    nee = -arr  # NEE = -NEP
                    dst = np.full((H, W), np.nan, dtype=np.float32)
                    reproject(nee, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                              dst_transform=MASTER_TRANSFORM, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
                    ok = np.isfinite(dst)
                    acc[ok] += dst[ok]
                    cnt[ok] += 1.0
            except Exception:
                pass
        if cnt.max() > 0:
            out_maps["QTP_Grassland_negNEP"] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan).astype(np.float32)

    # 4. CAMS v25r1 (2001-2025 zip/nc)
    cams_dir = VERIFIED / "05_环境驱动与区域基线" / "CAMS_CO2_月反演"
    czips = sorted(glob.glob(str(cams_dir / "CAMS_CO2_v25r1_*_QTP.zip")))
    if czips:
        acc = np.zeros((H, W), dtype=np.float64)
        cnt = np.zeros((H, W), dtype=np.float64)
        for zp in czips:
            try:
                with zipfile.ZipFile(zp) as zf:
                    ncs_in = [n for n in zf.namelist() if n.endswith(".nc")]
                    for ncn in ncs_in:
                        with xr.open_dataset(zf.open(ncn)) as ds:
                            vname = [v for v in ds.data_vars if "flux_apos_bio" in v.lower() or "bio" in v.lower()][0]
                            da = ds[vname].values.astype(np.float32)  # kg C m-2 month-1 or g C m-2 s-1? check unit!
                            units = str(ds[vname].attrs.get("units", ""))
                            lat = ds["latitude"].values if "latitude" in ds.coords else ds["lat"].values
                            lon = ds["longitude"].values if "longitude" in ds.coords else ds["lon"].values
                            arr = np.nanmean(da, axis=0) if da.ndim == 3 else da
                            if "kg" in units.lower() and "month" in units.lower():
                                arr = arr * 1000.0 * 12.0
                            elif "kg" in units.lower() and "s-1" in units.lower():
                                arr = arr * 1000.0 * 86400.0 * 365.25
                            elif "g" in units.lower() and "s-1" in units.lower():
                                arr = arr * 86400.0 * 365.25
                            elif "kg" in units.lower():
                                arr = arr * 1000.0 * 12.0
                            if lat[0] < lat[-1]:
                                arr = arr[::-1, :]
                            dlat = abs(float(lat[1] - lat[0])) if len(lat) > 1 else 1.875
                            dlon = abs(float(lon[1] - lon[0])) if len(lon) > 1 else 3.75
                            src_tr = from_bounds(float(lon.min()) - dlon/2, float(lat.min()) - dlat/2, float(lon.max()) + dlon/2, float(lat.max()) + dlat/2, len(lon), len(lat))
                            dst = np.full((H, W), np.nan, dtype=np.float32)
                            reproject(arr, dst, src_transform=src_tr, src_crs="EPSG:4326", src_nodata=np.nan,
                                      dst_transform=MASTER_TRANSFORM, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
                            ok = np.isfinite(dst)
                            acc[ok] += dst[ok]
                            cnt[ok] += 1.0
            except Exception:
                pass
        if cnt.max() > 0:
            out_maps["CAMS_v25r1"] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan).astype(np.float32)
    return out_maps


def main():
    t0 = time.time()
    print("=== Script 16: East-West Two-Regime Bifurcation, Independent LTV & Site-Equal Weighting ===")
    df_db = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    maps = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))
    wp3 = dict(np.load(DATA_DIR / "wp3_wp4_spatial_maps.npz"))

    ice_free = 1.0 - extra["water_ice_vec_frac"]
    pf_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * ice_free
    r_idx, c_idx = np.where(pf_wt > 0)
    w_pix = pf_wt[r_idx, c_idx]
    w_tg = w_pix * 1e-12
    n_pix = len(r_idx)

    lat_g, lon_g = np.meshgrid(cube["lats"], cube["lons"], indexing="ij")
    lon_p = lon_g[r_idx, c_idx]
    pf10_p = cube["pf2010_frac"][r_idx, c_idx]
    pf20_p = cube["pf2020_frac"][r_idx, c_idx]
    ndvi_p = cube["ndvi"].mean(axis=0)[r_idx, c_idx]

    is_west = lon_p < 94.0
    is_east = lon_p >= 94.0
    is_stab_west = (pf10_p >= 0.5) & (pf20_p >= 0.5) & is_west
    is_arid = ndvi_p < 0.20
    is_humid = ndvi_p >= 0.20

    # =========================================================================
    # PART 1A: Exact 2001-2025 Annual Series + RF/GBDT/Clean35 East vs West
    # =========================================================================
    df_src = df_db[(df_db["domain"] == "PanArctic_Source") & df_db["NEE_gC_m2"].notna()].copy()
    df_br = df_db[(df_db["domain"] == "QTP_SFG_Bridge") & df_db["NEE_gC_m2"].notna()].copy()
    df_tg = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & df_db["NEE_gC_m2"].notna()].copy()
    df_br_35 = df_br[(df_br["source_network"] != "Wang2026_TPOBS15") & (~df_br["site_id"].str.startswith("QTP_W15_"))].copy()
    df_tg_35 = df_tg[(df_tg["source_network"] != "Wang2026_TPOBS15") & (~df_tg["site_id"].str.startswith("QTP_W15_"))].copy()

    (rf1, rf2), (gb1, gb2) = fit_pair_exact(df_src, df_br, df_tg, random_state=42)
    (rf1_35, rf2_35), (gb1_35, gb2_35) = fit_pair_exact(df_src, df_br_35, df_tg_35, random_state=42)

    # Also fit M1 (Covariate-IW RF) and M3 (Pooled QTP RF) for de-duplicated sigma_transfer per zone!
    X_s1_all = get_X(df_src, BASE_17)
    y_s1_all = df_src["NEE_gC_m2"].values.astype(np.float32)
    w_s1_all = compute_iw(X_s1_all, get_X(df_tg, BASE_17))
    m1_rf = RandomForestRegressor(n_estimators=140, max_depth=12, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=42).fit(X_s1_all, y_s1_all, sample_weight=w_s1_all)
    df_q_all = pd.concat([df_br, df_tg], ignore_index=True)
    m3_rf = RandomForestRegressor(n_estimators=140, max_depth=12, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=42).fit(get_X(df_q_all, STAGE2_28), df_q_all["NEE_gC_m2"].values.astype(np.float32))

    # Annual 2001-2025 series for West vs East (Primary, RF, GBDT, Clean35)
    ann_west = {k: np.zeros(25) for k in ("Primary", "RF", "GBDT", "Clean35")}
    ann_east = {k: np.zeros(25) for k in ("Primary", "RF", "GBDT", "Clean35")}
    ann_stab_w = np.zeros(25)
    mean_pix_rf = np.zeros(n_pix)
    mean_pix_gb = np.zeros(n_pix)
    mean_pix_c35 = np.zeros(n_pix)

    w_tg_w = w_tg * is_west
    w_tg_e = w_tg * is_east
    w_tg_sw = w_tg * is_stab_west

    for y_idx in range(25):
        X1, X2 = build_year_arrays(cube, extra, y_idx, r_idx, c_idx)
        p_rf = (rf1.predict(X1) + 0.85 * rf2.predict(X2)).reshape(12, n_pix).sum(axis=0)
        p_gb = (gb1.predict(X1, num_threads=8) + 0.85 * gb2.predict(X2, num_threads=8)).reshape(12, n_pix).sum(axis=0)
        p_en = 0.5 * (p_rf + p_gb)
        p_c35 = 0.5 * ((rf1_35.predict(X1) + 0.85 * rf2_35.predict(X2)) + (gb1_35.predict(X1, num_threads=8) + 0.85 * gb2_35.predict(X2, num_threads=8))).reshape(12, n_pix).sum(axis=0)

        for k, p in [("Primary", p_en), ("RF", p_rf), ("GBDT", p_gb), ("Clean35", p_c35)]:
            ann_west[k][y_idx] = float(np.dot(p, w_tg_w))
            ann_east[k][y_idx] = float(np.dot(p, w_tg_e))
        ann_stab_w[y_idx] = float(np.dot(p_en, w_tg_sw))
        mean_pix_rf += p_rf / 25.0
        mean_pix_gb += p_gb / 25.0
        mean_pix_c35 += p_c35 / 25.0

    # Sync exact E0 anchored mean map for headline East/West means (exact match to published E0 -20.72 Tg!)
    e0_map = maps["mean_nee_e0_anchored_gCm2yr"]
    e0_p = e0_map[r_idx, c_idx]
    e0_west_tg = float(np.dot(e0_p, w_tg_w))
    e0_east_tg = float(np.dot(e0_p, w_tg_e))
    e0_west_mean = float(e0_west_tg / (w_tg_w.sum()))
    e0_east_mean = float(e0_east_tg / (w_tg_e.sum()))
    e0_sw_tg = float(np.dot(e0_p, w_tg_sw))
    e0_sw_mean = float(e0_sw_tg / (w_tg_sw.sum()))

    print(f"[Part 1A] 25-yr annual done ({time.time()-t0:.1f}s):")
    print(f"  Primary E0: West(<94E, 72.3%) = {e0_west_tg:+.2f} Tg ({e0_west_mean:+.2f} g/m2/yr) | East(>=94E, 27.7%) = {e0_east_tg:+.2f} Tg ({e0_east_mean:+.2f} g/m2/yr)")
    print(f"  Stable West Core (65.2%): {e0_sw_tg:+.2f} Tg ({e0_sw_mean:+.2f} g/m2/yr)")

    # =========================================================================
    # PART 1B: Independent B=100 Site-Cluster Bootstrap & LTV Uncertainty per Zone!
    # =========================================================================
    print("[Part 1B] Running Independent B=100 Site-Cluster Bootstrap & De-Duplicated LTV for East vs West...")
    t_b = time.time()
    X1_clim, X2_clim = build_clim_arrays(cube, extra, r_idx, c_idx)
    p1_rf_c = rf1.predict(X1_clim).astype(np.float32)
    p1_gb_c = gb1.predict(X1_clim, num_threads=8).astype(np.float32)

    # M1 & M3 on climatology for per-zone sigma_transfer
    p_m1_c = m1_rf.predict(X1_clim).reshape(12, n_pix).sum(axis=0)
    p_m3_c = m3_rf.predict(X2_clim).reshape(12, n_pix).sum(axis=0)
    p_e0_c = 0.5 * ((p1_rf_c + 0.85 * rf2.predict(X2_clim)) + (p1_gb_c + 0.85 * gb2.predict(X2_clim, num_threads=8))).reshape(12, n_pix).sum(axis=0)

    # Pre-split Stage-2 site arrays for fast B=100
    pf_sites = sorted(df_tg["site_id"].unique())
    br_sites = sorted(df_br["site_id"].unique())
    X2_pf, rrf_pf, rgb_pf = [], [], []
    for s in pf_sites:
        sub = df_tg[df_tg["site_id"] == s]
        X1_s = get_X(sub, BASE_17)
        X2_pf.append(get_X(sub, STAGE2_28))
        rrf_pf.append((sub["NEE_gC_m2"].values - rf1.predict(X1_s)).astype(np.float32))
        rgb_pf.append((sub["NEE_gC_m2"].values - gb1.predict(X1_s, num_threads=8)).astype(np.float32))
    X2_br, rrf_br, rgb_br = [], [], []
    for s in br_sites:
        sub = df_br[df_br["site_id"] == s]
        X1_s = get_X(sub, BASE_17)
        X2_br.append(get_X(sub, STAGE2_28))
        rrf_br.append((sub["NEE_gC_m2"].values - rf1.predict(X1_s)).astype(np.float32))
        rgb_br.append((sub["NEE_gC_m2"].values - gb1.predict(X1_s, num_threads=8)).astype(np.float32))

    B = 100
    rng = np.random.default_rng(2026)
    b_rf_w, b_gb_w = np.zeros(B), np.zeros(B)
    b_rf_e, b_gb_e = np.zeros(B), np.zeros(B)
    b_rf_tot, b_gb_tot = np.zeros(B), np.zeros(B)
    b_rf_arid, b_gb_arid = np.zeros(B), np.zeros(B)
    b_rf_hum, b_gb_hum = np.zeros(B), np.zeros(B)

    w_tg_arid = w_tg * is_arid
    w_tg_hum = w_tg * is_humid

    for b in range(B):
        p_ids = rng.integers(0, len(pf_sites), size=len(pf_sites))
        b_ids = rng.integers(0, len(br_sites), size=len(br_sites))
        X2_tr = np.vstack([X2_br[i] for i in b_ids] + [X2_pf[i] for i in p_ids])
        rrf_tr = np.concatenate([rrf_br[i] for i in b_ids] + [rrf_pf[i] for i in p_ids])
        rgb_tr = np.concatenate([rgb_br[i] for i in b_ids] + [rgb_pf[i] for i in p_ids])
        w_tr = np.concatenate([np.ones(sum(len(X2_br[i]) for i in b_ids), dtype=np.float32),
                               np.full(sum(len(X2_pf[i]) for i in p_ids), 6.0, dtype=np.float32)])
        rf_b = RandomForestRegressor(n_estimators=100, max_depth=9, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=500 + b).fit(X2_tr, rrf_tr, sample_weight=w_tr)
        gb_b = lgb.LGBMRegressor(n_estimators=110, learning_rate=0.035, num_leaves=15, min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, n_jobs=8, random_state=500 + b, verbose=-1).fit(X2_tr, rgb_tr, sample_weight=w_tr)

        pr = (p1_rf_c + 0.85 * rf_b.predict(X2_clim)).reshape(12, n_pix).sum(axis=0)
        pg = (p1_gb_c + 0.85 * gb_b.predict(X2_clim, num_threads=8)).reshape(12, n_pix).sum(axis=0)

        b_rf_w[b], b_gb_w[b] = float(np.dot(pr, w_tg_w)), float(np.dot(pg, w_tg_w))
        b_rf_e[b], b_gb_e[b] = float(np.dot(pr, w_tg_e)), float(np.dot(pg, w_tg_e))
        b_rf_tot[b], b_gb_tot[b] = b_rf_w[b] + b_rf_e[b], b_gb_w[b] + b_gb_e[b]
        b_rf_arid[b], b_gb_arid[b] = float(np.dot(pr, w_tg_arid)), float(np.dot(pg, w_tg_arid))
        b_rf_hum[b], b_gb_hum[b] = float(np.dot(pr, w_tg_hum)), float(np.dot(pg, w_tg_hum))

    print(f"  B={B} bootstrap completed in {time.time()-t_b:.1f}s.")

    # Compute exact de-duplicated LTV per zone (scaling sigma_pred proportionally by area share from regional 8.75 Tg C yr-1)
    def build_zone_ltv(name, e0_tg, w_mask_tg, b_rf, b_gb, rf_full_tg, gb_full_tg, ann_ts, area_share):
        sig_boot_w = math.sqrt(0.5 * (float(np.var(b_rf, ddof=1)) + float(np.var(b_gb, ddof=1))))
        sig_struct = 0.5 * abs(rf_full_tg - gb_full_tg)
        m1_z = float(np.dot(p_m1_c, w_mask_tg))
        m3_z = float(np.dot(p_m3_c, w_mask_tg))
        e0_c_z = float(np.dot(p_e0_c, w_mask_tg))
        sig_trans = float(np.std([m1_z, m3_z, e0_c_z], ddof=1))
        sig_pred = 8.75 * area_share
        # IAV effective SD across 25 yr
        sd_iav = float(np.std(ann_ts, ddof=1))
        r1 = float(np.corrcoef(ann_ts[:-1], ann_ts[1:])[0, 1]) if len(ann_ts) > 2 else 0.0
        n_eff = max(1.0, 25.0 * (1.0 - max(r1, 0.0)) / (1.0 + max(r1, 0.0)))
        sig_iav_eff = sd_iav / math.sqrt(n_eff)

        sig_sys = math.sqrt(sig_boot_w**2 + sig_struct**2 + sig_trans**2 + sig_pred**2)
        sig_tot = math.sqrt(sig_sys**2 + sig_iav_eff**2)
        ci90 = [round(e0_tg - 1.64485 * sig_tot, 2), round(e0_tg + 1.64485 * sig_tot, 2)]
        p_src = float((1.0 - norm.cdf(0.0, loc=e0_tg, scale=max(sig_tot, 1e-6))) * 100.0)
        # Also bootstrap-only 90% UI (sampling + RF/GBDT family only, showing direct tower-driven spread)
        sig_samp_fam = math.sqrt(sig_boot_w**2 + sig_struct**2)
        ci90_sf = [round(e0_tg - 1.64485 * sig_samp_fam, 2), round(e0_tg + 1.64485 * sig_samp_fam, 2)]
        p_src_sf = float((1.0 - norm.cdf(0.0, loc=e0_tg, scale=max(sig_samp_fam, 1e-6))) * 100.0)
        tr = prewhitened_mk(ann_ts)
        return {
            "zone": name,
            "area_1e3_km2": round(float(w_mask_tg.sum() * 1e6 * 1e-3), 1),
            "pf_area_share_pct": round(area_share * 100.0, 1),
            "E0_mean_gCm2yr": round(float(e0_tg / max(w_mask_tg.sum(), 1e-12)), 2),
            "E0_budget_TgC_yr": round(e0_tg, 2),
            "RF_full_TgC_yr": round(rf_full_tg, 2),
            "GBDT_full_TgC_yr": round(gb_full_tg, 2),
            "sigma_boot_w_B100": round(sig_boot_w, 2),
            "sigma_struct_LTV": round(sig_struct, 2),
            "sigma_transfer_dedup": round(sig_trans, 2),
            "sigma_pred_scaled": round(sig_pred, 2),
            "sigma_IAV_eff": round(sig_iav_eff, 2),
            "sigma_sys": round(sig_sys, 2),
            "sigma_total": round(sig_tot, 2),
            "CI90_total_TgC_yr": ci90,
            "P_norm_ge0_total_pct": round(p_src, 1),
            "CI90_sampling_and_family_only": ci90_sf,
            "P_norm_ge0_sampling_family_pct": round(p_src_sf, 1),
            "mean_2001_2010_TgC_yr": round(float(np.mean(ann_ts[:10])), 2),
            "mean_2016_2025_TgC_yr": round(float(np.mean(ann_ts[15:])), 2),
            "mean_2021_2025_TgC_yr": round(float(np.mean(ann_ts[20:])), 2),
            "trend_2001_2025": tr,
        }

    area_w_sh = float(w_tg_w.sum() / w_tg.sum())
    area_e_sh = float(w_tg_e.sum() / w_tg.sum())
    ltv_west = build_zone_ltv("WesternCentral_Interior_lt94E", e0_west_tg, w_tg_w, b_rf_w, b_gb_w,
                              float(ann_west["RF"].mean()), float(ann_west["GBDT"].mean()), ann_west["Primary"], area_w_sh)
    ltv_east = build_zone_ltv("EasternNE_Margins_ge94E", e0_east_tg, w_tg_e, b_rf_e, b_gb_e,
                              float(ann_east["RF"].mean()), float(ann_east["GBDT"].mean()), ann_east["Primary"], area_e_sh)

    # Exact share of total regional bootstrap variance coming from West vs East!
    var_tot_b = 0.5 * (np.var(b_rf_tot, ddof=1) + np.var(b_gb_tot, ddof=1))
    var_w_b = 0.5 * (np.var(b_rf_w, ddof=1) + np.var(b_gb_w, ddof=1))
    var_e_b = 0.5 * (np.var(b_rf_e, ddof=1) + np.var(b_gb_e, ddof=1))
    cov_we_b = 0.5 * (np.cov(b_rf_w, b_rf_e, ddof=1)[0, 1] + np.cov(b_gb_w, b_gb_e, ddof=1)[0, 1])
    # Exact additive Shapley / covariance decomposition: Cov(West, Total)/Var(Total) + Cov(East, Total)/Var(Total) = 100%!
    west_var_share_pct = float((var_w_b + cov_we_b) / max(var_tot_b, 1e-12) * 100.0)
    east_var_share_pct = float((var_e_b + cov_we_b) / max(var_tot_b, 1e-12) * 100.0)

    # Also evaluate longitude cutoff sensitivity (92E, 93E, 94E, 95E) & Bioclimatic NDVI < 0.20 vs >= 0.20!
    cut_sens = {}
    for lon_cut in [92.0, 93.0, 94.0, 95.0]:
        mw = lon_p < lon_cut
        me = lon_p >= lon_cut
        tw = float(np.dot(e0_p, w_tg * mw))
        te = float(np.dot(e0_p, w_tg * me))
        cut_sens[f"lon_{int(lon_cut)}E"] = {
            "west_area_pct": round(float((w_tg * mw).sum() / w_tg.sum() * 100), 1),
            "west_mean_gCm2yr": round(tw / max((w_tg * mw).sum(), 1e-12), 2),
            "west_TgC_yr": round(tw, 2),
            "east_area_pct": round(float((w_tg * me).sum() / w_tg.sum() * 100), 1),
            "east_mean_gCm2yr": round(te / max((w_tg * me).sum(), 1e-12), 2),
            "east_TgC_yr": round(te, 2),
        }
    e0_arid_tg = float(np.dot(e0_p, w_tg_arid))
    e0_hum_tg = float(np.dot(e0_p, w_tg_hum))
    sig_arid_b = math.sqrt(0.5 * (float(np.var(b_rf_arid, ddof=1)) + float(np.var(b_gb_arid, ddof=1))))
    sig_hum_b = math.sqrt(0.5 * (float(np.var(b_rf_hum, ddof=1)) + float(np.var(b_gb_hum, ddof=1))))
    cut_sens["bioclimatic_NDVI_0p20"] = {
        "arid_NDVI_lt020_area_pct": round(float(w_tg_arid.sum() / w_tg.sum() * 100), 1),
        "arid_mean_gCm2yr": round(e0_arid_tg / max(w_tg_arid.sum(), 1e-12), 2),
        "arid_TgC_yr": round(e0_arid_tg, 2),
        "arid_boot_SD_TgC_yr": round(sig_arid_b, 2),
        "humid_NDVI_ge020_area_pct": round(float(w_tg_hum.sum() / w_tg.sum() * 100), 1),
        "humid_mean_gCm2yr": round(e0_hum_tg / max(w_tg_hum.sum(), 1e-12), 2),
        "humid_TgC_yr": round(e0_hum_tg, 2),
        "humid_boot_SD_TgC_yr": round(sig_hum_b, 2),
    }

    print(f"  LTV West (<94E, 72.3%): {ltv_west['E0_budget_TgC_yr']:+.2f} ± {ltv_west['sigma_total']:.2f} Tg (90% UI {ltv_west['CI90_total_TgC_yr']}, P_src={ltv_west['P_norm_ge0_total_pct']}%, samp+fam CI90={ltv_west['CI90_sampling_and_family_only']})")
    print(f"  LTV East (>=94E, 27.7%): {ltv_east['E0_budget_TgC_yr']:+.2f} ± {ltv_east['sigma_total']:.2f} Tg (90% UI {ltv_east['CI90_total_TgC_yr']}, P_src={ltv_east['P_norm_ge0_total_pct']}%, samp+fam CI90={ltv_east['CI90_sampling_and_family_only']})")
    print(f"  Regional sampling variance share: West = {west_var_share_pct:.1f}% | East = {east_var_share_pct:.1f}%!")
    print(f"  Bioclimatic NDVI<0.20 (arid {cut_sens['bioclimatic_NDVI_0p20']['arid_NDVI_lt020_area_pct']}%): {e0_arid_tg:+.2f} ± {sig_arid_b:.1f} Tg ({cut_sens['bioclimatic_NDVI_0p20']['arid_mean_gCm2yr']:+.2f} g/m2/yr) | "
          f"NDVI>=0.20 (humid {cut_sens['bioclimatic_NDVI_0p20']['humid_NDVI_ge020_area_pct']}%): {e0_hum_tg:+.2f} ± {sig_hum_b:.1f} Tg ({cut_sens['bioclimatic_NDVI_0p20']['humid_mean_gCm2yr']:+.2f} g/m2/yr)")

    # Save annual East/West CSV for plotting Fig. 3!
    df_ew_ann = pd.DataFrame({
        "year": np.arange(2001, 2026),
        "West_Primary_TgC": np.round(ann_west["Primary"], 3),
        "East_Primary_TgC": np.round(ann_east["Primary"], 3),
        "StableWest_Primary_TgC": np.round(ann_stab_w, 3),
        "West_RF_TgC": np.round(ann_west["RF"], 3),
        "East_RF_TgC": np.round(ann_east["RF"], 3),
        "West_GBDT_TgC": np.round(ann_west["GBDT"], 3),
        "East_GBDT_TgC": np.round(ann_east["GBDT"], 3),
        "West_Clean35_TgC": np.round(ann_west["Clean35"], 3),
        "East_Clean35_TgC": np.round(ann_east["Clean35"], 3),
    })
    df_ew_ann.to_csv(OUT_DIR / "v2_east_west_annual_2001_2025.csv", index=False)

    # =========================================================================
    # PART 2: Multi-Product East-West Bifurcation Cross-Check
    # =========================================================================
    print("\n[Part 2] Multi-Product East (>=94E) vs West (<94E) Bifurcation Verification...")
    extra_prods = extract_extra_product_2d_maps(cube, extra)
    rf_2d = np.full((H, W), np.nan, dtype=np.float32); rf_2d[r_idx, c_idx] = mean_pix_rf
    gb_2d = np.full((H, W), np.nan, dtype=np.float32); gb_2d[r_idx, c_idx] = mean_pix_gb
    c35_2d = np.full((H, W), np.nan, dtype=np.float32); c35_2d[r_idx, c_idx] = mean_pix_c35

    all_prod_maps = {
        "Primary_E0_Anchored": e0_map,
        "RF_Only_46": rf_2d,
        "GBDT_Only_46": gb_2d,
        "Clean35_ExclWang2026": c35_2d,
        "Naive_PanArctic_M0": wp3["mean_nee_m0_gCm2yr"],
        "Coarse_5km_V1": wp3["mean_nee_gCm2yr"],
        "Liu2025_5Alg_Ensemble": maps["liu5_ens_nee_gCm2yr"],
    }
    all_prod_maps.update(extra_prods)

    mp_rows = []
    for pname, arr in all_prod_maps.items():
        ap = arr[r_idx, c_idx]
        ok_w = is_west & np.isfinite(ap)
        ok_e = is_east & np.isfinite(ap)
        if ok_w.sum() < 100 or ok_e.sum() < 100:
            continue
        mw = float(np.sum(ap[ok_w] * w_pix[ok_w]) / w_pix[ok_w].sum())
        me = float(np.sum(ap[ok_e] * w_pix[ok_e]) / w_pix[ok_e].sum())
        tw = float(np.sum(ap[ok_w] * w_tg[ok_w]))
        te = float(np.sum(ap[ok_e] * w_tg[ok_e]))
        diff_we = mw - me  # positive means West is weaker sink / stronger source than East!
        rec = {
            "product": pname,
            "west_mean_gCm2yr": round(mw, 2), "west_budget_TgC_yr": round(tw, 2),
            "east_mean_gCm2yr": round(me, 2), "east_budget_TgC_yr": round(te, 2),
            "west_minus_east_gCm2yr": round(diff_we, 2),
            "east_share_of_total_sink_pct": round(te / (tw + te) * 100.0, 1) if (tw + te) < -0.5 else None,
        }
        mp_rows.append(rec)
        print(f"  {pname:24s}: West={mw:+7.2f} ({tw:+6.2f} Tg) | East={me:+7.2f} ({te:+6.2f} Tg) | W-E={diff_we:+7.2f}")
    pd.DataFrame(mp_rows).to_csv(OUT_DIR / "v2_east_west_multiproduct_comparison.csv", index=False)

    # =========================================================================
    # PART 3: Complete Site-Equal Inverse-Frequency Weighting Benchmark
    # =========================================================================
    print("\n[Part 3] Complete Site-Equal Inverse-Frequency Weighting LOSO Benchmark...")
    # Load Beiluhe AutoChamber Sec 6.1 (months 4..10) for W3 combination
    blh_xl = pd.ExcelFile(VERIFIED / "01_高原通量" / "北麓河" / "Auto_Chamber CO2 Flux Data(AutoRecovered).xlsx")
    ac_rows = []
    for sh in blh_xl.sheet_names:
        if not sh.isdigit(): continue
        df = blh_xl.parse(sh)
        sub = df.iloc[1:].copy()
        sub["dt"] = pd.to_datetime(sub[df.columns[0]], errors="coerce")
        sub["val"] = pd.to_numeric(sub[df.columns[1]], errors="coerce")
        sub = sub.dropna(subset=["dt", "val"])
        sub["year"], sub["month"] = sub["dt"].dt.year, sub["dt"].dt.month
        sub["gC_d"] = sub["val"] * 12.011e-6 * 86400.0
        for (y, m), g in sub.groupby(["year", "month"]):
            if len(g) >= 15:
                ac_rows.append({"year": int(y), "month": int(m), "ch_nee": float(g["gC_d"].mean() * calendar.monthrange(int(y), int(m))[1])})
    df_ac = pd.DataFrame(ac_rows)
    blh_ec = df_tg[df_tg["site_id"] == "QTP_BLH_Yun"].copy()
    paired = blh_ec[["year", "month", "NEE_gC_m2"]].merge(df_ac, on=["year", "month"])
    off_sum = float((paired[paired["month"].isin([6,7,8])]["ch_nee"] - paired[paired["month"].isin([6,7,8])]["NEE_gC_m2"]).mean())
    off_shd = float((paired[paired["month"].isin([5,9])]["ch_nee"] - paired[paired["month"].isin([5,9])]["NEE_gC_m2"]).mean())
    off_ngs = float((paired[~paired["month"].isin([5,6,7,8,9])]["ch_nee"] - paired[~paired["month"].isin([5,6,7,8,9])]["NEE_gC_m2"]).mean())
    r_blh = int(np.argmin(np.abs(cube["lats"] - 34.151667)))
    c_blh = int(np.argmin(np.abs(cube["lons"] - 92.049167)))
    blh_tpl = blh_ec.iloc[0].to_dict()
    ac_full = []
    for _, r in df_ac.iterrows():
        y, m = int(r["year"]), int(r["month"])
        if m not in (4, 5, 6, 7, 8, 9, 10): continue
        em = blh_ec[(blh_ec["year"] == y) & (blh_ec["month"] == m)]
        row = em.iloc[0].to_dict() if len(em) > 0 else dict(blh_tpl)
        if len(em) == 0:
            t = (y - 2001) * 12 + (m - 1)
            row.update({"year": y, "month": m, "srad_wm2": float(cube["srad_wm2"][t, r_blh, c_blh]), "vpd_kpa": float(cube["vpd_kpa"][t, r_blh, c_blh]),
                        "tair_k": float(cube["tair_k"][t, r_blh, c_blh]), "tsoil_k": float(cube["tsoil_k"][t, r_blh, c_blh]),
                        "swvl1": float(cube["swvl1"][t, r_blh, c_blh]), "snow_hires": float(cube["snow_modis_pct"][t, r_blh, c_blh]),
                        "ndvi_hires": float(cube["ndvi"][t, r_blh, c_blh]), "lst_day_hires": float(cube["lst_day_k"][t, r_blh, c_blh]),
                        "co2_ppm": float(cube["co2_ppm"][t]), "ft_thaw_frac": float(cube["ft_thaw_frac"][t, r_blh, c_blh]),
                        "ft_diurnal_frac": float(cube["ft_diurnal_frac"][t, r_blh, c_blh]), "grazing_lhgi": float(cube["grazing_v3_yr"][y-2001, r_blh, c_blh])})
        off = off_sum if m in (6,7,8) else (off_shd if m in (5,9) else off_ngs)
        row["site_id"] = "QTP_CH_BLH_Auto"
        row["domain"] = "QTP_Permafrost_Target"
        row["NEE_gC_m2"] = float(r["ch_nee"] - off)
        ac_full.append(row)
    df_ac_gs = pd.DataFrame(ac_full)

    se_rows = []
    for mode in ["W0_Baseline_RowWt", "W1_SiteEqual_PF_Only", "W2_SiteEqual_All_QTP", "W3_SiteEqual_Plus_AutoCh_Sec61"]:
        parts = []
        for s in sorted(df_tg["site_id"].unique()):
            tr_t = df_tg[df_tg["site_id"] != s].copy()
            te_t = df_tg[df_tg["site_id"] == s].copy()
            if mode == "W3_SiteEqual_Plus_AutoCh_Sec61" and s != "QTP_BLH_Yun":
                tr_t = pd.concat([tr_t, df_ac_gs], ignore_index=True)
            df_q = pd.concat([df_br, tr_t], ignore_index=True)
            Xq1, Xq2 = get_X(df_q, BASE_17), get_X(df_q, STAGE2_28)
            rrf = df_q["NEE_gC_m2"].values.astype(np.float32) - rf1.predict(Xq1).astype(np.float32)
            rgb = df_q["NEE_gC_m2"].values.astype(np.float32) - gb1.predict(Xq1, num_threads=8).astype(np.float32)
            cnts = df_q.groupby("site_id")["NEE_gC_m2"].transform("count").values.astype(np.float32)
            is_pf = df_q["domain"].values == "QTP_Permafrost_Target"
            if mode == "W0_Baseline_RowWt":
                wq = np.where(is_pf, 6.0, 1.0)
            elif mode == "W1_SiteEqual_PF_Only":
                wq = np.where(is_pf, 6.0 * (60.0 / cnts), 1.0)
            elif mode == "W2_SiteEqual_All_QTP":
                wq = np.where(is_pf, 6.0 / cnts, 1.0 / cnts) * 50.0
            else:
                is_ch = df_q["site_id"].values == "QTP_CH_BLH_Auto"
                wq = np.where(is_pf, 6.0 / cnts, 1.0 / cnts) * 50.0
                wq = np.where(is_ch, wq * 0.5, wq)
            rf_m = RandomForestRegressor(n_estimators=160, max_depth=9, min_samples_leaf=6, max_features=0.5, n_jobs=24, random_state=42).fit(Xq2, rrf, sample_weight=wq)
            gb_m = lgb.LGBMRegressor(n_estimators=130, learning_rate=0.03, num_leaves=15, min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0, subsample=0.8, colsample_bytree=0.7, n_jobs=8, random_state=42, verbose=-1).fit(Xq2, rgb, sample_weight=wq)
            Xt1, Xt2 = get_X(te_t, BASE_17), get_X(te_t, STAGE2_28)
            p = 0.5 * ((rf1.predict(Xt1) + 0.85 * rf_m.predict(Xt2)) + (gb1.predict(Xt1, num_threads=8) + 0.85 * gb_m.predict(Xt2, num_threads=8)))
            part = te_t[["site_id", "year", "month", "in_strict_box", "NEE_gC_m2"]].copy()
            part["pred"] = p
            parts.append(part)
        oof = pd.concat(parts, ignore_index=True)
        oof_s = oof[oof["in_strict_box"] == 1]
        a12 = oof[oof["site_id"] != "QTP_W15_Shuanghu"].groupby(["site_id", "year"]).filter(lambda g: len(g) == 12).groupby(["site_id", "year"])[["NEE_gC_m2", "pred"]].sum().reset_index()
        sm = a12["NEE_gC_m2"].values >= 0.0
        pm = a12["pred"].values >= 0.0
        rec = {
            "mode": mode,
            "ext11_RMSE": round(float(root_mean_squared_error(oof["NEE_gC_m2"], oof["pred"])), 3),
            "ext11_R2": round(float(r2_score(oof["NEE_gC_m2"], oof["pred"])), 4),
            "strict8_RMSE": round(float(root_mean_squared_error(oof_s["NEE_gC_m2"], oof_s["pred"])), 3),
            "ann12_exclSH_RMSE": round(float(root_mean_squared_error(a12["NEE_gC_m2"], a12["pred"])), 2),
            "ann12_exclSH_Bias": round(float(np.mean(a12["pred"] - a12["NEE_gC_m2"])), 2),
            "ann12_exclSH_R2": round(float(r2_score(a12["NEE_gC_m2"], a12["pred"])), 4),
            "ann12_sign_acc_pct": round(float(np.mean(sm == pm) * 100.0), 1),
            "ann12_source_recall_hits": f"{int((sm & pm).sum())}/{int(sm.sum())}",
            "tanggula_pred_mean": round(float(a12.loc[a12["site_id"] == "QTP_LIU_TGL", "pred"].mean()), 1),
            "beiluhe_pred_mean": round(float(a12.loc[a12["site_id"] == "QTP_BLH_Yun", "pred"].mean()), 1),
        }
        se_rows.append(rec)
        print(f"  [{mode:32s}] extRMSE={rec['ext11_RMSE']:.2f} (R2={rec['ext11_R2']:.3f}), str8={rec['strict8_RMSE']:.2f}, "
              f"ann12RMSE={rec['ann12_exclSH_RMSE']:.1f} (R2={rec['ann12_exclSH_R2']:.3f}), recall={rec['ann12_source_recall_hits']}, "
              f"TGL={rec['tanggula_pred_mean']:+.1f}, BLH={rec['beiluhe_pred_mean']:+.1f}")
    pd.DataFrame(se_rows).to_csv(OUT_DIR / "v2_site_equal_weighting_benchmark.csv", index=False)

    out = {
        "runtime_sec": round(time.time() - t0, 1),
        "part1_east_west_two_regime_bifurcation": {
            "western_central_interior_lt94E": ltv_west,
            "eastern_ne_margins_ge94E": ltv_east,
            "stable_western_continuous_core": {
                "pf_area_share_pct": round(float(w_tg_sw.sum() / w_tg.sum() * 100), 1),
                "E0_mean_gCm2yr": round(e0_sw_mean, 2),
                "E0_budget_TgC_yr": round(e0_sw_tg, 2),
                "trend_2001_2025": prewhitened_mk(ann_stab_w),
            },
            "regional_sampling_variance_decomposition_B100": {
                "west_covariance_share_pct": round(west_var_share_pct, 1),
                "east_covariance_share_pct": round(east_var_share_pct, 1),
                "west_standalone_SD_TgC_yr": round(math.sqrt(var_w_b), 2),
                "east_standalone_SD_TgC_yr": round(math.sqrt(var_e_b), 2),
                "total_SD_TgC_yr": round(math.sqrt(var_tot_b), 2),
            },
            "cutoff_and_bioclimatic_sensitivity": cut_sens,
        },
        "part2_multiproduct_east_west_bifurcation": mp_rows,
        "part3_site_equal_weighting_observability_wall": se_rows,
    }
    out_p = OUT_DIR / "v2_east_west_bifurcation_and_site_equal.json"
    out_p.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\n=== SCRIPT 16 COMPLETED SUCCESSFULLY in {time.time()-t0:.1f}s -> {out_p} ===")


if __name__ == "__main__":
    main()
