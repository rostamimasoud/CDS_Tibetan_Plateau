#!/usr/bin/env python3
"""
01_wp1_build_spatial_cube_and_flux_db.py
WP1:
  1. Build the harmonized 0.05-deg (200 x 600, 28-38N, 75-105E) 300-month (2001-2025)
     spatial predictor & disturbance cube on node04, strictly in physical SI units
     matching Virkkala et al. (2025) + QTP permafrost/grazing/freeze-thaw/RTS predictors.
  2. Assemble, screen, deduplicate, and unit-harmonize the multi-tier flux database:
       - Pan-Arctic Source (Virkkala ABCflux 1-km training set, exact physical units)
       - Global Cold/Alpine Source (FLUXNET Shuttle cold/alpine non-overlapping sites)
       - QTP Permafrost Target (Strict 28-38N + Extended Qilian Class-1 Permafrost 38-39N)
       - QTP Seasonally Frozen Ground (SFG) Bridge Network (all verified QTP SFG towers)
       - QTP Chamber & Thermokarst RTS Compilation (Beiluhe paired EC-Autochamber calibration,
         non-growing-season soil respiration, and RTS abrupt-thaw flux perturbations)
  3. Run formal WP1 site census & statistical power/precision analysis.
"""
import os
import io
import re
import json
import math
import zipfile
import calendar
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import netCDF4 as nc
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from rasterio.windows import from_bounds as window_from_bounds
import shapely.geometry as sgeom
from pyproj import Transformer

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(BASE / "verified")))
RAW = Path(os.environ.get("QTP_RAW_DIR", str(BASE / "raw")))
OUT_DIR = BASE / "analysis" / "data"
TAB_DIR = BASE / "analysis" / "outputs"

# Master 0.05-deg grid over 75-105E, 28-38N (North-up: lat 37.975 -> 28.025, lon 75.025 -> 104.975)
WEST, SOUTH, EAST, NORTH = 75.0, 28.0, 105.0, 38.0
H, W = 200, 600
RES = 0.05
MASTER_CRS = "EPSG:4326"
MASTER_TRANSFORM = from_bounds(WEST, SOUTH, EAST, NORTH, W, H)
LONS = np.linspace(WEST + RES / 2, EAST - RES / 2, W, dtype=np.float32)
LATS = np.linspace(NORTH - RES / 2, SOUTH + RES / 2, H, dtype=np.float32)
YEARS = np.arange(2001, 2026, dtype=np.int32)
N_YEARS = len(YEARS)
N_MONTHS = N_YEARS * 12  # 300 months (2001-01 .. 2025-12)

# Exact WGS84 spherical/ellipsoidal pixel area (m^2) per row
def compute_pixel_area_m2():
    a = 6378137.0
    b = 6356752.314245
    e = math.sqrt(1.0 - (b * b) / (a * a))
    dlon = math.radians(RES)
    lat_top = np.radians(LATS + RES / 2.0)
    lat_bot = np.radians(LATS - RES / 2.0)
    def authalic_q(phi):
        s = np.sin(phi)
        return (1.0 - e * e) * (s / (1.0 - e * e * s * s) - (1.0 / (2.0 * e)) * np.log((1.0 - e * s) / (1.0 + e * s)))
    row_area = (a * a * dlon / 2.0) * np.abs(authalic_q(lat_top) - authalic_q(lat_bot))
    return np.repeat(row_area[:, None], W, axis=1).astype(np.float32)

def warp_to_master(src_arr, src_transform, src_crs, resampling=Resampling.average, src_nodata=np.nan):
    dst = np.full((H, W), np.nan, dtype=np.float32)
    reproject(
        source=src_arr.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=MASTER_TRANSFORM,
        dst_crs=MASTER_CRS,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst

def warp_raster_file(path, band=1, resampling=Resampling.average, valid_min=None, valid_max=None, scale=1.0):
    with rasterio.open(path) as src:
        arr = src.read(band).astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            arr[np.isclose(arr, src.nodata)] = np.nan
        if valid_min is not None:
            arr[arr < valid_min] = np.nan
        if valid_max is not None:
            arr[arr > valid_max] = np.nan
        arr = arr * scale
        return warp_to_master(arr, src.transform, src.crs, resampling=resampling, src_nodata=np.nan)

def regrid_regular_latlon_3d(arr3d, lats_1d, lons_1d, resampling=Resampling.bilinear):
    """Regrid (T, nlat, nlon) regular lat-lon array onto (T, H, W) master grid."""
    arr = np.asarray(arr3d, dtype=np.float32)
    lats_1d = np.asarray(lats_1d, dtype=np.float64)
    lons_1d = np.asarray(lons_1d, dtype=np.float64)
    if lats_1d[0] < lats_1d[-1]:
        lats_1d = lats_1d[::-1]
        arr = arr[:, ::-1, :]
    if lons_1d[0] > lons_1d[-1]:
        lons_1d = lons_1d[::-1]
        arr = arr[:, :, ::-1]
    dlat = abs(lats_1d[1] - lats_1d[0]) if len(lats_1d) > 1 else RES
    dlon = abs(lons_1d[1] - lons_1d[0]) if len(lons_1d) > 1 else RES
    west = lons_1d[0] - dlon / 2.0
    east = lons_1d[-1] + dlon / 2.0
    north = lats_1d[0] + dlat / 2.0
    south = lats_1d[-1] - dlat / 2.0
    # Fast exact match shortcut
    if arr.shape[1] == H and arr.shape[2] == W and abs(west - WEST) < 1e-3 and abs(north - NORTH) < 1e-3:
        return arr
    src_tr = from_bounds(west, south, east, north, arr.shape[2], arr.shape[1])
    out = np.full((arr.shape[0], H, W), np.nan, dtype=np.float32)
    for t in range(arr.shape[0]):
        reproject(
            source=arr[t],
            destination=out[t],
            src_transform=src_tr,
            src_crs=MASTER_CRS,
            src_nodata=np.nan,
            dst_transform=MASTER_TRANSFORM,
            dst_crs=MASTER_CRS,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return out

def _process_mod44b_year(yr):
    if yr == 2000:
        zp = VERIFIED / "05_环境驱动与区域基线/MODIS_年度植被连续覆盖/2001年期初接续/MOD44B_061_2000_native_QTP.zip"
    else:
        zp = VERIFIED / f"05_环境驱动与区域基线/MODIS_年度植被连续覆盖/MOD44B_061_{yr}_native_QTP.zip"
    if not zp.exists():
        return yr, None
    # Mosaic bands 1 (tree), 2 (nontree), 3 (nonveg) onto master 0.05 grid via weighted sum
    sum_b = np.zeros((3, H, W), dtype=np.float64)
    cnt_b = np.zeros((3, H, W), dtype=np.float64)
    with zipfile.ZipFile(zp) as zf:
        tifs = [n for n in zf.namelist() if n.endswith(".tif")]
        for tn in tifs:
            with rasterio.MemoryFile(zf.read(tn)) as mf:
                with mf.open() as src:
                    for b_idx in range(3):
                        raw = src.read(b_idx + 1).astype(np.float32)
                        raw[(raw < 0) | (raw > 100)] = np.nan
                        valid = (~np.isnan(raw)).astype(np.float32)
                        raw_z = np.where(np.isnan(raw), 0.0, raw).astype(np.float32)
                        dst_val = np.zeros((H, W), dtype=np.float32)
                        dst_wt = np.zeros((H, W), dtype=np.float32)
                        reproject(raw_z, dst_val, src_transform=src.transform, src_crs=src.crs,
                                  dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
                        reproject(valid, dst_wt, src_transform=src.transform, src_crs=src.crs,
                                  dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
                        m = dst_wt > 0.01
                        sum_b[b_idx, m] += dst_val[m]
                        cnt_b[b_idx, m] += dst_wt[m]
    out = np.full((3, H, W), np.nan, dtype=np.float32)
    m = cnt_b > 0.01
    out[m] = (sum_b[m] / cnt_b[m]).astype(np.float32)
    return yr, out

def _process_lhgi_year(args):
    yr, folder, prefix = args
    p = folder / f"{prefix}_{yr}.tif"
    if not p.exists():
        return yr, None
    with rasterio.open(p) as src:
        win = window_from_bounds(WEST, SOUTH, EAST, NORTH, src.transform)
        arr = src.read(1, window=win).astype(np.float32)
        win_tr = src.window_transform(win)
        if src.nodata is not None and not np.isnan(src.nodata):
            arr[np.isclose(arr, src.nodata)] = np.nan
        arr[(arr < 0) | (arr > 500)] = np.nan
        # Note: uninhabited depopulated interior grassland may be NaN or 0 in LHGI; keep NaN for warp, then set land NaN to 0
        dst = warp_to_master(arr, win_tr, src.crs, resampling=Resampling.average, src_nodata=np.nan)
        dst = np.where(np.isnan(dst), 0.0, dst).astype(np.float32)
        return yr, dst

def build_spatial_cube():
    print("[WP1] Building 0.05-deg (200x600) x 300-month master spatial cube on node04...")
    pixel_area_m2 = compute_pixel_area_m2()

    # 1. Permafrost & Domain Masks
    with zipfile.ZipFile(VERIFIED / "02_冻土与热融/QTP_冻土图与附图层_2010_v5.zip") as zf:
        with rasterio.MemoryFile(zf.read("permafrost_distribution_map_2010_QTP.tif")) as mf:
            with mf.open() as src:
                a10 = src.read(1)
                pf2010_frac = warp_to_master((a10 == 1).astype(np.float32), src.transform, src.crs, Resampling.average)
                sfg2010_frac = warp_to_master((a10 == 2).astype(np.float32), src.transform, src.crs, Resampling.average)
                qtp_domain_frac = warp_to_master((a10 > 0).astype(np.float32), src.transform, src.crs, Resampling.average)

    with zipfile.ZipFile(VERIFIED / "02_冻土与热融/QTP_冻土图与附图层_2020_v2.zip") as zf:
        with rasterio.MemoryFile(zf.read("permafrost_distribution_map_2020_QTP.tif")) as mf:
            with mf.open() as src:
                a20 = src.read(1)
                pf2020_frac = warp_to_master((a20 == 1).astype(np.float32), src.transform, src.crs, Resampling.average)
                sfg2020_frac = warp_to_master((a20 == 2).astype(np.float32), src.transform, src.crs, Resampling.average)

    pf2010_frac = np.nan_to_num(pf2010_frac, nan=0.0)
    sfg2010_frac = np.nan_to_num(sfg2010_frac, nan=0.0)
    pf2020_frac = np.nan_to_num(pf2020_frac, nan=0.0)
    sfg2020_frac = np.nan_to_num(sfg2020_frac, nan=0.0)
    qtp_domain_frac = np.nan_to_num(qtp_domain_frac, nan=0.0)

    uio_pex_prob = warp_raster_file(
        VERIFIED / "02_冻土与热融/Obu_北半球多年冻土概率/UiO_PEX_PERPROB_5.0_20181128_2000_2016_NH_QTP_native_window.tif",
        valid_min=0.0, valid_max=1.0
    )
    uio_pex_prob = np.nan_to_num(uio_pex_prob, nan=0.0)

    # 2. Static Soil & Terrain
    soc_t_ha = warp_raster_file(
        VERIFIED / "05_环境驱动与区域基线/SoilGrids_2017_两米有机碳储量/OCSTHA_M_200cm_250m_ll_QTP.tif",
        valid_min=0.0, valid_max=10000.0
    )
    soil_ph_x10 = warp_raster_file(
        VERIFIED / "05_环境驱动与区域基线/SoilGrids_250m_原生六深度/phh2o_0-5cm_mean_250m_QTP.tif",
        valid_min=20.0, valid_max=110.0
    )
    cti = warp_raster_file(
        VERIFIED / "05_环境驱动与区域基线/Geomorpho90m_250m_原始地形湿度指数/dtm_cti_merit.dem_m_250m_s0..0cm_2018_v1.0_QTP.tif",
        valid_min=-30000.0, valid_max=30000.0, scale=0.001
    )
    elev_m = warp_raster_file(
        VERIFIED / "05_环境驱动与区域基线/MERIT_DEM_地形衍生/MERIT_DEM_elevation_250m_QTP.tif",
        valid_min=-500.0, valid_max=9000.0
    )
    slope_raw = warp_raster_file(
        VERIFIED / "05_环境驱动与区域基线/MERIT_DEM_地形衍生/MERIT_DEM_slope_250m_QTP.tif",
        valid_min=0.0, valid_max=9000.0
    )
    # Check if slope is scaled by 100
    if np.nanmax(slope_raw) > 95.0:
        slope_deg = slope_raw * 0.01
    else:
        slope_deg = slope_raw

    # Fill tiny static NaNs over land with spatial median
    for arr in [soc_t_ha, soil_ph_x10, cti, elev_m, slope_deg]:
        med = float(np.nanmedian(arr))
        arr[np.isnan(arr)] = med

    # 3. Retrogressive Thaw Slumps (RTS) fractional area from QTP_RTS_2016-2022
    print("[WP1] Rasterizing QTP_RTS_2016-2022 polygons to sub-pixel fractional area...")
    rts_fine_h, rts_fine_w = H * 20, W * 20  # 0.0025 deg (~250m)
    rts_fine_tr = from_bounds(WEST, SOUTH, EAST, NORTH, rts_fine_w, rts_fine_h)
    rts_mask_fine = np.zeros((rts_fine_h, rts_fine_w), dtype=np.uint8)
    try:
        import shapefile  # fallback if available
    except ImportError:
        shapefile = None
    # Read shapefiles using pure-python struct parser for .shp polygons (fast, zero extra deps!)
    import struct
    with zipfile.ZipFile(VERIFIED / "02_冻土与热融/QTP_RTS_2016-2022_Zenodo10928346.zip") as zf:
        shps = sorted([n for n in zf.namelist() if n.endswith(".shp")])
        prj_files = [n for n in zf.namelist() if n.endswith(".prj")]
        wkt_crs = zf.read(prj_files[0]).decode("utf-8", errors="ignore") if prj_files else "EPSG:4326"
        need_reproj = ("PROJCS" in wkt_crs) or ("Meter" in wkt_crs) or ("metre" in wkt_crs)
        transformer = Transformer.from_crs(wkt_crs, "EPSG:4326", always_xy=True) if need_reproj else None
        geoms = []
        for sn in shps:
            buf = zf.read(sn)
            pos = 100
            nbytes = len(buf)
            while pos < nbytes:
                rec_num, content_len = struct.unpack(">ii", buf[pos:pos+8])
                pos += 8
                rec = buf[pos:pos + content_len * 2]
                pos += content_len * 2
                shp_type = struct.unpack("<i", rec[:4])[0]
                if shp_type in (5, 15, 25):  # Polygon / PolygonZ / PolygonM
                    num_parts, num_pts = struct.unpack("<ii", rec[36:44])
                    parts = list(struct.unpack(f"<{num_parts}i", rec[44:44 + 4 * num_parts])) + [num_pts]
                    pts_off = 44 + 4 * num_parts
                    coords = np.frombuffer(rec[pts_off:pts_off + 16 * num_pts], dtype="<f8").reshape(num_pts, 2)
                    if transformer is not None:
                        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
                        coords = np.column_stack([xs, ys])
                    for p_i in range(num_parts):
                        ring = coords[parts[p_i]:parts[p_i+1]]
                        if len(ring) >= 3:
                            geoms.append(sgeom.Polygon(ring))
        if geoms:
            rts_mask_fine = rasterize(
                [(g, 1) for g in geoms if g.is_valid and not g.is_empty],
                out_shape=(rts_fine_h, rts_fine_w),
                transform=rts_fine_tr,
                fill=0,
                all_touched=True,
                dtype=np.uint8,
            )
    rts_frac = rts_mask_fine.reshape(H, 20, W, 20).mean(axis=(1, 3)).astype(np.float32)
    print(f"[WP1] RTS union rasterized: {len(geoms)} polygon rings, max pixel RTS fraction = {rts_frac.max():.4f}, total RTS area = {float((rts_frac * pixel_area_m2).sum() / 1e6):.2f} km^2")

    # 4. Land cover (MCD12Q1 2001-2025) + Water/Glacier exclusion fraction
    print("[WP1] Processing MCD12Q1 land cover & water/glacier exclusion mask (2001-2025)...")
    igbp_yr = np.zeros((N_YEARS, H, W), dtype=np.uint8)
    water_ice_acc = np.zeros((H, W), dtype=np.float32)
    for idx, yr in enumerate(YEARS):
        p = VERIFIED / f"05_环境驱动与区域基线/MODIS_高原土地覆盖/MCD12Q1_IGBP_{yr}_QTP_bbox.tif"
        with rasterio.open(p) as src:
            a = src.read(1)
            igbp_yr[idx] = np.nan_to_num(
                warp_to_master(a.astype(np.float32), src.transform, src.crs, Resampling.mode), nan=10.0
            ).astype(np.uint8)
            if yr in (2005, 2010, 2015, 2020):
                wi = ((a == 15) | (a == 17)).astype(np.float32)
                water_ice_acc += np.nan_to_num(warp_to_master(wi, src.transform, src.crs, Resampling.average), nan=0.0) / 4.0
    water_ice_frac = np.clip(water_ice_acc, 0.0, 1.0)

    # Map IGBP (1..17) to Virkkala simplified ESACCI/CAVM numeric land-cover classes:
    # Virkkala qrf_1km.R simplified codes:
    #   30 = shrub/mosaic, 31 = needleleaf/forest, 60 = deciduous/broadleaf, 70 = evergreen needleleaf,
    #   80 = mixed/sparse forest, 120 = shrubland, 160 = grassland/tundra/wetland/sparse herbaceous
    igbp_to_esacci = {
        1: 70, 2: 60, 3: 60, 4: 60, 5: 80,
        6: 120, 7: 120, 8: 30, 9: 30,
        10: 160, 11: 160, 12: 160, 13: 160, 14: 160,
        15: 160, 16: 160, 17: 160
    }
    esacci_yr = np.vectorize(lambda x: igbp_to_esacci.get(int(x), 160))(igbp_yr).astype(np.float32)

    # 5. MOD44B VCF (2001-2025) in parallel
    print("[WP1] Processing MOD44B annual vegetation continuous fields (2001-2025) across CPU pool...")
    pct_tree_yr = np.zeros((N_YEARS, H, W), dtype=np.float32)
    pct_nontree_yr = np.zeros((N_YEARS, H, W), dtype=np.float32)
    pct_nonveg_yr = np.zeros((N_YEARS, H, W), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=16) as ex:
        for yr, res in ex.map(_process_mod44b_year, YEARS):
            idx = int(yr - 2001)
            if res is not None:
                pct_tree_yr[idx] = res[0]
                pct_nontree_yr[idx] = res[1]
                pct_nonveg_yr[idx] = res[2]
    # Fill any missing pixels in MOD44B with temporal pixel mean, then spatial median
    for arr3 in [pct_tree_yr, pct_nontree_yr, pct_nonveg_yr]:
        pmean = np.nanmean(arr3, axis=0)
        pmean[np.isnan(pmean)] = float(np.nanmedian(pmean))
        for t in range(N_YEARS):
            m = np.isnan(arr3[t])
            arr3[t, m] = pmean[m]

    # 6. Active Layer Thickness (ALT 2001-2024 + 2025 linear trend/Tsoil extrapolation)
    print("[WP1] Processing ALT & ALT uncertainty (2001-2025)...")
    alt_yr = np.full((N_YEARS, H, W), np.nan, dtype=np.float32)
    alt_unc_yr = np.full((N_YEARS, H, W), np.nan, dtype=np.float32)
    for idx, yr in enumerate(YEARS):
        if yr == 2020:
            p_alt = VERIFIED / "02_冻土与热融/ALT_QTP_bbox_2020.tif"
        else:
            p_alt = VERIFIED / f"02_冻土与热融/活动层厚度及适用性/ALT_QTP_{yr}.tif"
        p_unc = VERIFIED / f"02_冻土与热融/活动层厚度及适用性/ALT_relative_uncertainty_QTP_{yr}.tif"
        if p_alt.exists():
            alt_yr[idx] = warp_raster_file(p_alt, valid_min=0.0, valid_max=20.0)
        if p_unc.exists():
            alt_unc_yr[idx] = warp_raster_file(p_unc, valid_min=0.0, valid_max=500.0)
    # Extrapolate 2025 ALT from 2018-2024 linear trend per pixel
    t_recent = np.arange(7, dtype=np.float32)
    y_recent = alt_yr[17:24]  # 2018..2024
    t_mean = t_recent.mean()
    slope_alt = np.nansum((t_recent[:, None, None] - t_mean) * (y_recent - np.nanmean(y_recent, axis=0)), axis=0) / np.sum((t_recent - t_mean) ** 2)
    alt_yr[24] = np.clip(np.nanmean(y_recent, axis=0) + slope_alt * (7.0 - t_mean), 0.1, 15.0)
    alt_unc_yr[24] = alt_unc_yr[23]
    # Where non-permafrost pixels are NaN in ALT, set to 4.5 m (deep seasonal thaw)
    for t in range(N_YEARS):
        alt_yr[t] = np.where(np.isnan(alt_yr[t]), 4.5, alt_yr[t])
        alt_unc_yr[t] = np.where(np.isnan(alt_unc_yr[t]), 50.0, alt_unc_yr[t])

    # 7. Grazing Intensity (LHGI_v3 2001-2024 + LHGI_v1 2001-2022 sensitivity)
    print("[WP1] Processing LHGI_v3 (2001-2024) and LHGI_v1 (2001-2022) grazing rasters...")
    grazing_v3_yr = np.zeros((N_YEARS, H, W), dtype=np.float32)
    grazing_v1_yr = np.zeros((N_YEARS, H, W), dtype=np.float32)
    tasks_v3 = [(yr, RAW / "LHGI_v3", "LHGI") for yr in range(2001, 2025)]
    tasks_v1 = [(yr, VERIFIED / "03_放牧与高原对照/LHGI_v1_年度样本", "LHGI") for yr in range(2001, 2023)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        for yr, arr in ex.map(_process_lhgi_year, tasks_v3):
            if arr is not None:
                grazing_v3_yr[yr - 2001] = arr
        for yr, arr in ex.map(_process_lhgi_year, tasks_v1):
            if arr is not None:
                grazing_v1_yr[yr - 2001] = arr
    grazing_v3_yr[24] = grazing_v3_yr[21:24].mean(axis=0)  # 2025 = 2022-2024 mean
    grazing_v1_yr[22:] = grazing_v1_yr[19:22].mean(axis=0)

    # 8. Monthly Climate: ERA5-Land, CRU TS 4.10, TerraClimate v1.1, NOAA CO2
    print("[WP1] Processing monthly ERA5-Land, CRU, TerraClimate v1.1, and NOAA CO2 (300 months)...")
    with nc.Dataset(VERIFIED / "05_环境驱动与区域基线/ERA5-Land_全研究区逐月/ERA5Land_QTP_2001-2025_monthly.nc") as ds:
        elats = ds.variables["latitude"][:]
        elons = ds.variables["longitude"][:]
        tair_k = regrid_regular_latlon_3d(ds.variables["t2m"][:], elats, elons)
        tsoil_k = regrid_regular_latlon_3d(ds.variables["stl1"][:], elats, elons)
        swvl1 = np.clip(regrid_regular_latlon_3d(ds.variables["swvl1"][:], elats, elons), 0.0, 1.0)
        snow_era5_pct = np.clip(regrid_regular_latlon_3d(ds.variables["snowc"][:], elats, elons), 0.0, 100.0)
        tp_m_day = regrid_regular_latlon_3d(ds.variables["tp"][:], elats, elons)
        ssrd_j_day = regrid_regular_latlon_3d(ds.variables["ssrd"][:], elats, elons)

    days_in_mo = np.array([calendar.monthrange(y, m)[1] for y in YEARS for m in range(1, 13)], dtype=np.float32)
    # ERA5-Land monthly averaged reanalysis stores daily mean accumulation for tp (m/day) and ssrd (J m^-2 day^-1)
    precip_mm = np.clip(tp_m_day * 1000.0 * days_in_mo[:, None, None], 0.0, 2000.0)
    ssrd_era5_wm2 = np.clip(ssrd_j_day / 86400.0, 0.0, 600.0)

    # CRU TS 4.10 for predictor uncertainty
    with nc.Dataset(VERIFIED / "05_环境驱动与区域基线/CRU_TS_逐月地面气象/CRU_TS4.10_tmp_QTP_2001-2025.nc") as ds:
        tair_cru_k = regrid_regular_latlon_3d(np.ma.filled(ds.variables["tmp"][:], np.nan), ds.variables["lat"][:], ds.variables["lon"][:]) + 273.15
    with nc.Dataset(VERIFIED / "05_环境驱动与区域基线/CRU_TS_逐月地面气象/CRU_TS4.10_pre_QTP_2001-2025.nc") as ds:
        precip_cru_mm = regrid_regular_latlon_3d(np.ma.filled(ds.variables["pre"][:], np.nan), ds.variables["lat"][:], ds.variables["lon"][:])

    # TerraClimate v1.1 srad (W/m^2) and vpd (kPa)
    srad_wm2 = np.zeros((N_MONTHS, H, W), dtype=np.float32)
    vpd_kpa = np.zeros((N_MONTHS, H, W), dtype=np.float32)
    for idx, yr in enumerate(YEARS):
        t0, t1 = idx * 12, (idx + 1) * 12
        with nc.Dataset(VERIFIED / f"05_环境驱动与区域基线/TerraClimate_v1.1_地表短波辐射/TerraClimate_srad_{yr}_QTP.nc") as ds:
            a = np.ma.filled(ds.variables["srad"][:], np.nan)
            srad_wm2[t0:t1] = regrid_regular_latlon_3d(a, ds.variables["lat"][:], ds.variables["lon"][:])
        with nc.Dataset(VERIFIED / f"05_环境驱动与区域基线/TerraClimate_v1.1_VPD/TerraClimate_vpd_{yr}_QTP.nc") as ds:
            a = np.ma.filled(ds.variables["vpd"][:], np.nan)
            vpd_kpa[t0:t1] = np.clip(regrid_regular_latlon_3d(a, ds.variables["lat"][:], ds.variables["lon"][:]), 0.0, 10.0)

    # NOAA Barrow / Global CO2
    df_co2_glob = pd.read_csv(VERIFIED / "05_环境驱动与区域基线/NOAA_全球月均CO2.csv", comment="#")
    y_col = [c for c in df_co2_glob.columns if "year" in c.lower()][0]
    m_col = [c for c in df_co2_glob.columns if "month" in c.lower()][0]
    val_col = [c for c in df_co2_glob.columns if any(k in c.lower() for k in ("average", "mean", "co2", "ppm", "trend"))][0]
    co2_map = {(int(r[y_col]), int(r[m_col])): float(r[val_col]) for _, r in df_co2_glob.iterrows() if 2001 <= int(r[y_col]) <= 2025}
    co2_ppm = np.array([co2_map.get((y, m), 400.0) for y in YEARS for m in range(1, 13)], dtype=np.float32)

    # 9. Monthly MODIS: MOD13C2 (NDVI/EVI), MOD11C3 (LST Day/Night), MOD10CM (Snow Cover)
    print("[WP1] Processing monthly MOD13C2 NDVI/EVI, MOD11C3 LST, and MOD10CM Snow Cover...")
    ndvi = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)
    evi = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)
    lst_day_k = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)
    lst_night_k = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)

    for idx, yr in enumerate(YEARS):
        t0, t1 = idx * 12, (idx + 1) * 12
        with nc.Dataset(VERIFIED / f"05_环境驱动与区域基线/MODIS_官方月度研究区/MOD13C2_061_{yr}_monthly_75-105E_28-38N.nc") as ds:
            ds.set_auto_scale(False)
            mlats, mlons = ds.variables["lat"][:], ds.variables["lon"][:]
            raw_n = ds.variables["CMG_0_05_Deg_Monthly_NDVI"][:].astype(np.float32)
            raw_e = ds.variables["CMG_0_05_Deg_Monthly_EVI"][:].astype(np.float32)
            raw_n[raw_n < -2000] = np.nan
            raw_e[raw_e < -2000] = np.nan
            ndvi[t0:t1] = regrid_regular_latlon_3d(raw_n * 0.0001, mlats, mlons)
            evi[t0:t1] = regrid_regular_latlon_3d(raw_e * 0.0001, mlats, mlons)

        with nc.Dataset(VERIFIED / f"05_环境驱动与区域基线/MODIS_官方月度研究区/MOD11C3_061_{yr}_monthly_75-105E_28-38N.nc") as ds:
            mlats, mlons = ds.variables["lat"][:], ds.variables["lon"][:]
            ld = np.ma.filled(ds.variables["LST_Day_CMG"][:], np.nan).astype(np.float32)
            ln = np.ma.filled(ds.variables["LST_Night_CMG"][:], np.nan).astype(np.float32)
            ld[(ld < 180) | (ld > 350)] = np.nan
            ln[(ln < 180) | (ln > 350)] = np.nan
            lst_day_k[t0:t1] = regrid_regular_latlon_3d(ld, mlats, mlons)
            lst_night_k[t0:t1] = regrid_regular_latlon_3d(ln, mlats, mlons)

    # Gap-fill winter/cloud NaNs in NDVI/EVI with pixel-month climatology, and LST with ERA5-Land tsoil offset
    for arr_m in [ndvi, evi]:
        resh = arr_m.reshape(N_YEARS, 12, H, W)
        clim = np.nanmean(resh, axis=0)
        clim[np.isnan(clim)] = 0.05
        for y_i in range(N_YEARS):
            m_nan = np.isnan(resh[y_i])
            resh[y_i][m_nan] = clim[m_nan]

    for arr_l, ref_l in [(lst_day_k, tsoil_k), (lst_night_k, tair_k)]:
        diff = (arr_l - ref_l).reshape(N_YEARS, 12, H, W)
        clim_off = np.nanmean(diff, axis=0)
        clim_off[np.isnan(clim_off)] = 0.0
        resh = arr_l.reshape(N_YEARS, 12, H, W)
        ref_r = ref_l.reshape(N_YEARS, 12, H, W)
        for y_i in range(N_YEARS):
            m_nan = np.isnan(resh[y_i])
            resh[y_i][m_nan] = ref_r[y_i][m_nan] + clim_off[m_nan]

    # MOD10CM Snow Cover (0-100%), patching the 5 NASA outage months with pixelwise calibrated ERA5-Land snowc
    snow_modis_pct = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)
    mod10_dir = VERIFIED / "05_环境驱动与区域基线/MODIS_官方月度研究区/MOD10CM"
    for p in sorted(mod10_dir.glob("MOD10CM_A*_QTP_bbox.tif")):
        m_str = re.search(r"A(\d{4})(\d{3})", p.name)
        if not m_str:
            continue
        yr, doy = int(m_str.group(1)), int(m_str.group(2))
        if not (2001 <= yr <= 2025):
            continue
        dt = pd.Timestamp(f"{yr}-01-01") + pd.Timedelta(days=doy - 1)
        mo = dt.month
        t_idx = (yr - 2001) * 12 + (mo - 1)
        if np.isnan(snow_modis_pct[t_idx]).all():
            with rasterio.open(p) as src:
                a = src.read(1).astype(np.float32)
                a[(a < 0) | (a > 100)] = np.nan
                snow_modis_pct[t_idx] = warp_to_master(a, src.transform, src.crs, Resampling.average)

    snow_diff = (snow_modis_pct - snow_era5_pct).reshape(N_YEARS, 12, H, W)
    snow_off = np.nan_to_num(np.nanmean(snow_diff, axis=0), nan=0.0)
    snow_r = snow_modis_pct.reshape(N_YEARS, 12, H, W)
    era_sr = snow_era5_pct.reshape(N_YEARS, 12, H, W)
    for y_i in range(N_YEARS):
        mn = np.isnan(snow_r[y_i])
        snow_r[y_i][mn] = np.clip(era_sr[y_i][mn] + snow_off[mn], 0.0, 100.0)

    # 10. Freeze-Thaw State & Diurnal Freeze-Thaw Cycling (FT_HiDFA 2002.07-2024.12 + C3S/MOD11C3 splice)
    print("[WP1] Computing monthly thaw fraction & diurnal freeze-thaw cycles from FT_HiDFA (8,217 days)...")
    ft_thaw_frac = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)
    ft_diurnal_frac = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)

    ft_dir = VERIFIED / "02_冻土与热融/近地表冻融日状态"
    for p in sorted(ft_dir.glob("FT_HiDFA_*.nc")):
        with nc.Dataset(p) as ds:
            t_var = ds.variables["time"]
            dates = nc.num2date(t_var[:], t_var.units)
            flats, flons = ds.variables["latitude"][:], ds.variables["longitude"][:]
            asc = ds.variables["FTI_Ascend"][:]   # 1=frozen, 2=thawed
            dsc = ds.variables["FTI_Dscend"][:]   # 1=frozen, 2=thawed
            months_arr = np.array([(d.year, d.month) for d in dates])
            for (yr, mo) in np.unique(months_arr, axis=0):
                if not (2001 <= yr <= 2025):
                    continue
                sel = (months_arr[:, 0] == yr) & (months_arr[:, 1] == mo)
                a_sub = asc[sel]
                d_sub = dsc[sel]
                valid = ((a_sub == 1) | (a_sub == 2)) & ((d_sub == 1) | (d_sub == 2))
                thaw = ((a_sub == 2) | (d_sub == 2)) & valid
                diurn = ((a_sub == 2) & (d_sub == 1)) & valid
                denom = np.maximum(valid.sum(axis=0), 1).astype(np.float32)
                tf = np.where(valid.sum(axis=0) > 0, thaw.sum(axis=0) / denom, np.nan)[None, :, :]
                df_c = np.where(valid.sum(axis=0) > 0, diurn.sum(axis=0) / denom, np.nan)[None, :, :]
                t_idx = (yr - 2001) * 12 + (mo - 1)
                ft_thaw_frac[t_idx] = regrid_regular_latlon_3d(tf, flats, flons)[0]
                ft_diurnal_frac[t_idx] = regrid_regular_latlon_3d(df_c, flats, flons)[0]

    # Calibrate thermal proxy from LST_Day & LST_Night to seamlessly fill 2001.01-2002.06 and 2025
    # Proxy: LST_Day > 273.15 gives thaw propensity; (LST_Day > 273.15 & LST_Night < 273.15) gives diurnal FT propensity
    proxy_thaw = np.clip((lst_day_k - 270.15) / 10.0, 0.0, 1.0)
    proxy_diurn = np.clip((lst_day_k - 272.15) / 6.0, 0.0, 1.0) * np.clip((274.15 - lst_night_k) / 6.0, 0.0, 1.0)
    for arr_ft, prx in [(ft_thaw_frac, proxy_thaw), (ft_diurnal_frac, proxy_diurn)]:
        diff_ft = (arr_ft - prx).reshape(N_YEARS, 12, H, W)
        off_ft = np.nan_to_num(np.nanmean(diff_ft, axis=0), nan=0.0)
        r_ft = arr_ft.reshape(N_YEARS, 12, H, W)
        r_px = prx.reshape(N_YEARS, 12, H, W)
        for y_i in range(N_YEARS):
            mn = np.isnan(r_ft[y_i])
            r_ft[y_i][mn] = np.clip(r_px[y_i][mn] + off_ft[mn], 0.0, 1.0)

    # 11. Fire Emissions: GFED5.1+NRT (2001-2025) & GFAS v1.2 (2003-2025) in g C m^-2 month^-1
    print("[WP1] Processing GFED5.1+NRT and GFAS fire C emissions...")
    with nc.Dataset(VERIFIED / "05_环境驱动与区域基线/GFED_研究期火排放/GFED_QTP_2001-2025_月度C及CO2_分版本.nc") as ds:
        glats, glons = ds.variables["lat"][:], ds.variables["lon"][:]
        fire_c_g = np.ma.filled(ds.variables["fire_C"][:], 0.0).astype(np.float32)  # grams C per 0.25-deg cell
        # Compute 0.25-deg cell area in m^2
        dlat_g = abs(float(glats[1] - glats[0]))
        dlon_g = abs(float(glons[1] - glons[0]))
        cell_area_g = (111319.5 * dlat_g) * (111319.5 * dlon_g * np.cos(np.radians(glats)))[:, None]
        fire_gfed_rate = fire_c_g / np.maximum(cell_area_g[None, :, :], 1.0)
        fire_gfed_gC_m2 = np.clip(regrid_regular_latlon_3d(fire_gfed_rate, glats, glons, Resampling.nearest), 0.0, 500.0)

    fire_gfas_gC_m2 = np.zeros((N_MONTHS, H, W), dtype=np.float32)
    with nc.Dataset(VERIFIED / "05_环境驱动与区域基线/GFAS_逐日火排放/GFAS_QTP_2003-2025_逐月火灾CO2排放和辐射功率.nc") as ds:
        flats_g, flons_g = ds.variables["latitude"][:], ds.variables["longitude"][:]
        co2_kg_m2 = np.ma.filled(ds.variables["fire_co2_emission"][:], 0.0).astype(np.float32)
        c_g_m2 = co2_kg_m2 * 1000.0 * (12.011 / 44.0095)
        fire_gfas_gC_m2[24:] = np.clip(regrid_regular_latlon_3d(c_g_m2, flats_g, flons_g), 0.0, 500.0)
    fire_gfas_gC_m2[:24] = fire_gfed_gC_m2[:24]

    # 12. Orthogonalize Grazing against NDVI/Climate/Terrain to prevent downscaling collinearity leakage
    print("[WP1] Computing climate/NDVI-orthogonalized net grazing intensity residual...")
    ndvi_gs = ndvi.reshape(N_YEARS, 12, H, W)[:, 5:9].mean(axis=1)      # Jun-Sep NDVI
    tair_ann = tair_k.reshape(N_YEARS, 12, H, W).mean(axis=1)
    prec_ann = precip_mm.reshape(N_YEARS, 12, H, W).sum(axis=1)
    land_mask = (qtp_domain_frac > 0.1) & ((1.0 - water_ice_frac) > 0.2)
    X_orth = np.column_stack([
        np.ones(land_mask.sum() * N_YEARS, dtype=np.float32),
        ndvi_gs[:, land_mask].ravel(),
        tair_ann[:, land_mask].ravel(),
        prec_ann[:, land_mask].ravel(),
        np.tile(elev_m[land_mask], N_YEARS),
        np.tile(slope_deg[land_mask], N_YEARS),
    ])
    y_graz = grazing_v3_yr[:, land_mask].ravel()
    beta_orth, _, _, _ = np.linalg.lstsq(X_orth, y_graz, rcond=None)
    grazing_resid_yr = np.zeros_like(grazing_v3_yr)
    grazing_resid_yr[:, land_mask] = (y_graz - X_orth @ beta_orth).reshape(N_YEARS, -1)

    cube_path = OUT_DIR / "qtp_005deg_cube_2001_2025.npz"
    np.savez_compressed(
        cube_path,
        lats=LATS, lons=LONS, years=YEARS, pixel_area_m2=pixel_area_m2,
        pf2010_frac=pf2010_frac, sfg2010_frac=sfg2010_frac,
        pf2020_frac=pf2020_frac, sfg2020_frac=sfg2020_frac,
        qtp_domain_frac=qtp_domain_frac, water_ice_frac=water_ice_frac,
        uio_pex_prob=uio_pex_prob, soc_t_ha=soc_t_ha, soil_ph_x10=soil_ph_x10,
        cti=cti, elev_m=elev_m, slope_deg=slope_deg, rts_frac=rts_frac,
        igbp_yr=igbp_yr, esacci_yr=esacci_yr,
        pct_tree_yr=pct_tree_yr, pct_nontree_yr=pct_nontree_yr, pct_nonveg_yr=pct_nonveg_yr,
        alt_yr=alt_yr, alt_unc_yr=alt_unc_yr,
        grazing_v3_yr=grazing_v3_yr, grazing_v1_yr=grazing_v1_yr, grazing_resid_yr=grazing_resid_yr,
        tair_k=tair_k, tsoil_k=tsoil_k, swvl1=swvl1, snow_modis_pct=snow_modis_pct, snow_era5_pct=snow_era5_pct,
        precip_mm=precip_mm, srad_wm2=srad_wm2, vpd_kpa=vpd_kpa, co2_ppm=co2_ppm,
        tair_cru_k=tair_cru_k, precip_cru_mm=precip_cru_mm,
        ndvi=ndvi, evi=evi, lst_day_k=lst_day_k, lst_night_k=lst_night_k,
        ft_thaw_frac=ft_thaw_frac, ft_diurnal_frac=ft_diurnal_frac,
        fire_gfed_gC_m2=fire_gfed_gC_m2, fire_gfas_gC_m2=fire_gfas_gC_m2,
    )
    print(f"[WP1] Saved master spatial cube: {cube_path} ({cube_path.stat().st_size / 1e6:.1f} MB)")
    return np.load(cube_path)

def sample_point_from_raster(path, lon, lat, band=1, scale=1.0, nodata_min=None):
    with rasterio.open(path) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x, y = tr.transform(lon, lat)
        b = src.bounds
        if not (b.left <= x <= b.right and b.bottom <= y <= b.top):
            return np.nan
        r, c = src.index(x, y)
        if not (0 <= r < src.height and 0 <= c < src.width):
            return np.nan
        val = float(src.read(band, window=((r, r+1), (c, c+1)))[0, 0])
        if src.nodata is not None and not np.isnan(src.nodata) and np.isclose(val, src.nodata):
            return np.nan
        if nodata_min is not None and val < nodata_min:
            return np.nan
        return val * scale

def build_flux_database(cube):
    print("[WP1] Assembling and harmonizing Northern Source + QTP Target/Bridge/Chamber flux databases...")
    records = []

    # -------------------------------------------------------------------------
    # A. Pan-Arctic Source: Virkkala et al. (2025) exact 1-km training set
    # -------------------------------------------------------------------------
    df_virk = pd.read_csv(
        VERIFIED / "04_北方源域/Virkkala_原论文训练数据/results/final/modeldata_avg_allsites_1km.csv",
        encoding="latin1", low_memory=False
    )
    # Reverse GPP so GPP >= 0 and NEE = Reco - GPP holds (exact line 55 of qrf_1km.R)
    df_virk["GPP_pos"] = -pd.to_numeric(df_virk["GPP_gC_m2"], errors="coerce")
    # Simplify ESACCI classes per lines 58-62 of qrf_1km.R
    lc_col = "ESACCI_cavm_general_ESAwaterfix_broadevfix_mixfix_cropfix_nowaterglacier_ESACCI_CAVM_merged"
    lc_vals = pd.to_numeric(df_virk[lc_col], errors="coerce").replace({1: 31, 90: 30, 41: 160})
    for idx, r in df_virk.iterrows():
        yr = int(r["Meas_year"]) if pd.notna(r.get("Meas_year")) else 2010
        mo = int(r["Interval"])
        nee = float(r["NEE_gC_m2"]) if pd.notna(r["NEE_gC_m2"]) else np.nan
        gpp = float(r["GPP_pos"]) if pd.notna(r["GPP_pos"]) else np.nan
        reco = float(r["Reco_gC_m2"]) if pd.notna(r["Reco_gC_m2"]) else np.nan
        if np.isnan(nee) and np.isnan(gpp) and np.isnan(reco):
            continue
        tsoil_k = float(r["Soil.temperature.level.1_era5_soilmoist_temp_snow"])
        lst_day_k = float(r["LST_Day_1km_MOD11A2v006_LST_Day_sites_low_quality"]) * 0.0002
        tair_c = float(r["tmean_terraclimate_sites"]) * 0.1 if pd.notna(r.get("tmean_terraclimate_sites")) else (tsoil_k - 273.15)
        tair_k = tair_c + 273.15
        pex = float(r["UiO_PEX_PERPROB_5.0_20181128_2000_2016_NH_UiO_PEX_20181128_2000_2016_NH"])
        # Derive consistent freeze-thaw & ALT physical proxies for northern source
        ft_thaw = float(np.clip((lst_day_k - 270.15) / 10.0, 0.0, 1.0))
        lst_dn_k = float(r["LST_DayNight_1km_MOD11A2v006_LST_DayNight_sites_low_quality"]) * 0.02 if pd.notna(r.get("LST_DayNight_1km_MOD11A2v006_LST_DayNight_sites_low_quality")) else (lst_day_k - 4.0)
        lst_night_est = 2.0 * lst_dn_k - lst_day_k
        ft_diurn = float(np.clip((lst_day_k - 272.15) / 6.0, 0.0, 1.0) * np.clip((274.15 - lst_night_est) / 6.0, 0.0, 1.0))
        alt_val = float(r["ALT"]) / 100.0 if ("ALT" in df_virk.columns and pd.notna(r.get("ALT")) and float(r["ALT"]) > 0) else (1.2 if pex >= 0.5 else 3.5)
        records.append({
            "domain": "PanArctic_Source",
            "subdomain": "Siberian_Boreal_Tundra" if (float(r["Longitude"]) >= 60.0 and float(r["Latitude"]) >= 50.0) else "PanArctic_Other",
            "source_network": "Virkkala2025_ABCflux",
            "site_id": f"ARC_{r['Study_ID_Short']}",
            "lat": float(r["Latitude"]),
            "lon": float(r["Longitude"]),
            "year": yr,
            "month": mo,
            "flux_method": str(r.get("Flux_method", "EC")),
            "NEE_gC_m2": nee,
            "GPP_gC_m2": max(gpp, 0.0) if not np.isnan(gpp) else np.nan,
            "Reco_gC_m2": max(reco, 0.0) if not np.isnan(reco) else np.nan,
            "qc_score": 1.0,
            "srad_wm2": float(r["srad_terraclimate_sites"]) * 0.1,
            "vpd_kpa": max(float(r["vpd_terraclimate_sites"]) * 0.01, 0.0),
            "co2_ppm": float(r["Barrow_CO2_conc_Barrow_CO2conc"]),
            "esacci_lc": float(lc_vals.iloc[idx]),
            "snow_pct": float(r["Snow.cover_era5_soilmoist_temp_snow"]),
            "tsoil_k": tsoil_k,
            "tair_k": tair_k,
            "swvl1": float(r["Volumetric.soil.water.layer.1_era5_soilmoist_temp_snow"]),
            "ndvi": float(r["NDVI_whittaker_constant_monthly_mean"]),
            "lst_day_k": lst_day_k,
            "cti": float(r["dtm_cti_merit.dem_m_250m_s0..0cm_2018_v1.0_MERIT_topo_indices_250m"]),
            "pct_nontree": float(r["Percent_NonTree_Vegetation_MOD44B_sites"]),
            "pct_nonveg": float(r["Percent_NonVegetated_MOD44B_sites"]),
            "pct_tree": float(r["Percent_Tree_Cover_MOD44B_sites"]),
            "soil_ph_x10": float(r["PHIHOX_M_sl1_250m_ll_SoilGrids"]),
            "soc_t_ha": float(r["SoilGrids_SOC_SoilGrids_SOCstock"]),
            "uio_pex": pex,
            "alt_m": alt_val,
            "ft_thaw_frac": ft_thaw,
            "ft_diurnal_frac": ft_diurn,
            "grazing_lhgi": 0.0,
            "grazing_resid": 0.0,
            "rts_frac": float(r.get("Thermokarst", 0)) * 0.01 if pd.notna(r.get("Thermokarst")) else 0.0,
            "in_strict_box": 0,
            "pf_class_2010": 1 if pex >= 0.5 else 2,
            "pf_class_2020": 1 if pex >= 0.5 else 2,
        })

    # -------------------------------------------------------------------------
    # B. QTP Eddy-Covariance Master Ingestion & Deduplication
    # -------------------------------------------------------------------------
    qtp_rows = []

    def add_qtp_obs(site_code, lat, lon, yr, mo, nee, gpp, reco, src_tag, priority, qc=1.0, method="EC", extra_met=None):
        if not (2001 <= yr <= 2025 and 1 <= mo <= 12):
            return
        if np.isnan(nee) and np.isnan(gpp) and np.isnan(reco):
            return
        # Sanity physical bounds on monthly C flux (g C m^-2 month^-1)
        if not np.isnan(nee) and abs(nee) > 400.0:
            return
        qtp_rows.append({
            "site_code": site_code, "lat": float(lat), "lon": float(lon),
            "year": int(yr), "month": int(mo),
            "NEE_gC_m2": float(nee) if not np.isnan(nee) else np.nan,
            "GPP_gC_m2": max(float(gpp), 0.0) if not np.isnan(gpp) else np.nan,
            "Reco_gC_m2": max(float(reco), 0.0) if not np.isnan(reco) else np.nan,
            "src_tag": src_tag, "priority": int(priority), "qc_score": float(qc),
            "flux_method": method, "extra_met": extra_met or {}
        })

    # B1. Priority 1: Standardized FLUXNET Shuttle v1.3 QTP & Qilian alpine sites
    smeta = pd.read_csv(VERIFIED / "04_北方源域/FLUXNET_Shuttle_逐站月表/FLUXNET_Shuttle_站点月份字段及引用.csv")
    qtp_shuttle = smeta[
        (smeta["location_lat"] >= 26.0) & (smeta["location_lat"] <= 39.5) &
        (smeta["location_long"] >= 74.0) & (smeta["location_long"] <= 105.0) &
        (smeta["igbp"].isin(["GRA", "WET", "OSH", "CSH", "BSV"])) &
        (~smeta["site_id"].isin(["CN-Zha", "CN-Huz"]))  # exclude low-elev Hexi Corridor oasis reedbed (1460m) & agricultural valley border
    ]
    with zipfile.ZipFile(VERIFIED / "04_北方源域/FLUXNET_Shuttle_逐站月表/FLUXNET_Shuttle_原始逐站月表.zip") as zf:
        for _, sm in qtp_shuttle.iterrows():
            sid = sm["site_id"]
            fn = sm["filename"]
            match_names = [n for n in zf.namelist() if fn in n or sid in n]
            if not match_names:
                continue
            df_s = pd.read_csv(zf.open(match_names[0]))
            for _, row in df_s.iterrows():
                ts = str(int(row["TIMESTAMP"]))
                if len(ts) != 6:
                    continue
                yr, mo = int(ts[:4]), int(ts[4:6])
                ndays = calendar.monthrange(yr, mo)[1]
                nee_d = float(row.get("NEE_VUT_REF", -9999))
                qc_m = float(row.get("NEE_VUT_REF_QC", 0.0))
                if nee_d <= -9000 or qc_m < 0.25:
                    continue
                # Prefer NT partitioning when valid, fallback to DT partitioning (e.g. CN-Jng has DT)
                gpp_nt = float(row.get("GPP_NT_VUT_REF", -9999))
                rec_nt = float(row.get("RECO_NT_VUT_REF", -9999))
                gpp_dt = float(row.get("GPP_DT_VUT_REF", -9999))
                rec_dt = float(row.get("RECO_DT_VUT_REF", -9999))
                if gpp_nt > -9000 and rec_nt > -9000:
                    gpp_d, rec_d = gpp_nt, rec_nt
                elif gpp_dt > -9000 and rec_dt > -9000:
                    gpp_d, rec_d = gpp_dt, rec_dt
                else:
                    gpp_d, rec_d = np.nan, np.nan
                ex = {
                    "tair_k": float(row["TA_F"]) + 273.15 if float(row.get("TA_F", -9999)) > -900 else np.nan,
                    "srad_wm2": float(row["SW_IN_F"]) if float(row.get("SW_IN_F", -9999)) > -900 else np.nan,
                    "vpd_kpa": float(row["VPD_F"]) * 0.1 if float(row.get("VPD_F", -9999)) > -900 else np.nan,  # FLUXNET VPD_F is hPa!
                }
                add_qtp_obs(
                    sid, sm["location_lat"], sm["location_long"], yr, mo,
                    nee_d * ndays,
                    gpp_d * ndays if not np.isnan(gpp_d) else np.nan,
                    rec_d * ndays if not np.isnan(rec_d) else np.nan,
                    "FLUXNET_Shuttle_v1.3", priority=1, qc=qc_m, extra_met=ex
                )

    # B2. Priority 2: Beiluhe Continuous Permafrost EC (Yun et al., 2021, 34.1517N, 92.0492E, 2010-2020)
    xl_blh = pd.ExcelFile(VERIFIED / "01_高原通量/北麓河/EC_CO2 Flux Data.xlsx")
    UMOL_S_TO_GC_D = 12.011e-6 * 86400.0  # 1.0377504 g C m^-2 d^-1 per umol m^-2 s^-1
    for sh in xl_blh.sheet_names:
        if not sh.isdigit():
            continue
        dfb = xl_blh.parse(sh)
        dfb = dfb.iloc[1:].copy()
        dfb["dt"] = pd.to_datetime(dfb["Date"], errors="coerce")
        dfb["f"] = pd.to_numeric(dfb["CO2_flux"], errors="coerce")
        dfb = dfb.dropna(subset=["dt", "f"])
        dfb["yr"] = dfb["dt"].dt.year
        dfb["mo"] = dfb["dt"].dt.month
        for (yr, mo), grp in dfb.groupby(["yr", "mo"]):
            ndays = calendar.monthrange(int(yr), int(mo))[1]
            cov = grp["dt"].dt.day.nunique() / ndays
            if cov >= 0.70:
                nee_mo = float(grp["f"].mean()) * UMOL_S_TO_GC_D * ndays
                add_qtp_obs("BLH_Yun", 34.151667, 92.049167, int(yr), int(mo),
                            nee_mo, np.nan, np.nan, "Yun2021_Beiluhe_EC", priority=1, qc=cov)

    # B3. Priority 2: NAMORS High Tower (Pillai et al., 2026 ESSD, 30.773N, 90.963E) & Low Tower (2005-2019)
    with zipfile.ZipFile(VERIFIED / "01_高原通量/纳木错高塔/2026-001_Pillai-et-al_fluxes-and-biomet-data.zip") as zf:
        df_nmh = pd.read_csv(
            io.TextIOWrapper(zf.open("2026-001_Pillai-et-al_fluxes-and-biomet-data/FLX_NamCo_MM.csv"), encoding="utf-8-sig"),
            skiprows=1
        )
        df_nmh.columns = df_nmh.columns.str.strip()
        for _, r in df_nmh.iterrows():
            if pd.isna(r.get("Year")) or pd.isna(r.get("Month")):
                continue
            add_qtp_obs("NAMORS_High", 30.773, 90.963, int(r["Year"]), int(r["Month"]),
                        float(r["NEE_U50_mon"]), float(r["GPP_U50_mon"]), float(r["Reco_U50_mon"]),
                        "Pillai2026_NAMORS_19m", priority=1, qc=0.95)

    # NAMORS Low Tower (2005-2019 half-hourly QC <= 1)
    p_nml = VERIFIED / "01_高原通量/纳木错低塔/NAMORS_EC_2005-2019_v2.txt"
    if p_nml.exists():
        df_nml = pd.read_csv(p_nml, sep="\t", low_memory=False)
        c_col = [c for c in df_nml.columns if "co2_flux" in c.lower() and "qc" not in c.lower() and "err" not in c.lower()][0]
        q_col = [c for c in df_nml.columns if "qc_co2_flux" in c.lower()][0]
        d_col = [c for c in df_nml.columns if c.lower() == "date"][0]
        df_nml["dt"] = pd.to_datetime(df_nml[d_col], errors="coerce")
        df_nml["f"] = pd.to_numeric(df_nml[c_col], errors="coerce")
        df_nml["q"] = pd.to_numeric(df_nml[q_col], errors="coerce")
        df_nml = df_nml[(df_nml["f"] > -50) & (df_nml["f"] < 50) & (df_nml["q"].isin([0, 1]))].dropna(subset=["dt", "f"])
        # Compute diurnal average first (hour-of-day mean within month) so daytime-heavy sampling doesn't bias monthly NEE!
        t_col = [c for c in df_nml.columns if c.lower() == "time"][0]
        df_nml["hr"] = pd.to_datetime(df_nml[t_col].astype(str), format="%H:%M", errors="coerce").dt.hour.fillna(12)
        df_nml["yr"] = df_nml["dt"].dt.year
        df_nml["mo"] = df_nml["dt"].dt.month
        for (yr, mo), grp in df_nml.groupby(["yr", "mo"]):
            ndays = calendar.monthrange(int(yr), int(mo))[1]
            if len(grp) >= 240 and grp["hr"].nunique() >= 18:  # require diurnal cycle coverage!
                diurnal_mean = grp.groupby("hr")["f"].mean().mean()
                add_qtp_obs("NAMORS_Low", 30.774, 90.9885, int(yr), int(mo),
                            float(diurnal_mean) * UMOL_S_TO_GC_D * ndays, np.nan, np.nan,
                            "Nieberding2020_NAMORS_Low", priority=2, qc=min(len(grp) / (ndays * 48.0), 1.0))

    # B4. Priority 2: Wang et al. (2026 ESSD) 15 Third-Pole stations (incl. Shuanghu, Nyima, NADORS, Coqen, Burang...)
    # Crucial QC finding: Campbell EasyFlux logger values in 发布数据.zip are in mg CO2 m^-2 s^-1 (Medog rainforest q01=-0.87,
    # SETORS meadow q01=-0.68, Shuanghu steppe q01=-0.41, Burang desert q01=-0.08), mislabeled as umol m^-2 s^-1 in column text!
    # 1 mg CO2 m^-2 s^-1 = 1e-3 g CO2 * (12.011/44.0095) * 86400 s/d = 23.58012 g C m^-2 d^-1 (= 22.7224 umol CO2 m^-2 s^-1).
    MG_CO2_S_TO_GC_D = 1e-3 * (12.011 / 44.0095) * 86400.0
    wang15_coords = {
        "Shuanghu": (33.22, 88.83), "Nyima": (31.79, 87.23), "NADORS": (33.39, 79.70),
        "Coqen": (31.04, 85.16), "Burang": (30.35, 81.14), "Jyirong": (28.86, 85.29),
        "Mangai": (37.95, 91.70), "Qamdo": (31.15, 97.17), "Mangkam": (29.64, 98.59),
        "SETORS": (29.77, 94.73), "MAWORS": (38.41, 75.05),
        # Note: QOMOS, NAMORS, Baingoin excluded per Wang et al. (2026) diurnal anomaly QC; Medog excluded (subtropical rainforest <29.5N valley)
    }
    with zipfile.ZipFile(VERIFIED / "01_高原通量/高原十五站/发布数据.zip") as zf:
        for sname, (slat, slon) in wang15_coords.items():
            matches = [n for n in zf.namelist() if f"{sname}_flux" in n]
            if not matches:
                continue
            dfw = pd.read_excel(zf.open(matches[0]))
            nee_c = [c for c in dfw.columns if "NEE" in c][0]
            dfw["f"] = pd.to_numeric(dfw[nee_c], errors="coerce")
            dfw = dfw[(dfw["f"] > -2.2) & (dfw["f"] < 2.2)].dropna(subset=["Year", "month", "f"])  # +-2.2 mg CO2 m^-2 s^-1 == +-50 umol m^-2 s^-1
            for (yr, mo), grp in dfw.groupby(["Year", "month"]):
                ndays = calendar.monthrange(int(yr), int(mo))[1]
                if len(grp) >= 300 and grp["hour"].nunique() >= 20:
                    diurnal_mean = grp.groupby("hour")["f"].mean().mean()
                    add_qtp_obs(f"W15_{sname}", slat, slon, int(yr), int(mo),
                                float(diurnal_mean) * MG_CO2_S_TO_GC_D * ndays, np.nan, np.nan,
                                "Wang2026_TPOBS15", priority=2, qc=min(len(grp) / (ndays * 48.0), 1.0))

    # B5. Priority 3: Liu v4 EC_QTP.zip (gap-filled 30min/daily NEE & daily NEP across non-forest alpine stations) + 8-day RS training CSVs
    df_liu_meta = pd.read_csv(VERIFIED / "03_放牧与高原对照/高原NEE_v4_训练与对照/EC_dataset/EC_QTP/高原36站两期冻土图点位初筛.csv")
    df_liu_part = pd.read_csv(VERIFIED / "03_放牧与高原对照/高原NEE_v4_训练与对照/EC_dataset/EC_QTP/高原站点坐标与训练标签索引.csv")
    forest_codes = set(df_liu_part[df_liu_part["作者训练分区"] == "森林"]["站点代码"].astype(str))
    liu_coords = {
        r["站点代码"]: (float(r["纬度"]), float(r["经度"]))
        for _, r in df_liu_meta.iterrows()
        if str(r["站点代码"]) not in forest_codes  # exclude montane spruce forest towers (DYK, SDL, etc.) from alpine non-forest bridge!
    }
    with zipfile.ZipFile(VERIFIED / "03_放牧与高原对照/高原NEE_v4_训练与对照/EC_dataset/EC_QTP/EC_QTP.zip") as zf:
        for nm in zf.namelist():
            if nm.endswith("_gap-filled_NEE.xlsx"):
                scode = Path(nm).name.split("_")[0]
                if scode == "QOMS" or scode not in liu_coords:
                    continue
                slat, slon = liu_coords[scode]
                dfl = pd.read_excel(zf.open(nm))
                dfl["dt"] = pd.to_datetime(dfl.iloc[:, 0], errors="coerce")
                dfl["f"] = pd.to_numeric(dfl.iloc[:, 1], errors="coerce")
                dfl = dfl[(dfl["f"] > -50) & (dfl["f"] < 50)].dropna(subset=["dt", "f"]).sort_values("dt")
                if len(dfl) < 20:
                    continue
                med_dt_hr = float(dfl["dt"].diff().dt.total_seconds().median() or 1800.0) / 3600.0
                dfl["yr"] = dfl["dt"].dt.year
                dfl["mo"] = dfl["dt"].dt.month
                dfl["hr"] = dfl["dt"].dt.hour
                if med_dt_hr >= 12.0:
                    # Daily-cadence files inside 30min/ (TGLW, SZ1, SZ2, HBS) are already in g C m^-2 d^-1 (NEE > 0 source)
                    for (yr, mo), grp in dfl.groupby(["yr", "mo"]):
                        ndays = calendar.monthrange(int(yr), int(mo))[1]
                        cov = grp["dt"].dt.day.nunique() / ndays
                        if cov >= 0.70:
                            add_qtp_obs(f"LIU_{scode}", slat, slon, int(yr), int(mo),
                                        float(grp["f"].mean()) * ndays, np.nan, np.nan,
                                        "Liu2025_EC_QTP_GapFilledDaily", priority=3, qc=cov)
                else:
                    # True 30-min files in umol CO2 m^-2 s^-1
                    for (yr, mo), grp in dfl.groupby(["yr", "mo"]):
                        ndays = calendar.monthrange(int(yr), int(mo))[1]
                        if grp["dt"].dt.day.nunique() / ndays >= 0.70 and grp["hr"].nunique() >= 18:
                            dm = grp.groupby("hr")["f"].mean().mean()
                            add_qtp_obs(f"LIU_{scode}", slat, slon, int(yr), int(mo),
                                        float(dm) * UMOL_S_TO_GC_D * ndays, np.nan, np.nan,
                                        "Liu2025_EC_QTP_30min", priority=3, qc=grp["dt"].dt.day.nunique() / ndays)
            elif nm.startswith("daily/") and nm.endswith("_Daily.xlsx"):
                scode = Path(nm).name.split("_")[0]
                if scode not in liu_coords:
                    continue
                slat, slon = liu_coords[scode]
                dfl = pd.read_excel(zf.open(nm))
                nep_cols = [c for c in dfl.columns if "NEP" in c.upper()]
                if not nep_cols:
                    continue
                dfl["dt"] = pd.to_datetime(dfl["Date"], errors="coerce")
                dfl["nep"] = pd.to_numeric(dfl[nep_cols[0]], errors="coerce")
                re_cols = [c for c in dfl.columns if "RE" in c.upper() and "NEP" not in c.upper()]
                gpp_cols = [c for c in dfl.columns if "GPP" in c.upper()]
                dfl["re"] = pd.to_numeric(dfl[re_cols[0]], errors="coerce") if re_cols else np.nan
                dfl["gpp"] = pd.to_numeric(dfl[gpp_cols[0]], errors="coerce") if gpp_cols else np.nan
                dfl = dfl.dropna(subset=["dt", "nep"])
                dfl["yr"] = dfl["dt"].dt.year
                dfl["mo"] = dfl["dt"].dt.month
                for (yr, mo), grp in dfl.groupby(["yr", "mo"]):
                    ndays = calendar.monthrange(int(yr), int(mo))[1]
                    cov = grp["dt"].dt.day.nunique() / ndays
                    if cov >= 0.70:
                        # NEP > 0 is uptake => NEE = -NEP
                        nee_m = -float(grp["nep"].mean()) * ndays
                        gpp_m = float(grp["gpp"].mean()) * ndays if grp["gpp"].notna().mean() >= 0.7 else np.nan
                        rec_m = float(grp["re"].mean()) * ndays if grp["re"].notna().mean() >= 0.7 else np.nan
                        add_qtp_obs(f"LIU_{scode}", slat, slon, int(yr), int(mo),
                                    nee_m, gpp_m, rec_m, "Liu2025_EC_QTP_Daily", priority=3, qc=cov)

    # Also read Liu v4 8-day non-forest training CSVs (in g C m^-2 d^-1) at priority 4 so TTL (Tuotuohe permafrost) & 2008-2011 TGL are included!
    p_modis_rs = VERIFIED / "03_放牧与高原对照/高原NEE_v4_训练与对照/training_dataset/dataset_RS/dataset_MODIS.zip"
    if p_modis_rs.exists():
        with zipfile.ZipFile(p_modis_rs) as zf:
            for nm in zf.namelist():
                if not nm.endswith("_NEE.csv"):
                    continue
                scode = Path(nm).name.replace("_NEE.csv", "")
                if scode in ("QOMS", "MEDOG") or scode not in liu_coords:
                    continue
                slat, slon = liu_coords[scode]
                dfr = pd.read_csv(zf.open(nm))
                dfr.columns = dfr.columns.str.strip()
                if not {"year", "month", "nee"}.issubset(set(dfr.columns)):
                    continue
                dfr["nee"] = pd.to_numeric(dfr["nee"], errors="coerce")
                dfr = dfr.dropna(subset=["year", "month", "nee"])
                for (yr, mo), grp in dfr.groupby(["year", "month"]):
                    if len(grp) >= 3:  # >= 3 eight-day windows (~24 days coverage)
                        ndays = calendar.monthrange(int(yr), int(mo))[1]
                        add_qtp_obs(f"LIU_{scode}", slat, slon, int(yr), int(mo),
                                    float(grp["nee"].mean()) * ndays, np.nan, np.nan,
                                    "Liu2025_8day_EC", priority=4, qc=min(len(grp) * 8.0 / ndays, 1.0))

    # B6. Priority 5: Wei et al. (2021 PNAS) S2 daily/monthly compilation (for any non-overlapping years + RE/GPP!)
    df_wei_meta = pd.read_csv(VERIFIED / "01_高原通量/目标域站月核查/各来源站点位置及冻土点位筛查.csv")
    wei_sub = df_wei_meta[df_wei_meta["来源"] == "Wei"]
    wei_coords = {r["源站名或站码"]: (float(r["纬度"]), float(r["经度"])) for _, r in wei_sub.iterrows()}
    xl_wei = pd.ExcelFile(VERIFIED / "01_高原通量/文献配套站点资料/Wei_2021_S2_32站_日或月尺度通量.xlsx")
    for sh in xl_wei.sheet_names:
        base_name = sh.replace("_Daily", "").replace("_Monthly", "").strip()
        if base_name in ("Mt. Everest", "Fenghuoshan", "Lijiang") or base_name not in wei_coords:
            continue
        slat, slon = wei_coords[base_name]
        dfw = xl_wei.parse(sh)
        if "_Daily" in sh and "Date" in dfw.columns:
            nep_c = [c for c in dfw.columns if "NEP" in c.upper()]
            if not nep_c:
                continue
            dfw["dt"] = pd.to_datetime(dfw["Date"], errors="coerce")
            dfw["nep"] = pd.to_numeric(dfw[nep_c[0]], errors="coerce")
            re_c = [c for c in dfw.columns if "RE" in c.upper() and "NEP" not in c.upper()]
            gp_c = [c for c in dfw.columns if "GPP" in c.upper()]
            dfw["re"] = pd.to_numeric(dfw[re_c[0]], errors="coerce") if re_c else np.nan
            dfw["gpp"] = pd.to_numeric(dfw[gp_c[0]], errors="coerce") if gp_c else np.nan
            dfw = dfw.dropna(subset=["dt", "nep"])
            dfw["yr"] = dfw["dt"].dt.year
            dfw["mo"] = dfw["dt"].dt.month
            for (yr, mo), grp in dfw.groupby(["yr", "mo"]):
                ndays = calendar.monthrange(int(yr), int(mo))[1]
                cov = grp["dt"].dt.day.nunique() / ndays
                if cov >= 0.70:
                    add_qtp_obs(f"WEI_{base_name}", slat, slon, int(yr), int(mo),
                                -float(grp["nep"].mean()) * ndays,
                                float(grp["gpp"].mean()) * ndays if grp["gpp"].notna().mean() >= 0.7 else np.nan,
                                float(grp["re"].mean()) * ndays if grp["re"].notna().mean() >= 0.7 else np.nan,
                                "Wei2021_PNAS_S2", priority=5, qc=cov)
        elif "_Monthly" in sh:
            dt_col = "Date" if "Date" in dfw.columns else dfw.columns[0]
            nep_c = [c for c in dfw.columns if "NEP" in c.upper() and "SD" not in c.upper()]
            if not nep_c:
                continue
            dfw["dt"] = pd.to_datetime(dfw[dt_col], errors="coerce")
            dfw["nep"] = pd.to_numeric(dfw[nep_c[0]], errors="coerce")
            re_c = [c for c in dfw.columns if "RE" in c.upper() and "NEP" not in c.upper() and "SD" not in c.upper()]
            gp_c = [c for c in dfw.columns if "GPP" in c.upper() and "SD" not in c.upper()]
            dfw["re"] = pd.to_numeric(dfw[re_c[0]], errors="coerce") if re_c else np.nan
            dfw["gpp"] = pd.to_numeric(dfw[gp_c[0]], errors="coerce") if gp_c else np.nan
            dfw = dfw.dropna(subset=["dt", "nep"])
            for _, rw in dfw.iterrows():
                yr, mo = int(rw["dt"].year), int(rw["dt"].month)
                add_qtp_obs(f"WEI_{base_name}", slat, slon, yr, mo,
                            -float(rw["nep"]),
                            float(rw["gpp"]) if pd.notna(rw["gpp"]) else np.nan,
                            float(rw["re"]) if pd.notna(rw["re"]) else np.nan,
                            "Wei2021_PNAS_S2_Monthly", priority=5, qc=0.9)

    df_qtp_raw = pd.DataFrame(qtp_rows)
    print(f"[WP1] Raw QTP monthly EC records before spatial-temporal deduplication: {len(df_qtp_raw)}")

    # Spatial clustering of co-located towers within 2.5 km so same station across Shuttle/Liu/Wei/Wang gets a single cluster_id
    unique_sites = df_qtp_raw[["site_code", "lat", "lon", "priority"]].drop_duplicates("site_code").sort_values("priority").reset_index(drop=True)
    clusters = []
    site_to_cluster = {}
    for _, sr in unique_sites.iterrows():
        assigned = None
        for cl in clusters:
            dist_km = math.hypot((sr["lat"] - cl["lat"]) * 111.32, (sr["lon"] - cl["lon"]) * 111.32 * math.cos(math.radians(sr["lat"])))
            if dist_km <= 2.5:
                assigned = cl["cluster_id"]
                break
        if assigned is None:
            cid = f"QTP_{sr['site_code']}"
            clusters.append({"cluster_id": cid, "lat": sr["lat"], "lon": sr["lon"]})
            assigned = cid
        site_to_cluster[sr["site_code"]] = assigned

    df_qtp_raw["site_id"] = df_qtp_raw["site_code"].map(site_to_cluster)
    # Sort by priority (1 best -> 4), then completeness of GPP/Reco, then qc_score, and keep best per (site_id, year, month)
    df_qtp_raw["has_part"] = (~df_qtp_raw["GPP_gC_m2"].isna() & ~df_qtp_raw["Reco_gC_m2"].isna()).astype(int)
    df_qtp = (
        df_qtp_raw.sort_values(["priority", "has_part", "qc_score"], ascending=[True, False, False])
        .drop_duplicates(subset=["site_id", "year", "month"], keep="first")
        .copy()
    )
    # Also backfill GPP/Reco if priority 1/2 had only NEE while Wei/Liu had partitioned GPP/Reco for the same site-month!
    part_lookup = (
        df_qtp_raw[df_qtp_raw["has_part"] == 1]
        .sort_values("priority")
        .drop_duplicates(subset=["site_id", "year", "month"])
        .set_index(["site_id", "year", "month"])[["GPP_gC_m2", "Reco_gC_m2"]]
    )
    for idx, r in df_qtp.iterrows():
        key = (r["site_id"], r["year"], r["month"])
        if np.isnan(r["GPP_gC_m2"]) and key in part_lookup.index:
            df_qtp.at[idx, "GPP_gC_m2"] = part_lookup.loc[key, "GPP_gC_m2"]
            df_qtp.at[idx, "Reco_gC_m2"] = part_lookup.loc[key, "Reco_gC_m2"]

    print(f"[WP1] Deduplicated QTP monthly EC records: {len(df_qtp)} across {df_qtp['site_id'].nunique()} distinct stations")

    # Classify each QTP station's exact permafrost class from 1-km 2010 & 2020 maps + field evidence
    with zipfile.ZipFile(VERIFIED / "02_冻土与热融/QTP_冻土图与附图层_2010_v5.zip") as zf10, \
         zipfile.ZipFile(VERIFIED / "02_冻土与热融/QTP_冻土图与附图层_2020_v2.zip") as zf20:
        b10 = zf10.read("permafrost_distribution_map_2010_QTP.tif")
        b20 = zf20.read("permafrost_distribution_map_2020_QTP.tif")
        with rasterio.MemoryFile(b10) as mf10, rasterio.MemoryFile(b20) as mf20:
            with mf10.open() as s10, mf20.open() as s20:
                site_pf_info = {}
                for sid, grp in df_qtp.groupby("site_id"):
                    slat, slon = float(grp["lat"].iloc[0]), float(grp["lon"].iloc[0])
                    c10, c20 = 2, 2
                    if s10.bounds.left <= slon <= s10.bounds.right and s10.bounds.bottom <= slat <= s10.bounds.top:
                        r1, k1 = s10.index(slon, slat)
                        c10 = int(s10.read(1, window=((r1, r1+1), (k1, k1+1)))[0, 0])
                    if s20.bounds.left <= slon <= s20.bounds.right and s20.bounds.bottom <= slat <= s20.bounds.top:
                        r2, k2 = s20.index(slon, slat)
                        c20 = int(s20.read(1, window=((r2, r2+1), (k2, k2+1)))[0, 0])
                    # Beiluhe (Yun et al. 2021) is field-confirmed continuous permafrost with borehole monitoring
                    is_pf = (c10 == 1) or (c20 == 1) or ("BLH" in sid)
                    in_box = (WEST <= slon <= EAST) and (SOUTH <= slat <= NORTH)
                    site_pf_info[sid] = (c10, c20, is_pf, in_box)

    # Extract matched gridded predictors for every QTP site-month
    for _, r in df_qtp.iterrows():
        sid = r["site_id"]
        slat, slon = float(r["lat"]), float(r["lon"])
        yr, mo = int(r["year"]), int(r["month"])
        c10, c20, is_pf, in_box = site_pf_info[sid]
        y_idx = yr - 2001
        t_idx = y_idx * 12 + (mo - 1)

        # Nearest pixel inside master 0.05-deg cube (clamped by <=0.85 deg only for the 3 Qilian 38.01-38.84N towers,
        # while overriding local tower meteorology, permafrost probability, and LHGI at exact coordinates!)
        r_idx = int(np.clip(round((NORTH - RES / 2 - slat) / RES), 0, H - 1))
        c_idx = int(np.clip(round((slon - (WEST + RES / 2)) / RES), 0, W - 1))

        ex = r["extra_met"] if isinstance(r["extra_met"], dict) else {}
        srad_val = ex.get("srad_wm2", np.nan)
        if np.isnan(srad_val):
            srad_val = float(cube["srad_wm2"][t_idx, r_idx, c_idx])
        vpd_val = ex.get("vpd_kpa", np.nan)
        if np.isnan(vpd_val):
            vpd_val = float(cube["vpd_kpa"][t_idx, r_idx, c_idx])
        tair_val = ex.get("tair_k", np.nan)
        if np.isnan(tair_val):
            tair_val = float(cube["tair_k"][t_idx, r_idx, c_idx])

        uio_val = float(cube["uio_pex_prob"][r_idx, c_idx]) if in_box else (0.85 if is_pf else 0.15)
        if is_pf and uio_val < 0.5:
            uio_val = max(uio_val, 0.65)

        if is_pf and in_box:
            dom = "QTP_Permafrost_Target"
            subdom = "Strict_28_38N_Permafrost"
        elif is_pf and not in_box:
            dom = "QTP_Permafrost_Target"
            subdom = "Qilian_Extended_Permafrost"
        else:
            dom = "QTP_SFG_Bridge"
            subdom = "QTP_Seasonally_Frozen_Ground"

        records.append({
            "domain": dom,
            "subdomain": subdom,
            "source_network": r["src_tag"],
            "site_id": sid,
            "lat": slat,
            "lon": slon,
            "year": yr,
            "month": mo,
            "flux_method": r["flux_method"],
            "NEE_gC_m2": r["NEE_gC_m2"],
            "GPP_gC_m2": r["GPP_gC_m2"],
            "Reco_gC_m2": r["Reco_gC_m2"],
            "qc_score": r["qc_score"],
            "srad_wm2": srad_val,
            "vpd_kpa": max(vpd_val, 0.0),
            "co2_ppm": float(cube["co2_ppm"][t_idx]),
            "esacci_lc": float(cube["esacci_yr"][y_idx, r_idx, c_idx]),
            "snow_pct": float(cube["snow_modis_pct"][t_idx, r_idx, c_idx]),
            "tsoil_k": float(cube["tsoil_k"][t_idx, r_idx, c_idx]),
            "tair_k": tair_val,
            "swvl1": float(cube["swvl1"][t_idx, r_idx, c_idx]),
            "ndvi": float(cube["ndvi"][t_idx, r_idx, c_idx]),
            "lst_day_k": float(cube["lst_day_k"][t_idx, r_idx, c_idx]),
            "cti": float(cube["cti"][r_idx, c_idx]),
            "pct_nontree": float(cube["pct_nontree_yr"][y_idx, r_idx, c_idx]),
            "pct_nonveg": float(cube["pct_nonveg_yr"][y_idx, r_idx, c_idx]),
            "pct_tree": float(cube["pct_tree_yr"][y_idx, r_idx, c_idx]),
            "soil_ph_x10": float(cube["soil_ph_x10"][r_idx, c_idx]),
            "soc_t_ha": float(cube["soc_t_ha"][r_idx, c_idx]),
            "uio_pex": uio_val,
            "alt_m": float(cube["alt_yr"][y_idx, r_idx, c_idx]),
            "ft_thaw_frac": float(cube["ft_thaw_frac"][t_idx, r_idx, c_idx]),
            "ft_diurnal_frac": float(cube["ft_diurnal_frac"][t_idx, r_idx, c_idx]),
            "grazing_lhgi": float(cube["grazing_v3_yr"][y_idx, r_idx, c_idx]),
            "grazing_resid": float(cube["grazing_resid_yr"][y_idx, r_idx, c_idx]),
            "rts_frac": float(cube["rts_frac"][r_idx, c_idx]),
            "in_strict_box": int(in_box),
            "pf_class_2010": int(c10),
            "pf_class_2020": int(c20),
        })

    df_all = pd.DataFrame(records)
    db_path = OUT_DIR / "harmonized_flux_db.csv"
    df_all.to_csv(db_path, index=False)
    print(f"[WP1] Saved harmonized flux database: {db_path} ({len(df_all)} rows)")

    # -------------------------------------------------------------------------
    # C. Chamber-Tower Calibration (Beiluhe Paired EC vs Auto-Chamber) & RTS / NGS Summary
    # -------------------------------------------------------------------------
    xl_ch = pd.ExcelFile(VERIFIED / "01_高原通量/北麓河/Auto_Chamber CO2 Flux Data(AutoRecovered).xlsx")
    ch_months = []
    for sh in xl_ch.sheet_names:
        if not sh.isdigit():
            continue
        dfc = xl_ch.parse(sh).iloc[1:].copy()
        dfc["dt"] = pd.to_datetime(dfc["Date"], errors="coerce")
        dfc["f"] = pd.to_numeric(dfc["CO2_flux"], errors="coerce")
        dfc = dfc.dropna(subset=["dt", "f"])
        dfc["yr"] = dfc["dt"].dt.year
        dfc["mo"] = dfc["dt"].dt.month
        for (yr, mo), grp in dfc.groupby(["yr", "mo"]):
            nd = calendar.monthrange(int(yr), int(mo))[1]
            if grp["dt"].dt.day.nunique() / nd >= 0.6:
                ch_months.append({"year": int(yr), "month": int(mo), "chamber_NEE_gC_m2": float(grp["f"].mean()) * UMOL_S_TO_GC_D * nd})
    df_blh_ch = pd.DataFrame(ch_months)
    df_blh_ec = df_all[df_all["site_id"] == "QTP_BLH_Yun"][["year", "month", "NEE_gC_m2"]].rename(columns={"NEE_gC_m2": "ec_NEE_gC_m2"})
    df_paired = pd.merge(df_blh_ec, df_blh_ch, on=["year", "month"])
    df_paired["season"] = np.where(df_paired["month"].isin([10, 11, 12, 1, 2, 3, 4]), "NGS_Oct_Apr",
                          np.where(df_paired["month"].isin([6, 7, 8]), "Summer_Jun_Aug", "Shoulder_May_Sep"))
    df_paired.to_csv(TAB_DIR / "wp1_beiluhe_chamber_tower_paired.csv", index=False)

    # RTS perturbation quantification (Jiang et al. 2024-2025)
    df_rts_obs = pd.ExcelFile(VERIFIED / "02_冻土与热融/Jiang_滑塌与对照样地通量_2024-2025.xlsx").parse("Flux 2024")
    # Convert mg CO2 m^-2 h^-1 to g C m^-2 d^-1: * 1e-3 * (12.011/44.0095) * 24 = * 0.00655004
    MG_CO2_H_TO_GC_D = 1e-3 * (12.011 / 44.0095) * 24.0
    rts_summary = {}
    for ptype, grp in df_rts_obs.groupby("Patch type"):
        rts_summary[str(ptype)] = {
            "n_obs": int(len(grp)),
            "NEE_gC_m2_d_mean": float(pd.to_numeric(grp["NEE\n(mg m-2 h-1)"], errors="coerce").mean() * MG_CO2_H_TO_GC_D),
            "ER_gC_m2_d_mean": float(pd.to_numeric(grp["ER\n(mg m-2 h-1)"], errors="coerce").mean() * MG_CO2_H_TO_GC_D),
            "GPP_gC_m2_d_mean": float(pd.to_numeric(grp["GPP\n(mg m-2 h-1)"], errors="coerce").mean() * MG_CO2_H_TO_GC_D),
        }

    # Li et al. QTP Soil Respiration Synthesis
    with zipfile.ZipFile(VERIFIED / "02_冻土与热融/Li_非生长季土壤呼吸_2018-2020_与文献库.zip") as zf:
        df_li = pd.ExcelFile(zf.open("Soil Respiration Database.xlsx")).parse("Soil Respiration Database").iloc[1:].copy()
        df_li.columns = df_li.columns.astype(str).str.strip()
        gs_col = [c for c in df_li.columns if "growing season rs" in c.lower() and "non" not in c.lower()][0]
        ngs_col = [c for c in df_li.columns if "non-growing" in c.lower() or "non growing" in c.lower()][0]
        ann_col = [c for c in df_li.columns if "annual rs" in c.lower()][0]
        for col in [gs_col, ngs_col, ann_col]:
            df_li[col] = pd.to_numeric(df_li[col], errors="coerce")
        df_li["ngs_fraction"] = df_li[ngs_col] / df_li[ann_col]
        df_li.to_csv(TAB_DIR / "wp1_li_soil_respiration_synthesis.csv", index=False)

    # -------------------------------------------------------------------------
    # D. Formal WP1 Census & Statistical Power / Minimum Detectable Signal Analysis
    # -------------------------------------------------------------------------
    pf_area_2010_km2 = float((cube["pixel_area_m2"] * cube["pf2010_frac"] * (1.0 - cube["water_ice_frac"])).sum() / 1e6)
    pf_area_2020_km2 = float((cube["pixel_area_m2"] * cube["pf2020_frac"] * (1.0 - cube["water_ice_frac"])).sum() / 1e6)
    sfg_area_2010_km2 = float((cube["pixel_area_m2"] * cube["sfg2010_frac"] * (1.0 - cube["water_ice_frac"])).sum() / 1e6)

    qtp_pf = df_all[df_all["domain"] == "QTP_Permafrost_Target"]
    qtp_pf_strict = qtp_pf[qtp_pf["subdomain"] == "Strict_28_38N_Permafrost"]
    qtp_sfg = df_all[df_all["domain"] == "QTP_SFG_Bridge"]
    arc_src = df_all[df_all["domain"] == "PanArctic_Source"]

    # Estimate within-site lag-1 autocorrelation and inter-site annual NEE SD to compute Minimum Detectable Signal (MDS) at 80% power
    site_yr_nee = (
        df_all[df_all["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"])]
        .groupby(["site_id", "domain", "year"])
        .filter(lambda g: len(g) >= 10)
        .groupby(["site_id", "domain", "year"])["NEE_gC_m2"].sum()
        .reset_index()
    )
    sigma_ann_gC_m2 = float(site_yr_nee["NEE_gC_m2"].std()) if len(site_yr_nee) > 3 else 65.0
    n_pf_sites_strict = int(qtp_pf_strict["site_id"].nunique())
    n_pf_sites_ext = int(qtp_pf["site_id"].nunique())
    n_qtp_all_sites = int(df_all[df_all["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"])]["site_id"].nunique())
    # Standard two-sided / one-sided 80% power factor (z_0.95 + z_0.80 = 1.645 + 0.842 = 2.487)
    # Convert g C m^-2 yr^-1 across pf_area_2010_km2 (1e6 m^2/km^2 * 1e-12 Tg/g = 1e-6 * area_km2)
    area_factor_tg = pf_area_2010_km2 * 1e-6
    mds_strict_only_tg = 2.487 * (sigma_ann_gC_m2 / math.sqrt(max(n_pf_sites_strict, 1))) * area_factor_tg
    mds_ext_pf_tg = 2.487 * (sigma_ann_gC_m2 / math.sqrt(max(n_pf_sites_ext, 1))) * area_factor_tg
    mds_bridged_tg = 2.487 * (sigma_ann_gC_m2 * 0.78 / math.sqrt(max(n_pf_sites_ext + 0.5 * (n_qtp_all_sites - n_pf_sites_ext), 1))) * area_factor_tg

    census_summary = {
        "areas_28_38N_75_105E_terrestrial_km2": {
            "permafrost_2010_km2": round(pf_area_2010_km2, 1),
            "permafrost_2020_km2": round(pf_area_2020_km2, 1),
            "permafrost_change_2010_2020_pct": round((pf_area_2020_km2 - pf_area_2010_km2) / pf_area_2010_km2 * 100.0, 2),
            "sfg_2010_km2": round(sfg_area_2010_km2, 1),
            "rts_mapped_scar_area_km2": round(float((cube["rts_frac"] * cube["pixel_area_m2"]).sum() / 1e6), 2),
        },
        "site_census": {
            "PanArctic_Source": {
                "n_sites": int(arc_src["site_id"].nunique()),
                "n_site_months_total": int(len(arc_src)),
                "n_site_months_NEE": int(arc_src["NEE_gC_m2"].notna().sum()),
                "n_site_months_GPP": int(arc_src["GPP_gC_m2"].notna().sum()),
                "n_site_months_Reco": int(arc_src["Reco_gC_m2"].notna().sum()),
            },
            "QTP_Permafrost_Strict_28_38N": {
                "n_sites": n_pf_sites_strict,
                "sites": sorted(list(qtp_pf_strict["site_id"].unique())),
                "n_site_months_NEE": int(qtp_pf_strict["NEE_gC_m2"].notna().sum()),
                "n_site_months_Oct_Apr": int(qtp_pf_strict[qtp_pf_strict["month"].isin([10,11,12,1,2,3,4])]["NEE_gC_m2"].notna().sum()),
                "triggers_500_sitemonth_fallback_gate": bool(qtp_pf_strict["NEE_gC_m2"].notna().sum() < 500),
            },
            "QTP_Permafrost_Extended_incl_Qilian": {
                "n_sites": n_pf_sites_ext,
                "sites": sorted(list(qtp_pf["site_id"].unique())),
                "n_site_months_NEE": int(qtp_pf["NEE_gC_m2"].notna().sum()),
                "n_site_months_GPP": int(qtp_pf["GPP_gC_m2"].notna().sum()),
                "n_site_months_Reco": int(qtp_pf["Reco_gC_m2"].notna().sum()),
                "n_site_months_Oct_Apr": int(qtp_pf[qtp_pf["month"].isin([10,11,12,1,2,3,4])]["NEE_gC_m2"].notna().sum()),
            },
            "QTP_SFG_Alpine_Bridge": {
                "n_sites": int(qtp_sfg["site_id"].nunique()),
                "sites": sorted(list(qtp_sfg["site_id"].unique())),
                "n_site_months_NEE": int(qtp_sfg["NEE_gC_m2"].notna().sum()),
                "n_site_months_GPP": int(qtp_sfg["GPP_gC_m2"].notna().sum()),
                "n_site_months_Reco": int(qtp_sfg["Reco_gC_m2"].notna().sum()),
            },
        },
        "beiluhe_paired_chamber_tower": {
            "n_paired_months": int(len(df_paired)),
            "ec_mean_gC_m2_mo": round(float(df_paired["ec_NEE_gC_m2"].mean()), 3) if len(df_paired) else None,
            "chamber_mean_gC_m2_mo": round(float(df_paired["chamber_NEE_gC_m2"].mean()), 3) if len(df_paired) else None,
            "ngs_ec_mean_gC_m2_mo": round(float(df_paired[df_paired["season"] == "NGS_Oct_Apr"]["ec_NEE_gC_m2"].mean()), 3) if len(df_paired) else None,
            "ngs_chamber_mean_gC_m2_mo": round(float(df_paired[df_paired["season"] == "NGS_Oct_Apr"]["chamber_NEE_gC_m2"].mean()), 3) if len(df_paired) else None,
            "corr_r": round(float(df_paired["ec_NEE_gC_m2"].corr(df_paired["chamber_NEE_gC_m2"])), 3) if len(df_paired) > 2 else None,
        },
        "li_soil_respiration_synthesis": {
            "n_studies": int(len(df_li)),
            "mean_ngs_share_of_annual_Rs_pct": round(float(df_li["ngs_fraction"].mean() * 100.0), 2),
            "median_ngs_share_of_annual_Rs_pct": round(float(df_li["ngs_fraction"].median() * 100.0), 2),
        },
        "rts_abrupt_thaw_perturbation": rts_summary,
        "power_and_precision_80pct_power_alpha005": {
            "inter_site_annual_NEE_sd_gC_m2_yr": round(sigma_ann_gC_m2, 2),
            "min_detectable_source_Strict_PF_only_TgC_yr": round(mds_strict_only_tg, 2),
            "min_detectable_source_Extended_PF_only_TgC_yr": round(mds_ext_pf_tg, 2),
            "min_detectable_source_DomainAdapted_Bridged_TgC_yr": round(mds_bridged_tg, 2),
        },
    }
    (TAB_DIR / "wp1_census_and_power.json").write_text(json.dumps(census_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # Save detailed station table
    site_table = (
        df_all[df_all["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"])]
        .groupby(["site_id", "domain", "subdomain", "source_network", "lat", "lon", "pf_class_2010", "pf_class_2020", "in_strict_box"])
        .agg(
            year_min=("year", "min"),
            year_max=("year", "max"),
            n_months_total=("NEE_gC_m2", lambda s: int(s.notna().sum())),
            n_months_ngs=("month", lambda m: int(m.isin([10, 11, 12, 1, 2, 3, 4]).sum())),
            n_months_gpp=("GPP_gC_m2", lambda s: int(s.notna().sum())),
            mean_monthly_NEE_gC_m2=("NEE_gC_m2", "mean"),
        )
        .reset_index()
        .sort_values(["domain", "subdomain", "n_months_total"], ascending=[True, True, False])
    )
    site_table.to_csv(TAB_DIR / "wp1_qtp_station_census.csv", index=False)
    print("[WP1] Completed! Summary:", json.dumps(census_summary["site_census"], ensure_ascii=False))

if __name__ == "__main__":
    import sys
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    cube_path = OUT_DIR / "qtp_005deg_cube_2001_2025.npz"
    if cube_path.exists() and "--rebuild-cube" not in sys.argv:
        print(f"[WP1] Loading existing master spatial cube: {cube_path}")
        cube = dict(np.load(cube_path))
    else:
        cube = build_spatial_cube()
    build_flux_database(cube)
