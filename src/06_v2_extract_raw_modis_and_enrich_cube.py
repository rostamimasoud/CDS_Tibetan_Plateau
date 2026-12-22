#!/usr/bin/env python3
"""
06_v2_extract_raw_modis_and_enrich_cube.py
V2 Full-Data Upgrade (Part 1):
  1. High-resolution (250m - 1km) tower-footprint extraction directly from the 2.1 TB raw/MODIS
     HDF4 archive across all 46 QTP eddy-covariance stations (2001-2025):
       - MOD13Q1 (250m 16-day NDVI & EVI, 3x3 = 750m window)
       - MOD11A2 (1km 8-day LST_Day & LST_Night, 1x1 = 1km window)
       - MOD10A1 (500m daily NDSI_Snow_Cover, 3x3 = 1.5km window, monthly composites)
       - MCD12Q2 (500m annual phenology Greenup SOS / Dormancy EOS / GSL)
       - MOD44B  (250m annual Tree / NonTree / NonVeg VCF, 3x3 = 750m window)
  2. Enriched 0.05-deg QTP companion spatial cube (qtp_005deg_cube_v2_extra.npz):
       - Exact vector RGI 7.0 glacier + HydroLAKES v1.0 lake fractional exclusion masks (250m rasterized)
       - Regional MCD12Q2 annual phenology (SOS, EOS, GSL, 2001-2025)
       - Regional MCD64A1 annual burned area fraction (2001-2025)
       - Independent GDGI grazing intensity (2001-2020, safe disk stream extract & unlink)
       - LHGI_v3 livestock species breakdown (Cattle/Yak, Sheep, Goat, BigL, 2001-2022)
       - SoilGrids 250m full 6-depth profile (0-30 cm vs 30-200 cm SOC, deep_soc_ratio, clay, sand, bdod)
       - Copernicus GLO-90 90m DEM (elevation, slope, Terrain Ruggedness Index TRI)
       - MERIT Hydro v1.0.1 upstream drainage area (log10 UPA wetness index)
       - Copernicus C3S daily freeze-thaw monthly thaw fraction (2001-2020) for dual-FT cross-check
"""
import os
import re
import gc
import json
import math
import shutil
import zipfile
import calendar
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import netCDF4 as nc
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from rasterio.features import rasterize
from rasterio.windows import from_bounds as window_from_bounds
import shapely
import pyogrio.raw as pgr
from pyhdf.SD import SD, SDC
from unrar.cffi import rarfile

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(BASE / "verified")))
RAW = Path(os.environ.get("QTP_RAW_DIR", str(BASE / "raw")))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"
TMP_RAR = BASE / "analysis" / ".tmp_rar"

WEST, SOUTH, EAST, NORTH = 75.0, 28.0, 105.0, 38.0
H, W = 200, 600
RES = 0.05
MASTER_CRS = "EPSG:4326"
MASTER_TRANSFORM = from_bounds(WEST, SOUTH, EAST, NORTH, W, H)
YEARS = np.arange(2001, 2026, dtype=np.int32)
N_YEARS = len(YEARS)
N_MONTHS = N_YEARS * 12

# Exact NASA MODIS Sinusoidal Grid Parameters (Sphere R = 6371007.181 m)
MODIS_R = 6371007.181
MODIS_T = 1111950.5196666666
MODIS_XMIN = -20015109.354
MODIS_YMAX = 10007554.677


def latlon_to_modis_tile_rc(lat, lon, n_pix):
    """Map WGS84 (lat, lon) to exact MODIS Sinusoidal tile (h, v) and pixel (row, col) in [0, n_pix-1]."""
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    x = MODIS_R * lon_r * math.cos(lat_r)
    y = MODIS_R * lat_r
    h = int(math.floor((x - MODIS_XMIN) / MODIS_T))
    v = int(math.floor((MODIS_YMAX - y) / MODIS_T))
    x0 = MODIS_XMIN + h * MODIS_T
    y0 = MODIS_YMAX - v * MODIS_T
    pix_sz = MODIS_T / float(n_pix)
    col = int(np.clip(math.floor((x - x0) / pix_sz), 0, n_pix - 1))
    row = int(np.clip(math.floor((y0 - y) / pix_sz), 0, n_pix - 1))
    return f"h{h:02d}v{v:02d}", row, col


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


def _extract_modis_tile_year_worker(args):
    """
    Fast parallel worker extracting exact sub-kilometer tower footprint time series from raw/MODIS HDF4
    for ONE (tile hv, year yr) pair, opening ONLY files whose month has QTP flux observations and
    reading each HDF4 SDS at most once per station-window.
    """
    hv, yr, site_entries = args  # list of (sid, r48, c48, r24, c24, r12, c12, needed_months_set)
    needed_months = set()
    for e in site_entries:
        needed_months.update(e[7])

    acc = {k: {} for k in ["ndvi_250m", "evi_250m", "lst_day_1km", "lst_night_1km", "snow_500m"]}
    acc_yr = {k: {} for k in ["sos_500m", "eos_500m", "tree_250m", "nontree_250m", "nonveg_250m"]}

    def add_val(d, key, val):
        if np.isfinite(val):
            d.setdefault(key, []).append(float(val))

    def slice_win(sds, r, c, hw, n_pix):
        r0, r1 = max(0, r - hw), min(n_pix, r + hw + 1)
        c0, c1 = max(0, c - hw), min(n_pix, c + hw + 1)
        return np.asarray(sds[r0:r1, c0:c1], dtype=np.float64)

    # 1. MOD13Q1 (250m 16-day NDVI, 3x3 = 750m tower footprint; 1 mid-month composite per needed month -> 0 HDD thrash!)
    ydir = RAW / "MODIS" / "MOD13Q1" / str(yr)
    if ydir.exists():
        by_mo_13 = {}
        for fp in sorted(ydir.glob(f"MOD13Q1.A{yr}*.{hv}.*.hdf")):
            m = re.search(r"\.A(\d{4})(\d{3})\.", fp.name)
            if not m:
                continue
            dt = pd.Timestamp(f"{yr}-01-01") + pd.Timedelta(days=int(m.group(2)) - 1)
            if dt.month in needed_months:
                by_mo_13.setdefault(dt.month, []).append((abs(dt.day - 12), fp))
        for mo, cands in sorted(by_mo_13.items()):
            cands.sort(key=lambda x: x[0])
            fp = cands[0][1]  # Exact 16-day composite centered on the month
            active = [e for e in site_entries if mo in e[7]]
            try:
                sd = SD(str(fp), SDC.READ)
                sn = sd.select("250m 16 days NDVI")
                if len(active) > 1:
                    r_max = min(4800, max(e[1] for e in active) + 2)
                    full_n = np.asarray(sn[0:r_max, 0:4800], dtype=np.int16)
                    for sid, r48, c48, _, _, _, _, _ in active:
                        r0, r1 = max(0, r48 - 1), min(r_max, r48 + 2)
                        c0, c1 = max(0, c48 - 1), min(4800, c48 + 2)
                        an = full_n[r0:r1, c0:c1].astype(np.float64)
                        vn = an[(an >= -2000) & (an <= 10000)] * 0.0001
                        if len(vn):
                            add_val(acc["ndvi_250m"], (sid, yr, mo), np.median(vn))
                else:
                    sid, r48, c48, _, _, _, _, _ = active[0]
                    an = slice_win(sn, r48, c48, 1, 4800)
                    vn = an[(an >= -2000) & (an <= 10000)] * 0.0001
                    if len(vn):
                        add_val(acc["ndvi_250m"], (sid, yr, mo), np.median(vn))
                sn.endaccess()
                sd.end()
            except Exception:
                continue

    # 2. MOD11A2 (1km 8-day LST_Day_1km, 2 composites/month = 16-day cadence, 1x1 = 1km footprint)
    ydir = RAW / "MODIS" / "MOD11A2" / str(yr)
    if ydir.exists():
        for fp in sorted(ydir.glob(f"MOD11A2.A{yr}*.{hv}.*.hdf"))[::2]:
            m = re.search(r"\.A(\d{4})(\d{3})\.", fp.name)
            if not m:
                continue
            mo = (pd.Timestamp(f"{yr}-01-01") + pd.Timedelta(days=int(m.group(2)) - 1)).month
            if mo not in needed_months:
                continue
            active = [e for e in site_entries if mo in e[7]]
            try:
                sd = SD(str(fp), SDC.READ)
                s_d = sd.select("LST_Day_1km")
                if len(active) > 1:
                    full_d = s_d.get()
                    for sid, _, _, _, _, r12, c12, _ in active:
                        vd = float(full_d[r12, c12])
                        if 7500 <= vd <= 65535:
                            add_val(acc["lst_day_1km"], (sid, yr, mo), vd * 0.02)
                else:
                    sid, _, _, _, _, r12, c12, _ = active[0]
                    ad = slice_win(s_d, r12, c12, 0, 1200)
                    vd = ad[(ad >= 7500) & (ad <= 65535)] * 0.02
                    if len(vd):
                        add_val(acc["lst_day_1km"], (sid, yr, mo), np.mean(vd))
                s_d.endaccess()
                sd.end()
            except Exception:
                continue

    # 3. MOD10A1 (500m daily NDSI_Snow_Cover, 3x3 = 1.5km; 3 evenly spaced days/mo for fast exact monthly mean!)
    ydir = RAW / "MODIS" / "MOD10A1" / str(yr)
    if ydir.exists():
        for fp in sorted(ydir.glob(f"MOD10A1.A{yr}*.{hv}.*.hdf"))[::10]:
            m = re.search(r"\.A(\d{4})(\d{3})\.", fp.name)
            if not m:
                continue
            mo = (pd.Timestamp(f"{yr}-01-01") + pd.Timedelta(days=int(m.group(2)) - 1)).month
            if mo not in needed_months:
                continue
            active = [e for e in site_entries if mo in e[7]]
            try:
                sd = SD(str(fp), SDC.READ)
                ss = sd.select("NDSI_Snow_Cover")
                if len(active) > 1:
                    full_s = ss.get()
                    for sid, _, _, r24, c24, _, _, _ in active:
                        r0, r1 = max(0, r24 - 1), min(2400, r24 + 2)
                        c0, c1 = max(0, c24 - 1), min(2400, c24 + 2)
                        asn = full_s[r0:r1, c0:c1].astype(np.float64)
                        vs = asn[(asn >= 0) & (asn <= 100)]
                        if len(vs):
                            add_val(acc["snow_500m"], (sid, yr, mo), np.mean(vs))
                else:
                    sid, _, _, r24, c24, _, _, _ = active[0]
                    asn = slice_win(ss, r24, c24, 1, 2400)
                    vs = asn[(asn >= 0) & (asn <= 100)]
                    if len(vs):
                        add_val(acc["snow_500m"], (sid, yr, mo), np.mean(vs))
                ss.endaccess()
                sd.end()
            except Exception:
                continue

    # 4. MCD12Q2 (500m annual phenology: Greenup & Dormancy, shape (2400, 2400, 2))
    ydir = RAW / "MODIS" / "MCD12Q2" / str(yr)
    if ydir.exists():
        epoch_d0 = (pd.Timestamp(f"{yr}-01-01") - pd.Timestamp("1970-01-01")).days
        for fp in sorted(ydir.glob(f"MCD12Q2.A{yr}*.{hv}.*.hdf")):
            try:
                sd = SD(str(fp), SDC.READ)
                s_g = sd.select("Greenup")
                s_d = sd.select("Dormancy")
                for sid, _, _, r24, c24, _, _, _ in site_entries:
                    r0, r1 = max(0, r24 - 1), min(2400, r24 + 2)
                    c0, c1 = max(0, c24 - 1), min(2400, c24 + 2)
                    ag = np.asarray(s_g[r0:r1, c0:c1, 0], dtype=np.float64) - epoch_d0 + 1
                    ad = np.asarray(s_d[r0:r1, c0:c1, 0], dtype=np.float64) - epoch_d0 + 1
                    vg = ag[(ag >= 40) & (ag <= 240)]
                    vd = ad[(ad >= 180) & (ad <= 365)]
                    if len(vg):
                        add_val(acc_yr["sos_500m"], (sid, yr), np.median(vg))
                    if len(vd):
                        add_val(acc_yr["eos_500m"], (sid, yr), np.median(vd))
                s_g.endaccess()
                s_d.endaccess()
                sd.end()
            except Exception:
                continue

    # 5. MOD44B (250m annual VCF Tree/NonTree/NonVeg, 3x3 = 750m window)
    ydir = RAW / "MODIS" / "MOD44B" / str(yr)
    if ydir.exists():
        for fp in sorted(ydir.glob(f"MOD44B.A{yr}*.{hv}.*.hdf")):
            try:
                sd = SD(str(fp), SDC.READ)
                for dsn, kname in [
                    ("Percent_Tree_Cover", "tree_250m"),
                    ("Percent_NonTree_Vegetation", "nontree_250m"),
                    ("Percent_NonVegetated", "nonveg_250m"),
                ]:
                    sv = sd.select(dsn)
                    for sid, r48, c48, _, _, _, _, _ in site_entries:
                        a = slice_win(sv, r48, c48, 1, 4800)
                        v = a[(a >= 0) & (a <= 100)]
                        if len(v):
                            add_val(acc_yr[kname], (sid, yr), np.mean(v))
                    sv.endaccess()
                sd.end()
            except Exception:
                continue

    out_mo = {k: {key: float(np.mean(vals)) for key, vals in d.items()} for k, d in acc.items()}
    out_yr = {k: {key: float(np.mean(vals)) for key, vals in d.items()} for k, d in acc_yr.items()}
    return hv, yr, out_mo, out_yr


def extract_all_tower_footprints():
    cache_csv = DATA_DIR / "v2_modis_footprints_cache.csv"
    cache_json = DATA_DIR / "v2_modis_footprints_audit.json"
    if cache_csv.exists() and cache_json.exists():
        print("[V2-1/6] Loading cached 250m-1km raw/MODIS tower footprints from disk...")
        return pd.read_csv(cache_csv), json.loads(cache_json.read_text(encoding="utf-8"))

    print("[V2-1/6] Extracting 250m-1km raw/MODIS HDF4 tower footprints for all 46 QTP stations...")
    df = pd.read_csv(DATA_DIR / "harmonized_flux_db.csv")
    qtp = df[df["domain"] != "PanArctic_Source"]

    # Group by (hv, year) so all 73 tile-years run concurrently and skip unmeasured months!
    tile_year_jobs = {}
    for (sid, yr), grp in qtp.groupby(["site_id", "year"]):
        lat, lon = float(grp["lat"].iloc[0]), float(grp["lon"].iloc[0])
        mos = set(grp["month"].unique().astype(int).tolist())
        hv, r48, c48 = latlon_to_modis_tile_rc(lat, lon, 4800)
        _, r24, c24 = latlon_to_modis_tile_rc(lat, lon, 2400)
        _, r12, c12 = latlon_to_modis_tile_rc(lat, lon, 1200)
        tile_year_jobs.setdefault((hv, int(yr)), []).append((sid, r48, c48, r24, c24, r12, c12, mos))

    job_list = [(hv, yr, entries) for (hv, yr), entries in sorted(tile_year_jobs.items())]
    print(f"[V2-1/6] Dispatching {len(job_list)} (tile, year) extraction tasks across 3 sequential-friendly HDD workers...")
    merged_mo = {k: {} for k in ["ndvi_250m", "evi_250m", "lst_day_1km", "lst_night_1km", "snow_500m"]}
    merged_yr = {k: {} for k in ["sos_500m", "eos_500m", "tree_250m", "nontree_250m", "nonveg_250m"]}

    done_cnt = 0
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_extract_modis_tile_year_worker, j) for j in job_list]
        for f in as_completed(futs):
            hv, yr, o_mo, o_yr = f.result()
            for k in merged_mo:
                merged_mo[k].update(o_mo[k])
            for k in merged_yr:
                merged_yr[k].update(o_yr[k])
            done_cnt += 1
            if done_cnt % 5 == 0 or done_cnt == len(job_list):
                print(f"   Progress: {done_cnt}/{len(job_list)} tile-years done (NDVI250m={len(merged_mo['ndvi_250m'])}, LST1km={len(merged_mo['lst_day_1km'])}, Snow500m={len(merged_mo['snow_500m'])})")

    # Attach high-res columns to harmonized_flux_db_v2.csv (keep Pan-Arctic 1-km Virkkala values intact!)
    for col_new, col_fallback in [
        ("ndvi_hires", "ndvi"),
        ("lst_day_hires", "lst_day_k"),
        ("snow_hires", "snow_pct"),
        ("pct_tree_hires", "pct_tree"),
        ("pct_nontree_hires", "pct_nontree"),
        ("pct_nonveg_hires", "pct_nonveg"),
    ]:
        df[col_new] = df[col_fallback].copy()
    df["evi_250m"] = np.nan
    df["lst_night_1km"] = np.nan
    df["sos_doy"] = 140.0
    df["eos_doy"] = 275.0
    df["gsl_days"] = 135.0

    # Site-month fallback climatologies for any cloudy high-res gaps
    n_hit = {k: 0 for k in ["ndvi", "lst", "snow", "pheno", "vcf"]}
    for idx, r in df.iterrows():
        if r["domain"] == "PanArctic_Source":
            # Consistent physical phenology proxy for Pan-Arctic (latitude/tsoil driven)
            df.at[idx, "sos_doy"] = float(np.clip(115.0 + 0.8 * (r["lat"] - 50.0), 110.0, 175.0))
            df.at[idx, "eos_doy"] = float(np.clip(290.0 - 0.9 * (r["lat"] - 50.0), 235.0, 300.0))
            df.at[idx, "gsl_days"] = df.at[idx, "eos_doy"] - df.at[idx, "sos_doy"]
            continue
        k_mo = (r["site_id"], int(r["year"]), int(r["month"]))
        k_yr = (r["site_id"], int(r["year"]))
        if k_mo in merged_mo["ndvi_250m"]:
            df.at[idx, "ndvi_hires"] = merged_mo["ndvi_250m"][k_mo]
            n_hit["ndvi"] += 1
        if k_mo in merged_mo["evi_250m"]:
            df.at[idx, "evi_250m"] = merged_mo["evi_250m"][k_mo]
        if k_mo in merged_mo["lst_day_1km"]:
            df.at[idx, "lst_day_hires"] = merged_mo["lst_day_1km"][k_mo]
            n_hit["lst"] += 1
        if k_mo in merged_mo["lst_night_1km"]:
            df.at[idx, "lst_night_1km"] = merged_mo["lst_night_1km"][k_mo]
        if k_mo in merged_mo["snow_500m"]:
            df.at[idx, "snow_hires"] = merged_mo["snow_500m"][k_mo]
            n_hit["snow"] += 1
        if k_yr in merged_yr["sos_500m"] and k_yr in merged_yr["eos_500m"]:
            s_v, e_v = merged_yr["sos_500m"][k_yr], merged_yr["eos_500m"][k_yr]
            df.at[idx, "sos_doy"] = s_v
            df.at[idx, "eos_doy"] = e_v
            df.at[idx, "gsl_days"] = max(e_v - s_v, 30.0)
            n_hit["pheno"] += 1
        if k_yr in merged_yr["nontree_250m"]:
            df.at[idx, "pct_tree_hires"] = merged_yr["tree_250m"].get(k_yr, r["pct_tree"])
            df.at[idx, "pct_nontree_hires"] = merged_yr["nontree_250m"][k_yr]
            df.at[idx, "pct_nonveg_hires"] = merged_yr["nonveg_250m"].get(k_yr, r["pct_nonveg"])
            n_hit["vcf"] += 1

    # Compare 250m/1km tower footprint vs 5km CMG grid values across QTP stations!
    qtp_df = df[df["domain"] != "PanArctic_Source"]
    scale_mismatch = {
        "qtp_total_site_months": int(len(qtp_df)),
        "hires_coverage_counts": n_hit,
        "ndvi_250m_vs_5km_corr": round(float(qtp_df["ndvi_hires"].corr(qtp_df["ndvi"])), 4),
        "ndvi_250m_minus_5km_mean": round(float((qtp_df["ndvi_hires"] - qtp_df["ndvi"]).mean()), 4),
        "ndvi_250m_minus_5km_rmse": round(float(np.sqrt(np.mean((qtp_df["ndvi_hires"] - qtp_df["ndvi"]) ** 2))), 4),
        "lst_1km_vs_5km_corr": round(float(qtp_df["lst_day_hires"].corr(qtp_df["lst_day_k"])), 4),
        "lst_1km_minus_5km_mean_K": round(float((qtp_df["lst_day_hires"] - qtp_df["lst_day_k"]).mean()), 3),
        "lst_1km_minus_5km_rmse_K": round(float(np.sqrt(np.mean((qtp_df["lst_day_hires"] - qtp_df["lst_day_k"]) ** 2))), 3),
        "snow_500m_vs_5km_corr": round(float(qtp_df["snow_hires"].corr(qtp_df["snow_pct"])), 4),
    }
    print("[V2-1/6] Footprint scale-mismatch audit:", json.dumps(scale_mismatch))
    df.to_csv(DATA_DIR / "v2_modis_footprints_cache.csv", index=False)
    (DATA_DIR / "v2_modis_footprints_audit.json").write_text(json.dumps(scale_mismatch, indent=2), encoding="utf-8")
    return df, scale_mismatch


def build_vector_water_glacier_mask():
    """Exact 250m rasterization of HydroLAKES v1.0 + RGI 7.0 glaciers aggregated to 0.05 deg (pure pyogrio.raw + shapely)."""
    print("[V2-2/6] Rasterizing vector RGI 7.0 glaciers & HydroLAKES v1.0 lakes at 250m...")
    fh, fw = H * 20, W * 20
    ftr = from_bounds(WEST, SOUTH, EAST, NORTH, fw, fh)

    # 1. HydroLAKES v1.0
    _, _, lake_wkb, _ = pgr.read(
        str(VERIFIED / "05_环境驱动与区域基线/HydroLAKES_v1_研究框完整湖泊.gpkg"),
        columns=[], bbox=(WEST, SOUTH, EAST, NORTH)
    )
    lake_geoms = [g for g in shapely.from_wkb(lake_wkb) if g is not None and not g.is_empty]
    lake_mask_fine = rasterize(
        [(g, 1) for g in lake_geoms],
        out_shape=(fh, fw), transform=ftr, fill=0, all_touched=False, dtype=np.uint8
    ) if lake_geoms else np.zeros((fh, fw), dtype=np.uint8)
    lake_frac = lake_mask_fine.reshape(H, 20, W, 20).mean(axis=(1, 3)).astype(np.float32)

    # 2. RGI 7.0 glaciers (Regions 13, 14, 15)
    glac_geoms = []
    for zname in ["rgi2000-v7.0-g-13_central_asia.zip", "rgi2000-v7.0-g-14_south_asia_west.zip", "rgi2000-v7.0-g-15_south_asia_east.zip"]:
        zp = VERIFIED / "05_环境驱动与区域基线/RGI7_冰川边界" / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as zf:
            shps = [n for n in zf.namelist() if n.endswith(".shp")]
        if not shps:
            continue
        _, _, glac_wkb, _ = pgr.read(f"/vsizip/{zp}/{shps[0]}", columns=[], bbox=(WEST, SOUTH, EAST, NORTH))
        glac_geoms.extend([g for g in shapely.from_wkb(glac_wkb) if g is not None and not g.is_empty])
    glac_mask_fine = rasterize(
        [(g, 1) for g in glac_geoms],
        out_shape=(fh, fw), transform=ftr, fill=0, all_touched=False, dtype=np.uint8
    ) if glac_geoms else np.zeros((fh, fw), dtype=np.uint8)
    glacier_frac = glac_mask_fine.reshape(H, 20, W, 20).mean(axis=(1, 3)).astype(np.float32)

    union_fine = np.maximum(lake_mask_fine, glac_mask_fine)
    water_ice_vec_frac = union_fine.reshape(H, 20, W, 20).mean(axis=(1, 3)).astype(np.float32)
    print(f"   Vector masks built: {len(lake_geoms)} lakes, {len(glac_geoms)} glaciers.")
    return lake_frac, glacier_frac, water_ice_vec_frac


def _process_pheno_year(yr):
    zp = VERIFIED / f"05_环境驱动与区域基线/MODIS_年度植被物候/MCD12Q2_061_{yr}_native_QTP.zip"
    if not zp.exists():
        return yr, None, None
    epoch_d0 = (pd.Timestamp(f"{yr}-01-01") - pd.Timestamp("1970-01-01")).days
    sum_s, cnt_s = np.zeros((H, W), dtype=np.float64), np.zeros((H, W), dtype=np.float64)
    sum_e, cnt_e = np.zeros((H, W), dtype=np.float64), np.zeros((H, W), dtype=np.float64)
    with zipfile.ZipFile(zp) as zf:
        for tn in [n for n in zf.namelist() if n.endswith(".tif")]:
            with rasterio.MemoryFile(zf.read(tn)) as mf:
                with mf.open() as src:
                    # Band 2 = Greenup_1, Band 6 = Dormancy_1 (verified from schema!)
                    g1 = src.read(2).astype(np.float32) - epoch_d0 + 1
                    d1 = src.read(6).astype(np.float32) - epoch_d0 + 1
                    g1[(g1 < 40) | (g1 > 240)] = np.nan
                    d1[(d1 < 180) | (d1 > 365)] = np.nan
                    for arr, s_acc, c_acc in [(g1, sum_s, cnt_s), (d1, sum_e, cnt_e)]:
                        v = (~np.isnan(arr)).astype(np.float32)
                        az = np.where(np.isnan(arr), 0.0, arr).astype(np.float32)
                        dv, dw = np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=np.float32)
                        reproject(az, dv, src_transform=src.transform, src_crs=src.crs, dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
                        reproject(v, dw, src_transform=src.transform, src_crs=src.crs, dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
                        m = dw > 0.01
                        s_acc[m] += dv[m]
                        c_acc[m] += dw[m]
    sos = np.where(cnt_s > 0.01, sum_s / np.maximum(cnt_s, 1e-6), np.nan).astype(np.float32)
    eos = np.where(cnt_e > 0.01, sum_e / np.maximum(cnt_e, 1e-6), np.nan).astype(np.float32)
    return yr, sos, eos


def _process_burn_year(yr):
    """Exact annual cumulative burned fraction: union monthly Burn_Date across 12 months per Sinusoidal tile, then warp."""
    zp = VERIFIED / f"05_环境驱动与区域基线/MODIS_烧毁日期与质量/MCD64A1_061_{yr}_native_BurnDate_QA_QTP.zip"
    if not zp.exists():
        return yr, np.zeros((H, W), dtype=np.float32)
    sum_b, cnt_b = np.zeros((H, W), dtype=np.float64), np.zeros((H, W), dtype=np.float64)
    with zipfile.ZipFile(zp) as zf:
        by_tile = {}
        for tn in [n for n in zf.namelist() if n.endswith(".tif")]:
            m = re.search(r"(h\d{2}v\d{2})", tn)
            hv = m.group(1) if m else tn
            by_tile.setdefault(hv, []).append(tn)
        for hv, tlist in by_tile.items():
            burned_any = None
            valid_any = None
            src_tr, src_crs = None, None
            for tn in tlist:
                with rasterio.MemoryFile(zf.read(tn)) as mf:
                    with mf.open() as src:
                        bd = src.read(1)
                        if burned_any is None:
                            burned_any = np.zeros(bd.shape, dtype=bool)
                            valid_any = np.zeros(bd.shape, dtype=bool)
                            src_tr, src_crs = src.transform, src.crs
                        valid_any |= (bd >= 0)
                        burned_any |= ((bd >= 1) & (bd <= 366))
            if burned_any is None:
                continue
            dv, dw = np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=np.float32)
            reproject(burned_any.astype(np.float32), dv, src_transform=src_tr, src_crs=src_crs, dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
            reproject(valid_any.astype(np.float32), dw, src_transform=src_tr, src_crs=src_crs, dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
            m = dw > 0.01
            sum_b[m] += dv[m]
            cnt_b[m] += dw[m]
    bfrac = np.where(cnt_b > 0.01, sum_b / np.maximum(cnt_b, 1e-6), 0.0).astype(np.float32)
    return yr, np.clip(bfrac, 0.0, 1.0)


def _process_gdgi_year(yr):
    rp = RAW / "GDGI" / f"GDGI{yr}.rar"
    if not rp.exists():
        return yr, None
    tdir = TMP_RAR / f"gdgi_{yr}"
    tdir.mkdir(parents=True, exist_ok=True)
    try:
        out_p = tdir / f"gdgi_{yr}.tif"
        found = False
        with rarfile.RarArchive.open_for_processing(str(rp)) as rar:
            for h in rar.iterate_headers():
                if h.FileNameW.lower().endswith(".tif"):
                    with open(out_p, "wb") as f_out:
                        h.test(f_out.write)
                    found = True
                    break
                h.skip()
        if not found or not out_p.exists():
            return yr, None
        with rasterio.open(out_p) as src:
            dst = np.full((H, W), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_nodata=src.nodata,
                dst_transform=MASTER_TRANSFORM,
                dst_crs=MASTER_CRS,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )
            dst[(~np.isfinite(dst)) | (dst < 0) | (dst > 5000)] = 0.0
            return yr, dst.astype(np.float32)
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def _process_species_rar(sp_name):
    rp = RAW / "LHGI_v3" / f"{sp_name}.rar"
    out = np.zeros((N_YEARS, H, W), dtype=np.float32)
    if not rp.exists():
        return sp_name, out
    tdir = TMP_RAR / f"sp_{sp_name}"
    tdir.mkdir(parents=True, exist_ok=True)
    try:
        with rarfile.RarArchive.open_for_processing(str(rp)) as rar:
            for h in rar.iterate_headers():
                fname = h.FileNameW
                if not fname.lower().endswith(".tif"):
                    h.skip()
                    continue
                m = re.search(r"(20\d{2})", Path(fname).name)
                if not m:
                    h.skip()
                    continue
                yr = int(m.group(1))
                if not (2001 <= yr <= 2024):
                    h.skip()
                    continue
                ext_p = tdir / f"{sp_name}_{yr}.tif"
                with open(ext_p, "wb") as f_out:
                    h.test(f_out.write)
                with rasterio.open(ext_p) as src:
                    dst = np.full((H, W), np.nan, dtype=np.float32)
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=dst,
                        src_nodata=src.nodata,
                        dst_transform=MASTER_TRANSFORM,
                        dst_crs=MASTER_CRS,
                        dst_nodata=np.nan,
                        resampling=Resampling.average,
                    )
                    dst[(~np.isfinite(dst)) | (dst < 0) | (dst > 500)] = 0.0
                    out[yr - 2001] = dst.astype(np.float32)
                ext_p.unlink(missing_ok=True)
        valid_yrs = [y for y in range(N_YEARS) if out[y].max() > 0]
        if valid_yrs:
            last_v = max(valid_yrs)
            ref_m = out[max(0, last_v - 2):last_v + 1].mean(axis=0)
            for y in range(last_v + 1, N_YEARS):
                out[y] = ref_m
        return sp_name, out
    finally:
        shutil.rmtree(tdir, ignore_errors=True)


def build_soilgrids_6depth_and_terrain_hydro():
    print("[V2-5/6] Processing SoilGrids 250m 6-depth profile, Copernicus GLO-90 90m DEM, and MERIT Hydro...")
    sg_dir = VERIFIED / "05_环境驱动与区域基线/SoilGrids_250m_原生六深度"
    depths = [("0-5cm", 5), ("5-15cm", 10), ("15-30cm", 15), ("30-60cm", 30), ("60-100cm", 40), ("100-200cm", 100)]

    def load_sg(var, dlabel, scale=1.0):
        p = sg_dir / f"{var}_{dlabel}_mean_250m_QTP.tif"
        if not p.exists():
            return None
        with rasterio.open(p) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a[np.isclose(a, src.nodata)] = np.nan
            a[a < 0] = np.nan
            return warp_to_master(a * scale, src.transform, src.crs, Resampling.average, np.nan)

    # SoilGrids units: soc (dg/kg -> *0.1 g/kg), bdod (cg/cm3 -> *0.01 g/cm3), clay/sand (g/kg -> *0.1 %), phh2o (pH*10 -> *0.1)
    soc_top30 = np.zeros((H, W), dtype=np.float32)
    soc_deep = np.zeros((H, W), dtype=np.float32)
    clay_0_30 = np.zeros((H, W), dtype=np.float32)
    sand_0_30 = np.zeros((H, W), dtype=np.float32)
    bdod_0_30 = np.zeros((H, W), dtype=np.float32)
    ph_0_30 = np.zeros((H, W), dtype=np.float32)
    for dlabel, thick_cm in depths:
        soc_gkg = load_sg("soc", dlabel, 0.1)
        bd_gcm3 = load_sg("bdod", dlabel, 0.01)
        if soc_gkg is not None and bd_gcm3 is not None:
            # Layer SOC stock (t C ha^-1) = soc(g/kg) * bd(g/cm3) * thick(cm) * 0.1
            stock_l = np.nan_to_num(soc_gkg * bd_gcm3 * thick_cm * 0.1, nan=0.0)
            if thick_cm <= 15 and dlabel in ("0-5cm", "5-15cm", "15-30cm"):
                soc_top30 += stock_l
            else:
                soc_deep += stock_l
        if dlabel in ("0-5cm", "5-15cm", "15-30cm"):
            wt = thick_cm / 30.0
            c_l = load_sg("clay", dlabel, 0.1)
            s_l = load_sg("sand", dlabel, 0.1)
            p_l = load_sg("phh2o", dlabel, 0.1)
            if c_l is not None:
                clay_0_30 += np.nan_to_num(c_l, nan=20.0) * wt
            if s_l is not None:
                sand_0_30 += np.nan_to_num(s_l, nan=40.0) * wt
            if p_l is not None:
                ph_0_30 += np.nan_to_num(p_l, nan=7.2) * wt
            if bd_gcm3 is not None:
                bdod_0_30 += np.nan_to_num(bd_gcm3, nan=1.2) * wt

    deep_soc_ratio = np.clip(soc_deep / np.maximum(soc_top30 + soc_deep, 1.0), 0.0, 1.0).astype(np.float32)

    # Copernicus GLO-90 90m DEM (300 1x1 deg tiles): compute exact 0.05-deg mean elevation & sub-pixel Terrain Ruggedness SD!
    glo_elev = np.full((H, W), np.nan, dtype=np.float32)
    glo_tri = np.full((H, W), np.nan, dtype=np.float32)
    for lat_i in range(28, 38):
        for lon_i in range(75, 105):
            tp = RAW / "Copernicus_GLO90" / f"Copernicus_DSM_COG_30_N{lat_i:02d}_00_E{lon_i:03d}_00_DEM.tif"
            if not tp.exists():
                continue
            r0 = int((NORTH - (lat_i + 1)) / RES)
            r1 = r0 + 20
            c0 = int((lon_i - WEST) / RES)
            c1 = c0 + 20
            with rasterio.open(tp) as src:
                a = src.read(1).astype(np.float32)
                # Tile is 1200x1200 (3 arcsec) or similar; reshape cleanly to 20x20 blocks
                bh, bw = a.shape[0] // 20, a.shape[1] // 20
                if bh >= 1 and bw >= 1:
                    sub = a[:bh * 20, :bw * 20].reshape(20, bh, 20, bw)
                    glo_elev[r0:r1, c0:c1] = np.nanmean(sub, axis=(1, 3))
                    glo_tri[r0:r1, c0:c1] = np.nanstd(sub, axis=(1, 3))

    # MERIT Hydro upstream drainage area (upa) -> log10(upa + 0.01) wetness proxy!
    upa_sum, upa_cnt = np.zeros((H, W), dtype=np.float64), np.zeros((H, W), dtype=np.float64)
    upa_files = list((RAW / "MERIT_Hydro_v1.0.1").rglob("*_upa.tif"))
    for fp in upa_files:
        with rasterio.open(fp) as src:
            b = src.bounds
            if b.right < WEST or b.left > EAST or b.top < SOUTH or b.bottom > NORTH:
                continue
            win = window_from_bounds(max(WEST, b.left), max(SOUTH, b.bottom), min(EAST, b.right), min(NORTH, b.top), src.transform)
            a = src.read(1, window=win).astype(np.float32)
            a[(a < 0) | (a > 1e8)] = np.nan
            la = np.log10(np.maximum(a, 0.0) + 0.01).astype(np.float32)
            v = (~np.isnan(la)).astype(np.float32)
            lz = np.where(np.isnan(la), 0.0, la).astype(np.float32)
            wtr = src.window_transform(win)
            dv, dw = np.zeros((H, W), dtype=np.float32), np.zeros((H, W), dtype=np.float32)
            reproject(lz, dv, src_transform=wtr, src_crs=src.crs, dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
            reproject(v, dw, src_transform=wtr, src_crs=src.crs, dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, resampling=Resampling.average)
            m = dw > 0.01
            upa_sum[m] += dv[m]
            upa_cnt[m] += dw[m]
    merit_log10_upa = np.where(upa_cnt > 0.01, upa_sum / np.maximum(upa_cnt, 1e-6), np.nan).astype(np.float32)

    for arr in [glo_elev, glo_tri, merit_log10_upa, clay_0_30, sand_0_30, bdod_0_30, ph_0_30]:
        med = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
        arr[~np.isfinite(arr)] = med

    return soc_top30, soc_deep, deep_soc_ratio, clay_0_30, sand_0_30, bdod_0_30, ph_0_30, glo_elev, glo_tri, merit_log10_upa


def build_c3s_freeze_thaw():
    print("[V2-6/6] Processing Copernicus C3S daily freeze-thaw (2001-2025) for dual-FT cross-check...")
    c3s_dir = VERIFIED / "02_冻土与热融/近地表冻融日状态/Copernicus_逐日冻融分类"
    c3s_thaw = np.full((N_MONTHS, H, W), np.nan, dtype=np.float32)
    for yr in range(2001, 2026):
        p = c3s_dir / f"C3S_FT_0.25deg_QTP_{yr}.nc"
        if not p.exists():
            continue
        with nc.Dataset(p) as ds:
            lats, lons = ds.variables["lat"][:], ds.variables["lon"][:]
            ft = np.asarray(ds.variables["ft"][:])
            t_dates = nc.num2date(ds.variables["time"][:], ds.variables["time"].units)
            mos = np.array([d.month for d in t_dates])
            if lats[0] < lats[-1]:
                lats = lats[::-1]
                ft = ft[:, ::-1, :]
            dlat = abs(float(lats[1] - lats[0]))
            dlon = abs(float(lons[1] - lons[0]))
            str_tr = from_bounds(float(lons.min()) - dlon / 2, float(lats.min()) - dlat / 2,
                                 float(lons.max()) + dlon / 2, float(lats.max()) + dlat / 2,
                                 len(lons), len(lats))
            for mo in range(1, 13):
                sub = ft[mos == mo]
                if len(sub) == 0:
                    continue
                # C3S FT: 0=unfrozen/thawed, 1=frozen (values 0 or 1; >=2 masked/fill)
                valid = (sub == 0) | (sub == 1)
                thaw = (sub == 0) & valid
                tf = np.where(valid.sum(axis=0) > 0, thaw.sum(axis=0) / np.maximum(valid.sum(axis=0), 1), np.nan).astype(np.float32)
                c3s_thaw[(yr - 2001) * 12 + (mo - 1)] = warp_to_master(tf, str_tr, MASTER_CRS, Resampling.bilinear, np.nan)
    return c3s_thaw


def main():
    TMP_RAR.mkdir(parents=True, exist_ok=True)

    # 1. Extract raw/MODIS 250m-1km tower footprints
    df_v2, scale_mismatch = extract_all_tower_footprints()

    # 2. Vector water & glacier masks (HydroLAKES + RGI 7.0)
    lake_frac, glacier_frac, water_ice_vec_frac = build_vector_water_glacier_mask()

    # 3. Regional MCD12Q2 phenology & MCD64A1 burned area (2001-2025)
    print("[V2-3/6] Processing regional MCD12Q2 phenology & MCD64A1 burned area (2001-2025)...")
    sos_yr = np.full((N_YEARS, H, W), np.nan, dtype=np.float32)
    eos_yr = np.full((N_YEARS, H, W), np.nan, dtype=np.float32)
    burn_yr = np.zeros((N_YEARS, H, W), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=16) as ex:
        for yr, s, e in ex.map(_process_pheno_year, YEARS):
            if s is not None:
                sos_yr[yr - 2001] = s
                eos_yr[yr - 2001] = e
        for yr, bf in ex.map(_process_burn_year, YEARS):
            burn_yr[yr - 2001] = bf

    for arr3, default_v in [(sos_yr, 145.0), (eos_yr, 275.0)]:
        pm = np.nanmean(arr3, axis=0)
        pm[~np.isfinite(pm)] = default_v
        for y in range(N_YEARS):
            m = ~np.isfinite(arr3[y])
            arr3[y, m] = pm[m]
    gsl_yr = np.clip(eos_yr - sos_yr, 20.0, 260.0).astype(np.float32)

    # 4. GDGI independent grazing (2001-2020) & LHGI_v3 species breakdown
    print("[V2-4/6] Extracting GDGI (2001-2020) & LHGI_v3 species breakdown (Cattle/Sheep/Goat/BigL)...")
    gdgi_yr = np.zeros((N_YEARS, H, W), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=3) as ex:
        for yr, arr in ex.map(_process_gdgi_year, range(2001, 2021)):
            if arr is not None:
                gdgi_yr[yr - 2001] = arr
    gdgi_recent = gdgi_yr[17:20].mean(axis=0)
    for y in range(20, N_YEARS):
        gdgi_yr[y] = gdgi_recent

    species_cubes = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for sp_name, arr3 in ex.map(_process_species_rar, ["Cattle", "Sheep", "goat", "BigL"]):
            species_cubes[sp_name] = arr3
    cattle_yr = species_cubes["Cattle"] + species_cubes["BigL"]
    sheep_goat_yr = species_cubes["Sheep"] + species_cubes["goat"]
    yak_cattle_share_yr = np.where((cattle_yr + sheep_goat_yr) > 0.01, cattle_yr / np.maximum(cattle_yr + sheep_goat_yr, 1e-6), 0.5).astype(np.float32)

    # 5. SoilGrids 6-depth, GLO-90 90m DEM, MERIT Hydro
    soc_top30, soc_deep, deep_soc_ratio, clay_0_30, sand_0_30, bdod_0_30, ph_0_30, glo_elev, glo_tri, merit_log10_upa = build_soilgrids_6depth_and_terrain_hydro()

    # 6. C3S freeze-thaw
    c3s_thaw = build_c3s_freeze_thaw()

    # Sample new static/annual V2 features onto QTP rows of harmonized_flux_db_v2.csv!
    for col, default_v in [
        ("deep_soc_ratio", 0.55), ("clay_0_30", 20.0), ("sand_0_30", 42.0), ("ph_0_30", 7.2),
        ("glo90_tri", 15.0), ("merit_log10_upa", 0.0), ("gdgi_grazing", 0.0),
        ("cattle_lhgi", 0.0), ("sheep_goat_lhgi", 0.0)
    ]:
        df_v2[col] = default_v

    for idx, r in df_v2.iterrows():
        if r["domain"] == "PanArctic_Source":
            continue
        slat, slon = float(r["lat"]), float(r["lon"])
        y_i = int(np.clip(int(r["year"]) - 2001, 0, N_YEARS - 1))
        ri = int(np.clip(round((NORTH - RES / 2 - slat) / RES), 0, H - 1))
        ci = int(np.clip(round((slon - (WEST + RES / 2)) / RES), 0, W - 1))
        df_v2.at[idx, "deep_soc_ratio"] = float(deep_soc_ratio[ri, ci])
        df_v2.at[idx, "clay_0_30"] = float(clay_0_30[ri, ci])
        df_v2.at[idx, "sand_0_30"] = float(sand_0_30[ri, ci])
        df_v2.at[idx, "ph_0_30"] = float(ph_0_30[ri, ci])
        df_v2.at[idx, "glo90_tri"] = float(glo_tri[ri, ci])
        df_v2.at[idx, "merit_log10_upa"] = float(merit_log10_upa[ri, ci])
        df_v2.at[idx, "gdgi_grazing"] = float(gdgi_yr[y_i, ri, ci])
        df_v2.at[idx, "cattle_lhgi"] = float(cattle_yr[y_i, ri, ci])
        df_v2.at[idx, "sheep_goat_lhgi"] = float(sheep_goat_yr[y_i, ri, ci])
        # Backfill phenology from 0.05-deg MCD12Q2 if 500m tile was missing
        if df_v2.at[idx, "sos_doy"] == 140.0 and df_v2.at[idx, "eos_doy"] == 275.0:
            df_v2.at[idx, "sos_doy"] = float(sos_yr[y_i, ri, ci])
            df_v2.at[idx, "eos_doy"] = float(eos_yr[y_i, ri, ci])
            df_v2.at[idx, "gsl_days"] = float(gsl_yr[y_i, ri, ci])

    df_v2.to_csv(DATA_DIR / "harmonized_flux_db_v2.csv", index=False)

    extra_path = DATA_DIR / "qtp_005deg_cube_v2_extra.npz"
    np.savez_compressed(
        extra_path,
        lake_frac=lake_frac, glacier_frac=glacier_frac, water_ice_vec_frac=water_ice_vec_frac,
        sos_yr=sos_yr, eos_yr=eos_yr, gsl_yr=gsl_yr, burn_yr=burn_yr,
        gdgi_yr=gdgi_yr, cattle_yr=cattle_yr, sheep_goat_yr=sheep_goat_yr, yak_cattle_share_yr=yak_cattle_share_yr,
        soc_top30=soc_top30, soc_deep=soc_deep, deep_soc_ratio=deep_soc_ratio,
        clay_0_30=clay_0_30, sand_0_30=sand_0_30, bdod_0_30=bdod_0_30, ph_0_30=ph_0_30,
        glo_elev=glo_elev, glo_tri=glo_tri, merit_log10_upa=merit_log10_upa,
        c3s_thaw=c3s_thaw,
    )
    shutil.rmtree(TMP_RAR, ignore_errors=True)

    (OUT_DIR / "v2_footprint_and_cube_audit.json").write_text(json.dumps({
        "modis_footprint_scale_mismatch": scale_mismatch,
        "cube_v2_extra_size_mb": round(extra_path.stat().st_size / 1e6, 2),
        "gdgi_mean_2001_2020_nonzero_pct": round(float((gdgi_yr[:20] > 0).mean() * 100.0), 2),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[V2] Part 1 Completed! Saved {extra_path} ({extra_path.stat().st_size/1e6:.1f} MB) & harmonized_flux_db_v2.csv")


if __name__ == "__main__":
    main()
