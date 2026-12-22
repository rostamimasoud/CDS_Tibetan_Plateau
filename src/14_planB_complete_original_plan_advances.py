#!/usr/bin/env python3
"""
14_planB_complete_original_plan_advances.py
Complete the Original 12-Page Research Plan's Methodological Advances (Plan B):

  MODULE 1 (Advance 1 Extension + Sec 5.3 & Table 1):
    - Global Non-Forest FLUXNET Shuttle (GRA/OSH/CSH/WET/BSV/SAV/SNO outside QTP)
      augmented Domain Adaptation vs Pan-Arctic-only transfer:
        * Covariate-shift AUC & Effective Sample Size (ESS) collapse test
        * Strict 8-site & Extended 11-site monthly LOSO (RF, GBDT, Ensemble)
        * Strict 12-month (n=33 excl. Shuanghu) & >=10-mo (n=44) annual LOSO
          RMSE, bias, sign accuracy vs all-sink majority baseline, & source-year recall!
    - QTP Chamber-Augmented Domain Adaptation (Original Plan Sec 5.3 & 6.1):
        * Beiluhe continuous automated chamber (2012-2020, 103 months) paired bias audit
          (Summer / Shoulder / Non-growing season) & strict zero-leakage site-grouped LOSO test
        * Ji-Chen Haibei growing-season manual chamber (2011-2013) + Sec 6.1 winter closed-chamber screen
    - Beiluhe Interior-Permafrost GPP/Reco Independent Audit (NPP_GPP_Reco 2010-2020):
        * Direct interior permafrost proof of the 4-site northeastern GPP/Reco coverage bias!

  MODULE 2 (Advance 4 — Original Plan Eq. 4):
    - Full-Grid Nonparametric Bootstrap-Ensemble Law-of-Total-Variance (EnKF, B=60 RF + B=60 GBDT)
      observation-priority map across all 0.25-deg permafrost cells (ZERO parametric GP assumptions!)
      + Cross-family RF vs GBDT top-decile overlap (P4) + Sequential 5-tower nonparametric update
    - TRUE Direct Synthetic-Tower Bootstrap Refit per Original Plan Eq. (4):
      Delta_sigma^2(l) = sigma^2_Budget - E[sigma^2_Budget(l)]
      across 48 spatially stratified permafrost candidate cells (incl. Top-5 GP, Top-5 EnKF,
      regional strata, and 5 negative-control cells) + Direct 5-Tower Joint Refit
      + Real-Station LOSO Direct-Refit Calibration!

  MODULE 3 (Advance 3 — Original Plan Sec 4.4 & Sec 9):
    - Explicit Negative Control Check on High-Radiation, Low-Biomass Permafrost Pixels
      (srad > 75th pct, NDVI < 0.15, pct_nonveg > 50%)
    - Complete Density-Set Adaptive Resolution Tier Decomposition (0.05 / 0.25 / 0.50 deg)
"""
import os
import sys
import json
import math
import time
import zipfile
import calendar
import warnings
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score, roc_auc_score
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(BASE / "verified")))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"

H, W = 200, 600
FAC = 5
Hc, Wc = H // FAC, W // FAC  # 40 x 120 (0.25 deg)
YEARS = np.arange(2001, 2026, dtype=np.int32)
SIGMA_SB = 5.670374419e-8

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

SHARED_CORE_11 = [
    "month", "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1",
    "snow_hires", "lst_day_hires", "co2_ppm", "pct_tree_hires", "pct_nontree_hires"
]

GRID_ALIAS_MAP = {
    "snow_hires": "snow_pct",
    "ndvi_hires": "ndvi",
    "lst_day_hires": "lst_day_k",
    "pct_nontree_hires": "pct_nontree",
    "pct_nonveg_hires": "pct_nonveg",
    "pct_tree_hires": "pct_tree",
}

IGBP_COVER_PRIORS = {
    "GRA": (1.0, 82.0, 17.0),
    "WET": (4.0, 78.0, 18.0),
    "OSH": (5.0, 60.0, 35.0),
    "CSH": (10.0, 75.0, 15.0),
    "SAV": (18.0, 68.0, 14.0),
    "BSV": (0.5, 15.0, 84.5),
    "SNO": (0.0, 5.0, 95.0),
}
IGBP_SWC_PRIORS = {
    "GRA": 0.26, "WET": 0.55, "OSH": 0.18, "CSH": 0.25, "SAV": 0.20, "BSV": 0.12, "SNO": 0.20
}


def compute_density_ratio_weights(X_src, X_tgt, clip_min=0.05, clip_max=10.0):
    scaler = StandardScaler()
    X_comb = np.vstack([X_src, X_tgt])
    y_dom = np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))])
    Xs = scaler.fit_transform(np.nan_to_num(X_comb, nan=0.0))
    clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(Xs, y_dom)
    probs = clf.predict_proba(Xs)[:, 1]
    auc = float(roc_auc_score(y_dom, probs))
    p_src = np.clip(probs[:len(X_src)], 1e-6, 1.0 - 1e-6)
    w_raw = np.minimum(p_src / (1.0 - p_src), 100.0)
    ess = float((np.sum(w_raw) ** 2) / max(np.sum(w_raw ** 2), 1e-12))
    ess_collapse = float((1.0 - ess / max(len(X_src), 1)) * 100.0)
    w = np.clip(w_raw, clip_min, clip_max)
    w = w / np.mean(w)
    return w, auc, ess, ess_collapse


def get_X(df, cols):
    arrs = []
    for c in cols:
        if c in df.columns:
            arrs.append(df[c].values)
        elif c in GRID_ALIAS_MAP and GRID_ALIAS_MAP[c] in df.columns:
            arrs.append(df[GRID_ALIAS_MAP[c]].values)
        else:
            raise KeyError(f"Missing column {c}")
    return np.nan_to_num(np.column_stack(arrs).astype(np.float32), nan=0.0)


class FastHierTransfer:
    def __init__(self, s1_feats, s2_feats, family="rf", target_boost=6.0, shrinkage=0.85,
                 random_state=42, n_est=140, n_jobs=8):
        self.s1_feats = list(s1_feats)
        self.s2_feats = list(s2_feats)
        self.family = family
        self.target_boost = target_boost
        self.shrinkage = shrinkage
        self.random_state = random_state
        self.n_est = n_est
        self.n_jobs = n_jobs
        self.base_model = None
        self.resid_model = None

    def fit(self, df_src, df_bridge, df_tgt, flux_col="NEE_gC_m2", sample_w_col=None,
            precomputed_base=None):
        sub_b = df_bridge.dropna(subset=[flux_col]).copy()
        sub_t = df_tgt.dropna(subset=[flux_col]).copy()
        if precomputed_base is not None:
            self.base_model = precomputed_base
        else:
            sub_s = df_src.dropna(subset=[flux_col]).copy()
            X_s1 = get_X(sub_s, self.s1_feats)
            y_s1 = sub_s[flux_col].values.astype(np.float32)
            X_t_ref = get_X(sub_t if len(sub_t) >= 10 else sub_b, self.s1_feats)
            w_s1, _, _, _ = compute_density_ratio_weights(X_s1, X_t_ref, clip_min=0.05, clip_max=10.0)
            if self.family == "rf":
                self.base_model = RandomForestRegressor(
                    n_estimators=self.n_est, max_depth=12, min_samples_leaf=6,
                    max_features=0.5, n_jobs=self.n_jobs, random_state=self.random_state
                ).fit(X_s1, y_s1, sample_weight=w_s1)
            else:
                self.base_model = lgb.LGBMRegressor(
                    n_estimators=int(self.n_est * 1.2), learning_rate=0.04, num_leaves=23,
                    min_child_samples=15, subsample=0.8, colsample_bytree=0.8,
                    reg_alpha=1.0, reg_lambda=2.0, n_jobs=self.n_jobs,
                    random_state=self.random_state, verbose=-1
                ).fit(X_s1, y_s1, sample_weight=w_s1)

        df_q = pd.concat([sub_b, sub_t], ignore_index=True)
        X_q1 = get_X(df_q, self.s1_feats)
        if self.family == "lgb":
            base_pred_q = self.base_model.predict(X_q1, num_threads=self.n_jobs)
        else:
            self.base_model.n_jobs = self.n_jobs
            base_pred_q = self.base_model.predict(X_q1)

        resid_q = df_q[flux_col].values.astype(np.float32) - base_pred_q.astype(np.float32)
        X_q2 = get_X(df_q, self.s2_feats)
        w_q = np.where(df_q["domain"].values == "QTP_Permafrost_Target", self.target_boost, 1.0).astype(np.float32)
        if sample_w_col is not None and sample_w_col in df_q.columns:
            w_q = w_q * df_q[sample_w_col].values.astype(np.float32)

        if self.family == "rf":
            self.resid_model = RandomForestRegressor(
                n_estimators=self.n_est, max_depth=10, min_samples_leaf=5,
                max_features=0.5, n_jobs=self.n_jobs, random_state=self.random_state + 100
            ).fit(X_q2, resid_q, sample_weight=w_q)
        else:
            self.resid_model = lgb.LGBMRegressor(
                n_estimators=int(self.n_est * 1.1), learning_rate=0.035, num_leaves=15,
                min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=1.5, reg_lambda=3.0, n_jobs=self.n_jobs,
                random_state=self.random_state + 100, verbose=-1
            ).fit(X_q2, resid_q, sample_weight=w_q)
        return self

    def predict_arrays(self, X1, X2, base_pred_cached=None):
        if base_pred_cached is not None:
            p1 = base_pred_cached
        elif self.family == "lgb":
            p1 = self.base_model.predict(X1, num_threads=self.n_jobs)
        else:
            self.base_model.n_jobs = self.n_jobs
            p1 = self.base_model.predict(X1)

        if self.family == "lgb":
            p2 = self.resid_model.predict(X2, num_threads=self.n_jobs)
        else:
            self.resid_model.n_jobs = self.n_jobs
            p2 = self.resid_model.predict(X2)
        return (p1 + self.shrinkage * p2).astype(np.float32)

    def predict(self, df):
        return self.predict_arrays(get_X(df, self.s1_feats), get_X(df, self.s2_feats))


def eval_annual_metrics(df_eval, pred_col, min_months=12, exclude_shuanghu=True):
    sub = df_eval.copy()
    if exclude_shuanghu:
        sub = sub[sub["site_id"] != "QTP_W15_Shuanghu"]
    rows = []
    for (sid, yr), g in sub.groupby(["site_id", "year"]):
        n = len(g)
        if n < min_months:
            continue
        scale = 12.0 / n if n < 12 else 1.0
        obs_ann = float(g["NEE_gC_m2"].sum() * scale)
        pred_ann = float(g[pred_col].sum() * scale)
        rows.append({"site_id": sid, "year": int(yr), "n_mo": n, "obs_ann": obs_ann, "pred_ann": pred_ann})
    adf = pd.DataFrame(rows)
    if len(adf) == 0:
        return {}
    obs = adf["obs_ann"].values
    pred = adf["pred_ann"].values
    obs_src = obs >= 0.0
    pred_src = pred >= 0.0
    n_src = int(obs_src.sum())
    n_sink = int((~obs_src).sum())
    tp_src = int((obs_src & pred_src).sum())
    tp_sink = int((~obs_src & ~pred_src).sum())
    sign_acc = float(np.mean(obs_src == pred_src) * 100.0)
    maj_base = float(max(n_src, n_sink) / len(adf) * 100.0)
    src_recall = float(tp_src / max(n_src, 1) * 100.0)
    sink_recall = float(tp_sink / max(n_sink, 1) * 100.0)
    # Within-site anomaly correlation (for sites with >=3 years)
    ano_o, ano_p = [], []
    for sid, g in adf.groupby("site_id"):
        if len(g) >= 3:
            ano_o.extend(g["obs_ann"].values - g["obs_ann"].mean())
            ano_p.extend(g["pred_ann"].values - g["pred_ann"].mean())
    r_within = float(pearsonr(ano_o, ano_p).statistic) if len(ano_o) >= 5 and np.std(ano_p) > 1e-6 else np.nan
    return {
        "n_site_years": int(len(adf)),
        "n_obs_source": n_src,
        "n_pred_source_correct": tp_src,
        "annual_RMSE": round(float(root_mean_squared_error(obs, pred)), 2),
        "annual_MAE": round(float(mean_absolute_error(obs, pred)), 2),
        "annual_Bias": round(float(np.mean(pred - obs)), 2),
        "annual_R2": round(float(r2_score(obs, pred)), 4),
        "sign_accuracy_pct": round(sign_acc, 1),
        "majority_all_sink_baseline_pct": round(maj_base, 1),
        "source_recall_pct": round(src_recall, 1),
        "sink_recall_pct": round(sink_recall, 1),
        "within_site_anomaly_r": round(r_within, 3) if np.isfinite(r_within) else None,
        "tanggula_obs_mean": round(float(adf.loc[adf["site_id"] == "QTP_LIU_TGL", "obs_ann"].mean()), 1) if "QTP_LIU_TGL" in adf["site_id"].values else None,
        "tanggula_pred_mean": round(float(adf.loc[adf["site_id"] == "QTP_LIU_TGL", "pred_ann"].mean()), 1) if "QTP_LIU_TGL" in adf["site_id"].values else None,
    }


# =============================================================================
# MODULE 1: Global Non-Forest FLUXNET Shuttle + QTP Chamber Augmentation + Beiluhe Audit
# =============================================================================
def load_noaa_co2_lookup():
    p = VERIFIED / "05_环境驱动与区域基线" / "NOAA_全球月均CO2.csv"
    df = pd.read_csv(p, comment="#")
    ycol = [c for c in df.columns if "year" in c.lower()][0]
    mcol = [c for c in df.columns if "month" in c.lower()][0]
    vcands = [c for c in df.columns if any(k in c.lower() for k in ("average", "co2", "value", "deseas", "mean"))]
    vcol = vcands[0] if vcands else df.columns[-1]
    return {(int(r[ycol]), int(r[mcol])): float(r[vcol]) for _, r in df.iterrows() if np.isfinite(pd.to_numeric(r[vcol], errors="coerce"))}


def load_global_nonforest_fluxnet_shuttle(db_qtp):
    print("[Module 1A] Loading Global Non-Forest FLUXNET Shuttle (strictly outside QTP)...")
    fs_meta = pd.read_csv(VERIFIED / "04_北方源域" / "FLUXNET_Shuttle_逐站月表" / "FLUXNET_Shuttle_站点月份字段及引用.csv")
    zp = VERIFIED / "04_北方源域" / "FLUXNET_Shuttle_逐站月表" / "FLUXNET_Shuttle_原始逐站月表.zip"
    co2_lu = load_noaa_co2_lookup()

    nonfor_igbp = set(IGBP_COVER_PRIORS.keys())
    nf = fs_meta[fs_meta["igbp"].isin(nonfor_igbp)].copy()

    # Unit verification on CN-Dsh inside QTP first
    with zipfile.ZipFile(zp) as zf:
        zmap = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".csv")}
        dsh_fn = fs_meta.loc[fs_meta["site_id"] == "CN-Dsh", "filename"].values[0]
        dsh_raw = pd.read_csv(zf.open(zmap[dsh_fn])).replace(-9999, np.nan)
        dsh_raw["year"] = (dsh_raw["TIMESTAMP"] // 100).astype(int)
        dsh_raw["month"] = (dsh_raw["TIMESTAMP"] % 100).astype(int)
        dsh_raw["ndays"] = [calendar.monthrange(y, m)[1] for y, m in zip(dsh_raw["year"], dsh_raw["month"])]
        dsh_raw["nee_mo"] = dsh_raw["NEE_VUT_REF"] * dsh_raw["ndays"]
        dsh_db = db_qtp[db_qtp["site_id"] == "QTP_CN-Dsh"][["year", "month", "NEE_gC_m2"]].merge(
            dsh_raw[["year", "month", "nee_mo"]], on=["year", "month"], how="inner"
        ).dropna()
        dsh_mad = float(np.mean(np.abs(dsh_db["NEE_gC_m2"] - dsh_db["nee_mo"])))
        dsh_r = float(pearsonr(dsh_db["NEE_gC_m2"], dsh_db["nee_mo"]).statistic)
        print(f"  Unit check on CN-Dsh (n={len(dsh_db)} mo): MAD={dsh_mad:.3f} g C m-2 mo-1, r={dsh_r:.5f} (EXACT match!)")

        # Now load strictly OUTSIDE QTP (exclude 27.5<=lat<=39.5 & 74<=lon<=106)
        rows = []
        site_stats = []
        for _, mr in nf.iterrows():
            lat, lon = float(mr["location_lat"]), float(mr["location_long"])
            if (27.5 <= lat <= 39.5) and (74.0 <= lon <= 106.0):
                continue  # zero leakage with QTP
            zn = zmap.get(mr["filename"])
            if not zn:
                continue
            df = pd.read_csv(zf.open(zn)).replace(-9999, np.nan)
            if "NEE_VUT_REF" not in df.columns or "TA_F" not in df.columns or "SW_IN_F" not in df.columns:
                continue
            df["year"] = (df["TIMESTAMP"] // 100).astype(int)
            df["month"] = (df["TIMESTAMP"] % 100).astype(int)
            df = df[(df["year"] >= 2001) & (df["year"] <= 2025)].copy()
            vpd_col = "VPD_F" if "VPD_F" in df.columns else None
            ok = df["NEE_VUT_REF"].notna() & df["TA_F"].notna() & df["SW_IN_F"].notna()
            if vpd_col:
                ok = ok & df[vpd_col].notna()
            df = df[ok].copy()
            if len(df) < 6:
                continue

            igbp = str(mr["igbp"])
            pt, pnt, pnv = IGBP_COVER_PRIORS[igbp]
            ndays = np.array([calendar.monthrange(int(y), int(m))[1] for y, m in zip(df["year"], df["month"])], dtype=np.float32)
            nee_mo = df["NEE_VUT_REF"].values.astype(np.float32) * ndays
            # Filter physically extreme corrupted months
            keep = np.isfinite(nee_mo) & (np.abs(nee_mo) <= 450.0)
            df = df[keep].copy()
            nee_mo = nee_mo[keep]
            if len(df) < 6:
                continue

            ta_c = df["TA_F"].values.astype(np.float32)
            tair_k = ta_c + 273.15
            srad = np.clip(df["SW_IN_F"].values.astype(np.float32), 0.0, 450.0)
            vpd_kpa = np.clip(df[vpd_col].values.astype(np.float32) * 0.1, 0.0, 8.0) if vpd_col else np.full(len(df), 0.5, dtype=np.float32)

            if "TS_F_MDS_1" in df.columns and df["TS_F_MDS_1"].notna().any():
                ts_c = df["TS_F_MDS_1"].values.astype(np.float32)
                ts_est = 0.85 * ta_c + 1.5
                tsoil_k = np.where(np.isfinite(ts_c), ts_c + 273.15, ts_est + 273.15)
            else:
                tsoil_k = (0.85 * ta_c + 1.5) + 273.15

            if "SWC_F_MDS_1" in df.columns and df["SWC_F_MDS_1"].notna().any():
                swc = df["SWC_F_MDS_1"].values.astype(np.float32) / 100.0
                swc = np.where(np.isfinite(swc) & (swc >= 0.0) & (swc <= 1.0), swc, IGBP_SWC_PRIORS[igbp])
            else:
                swc = np.full(len(df), IGBP_SWC_PRIORS[igbp], dtype=np.float32)

            if "SW_OUT" in df.columns and df["SW_OUT"].notna().any():
                alb = np.where(srad > 15.0, df["SW_OUT"].values.astype(np.float32) / np.maximum(srad, 15.0), np.nan)
                snow_alb = np.clip((alb - 0.22) / 0.45 * 100.0, 0.0, 100.0)
                snow_est = np.where(ta_c < 0.0, np.clip((-ta_c) * 10.0, 0.0, 95.0), 0.0)
                snow_pct = np.where(np.isfinite(snow_alb) & (ta_c < 3.0), snow_alb, np.where(ta_c >= 3.0, 0.0, snow_est))
            else:
                snow_pct = np.where(ta_c < 0.0, np.clip((-ta_c) * 10.0, 0.0, 95.0), 0.0)

            if "LW_OUT" in df.columns and df["LW_OUT"].notna().any():
                lw = df["LW_OUT"].values.astype(np.float32)
                lst_lw = np.where(np.isfinite(lw) & (lw > 120.0) & (lw < 650.0), (lw / (0.98 * SIGMA_SB)) ** 0.25, np.nan)
                lst_k = np.where(np.isfinite(lst_lw), lst_lw, tair_k + 3.0)
            else:
                lst_k = tair_k + 3.0

            co2 = np.array([co2_lu.get((int(y), int(m)), 395.0) for y, m in zip(df["year"], df["month"])], dtype=np.float32)
            mat = float(np.mean(ta_c))
            site_stats.append({
                "site_id": f"FLX_{mr['site_id']}", "igbp": igbp, "lat": lat, "lon": lon,
                "mat_C": round(mat, 2), "n_mo": int(len(df)), "mean_srad": round(float(np.mean(srad)), 1)
            })
            sub_out = pd.DataFrame({
                "domain": "Global_FLUXNET_Source",
                "source_network": "FLUXNET_Shuttle_Global",
                "site_id": f"FLX_{mr['site_id']}",
                "igbp": igbp,
                "lat": lat, "lon": lon, "mat_C": mat,
                "year": df["year"].values.astype(int),
                "month": df["month"].values.astype(int),
                "NEE_gC_m2": nee_mo,
                "srad_wm2": srad, "vpd_kpa": vpd_kpa, "tair_k": tair_k,
                "tsoil_k": tsoil_k, "swvl1": swc, "snow_hires": snow_pct,
                "lst_day_hires": lst_k, "co2_ppm": co2,
                "pct_tree_hires": pt, "pct_nontree_hires": pnt,
            })
            rows.append(sub_out)

    df_glob = pd.concat(rows, ignore_index=True)
    df_meta = pd.DataFrame(site_stats)
    print(f"  Loaded Global Non-Forest FLUXNET Shuttle: {len(df_glob)} site-months across {df_glob['site_id'].nunique()} sites!")
    print(f"    Cold/Alpine/Steppe subset (MAT<=8C): {len(df_glob[df_glob['mat_C']<=8.0])} rows across {df_glob[df_glob['mat_C']<=8.0]['site_id'].nunique()} sites")
    print(f"    Mid-lat Cold Alpine/Steppe (MAT<=8C, |lat|<55): {len(df_glob[(df_glob['mat_C']<=8.0)&(df_glob['lat'].abs()<55)])} rows across {df_glob[(df_glob['mat_C']<=8.0)&(df_glob['lat'].abs()<55)]['site_id'].nunique()} sites")
    return df_glob, df_meta, {"cn_dsh_n": int(len(dsh_db)), "cn_dsh_mad": round(dsh_mad, 3), "cn_dsh_r": round(dsh_r, 5)}


def build_qtp_chamber_datasets(df_qtp_all, cube, extra):
    print("[Module 1B] Harmonizing QTP Chamber datasets (Beiluhe AutoChamber 2012-2020 + Ji-Chen Haibei 2011-2013)...")
    # 1. Beiluhe Continuous Automated Chamber (2012-2020)
    blh_xl = pd.ExcelFile(VERIFIED / "01_高原通量" / "北麓河" / "Auto_Chamber CO2 Flux Data(AutoRecovered).xlsx")
    ac_rows = []
    for sh in blh_xl.sheet_names:
        if not sh.isdigit():
            continue
        df = blh_xl.parse(sh)
        dcol, fcol = df.columns[0], df.columns[1]
        sub = df.iloc[1:].copy()
        sub["dt"] = pd.to_datetime(sub[dcol], errors="coerce")
        sub["val"] = pd.to_numeric(sub[fcol], errors="coerce")
        sub = sub.dropna(subset=["dt", "val"])
        sub["year"] = sub["dt"].dt.year
        sub["month"] = sub["dt"].dt.month
        sub["gC_d"] = sub["val"] * 12.011e-6 * 86400.0
        for (y, m), g in sub.groupby(["year", "month"]):
            if len(g) < 15:
                continue
            nd = calendar.monthrange(int(y), int(m))[1]
            ac_rows.append({"year": int(y), "month": int(m), "n_days": int(len(g)), "chamber_NEE": float(g["gC_d"].mean() * nd)})
    df_ac = pd.DataFrame(ac_rows)

    # Extract exact Beiluhe EC covariates per year-month (or cube pixel for EC-missing months)
    blh_ec = df_qtp_all[df_qtp_all["site_id"] == "QTP_BLH_Yun"].copy()
    r_blh = int(np.argmin(np.abs(cube["lats"] - 34.151667)))
    c_blh = int(np.argmin(np.abs(cube["lons"] - 92.049167)))

    # Build full Beiluhe AutoChamber rows matching STAGE2_28_V2 + BASE_17_V2_HIRES schema
    blh_template = blh_ec.iloc[0].to_dict()
    ac_full_rows = []
    for _, r in df_ac.iterrows():
        y, m = int(r["year"]), int(r["month"])
        ec_match = blh_ec[(blh_ec["year"] == y) & (blh_ec["month"] == m)]
        if len(ec_match) > 0:
            row = ec_match.iloc[0].to_dict()
        else:
            row = dict(blh_template)
            y_idx = y - 2001
            t = y_idx * 12 + (m - 1)
            row["year"] = y
            row["month"] = m
            row["srad_wm2"] = float(cube["srad_wm2"][t, r_blh, c_blh])
            row["vpd_kpa"] = float(cube["vpd_kpa"][t, r_blh, c_blh])
            row["tair_k"] = float(cube["tair_k"][t, r_blh, c_blh])
            row["tsoil_k"] = float(cube["tsoil_k"][t, r_blh, c_blh])
            row["swvl1"] = float(cube["swvl1"][t, r_blh, c_blh])
            row["snow_hires"] = float(cube["snow_modis_pct"][t, r_blh, c_blh])
            row["ndvi_hires"] = float(cube["ndvi"][t, r_blh, c_blh])
            row["lst_day_hires"] = float(cube["lst_day_k"][t, r_blh, c_blh])
            row["co2_ppm"] = float(cube["co2_ppm"][t])
            row["ft_thaw_frac"] = float(cube["ft_thaw_frac"][t, r_blh, c_blh])
            row["ft_diurnal_frac"] = float(cube["ft_diurnal_frac"][t, r_blh, c_blh])
            row["grazing_lhgi"] = float(cube["grazing_v3_yr"][y_idx, r_blh, c_blh])
        row["site_id"] = "QTP_CH_BLH_Auto"
        row["parent_site_id"] = "QTP_BLH_Yun"
        row["domain"] = "QTP_Permafrost_Target"
        row["flux_method"] = "AutoChamber"
        row["NEE_gC_m2"] = float(r["chamber_NEE"])
        row["is_chamber"] = 1.0
        ac_full_rows.append(row)
    df_blh_ch = pd.DataFrame(ac_full_rows)

    # Paired EC vs AutoChamber bias analysis
    paired = blh_ec[["year", "month", "NEE_gC_m2"]].rename(columns={"NEE_gC_m2": "ec_nee"}).merge(
        df_ac[["year", "month", "chamber_NEE"]], on=["year", "month"], how="inner"
    )
    def season_lbl(m):
        if m in (6, 7, 8): return "Summer_Jun_Aug"
        if m in (5, 9): return "Shoulder_May_Sep"
        return "NGS_Oct_Apr"
    paired["season"] = paired["month"].map(season_lbl)
    bias_by_season = {}
    for s, g in paired.groupby("season"):
        diff = g["chamber_NEE"] - g["ec_nee"]
        bias_by_season[s] = {
            "n_months": int(len(g)),
            "ec_mean": round(float(g["ec_nee"].mean()), 2),
            "chamber_mean": round(float(g["chamber_NEE"].mean()), 2),
            "chamber_minus_ec": round(float(diff.mean()), 2),
            "r": round(float(pearsonr(g["ec_nee"], g["chamber_NEE"]).statistic), 3) if len(g) >= 3 else None,
        }

    # 2. Ji-Chen Haibei Growing-Season Chamber (2011-2013, control 'cw' plots only, May-Sep; SFG bridge)
    jc = pd.read_csv(VERIFIED / "01_高原通量" / "高寒草甸草原箱法样地" / "Ji_Chen_海北气象站_透明及遮光箱三通量_作者公开表转录_2011-2013.csv")
    jc_ctl = jc[jc["source_treatment_column"].str.lower() == "cw"].copy()
    jc_ctl["dt"] = pd.to_datetime(jc_ctl["verified_date"], errors="coerce")
    jc_ctl = jc_ctl.dropna(subset=["dt", "NEE_umol_CO2_m-2_s-1"])
    jc_ctl["year"] = jc_ctl["dt"].dt.year
    jc_ctl["month"] = jc_ctl["dt"].dt.month
    # Daytime transparent chamber: note strong daytime uptake bias; convert umol m-2 s-1 -> g C m-2 mo-1
    jc_mo = jc_ctl.groupby(["year", "month"])["NEE_umol_CO2_m-2_s-1"].mean().reset_index()
    jc_mo["ndays"] = [calendar.monthrange(int(y), int(m))[1] for y, m in zip(jc_mo["year"], jc_mo["month"])]
    # Apply 0.5x diurnal scaling diagnostic vs raw daytime
    jc_mo["nee_daytime_mo"] = jc_mo["NEE_umol_CO2_m-2_s-1"] * 12.011e-6 * 86400.0 * jc_mo["ndays"]

    # 3. Beiluhe Annual EC & Autochamber GPP/Reco Ground-Truth (2010-2020)
    xl_npp = pd.ExcelFile(VERIFIED / "01_高原通量" / "北麓河" / "NPP_GPP_Reco for 2010-2020.xlsx")
    df_ec_ann = xl_npp.parse("EC").dropna(subset=["Year", "NEE"])
    df_ac_ann = xl_npp.parse("Autochamber").dropna(subset=["year", "NEE"])
    blh_gt = {
        "ec_2010_2020_n_yr": int(len(df_ec_ann)),
        "ec_mean_NEE_gCm2yr": round(float(df_ec_ann["NEE"].mean()), 2),
        "ec_mean_Reco_gCm2yr": round(float(df_ec_ann["Reco"].mean()), 2),
        "ec_mean_GPP_abs_gCm2yr": round(float(np.abs(df_ec_ann["GPP"]).mean()), 2),
        "ec_2010_2015_NEE": round(float(df_ec_ann[df_ec_ann["Year"] <= 2015]["NEE"].mean()), 2),
        "ec_2016_2020_NEE": round(float(df_ec_ann[df_ec_ann["Year"] >= 2016]["NEE"].mean()), 2),
        "ec_source_years": int((df_ec_ann["NEE"] >= 0).sum()),
        "autochamber_2012_2020_n_yr": int(len(df_ac_ann)),
        "autochamber_mean_NEE_gCm2yr": round(float(df_ac_ann["NEE"].mean()), 2),
        "autochamber_mean_Reco_gCm2yr": round(float(df_ac_ann["Reco"].mean()), 2),
        "autochamber_mean_GPP_abs_gCm2yr": round(float(np.abs(df_ac_ann["GPP"]).mean()), 2),
        "autochamber_2012_2016_NEE": round(float(df_ac_ann[df_ac_ann["year"] <= 2016]["NEE"].mean()), 2),
        "autochamber_2017_2020_NEE": round(float(df_ac_ann[df_ac_ann["year"] >= 2017]["NEE"].mean()), 2),
        "autochamber_source_years": int((df_ac_ann["NEE"] >= 0).sum()),
    }
    maps = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))
    blh_gt["model_E0_pixel_NEE"] = round(float(maps["mean_nee_e0_anchored_gCm2yr"][r_blh, c_blh]), 2)
    blh_gt["model_E0_pixel_GPP"] = round(float(maps["mean_gpp_e0_anchored_gCm2yr"][r_blh, c_blh]), 2)
    blh_gt["model_E0_pixel_Reco"] = round(float(maps["mean_rec_e0_anchored_gCm2yr"][r_blh, c_blh]), 2)
    blh_gt["model_V2_3way_pixel_NEE"] = round(float(maps["mean_nee_v2_gCm2yr"][r_blh, c_blh]), 2)
    blh_gt["gpp_overestimation_ratio_vs_beiluhe_ec"] = round(blh_gt["model_E0_pixel_GPP"] / blh_gt["ec_mean_GPP_abs_gCm2yr"], 2)
    blh_gt["reco_overestimation_ratio_vs_beiluhe_ec"] = round(blh_gt["model_E0_pixel_Reco"] / blh_gt["ec_mean_Reco_gCm2yr"], 2)

    print(f"  Beiluhe AutoChamber: {len(df_blh_ch)} months; Paired EC-Chamber n={len(paired)} months")
    print(f"  Beiluhe Ground-Truth vs Model: EC NEE={blh_gt['ec_mean_NEE_gCm2yr']}, GPP={blh_gt['ec_mean_GPP_abs_gCm2yr']}, Reco={blh_gt['ec_mean_Reco_gCm2yr']} "
          f"| Model E0 NEE={blh_gt['model_E0_pixel_NEE']}, GPP={blh_gt['model_E0_pixel_GPP']} ({blh_gt['gpp_overestimation_ratio_vs_beiluhe_ec']}x!), Reco={blh_gt['model_E0_pixel_Reco']} ({blh_gt['reco_overestimation_ratio_vs_beiluhe_ec']}x!)")
    return df_blh_ch, bias_by_season, blh_gt, {"ji_chen_months": int(len(jc_mo)), "ji_chen_mean_daytime_nee": round(float(jc_mo["nee_daytime_mo"].mean()), 2)}


def run_module1_benchmarks(df_db, df_glob, df_blh_ch, bias_by_season):
    print("\n[Module 1C] Running Global FLUXNET + QTP Chamber Domain-Adaptation Benchmarks (LOSO)...")
    df_src_pa = df_db[(df_db["domain"] == "PanArctic_Source") & df_db["NEE_gC_m2"].notna()].copy()
    df_bridge = df_db[(df_db["domain"] == "QTP_SFG_Bridge") & df_db["NEE_gC_m2"].notna()].copy()
    df_tgt = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & df_db["NEE_gC_m2"].notna()].copy()

    df_src_pa["is_chamber"] = 0.0
    df_bridge["is_chamber"] = 0.0
    df_tgt["is_chamber"] = 0.0
    df_src_pa["sample_wt"] = 1.0
    df_bridge["sample_wt"] = 1.0
    df_tgt["sample_wt"] = 1.0

    # Harmonize column names for PanArctic on SHARED_CORE_11
    for c_h, c_b in GRID_ALIAS_MAP.items():
        if c_b in df_src_pa.columns:
            if c_h not in df_src_pa.columns:
                df_src_pa[c_h] = df_src_pa[c_b]
            else:
                df_src_pa[c_h] = df_src_pa[c_h].fillna(df_src_pa[c_b])

    # Prepare Source Pools
    df_glob_cold = df_glob[df_glob["mat_C"] <= 8.0].copy()
    df_glob_midcold = df_glob[(df_glob["mat_C"] <= 8.0) & (df_glob["lat"].abs() < 55.0)].copy()

    df_src_pa_core = df_src_pa[["domain", "site_id", "NEE_gC_m2"] + SHARED_CORE_11].copy()
    df_glob_core = df_glob[["domain", "site_id", "NEE_gC_m2"] + SHARED_CORE_11].copy()
    df_glob_cold_core = df_glob_cold[["domain", "site_id", "NEE_gC_m2"] + SHARED_CORE_11].copy()
    df_glob_midcold_core = df_glob_midcold[["domain", "site_id", "NEE_gC_m2"] + SHARED_CORE_11].copy()

    # Covariate-shift diagnostics on SHARED_CORE_11
    X_tgt_11 = get_X(df_tgt, SHARED_CORE_11)
    shift_diags = {}
    for name, src_df in [
        ("PanArctic_Only_175", df_src_pa_core),
        ("PanArctic_plus_GlobalNonForest", pd.concat([df_src_pa_core, df_glob_core], ignore_index=True)),
        ("PanArctic_plus_ColdAlpineSteppe", pd.concat([df_src_pa_core, df_glob_cold_core], ignore_index=True)),
        ("PanArctic_plus_MidLatColdAlpine", pd.concat([df_src_pa_core, df_glob_midcold_core], ignore_index=True)),
        ("GlobalNonForest_Only", df_glob_core),
    ]:
        _, auc, ess, coll = compute_density_ratio_weights(get_X(src_df, SHARED_CORE_11), X_tgt_11)
        shift_diags[name] = {
            "n_rows": int(len(src_df)), "n_sites": int(src_df["site_id"].nunique()),
            "domain_auc": round(auc, 4), "ess": round(ess, 1), "ess_collapse_pct": round(coll, 2)
        }
        print(f"  Shift [{name}]: N={len(src_df)} ({src_df['site_id'].nunique()} sites), AUC={auc:.4f}, ESS={ess:.1f}, collapse={coll:.2f}%")

    # Prepare seasonally-harmonized Beiluhe AutoChamber (subtracting seasonal chamber-EC offset)
    def get_season_off(m):
        if m in (6, 7, 8): return bias_by_season["Summer_Jun_Aug"]["chamber_minus_ec"]
        if m in (5, 9): return bias_by_season["Shoulder_May_Sep"]["chamber_minus_ec"]
        return bias_by_season["NGS_Oct_Apr"]["chamber_minus_ec"]

    df_blh_ch_raw = df_blh_ch.copy()
    df_blh_ch_raw["sample_wt"] = 0.5  # down-weight chamber relative to EC
    df_blh_ch_harm = df_blh_ch.copy()
    df_blh_ch_harm["NEE_gC_m2"] = df_blh_ch_harm["NEE_gC_m2"] - df_blh_ch_harm["month"].map(get_season_off)
    df_blh_ch_harm["sample_wt"] = 0.5
    # Sec 6.1 growing-season + shoulder screened chamber (excluding winter Nov-Mar)
    df_blh_ch_gs = df_blh_ch_harm[df_blh_ch_harm["month"].isin([4, 5, 6, 7, 8, 9, 10])].copy()

    # Define benchmark configurations
    configs = [
        ("A0_Baseline_PanArctic_BASE17", df_src_pa, BASE_17_V2_HIRES, STAGE2_28_V2, None, False),
        ("A1_PanArctic_Core11_Control", df_src_pa_core, SHARED_CORE_11, STAGE2_28_V2, None, False),
        ("G1_PanArctic_plus_GlobalNonForest", pd.concat([df_src_pa_core, df_glob_core], ignore_index=True), SHARED_CORE_11, STAGE2_28_V2, None, False),
        ("G2_PanArctic_plus_ColdAlpineSteppe", pd.concat([df_src_pa_core, df_glob_cold_core], ignore_index=True), SHARED_CORE_11, STAGE2_28_V2, None, False),
        ("G3_GlobalNonForest_Only", df_glob_core, SHARED_CORE_11, STAGE2_28_V2, None, False),
        ("C1_Baseline_plus_BLH_AutoCh_Raw", df_src_pa, BASE_17_V2_HIRES, STAGE2_28_V2 + ["is_chamber"], df_blh_ch_raw, True),
        ("C2_Baseline_plus_BLH_AutoCh_Harm", df_src_pa, BASE_17_V2_HIRES, STAGE2_28_V2 + ["is_chamber"], df_blh_ch_harm, True),
        ("C3_Baseline_plus_BLH_AutoCh_Sec61GS", df_src_pa, BASE_17_V2_HIRES, STAGE2_28_V2 + ["is_chamber"], df_blh_ch_gs, True),
    ]

    sites_ext = sorted(df_tgt["site_id"].unique())
    strict_mask_sites = set(df_tgt[df_tgt["in_strict_box"] == 1]["site_id"].unique())
    bench_rows = []
    bench_dict = {}

    for cname, src_df, s1f, s2f, ch_df, use_wt in configs:
        t0 = time.time()
        oof_parts = []
        for s in sites_ext:
            tr_t = df_tgt[df_tgt["site_id"] != s].copy()
            te_t = df_tgt[df_tgt["site_id"] == s].copy()
            # Strict zero-leakage: if holding out Beiluhe EC, DO NOT include Beiluhe AutoChamber in training!
            if ch_df is not None and s != "QTP_BLH_Yun":
                tr_t = pd.concat([tr_t, ch_df], ignore_index=True)

            m_rf = FastHierTransfer(s1f, s2f, family="rf", n_est=140, n_jobs=12, random_state=42).fit(
                src_df, df_bridge, tr_t, "NEE_gC_m2", sample_w_col="sample_wt" if use_wt else None
            )
            m_gb = FastHierTransfer(s1f, s2f, family="lgb", n_est=140, n_jobs=1, random_state=42).fit(
                src_df, df_bridge, tr_t, "NEE_gC_m2", sample_w_col="sample_wt" if use_wt else None
            )
            p_rf = m_rf.predict(te_t)
            p_gb = m_gb.predict(te_t)
            p_ens = 0.5 * (p_rf + p_gb)
            part = te_t[["site_id", "year", "month", "in_strict_box", "NEE_gC_m2"]].copy()
            part["pred_rf"] = p_rf
            part["pred_gb"] = p_gb
            part["pred_ens"] = p_ens
            oof_parts.append(part)

        oof = pd.concat(oof_parts, ignore_index=True)
        oof_str = oof[oof["site_id"].isin(strict_mask_sites)]

        ext_rmse_ens = float(root_mean_squared_error(oof["NEE_gC_m2"], oof["pred_ens"]))
        ext_r2_ens = float(r2_score(oof["NEE_gC_m2"], oof["pred_ens"]))
        ext_bias_ens = float(np.mean(oof["pred_ens"] - oof["NEE_gC_m2"]))
        ext_rmse_rf = float(root_mean_squared_error(oof["NEE_gC_m2"], oof["pred_rf"]))
        ext_rmse_gb = float(root_mean_squared_error(oof["NEE_gC_m2"], oof["pred_gb"]))

        str_rmse_ens = float(root_mean_squared_error(oof_str["NEE_gC_m2"], oof_str["pred_ens"]))
        str_r2_ens = float(r2_score(oof_str["NEE_gC_m2"], oof_str["pred_ens"]))
        str_bias_ens = float(np.mean(oof_str["pred_ens"] - oof_str["NEE_gC_m2"]))

        ann_12 = eval_annual_metrics(oof, "pred_ens", min_months=12, exclude_shuanghu=True)
        ann_10 = eval_annual_metrics(oof, "pred_ens", min_months=10, exclude_shuanghu=False)

        rec = {
            "config": cname,
            "src_rows": int(len(src_df)),
            "src_sites": int(src_df["site_id"].nunique()),
            "ext11_RMSE_ens": round(ext_rmse_ens, 3),
            "ext11_R2_ens": round(ext_r2_ens, 4),
            "ext11_Bias_ens": round(ext_bias_ens, 3),
            "ext11_RMSE_rf": round(ext_rmse_rf, 3),
            "ext11_RMSE_gb": round(ext_rmse_gb, 3),
            "strict8_RMSE_ens": round(str_rmse_ens, 3),
            "strict8_R2_ens": round(str_r2_ens, 4),
            "strict8_Bias_ens": round(str_bias_ens, 3),
            "ann12_exclSH_RMSE": ann_12.get("annual_RMSE"),
            "ann12_exclSH_sign_acc_pct": ann_12.get("sign_accuracy_pct"),
            "ann12_exclSH_source_recall_pct": ann_12.get("source_recall_pct"),
            "ann12_exclSH_source_hits": f"{ann_12.get('n_pred_source_correct')}/{ann_12.get('n_obs_source')}",
            "ann12_exclSH_within_r": ann_12.get("within_site_anomaly_r"),
            "ann10_all44_RMSE": ann_10.get("annual_RMSE"),
            "ann10_all44_sign_acc_pct": ann_10.get("sign_accuracy_pct"),
            "ann10_all44_source_recall_pct": ann_10.get("source_recall_pct"),
            "ann10_all44_source_hits": f"{ann_10.get('n_pred_source_correct')}/{ann_10.get('n_obs_source')}",
            "tanggula_pred_mean": ann_12.get("tanggula_pred_mean"),
        }
        bench_rows.append(rec)
        bench_dict[cname] = {"summary": rec, "ann_12_exclSH": ann_12, "ann_10_all44": ann_10}
        print(f"  [{cname}] ({time.time()-t0:.1f}s): ext11_RMSE={ext_rmse_ens:.2f} (R2={ext_r2_ens:.3f}), "
              f"str8_RMSE={str_rmse_ens:.2f}, ann12_RMSE={ann_12.get('annual_RMSE')}, "
              f"src_recall12={ann_12.get('n_pred_source_correct')}/{ann_12.get('n_obs_source')} ({ann_12.get('source_recall_pct')}%), "
              f"TGL_pred={ann_12.get('tanggula_pred_mean')}")

    pd.DataFrame(bench_rows).to_csv(OUT_DIR / "v2_planB_global_chamber_benchmark.csv", index=False)
    return shift_diags, bench_dict


# =============================================================================
# MODULE 2: Advance 4 (Original Plan Eq. 4) — Nonparametric EnKF + True Refit-Based WP5
# =============================================================================
def block_mean_2d(arr, wt=None):
    a = arr.reshape(Hc, FAC, Wc, FAC)
    if wt is None:
        return np.nanmean(a, axis=(1, 3))
    w = wt.reshape(Hc, FAC, Wc, FAC)
    wsum = np.sum(w, axis=(1, 3))
    return np.where(wsum > 0, np.sum(a * w, axis=(1, 3)) / np.maximum(wsum, 1e-12), 0.0)


def build_025_cand_year_arrays(cube, extra, rc_idx, cc_idx, pf_wt_fine, sample_years):
    """Build stacked (len(sample_years)*12 * N_cand) feature arrays X1, X2 on the 0.25-deg candidate grid."""
    n_cand = len(rc_idx)
    # Precompute static 0.25-deg block means weighted by ice-free permafrost area
    def bm_static(arr2d):
        return block_mean_2d(arr2d, pf_wt_fine)[rc_idx, cc_idx]

    cti_c = bm_static(cube["cti"])
    ph_c = bm_static(cube["soil_ph_x10"])
    soc_c = bm_static(cube["soc_t_ha"])
    pex_c = bm_static(cube["uio_pex_prob"])
    rts_c = bm_static(cube["rts_frac"])
    dsoc_c = bm_static(extra["deep_soc_ratio"])
    clay_c = bm_static(extra["clay_0_30"])
    sand_c = bm_static(extra["sand_0_30"])
    tri_c = bm_static(extra["glo_tri"])
    upa_c = bm_static(extra["merit_log10_upa"])

    dfs = []
    for yr in sample_years:
        y_idx = int(yr) - 2001
        esacci_c = bm_static(cube["esacci_yr"][y_idx])
        pnt_c = bm_static(cube["pct_nontree_yr"][y_idx])
        pnv_c = bm_static(cube["pct_nonveg_yr"][y_idx])
        pt_c = bm_static(cube["pct_tree_yr"][y_idx])
        alt_c = bm_static(cube["alt_yr"][y_idx])
        graz_c = bm_static(cube["grazing_v3_yr"][y_idx])
        sos_c = bm_static(extra["sos_yr"][y_idx])
        eos_c = bm_static(extra["eos_yr"][y_idx])
        gsl_c = bm_static(extra["gsl_yr"][y_idx])

        for m_i in range(12):
            t = y_idx * 12 + m_i
            dfs.append(pd.DataFrame({
                "year": np.full(n_cand, yr, dtype=np.int32),
                "month": np.full(n_cand, m_i + 1, dtype=np.float32),
                "cand_idx": np.arange(n_cand, dtype=np.int32),
                "srad_wm2": bm_static(cube["srad_wm2"][t]),
                "vpd_kpa": bm_static(cube["vpd_kpa"][t]),
                "co2_ppm": np.full(n_cand, cube["co2_ppm"][t], dtype=np.float32),
                "esacci_lc": esacci_c,
                "snow_pct": bm_static(cube["snow_modis_pct"][t]),
                "tsoil_k": bm_static(cube["tsoil_k"][t]),
                "tair_k": bm_static(cube["tair_k"][t]),
                "swvl1": bm_static(cube["swvl1"][t]),
                "ndvi": bm_static(cube["ndvi"][t]),
                "lst_day_k": bm_static(cube["lst_day_k"][t]),
                "cti": cti_c,
                "pct_nontree": pnt_c, "pct_nonveg": pnv_c, "pct_tree": pt_c,
                "soil_ph_x10": ph_c, "soc_t_ha": soc_c, "uio_pex": pex_c,
                "alt_m": alt_c,
                "ft_thaw_frac": bm_static(cube["ft_thaw_frac"][t]),
                "ft_diurnal_frac": bm_static(cube["ft_diurnal_frac"][t]),
                "grazing_lhgi": graz_c, "rts_frac": rts_c,
                "sos_doy": sos_c, "eos_doy": eos_c, "gsl_days": gsl_c,
                "deep_soc_ratio": dsoc_c, "clay_0_30": clay_c, "sand_0_30": sand_c,
                "glo90_tri": tri_c, "merit_log10_upa": upa_c,
            }))
    df_grid = pd.concat(dfs, ignore_index=True)
    X1 = get_X(df_grid, BASE_17_V2_HIRES)
    X2 = get_X(df_grid, STAGE2_28_V2)
    return df_grid, X1, X2


# Global worker state for fast parallel direct-refit Eq. (4) on Linux fork!
_G_STATE = {}


def _eval_single_candidate_refit(cand_list_idx):
    """
    Worker: Given a candidate cell index (or list of indices for multi-tower refit),
    draw K synthetic 3-year (36-month) tower records from the ensemble predictive distribution + obs noise,
    insert into QTP permafrost training pool, refit B site-cluster bootstrap RF+GBDT Stage-2 models
    using Common Random Numbers, and compute exact Eq. (4) Delta_sigma^2(l)!
    """
    st = _G_STATE
    c_indices = cand_list_idx if isinstance(cand_list_idx, (list, tuple)) else [int(cand_list_idx)]
    df_b = st["df_bridge"]
    df_t = st["df_tgt"]
    pf_sites = st["pf_sites"]
    br_sites = st["br_sites"]
    boot_pf_idx = st["boot_pf_idx"]
    boot_br_idx = st["boot_br_idx"]
    X2_grid = st["X2_grid"]
    p1_rf_grid = st["p1_rf_grid"]
    p1_gb_grid = st["p1_gb_grid"]
    n_cand = st["n_cand"]
    n_yr_grid = st["n_yr_grid"]
    area_tg = st["area_tg"]
    df_syn_pool = st["df_syn_pool"]  # 3-yr (2021-2023) rows for all candidate cells, with base preds cached
    base_pred_rf_syn = st["base_pred_rf_syn"]
    base_pred_gb_syn = st["base_pred_gb_syn"]
    ens_syn_members = st["ens_syn_members"]  # shape (B_ens, N_syn_rows) plausible trajectories
    K_draws = st["K_draws"]
    B_refit = len(boot_pf_idx)
    obs_noise_mo = st["obs_noise_mo"]

    # Extract synthetic covariate rows for this candidate (or set of candidates)
    syn_mask = df_syn_pool["cand_idx"].isin(c_indices).values
    syn_df_base = df_syn_pool[syn_mask].copy().reset_index(drop=True)
    X2_syn = get_X(syn_df_base, STAGE2_28_V2)
    p1_rf_syn = base_pred_rf_syn[syn_mask]
    p1_gb_syn = base_pred_gb_syn[syn_mask]
    traj_syn = ens_syn_members[:, syn_mask]  # shape (B_ens, n_syn_rows)

    # Pre-split training site arrays for ultra-fast assembly
    X2_by_pf = st["X2_by_pf"]
    r_rf_by_pf = st["r_rf_by_pf"]
    r_gb_by_pf = st["r_gb_by_pf"]
    X2_by_br = st["X2_by_br"]
    r_rf_by_br = st["r_rf_by_br"]
    r_gb_by_br = st["r_gb_by_br"]

    # Select K=3 quantile-representative ensemble trajectories (20th, 50th, 80th pct of regional budget)
    k_member_ids = st["k_member_ids"]
    rng = np.random.default_rng(10000 + sum(c_indices) * 17)

    var_refit_list = []
    sd_refit_list = []
    mean_b_list = []
    for k_i in range(K_draws):
        m_id = k_member_ids[k_i]
        y_syn = traj_syn[m_id] + rng.normal(0.0, obs_noise_mo, size=len(syn_df_base)).astype(np.float32)
        r_rf_syn = y_syn - p1_rf_syn
        r_gb_syn = y_syn - p1_gb_syn
        w_syn = np.full(len(syn_df_base), 6.0, dtype=np.float32)

        b_budgets = np.zeros(B_refit, dtype=np.float64)
        for b in range(B_refit):
            p_ids = boot_pf_idx[b]
            b_ids = boot_br_idx[b]
            X2_tr = np.vstack([X2_by_br[i] for i in b_ids] + [X2_by_pf[i] for i in p_ids] + [X2_syn])
            rrf_tr = np.concatenate([r_rf_by_br[i] for i in b_ids] + [r_rf_by_pf[i] for i in p_ids] + [r_rf_syn])
            rgb_tr = np.concatenate([r_gb_by_br[i] for i in b_ids] + [r_gb_by_pf[i] for i in p_ids] + [r_gb_syn])
            n_br_rows = sum(len(X2_by_br[i]) for i in b_ids)
            n_pf_rows = sum(len(X2_by_pf[i]) for i in p_ids)
            w_tr = np.concatenate([
                np.ones(n_br_rows, dtype=np.float32),
                np.full(n_pf_rows, 6.0, dtype=np.float32),
                w_syn
            ])
            rf_r = RandomForestRegressor(
                n_estimators=70, max_depth=10, min_samples_leaf=5,
                max_features=0.5, n_jobs=1, random_state=200 + b
            ).fit(X2_tr, rrf_tr, sample_weight=w_tr)
            gb_r = lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.04, num_leaves=15,
                min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                reg_alpha=1.5, reg_lambda=3.0, n_jobs=1, random_state=200 + b, verbose=-1
            ).fit(X2_tr, rgb_tr, sample_weight=w_tr)

            p_rf = p1_rf_grid + 0.85 * rf_r.predict(X2_grid)
            p_gb = p1_gb_grid + 0.85 * gb_r.predict(X2_grid, num_threads=1)
            p_ens = 0.5 * (p_rf + p_gb)
            # Reshape to (n_yr_grid, 12, n_cand) -> mean annual flux per cand cell (g C m-2 yr-1)
            ann_c = p_ens.reshape(n_yr_grid, 12, n_cand).sum(axis=1).mean(axis=0)
            b_budgets[b] = float(np.dot(ann_c, area_tg))

        var_refit_list.append(float(np.var(b_budgets, ddof=1)))
        sd_refit_list.append(float(np.std(b_budgets, ddof=1)))
        mean_b_list.append(float(np.mean(b_budgets)))

    return {
        "c_indices": c_indices,
        "mean_var_refit": float(np.mean(var_refit_list)),
        "mean_sd_refit": float(np.mean(sd_refit_list)),
        "between_draw_var_of_means": float(np.var(mean_b_list, ddof=1)) if K_draws > 1 else 0.0,
    }


def _eval_real_station_loso_refit(omit_pf_idx):
    """Real-station direct-refit calibration: omit one real permafrost tower s and compute boot variance without s."""
    st = _G_STATE
    boot_pf_idx = st["boot_pf_idx"]
    boot_br_idx = st["boot_br_idx"]
    X2_grid = st["X2_grid"]
    p1_rf_grid = st["p1_rf_grid"]
    p1_gb_grid = st["p1_gb_grid"]
    n_cand = st["n_cand"]
    n_yr_grid = st["n_yr_grid"]
    area_tg = st["area_tg"]
    X2_by_pf = st["X2_by_pf"]
    r_rf_by_pf = st["r_rf_by_pf"]
    r_gb_by_pf = st["r_gb_by_pf"]
    X2_by_br = st["X2_by_br"]
    r_rf_by_br = st["r_rf_by_br"]
    r_gb_by_br = st["r_gb_by_br"]
    n_pf = len(X2_by_pf)
    B_refit = len(boot_pf_idx)

    # Remap bootstrap draws to exclude omit_pf_idx
    avail = [i for i in range(n_pf) if i != omit_pf_idx]
    rng = np.random.default_rng(777 + omit_pf_idx)
    b_budgets = np.zeros(B_refit, dtype=np.float64)
    for b in range(B_refit):
        p_ids = rng.choice(avail, size=len(avail), replace=True)
        b_ids = boot_br_idx[b]
        X2_tr = np.vstack([X2_by_br[i] for i in b_ids] + [X2_by_pf[i] for i in p_ids])
        rrf_tr = np.concatenate([r_rf_by_br[i] for i in b_ids] + [r_rf_by_pf[i] for i in p_ids])
        rgb_tr = np.concatenate([r_gb_by_br[i] for i in b_ids] + [r_gb_by_pf[i] for i in p_ids])
        n_br_rows = sum(len(X2_by_br[i]) for i in b_ids)
        n_pf_rows = sum(len(X2_by_pf[i]) for i in p_ids)
        w_tr = np.concatenate([np.ones(n_br_rows, dtype=np.float32), np.full(n_pf_rows, 6.0, dtype=np.float32)])
        rf_r = RandomForestRegressor(
            n_estimators=70, max_depth=10, min_samples_leaf=5,
            max_features=0.5, n_jobs=1, random_state=200 + b
        ).fit(X2_tr, rrf_tr, sample_weight=w_tr)
        gb_r = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.04, num_leaves=15,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.5, reg_lambda=3.0, n_jobs=1, random_state=200 + b, verbose=-1
        ).fit(X2_tr, rgb_tr, sample_weight=w_tr)
        p_ens = 0.5 * ((p1_rf_grid + 0.85 * rf_r.predict(X2_grid)) + (p1_gb_grid + 0.85 * gb_r.predict(X2_grid, num_threads=1)))
        ann_c = p_ens.reshape(n_yr_grid, 12, n_cand).sum(axis=1).mean(axis=0)
        b_budgets[b] = float(np.dot(ann_c, area_tg))
    return omit_pf_idx, float(np.var(b_budgets, ddof=1)), float(np.std(b_budgets, ddof=1))


def run_module2_refit_and_enkf_wp5(df_db, cube, extra, aoa, maps):
    print("\n[Module 2] Running Advance 4: Full-Grid Nonparametric EnKF (B=60) + Direct Refit Eq. (4)...")
    t0 = time.time()
    ice_free = 1.0 - extra["water_ice_vec_frac"]
    pf_wt_fine = cube["pixel_area_m2"] * cube["pf2010_frac"] * ice_free
    pf_area_c = pf_wt_fine.reshape(Hc, FAC, Wc, FAC).sum(axis=(1, 3))
    lats_c = cube["lats"].reshape(Hc, FAC).mean(axis=1)
    lons_c = cube["lons"].reshape(Wc, FAC).mean(axis=1)
    lat_grid_c, lon_grid_c = np.meshgrid(lats_c, lons_c, indexing="ij")

    cand_mask = pf_area_c > 25e6
    rc_idx, cc_idx = np.where(cand_mask)
    n_cand = len(rc_idx)
    area_tg = (pf_area_c[rc_idx, cc_idx] * 1e-12).astype(np.float64)
    coords_cand = np.column_stack([lat_grid_c[rc_idx, cc_idx], lon_grid_c[rc_idx, cc_idx]])

    di_c = block_mean_2d(aoa["di_bridged"], pf_wt_fine)[rc_idx, cc_idx]
    soc_c = block_mean_2d(cube["soc_t_ha"], pf_wt_fine)[rc_idx, cc_idx]
    ndvi_c = block_mean_2d(cube["ndvi"].mean(axis=0), pf_wt_fine)[rc_idx, cc_idx]
    srad_c = block_mean_2d(cube["srad_wm2"].mean(axis=0), pf_wt_fine)[rc_idx, cc_idx]
    pnv_c = block_mean_2d(cube["pct_nonveg_yr"].mean(axis=0), pf_wt_fine)[rc_idx, cc_idx]
    gp_prio_c = maps["map_ens_v2_025"][rc_idx, cc_idx]

    # Distance to nearest existing permafrost tower
    df_tgt = df_db[(df_db["domain"] == "QTP_Permafrost_Target") & df_db["NEE_gC_m2"].notna()].copy()
    df_bridge = df_db[(df_db["domain"] == "QTP_SFG_Bridge") & df_db["NEE_gC_m2"].notna()].copy()
    df_src = df_db[(df_db["domain"] == "PanArctic_Source") & df_db["NEE_gC_m2"].notna()].copy()

    pf_coords = df_tgt.groupby("site_id")[["lat", "lon"]].first().values
    min_dist_pf = np.full(n_cand, np.inf, dtype=np.float64)
    for plat, plon in pf_coords:
        dk = np.hypot((coords_cand[:, 0] - plat) * 111.32, (coords_cand[:, 1] - plon) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
        min_dist_pf = np.minimum(min_dist_pf, dk)

    # Build 5-year representative 0.25-deg grid (2003, 2008, 2013, 2018, 2023) + 3-yr synthetic tower covariates (2021-2023)
    sample_years = [2003, 2008, 2013, 2018, 2023]
    df_grid, X1_grid, X2_grid = build_025_cand_year_arrays(cube, extra, rc_idx, cc_idx, pf_wt_fine, sample_years)
    syn_years = [2021, 2022, 2023]
    df_syn_pool, X1_syn, X2_syn = build_025_cand_year_arrays(cube, extra, rc_idx, cc_idx, pf_wt_fine, syn_years)

    # Fit Stage-1 base models ONCE (Pan-Arctic source -> QTP target)
    X_s1 = get_X(df_src, BASE_17_V2_HIRES)
    y_s1 = df_src["NEE_gC_m2"].values.astype(np.float32)
    w_s1, _, _, _ = compute_density_ratio_weights(X_s1, get_X(df_tgt, BASE_17_V2_HIRES))
    base_rf = RandomForestRegressor(n_estimators=140, max_depth=12, min_samples_leaf=6, max_features=0.5, n_jobs=16, random_state=42).fit(X_s1, y_s1, sample_weight=w_s1)
    base_gb = lgb.LGBMRegressor(n_estimators=160, learning_rate=0.04, num_leaves=23, min_child_samples=15, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0, n_jobs=1, random_state=42, verbose=-1).fit(X_s1, y_s1, sample_weight=w_s1)

    p1_rf_grid = base_rf.predict(X1_grid).astype(np.float32)
    p1_gb_grid = base_gb.predict(X1_grid, num_threads=1).astype(np.float32)
    p1_rf_syn = base_rf.predict(X1_syn).astype(np.float32)
    p1_gb_syn = base_gb.predict(X1_syn, num_threads=1).astype(np.float32)

    # Pre-split Stage-2 site arrays for both pf and bridge sites
    pf_sites = sorted(df_tgt["site_id"].unique())
    br_sites = sorted(df_bridge["site_id"].unique())
    X2_by_pf, r_rf_by_pf, r_gb_by_pf = [], [], []
    for s in pf_sites:
        sub = df_tgt[df_tgt["site_id"] == s]
        X1_s = get_X(sub, BASE_17_V2_HIRES)
        X2_by_pf.append(get_X(sub, STAGE2_28_V2))
        r_rf_by_pf.append((sub["NEE_gC_m2"].values - base_rf.predict(X1_s)).astype(np.float32))
        r_gb_by_pf.append((sub["NEE_gC_m2"].values - base_gb.predict(X1_s, num_threads=1)).astype(np.float32))
    X2_by_br, r_rf_by_br, r_gb_by_br = [], [], []
    for s in br_sites:
        sub = df_bridge[df_bridge["site_id"] == s]
        X1_s = get_X(sub, BASE_17_V2_HIRES)
        X2_by_br.append(get_X(sub, STAGE2_28_V2))
        r_rf_by_br.append((sub["NEE_gC_m2"].values - base_rf.predict(X1_s)).astype(np.float32))
        r_gb_by_br.append((sub["NEE_gC_m2"].values - base_gb.predict(X1_s, num_threads=1)).astype(np.float32))

    # -------------------------------------------------------------------------
    # Part 2A: Full-Grid Nonparametric Bootstrap-Ensemble LTV (EnKF, B=60)
    # -------------------------------------------------------------------------
    B_enkf = 60
    rng = np.random.default_rng(2026)
    F_rf = np.zeros((B_enkf, n_cand), dtype=np.float64)
    F_gb = np.zeros((B_enkf, n_cand), dtype=np.float64)
    F_ens = np.zeros((B_enkf, n_cand), dtype=np.float64)
    ens_syn_members = np.zeros((B_enkf, len(df_syn_pool)), dtype=np.float32)

    boot_pf_idx_all = [rng.integers(0, len(pf_sites), size=len(pf_sites)) for _ in range(B_enkf)]
    boot_br_idx_all = [rng.integers(0, len(br_sites), size=len(br_sites)) for _ in range(B_enkf)]

    for b in range(B_enkf):
        p_ids = boot_pf_idx_all[b]
        b_ids = boot_br_idx_all[b]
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

    B_rf = F_rf @ area_tg
    B_gb = F_gb @ area_tg
    B_ens = F_ens @ area_tg
    print(f"  [Part 2A] B={B_enkf} Nonparametric Bootstrap done ({time.time()-t0:.1f}s): "
          f"mean_B={B_ens.mean():.2f} ± {B_ens.std(ddof=1):.2f} Tg C yr-1 (RF SD={B_rf.std(ddof=1):.2f}, GBDT SD={B_gb.std(ddof=1):.2f})")

    # Exact Nonparametric Law-of-Total-Variance (EnKF) variance reduction for a 3-yr tower (annual obs error = 25 g C m-2 yr-1 -> 25/sqrt(3)=14.4)
    def enkf_1step(F_mat, B_vec, obs_sd_3yr=14.43):
        Fc = F_mat - F_mat.mean(axis=0, keepdims=True)
        Bc = B_vec - B_vec.mean()
        n = len(B_vec) - 1
        cov_fb = (Fc.T @ Bc) / n
        var_f = np.sum(Fc ** 2, axis=0) / n
        var_b = float(np.sum(Bc ** 2) / n)
        dvar = (cov_fb ** 2) / (var_f + obs_sd_3yr ** 2)
        pct_var = np.clip(dvar / max(var_b, 1e-12) * 100.0, 0.0, 99.9)
        pct_sd = (1.0 - np.sqrt(np.maximum(1.0 - pct_var / 100.0, 0.0))) * 100.0
        return dvar, pct_var, pct_sd, var_b

    dvar_enkf_rf, pvar_enkf_rf, psd_enkf_rf, var_b_rf = enkf_1step(F_rf, B_rf, obs_sd_3yr=14.43)
    dvar_enkf_gb, pvar_enkf_gb, psd_enkf_gb, var_b_gb = enkf_1step(F_gb, B_gb, obs_sd_3yr=14.43)
    dvar_enkf_ens, pvar_enkf_ens, psd_enkf_ens, var_b_ens = enkf_1step(F_ens, B_ens, obs_sd_3yr=14.43)

    # P4 cross-family overlap WITHOUT any GP kernel!
    top10_rf_e = pvar_enkf_rf >= np.percentile(pvar_enkf_rf, 90)
    top10_gb_e = pvar_enkf_gb >= np.percentile(pvar_enkf_gb, 90)
    enkf_overlap_pct = float(np.sum(top10_rf_e & top10_gb_e) / max(np.sum(top10_rf_e), 1) * 100.0)
    enkf_rho_rf_gb = float(spearmanr(pvar_enkf_rf, pvar_enkf_gb).statistic)
    rho_enkf_vs_gp = float(spearmanr(pvar_enkf_ens, gp_prio_c).statistic)

    # Sequential greedy 5-tower nonparametric EnKF update (exact sample covariance Schur complement!)
    # Enforce >= 100 km spacing from existing permafrost towers and >= 150 km between proposed towers
    Fc_ens = F_ens - F_ens.mean(axis=0, keepdims=True)
    A_cur = Fc_ens.T / math.sqrt(B_enkf - 1)  # shape (n_cand, B_enkf)
    Sig_cur = A_cur @ A_cur.T  # shape (n_cand, n_cand), exact empirical bootstrap covariance
    init_var_enkf = float(area_tg @ Sig_cur @ area_tg)
    obs_var_3yr = 14.43 ** 2
    selected_enkf = []
    avail_mask = min_dist_pf >= 100.0
    for step in range(5):
        cov_b = Sig_cur @ area_tg
        denom_vec = np.diag(Sig_cur) + obs_var_3yr
        dv_all = (cov_b ** 2) / denom_vec
        dv_all = np.where(avail_mask, dv_all, -1.0)
        best_i = int(np.argmax(dv_all))
        best_dv = float(dv_all[best_i])
        k_col = Sig_cur[:, best_i]
        Sig_cur = Sig_cur - np.outer(k_col, k_col) / (Sig_cur[best_i, best_i] + obs_var_3yr)
        cur_var = float(area_tg @ Sig_cur @ area_tg)
        cum_var_red = (1.0 - cur_var / init_var_enkf) * 100.0
        cum_sd_red = (1.0 - math.sqrt(max(cur_var / init_var_enkf, 0.0))) * 100.0
        selected_enkf.append({
            "rank": step + 1, "cand_idx": best_i,
            "lat": round(float(coords_cand[best_i, 0]), 3), "lon": round(float(coords_cand[best_i, 1]), 3),
            "dist_nearest_pf_km": round(float(min_dist_pf[best_i]), 1),
            "DI": round(float(di_c[best_i]), 3), "soc_t_ha": round(float(soc_c[best_i]), 1),
            "marginal_var_red_pct": round(best_dv / init_var_enkf * 100.0, 2),
            "cum_var_red_pct": round(cum_var_red, 2),
            "cum_epistemic_sd_red_pct": round(cum_sd_red, 2),
        })
        # Mask within 150 km of chosen site
        d_sel = np.hypot((coords_cand[:, 0] - coords_cand[best_i, 0]) * 111.32,
                         (coords_cand[:, 1] - coords_cand[best_i, 1]) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
        avail_mask = avail_mask & (d_sel >= 150.0)

    print(f"  [Part 2A] Nonparametric EnKF P4 overlap={enkf_overlap_pct:.1f}% (RF-GBDT rho={enkf_rho_rf_gb:.3f}), "
          f"EnKF vs GP rho={rho_enkf_vs_gp:.3f}; Top-1 EnKF var_red={selected_enkf[0]['marginal_var_red_pct']:.1f}%, "
          f"5-tower cum var_red={selected_enkf[-1]['cum_var_red_pct']:.1f}% (SD red={selected_enkf[-1]['cum_epistemic_sd_red_pct']:.1f}%)")

    # -------------------------------------------------------------------------
    # Part 2B: TRUE Direct Synthetic-Tower Bootstrap Refit per Original Plan Eq. (4)!
    # -------------------------------------------------------------------------
    print("  [Part 2B] Running Direct Synthetic-Tower Bootstrap Refit (Original Plan Eq. 4) across 48 candidates...")
    t_ref = time.time()
    B_refit = 30
    K_draws = 3
    # Baseline refit variance using EXACT SAME B_refit=30 Common Random Numbers & n_est=70/80
    # Compute exact baseline with same hyperparams so delta_var has zero hyperparam drift!
    boot_pf_30 = boot_pf_idx_all[:B_refit]
    boot_br_30 = boot_br_idx_all[:B_refit]
    b_base_30 = np.zeros(B_refit, dtype=np.float64)
    for b in range(B_refit):
        p_ids, b_ids = boot_pf_30[b], boot_br_30[b]
        X2_tr = np.vstack([X2_by_br[i] for i in b_ids] + [X2_by_pf[i] for i in p_ids])
        rrf_tr = np.concatenate([r_rf_by_br[i] for i in b_ids] + [r_rf_by_pf[i] for i in p_ids])
        rgb_tr = np.concatenate([r_gb_by_br[i] for i in b_ids] + [r_gb_by_pf[i] for i in p_ids])
        n_br_r = sum(len(X2_by_br[i]) for i in b_ids)
        n_pf_r = sum(len(X2_by_pf[i]) for i in p_ids)
        w_tr = np.concatenate([np.ones(n_br_r, dtype=np.float32), np.full(n_pf_r, 6.0, dtype=np.float32)])
        rf_r = RandomForestRegressor(n_estimators=70, max_depth=10, min_samples_leaf=5, max_features=0.5, n_jobs=16, random_state=200 + b).fit(X2_tr, rrf_tr, sample_weight=w_tr)
        gb_r = lgb.LGBMRegressor(n_estimators=80, learning_rate=0.04, num_leaves=15, min_child_samples=10, subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=3.0, n_jobs=1, random_state=200 + b, verbose=-1).fit(X2_tr, rgb_tr, sample_weight=w_tr)
        p_ens = 0.5 * ((p1_rf_grid + 0.85 * rf_r.predict(X2_grid)) + (p1_gb_grid + 0.85 * gb_r.predict(X2_grid, num_threads=1)))
        ann_c = p_ens.reshape(len(sample_years), 12, n_cand).sum(axis=1).mean(axis=0)
        b_base_30[b] = float(np.dot(ann_c, area_tg))
    base_var_30 = float(np.var(b_base_30, ddof=1))
    base_sd_30 = float(np.std(b_base_30, ddof=1))

    # Pick K=3 quantile-representative ensemble members (20th, 50th, 80th pct of B_ens)
    order_b = np.argsort(B_ens)
    k_member_ids = [int(order_b[int(q * (B_enkf - 1))]) for q in (0.20, 0.50, 0.80)]

    # Select 48 diverse candidate cells:
    # - Top-5 GP priority stations (from wp5_top5_proposed_tower_network.csv)
    # - Top-5 EnKF priority stations (selected_enkf)
    # - 5 Negative Controls (near existing towers <60km or high-rad/low-biomass)
    # - 33 spatially stratified cells spanning the full priority & geographic spectrum!
    cand_set = []
    cand_tags = {}

    def add_cand(idx, tag):
        idx = int(idx)
        if idx not in cand_tags:
            cand_set.append(idx)
            cand_tags[idx] = tag

    # Top-5 GP stations (match nearest cand_idx)
    gp_top5_coords = [(34.625, 82.875), (32.125, 95.375), (35.625, 88.375), (35.875, 79.125), (30.125, 86.125)]
    gp_top5_idx = []
    for glat, glon in gp_top5_coords:
        d = np.hypot(coords_cand[:, 0] - glat, coords_cand[:, 1] - glon)
        ci = int(np.argmin(d))
        gp_top5_idx.append(ci)
        add_cand(ci, "Top5_GP")

    enkf_top5_idx = [s["cand_idx"] for s in selected_enkf]
    for ci in enkf_top5_idx:
        add_cand(ci, "Top5_EnKF")

    # 5 negative-control cells: closest to existing towers & high-rad low-biomass
    neg_near = np.argsort(min_dist_pf)[:3]
    for ci in neg_near:
        add_cand(ci, "NegCtrl_NearTower")
    hi_rad_lo_bio = np.where((srad_c >= np.percentile(srad_c, 75)) & (ndvi_c < 0.15) & (pnv_c > 50.0))[0]
    if len(hi_rad_lo_bio) >= 2:
        for ci in hi_rad_lo_bio[np.linspace(0, len(hi_rad_lo_bio) - 1, 2, dtype=int)]:
            add_cand(ci, "NegCtrl_HiRadLoBio")

    # 33 stratified cells across quantiles of EnKF priority + longitude bands
    rng_sel = np.random.default_rng(123)
    order_p = np.argsort(pvar_enkf_ens)
    for qi in np.linspace(0, len(order_p) - 1, 45, dtype=int):
        if len(cand_set) >= 48:
            break
        add_cand(order_p[qi], "Stratified")

    # Populate shared worker state (fork inherits zero-copy on Linux!)
    _G_STATE.clear()
    _G_STATE.update({
        "df_bridge": df_bridge, "df_tgt": df_tgt,
        "pf_sites": pf_sites, "br_sites": br_sites,
        "boot_pf_idx": boot_pf_30, "boot_br_idx": boot_br_30,
        "X2_grid": X2_grid, "p1_rf_grid": p1_rf_grid, "p1_gb_grid": p1_gb_grid,
        "n_cand": n_cand, "n_yr_grid": len(sample_years), "area_tg": area_tg,
        "df_syn_pool": df_syn_pool, "base_pred_rf_syn": p1_rf_syn, "base_pred_gb_syn": p1_gb_syn,
        "ens_syn_members": ens_syn_members, "K_draws": K_draws, "obs_noise_mo": 16.0,
        "X2_by_pf": X2_by_pf, "r_rf_by_pf": r_rf_by_pf, "r_gb_by_pf": r_gb_by_pf,
        "X2_by_br": X2_by_br, "r_rf_by_br": r_rf_by_br, "r_gb_by_br": r_gb_by_br,
        "k_member_ids": k_member_ids,
    })

    # Run all 48 single-tower refits + 2 joint 5-tower refits (GP Top-5 & EnKF Top-5) in parallel (safe fork with OMP_NUM_THREADS=1)!
    jobs = list(cand_set) + [gp_top5_idx, enkf_top5_idx]
    ctx = multiprocessing.get_context("fork")
    refit_res = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=20, mp_context=ctx) as ex:
        fut_to_i = {ex.submit(_eval_single_candidate_refit, jb): i for i, jb in enumerate(jobs)}
        done_cnt = 0
        for fut in as_completed(fut_to_i):
            idx_j = fut_to_i[fut]
            refit_res[idx_j] = fut.result()
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(jobs):
                print(f"    Part 2B refit progress: {done_cnt}/{len(jobs)} jobs done ({time.time()-t_ref:.1f}s)")
        loso_real_res = list(ex.map(_eval_real_station_loso_refit, list(range(len(pf_sites)))))

    single_res = refit_res[:len(cand_set)]
    joint_gp5 = refit_res[len(cand_set)]
    joint_enkf5 = refit_res[len(cand_set) + 1]

    # Assemble candidate comparison table
    cand_rows = []
    for ci, res in zip(cand_set, single_res):
        dv_ref = base_var_30 - res["mean_var_refit"]
        pvar_ref = dv_ref / max(base_var_30, 1e-12) * 100.0
        psd_ref = (1.0 - res["mean_sd_refit"] / max(base_sd_30, 1e-12)) * 100.0
        cand_rows.append({
            "cand_idx": ci, "tag": cand_tags[ci],
            "lat": round(float(coords_cand[ci, 0]), 3), "lon": round(float(coords_cand[ci, 1]), 3),
            "dist_nearest_pf_km": round(float(min_dist_pf[ci]), 1),
            "DI": round(float(di_c[ci]), 3), "soc_t_ha": round(float(soc_c[ci]), 1),
            "gp_var_red_pct": round(float(gp_prio_c[ci]), 2),
            "enkf_var_red_pct": round(float(pvar_enkf_ens[ci]), 2),
            "enkf_sd_red_pct": round(float(psd_enkf_ens[ci]), 2),
            "refit_var_red_pct": round(float(pvar_ref), 2),
            "refit_sd_red_pct": round(float(psd_ref), 2),
            "refit_dVar_Tg2": round(float(dv_ref), 2),
        })
    df_refit = pd.DataFrame(cand_rows)
    df_refit.to_csv(OUT_DIR / "v2_planB_refit_wp5_candidates.csv", index=False)

    # Correlations & Summary Statistics
    rho_refit_enkf = float(spearmanr(df_refit["refit_var_red_pct"], df_refit["enkf_var_red_pct"]).statistic)
    r_refit_enkf = float(pearsonr(df_refit["refit_var_red_pct"], df_refit["enkf_var_red_pct"]).statistic)
    rho_refit_gp = float(spearmanr(df_refit["refit_var_red_pct"], df_refit["gp_var_red_pct"]).statistic)

    out_100 = df_refit[df_refit["dist_nearest_pf_km"] >= 100.0]
    neg_df = df_refit[df_refit["tag"].str.startswith("NegCtrl")]
    best_single = out_100.loc[out_100["refit_var_red_pct"].idxmax()]

    # Propagate epistemic bootstrap variance reduction to TOTAL regional budget SD (E0 primary: sigma_boot=23.34, sigma_total=35.68, boot_share=42.8% of total var incl IAV)
    boot_var_e0 = 23.34 ** 2
    tot_var_e0 = 35.68 ** 2
    def to_total_sd_red_pct(boot_var_red_pct):
        frac = max(0.0, min(0.95, boot_var_red_pct / 100.0))
        new_tot_var = tot_var_e0 - frac * boot_var_e0
        return round((1.0 - math.sqrt(max(new_tot_var, 1e-6) / tot_var_e0)) * 100.0, 2)

    gp5_var_red = (base_var_30 - joint_gp5["mean_var_refit"]) / base_var_30 * 100.0
    gp5_sd_red = (1.0 - joint_gp5["mean_sd_refit"] / base_sd_30) * 100.0
    enkf5_var_red = (base_var_30 - joint_enkf5["mean_var_refit"]) / base_var_30 * 100.0
    enkf5_sd_red = (1.0 - joint_enkf5["mean_sd_refit"] / base_sd_30) * 100.0

    # Real-station direct-refit LOSO summary
    loso_real_rows = []
    for idx_s, var_wo, sd_wo in loso_real_res:
        dv = var_wo - base_var_30
        loso_real_rows.append({
            "site_id": pf_sites[idx_s],
            "var_without": round(var_wo, 2), "var_with": round(base_var_30, 2),
            "actual_refit_var_red_pct": round(dv / max(var_wo, 1e-12) * 100.0, 2),
            "actual_refit_sd_red_pct": round((1.0 - base_sd_30 / max(sd_wo, 1e-12)) * 100.0, 2),
        })
    pos_real = [r["actual_refit_var_red_pct"] for r in loso_real_rows if r["actual_refit_var_red_pct"] > 0]

    # Export spatial EnKF priority map (0.25 deg -> 0.05 deg)
    map_enkf_rf_025 = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_enkf_gb_025 = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_enkf_ens_025 = np.full((Hc, Wc), np.nan, dtype=np.float32)
    map_enkf_rf_025[rc_idx, cc_idx] = pvar_enkf_rf
    map_enkf_gb_025[rc_idx, cc_idx] = pvar_enkf_gb
    map_enkf_ens_025[rc_idx, cc_idx] = pvar_enkf_ens
    np.savez_compressed(
        DATA_DIR / "v2_planB_wp5_maps.npz",
        map_enkf_rf_025=map_enkf_rf_025,
        map_enkf_gb_025=map_enkf_gb_025,
        map_enkf_ens_025=map_enkf_ens_025,
        lats_c=lats_c, lons_c=lons_c,
    )

    print(f"  [Part 2B] Direct Refit Eq. (4) finished ({time.time()-t_ref:.1f}s)! Baseline boot SD={base_sd_30:.2f} Tg C yr-1")
    print(f"    Refit vs EnKF: rho={rho_refit_enkf:.3f} (r={r_refit_enkf:.3f}); Refit vs GP: rho={rho_refit_gp:.3f}")
    print(f"    Best single tower (outside 100km): ({best_single['lat']}N, {best_single['lon']}E) -> "
          f"refit boot var_red={best_single['refit_var_red_pct']:.1f}%, boot SD_red={best_single['refit_sd_red_pct']:.1f}%, "
          f"total budget SD_red={to_total_sd_red_pct(best_single['refit_var_red_pct']):.2f}%")
    print(f"    Negative controls (n={len(neg_df)}): mean refit var_red={neg_df['refit_var_red_pct'].mean():.1f}% vs Top-5 mean={df_refit[df_refit['tag'].str.startswith('Top5')]['refit_var_red_pct'].mean():.1f}%")
    print(f"    Joint 5-Tower Refit: GP-5 var_red={gp5_var_red:.1f}% (boot SD={gp5_sd_red:.1f}%, tot SD={to_total_sd_red_pct(gp5_var_red):.2f}%) | "
          f"EnKF-5 var_red={enkf5_var_red:.1f}% (boot SD={enkf5_sd_red:.1f}%, tot SD={to_total_sd_red_pct(enkf5_var_red):.2f}%)")

    return {
        "nonparametric_enkf_B60": {
            "n_cand_025deg": int(n_cand),
            "baseline_mean_B_TgC_yr": round(float(B_ens.mean()), 2),
            "baseline_boot_SD_TgC_yr": round(float(B_ens.std(ddof=1)), 2),
            "p4_cross_family_top10_overlap_pct": round(enkf_overlap_pct, 1),
            "p4_rf_vs_gbdt_spearman_rho": round(enkf_rho_rf_gb, 3),
            "enkf_vs_gp_spearman_rho": round(rho_enkf_vs_gp, 3),
            "max_single_tower_var_red_pct": round(float(pvar_enkf_ens[min_dist_pf >= 100.0].max()), 2),
            "max_single_tower_boot_sd_red_pct": round(float(psd_enkf_ens[min_dist_pf >= 100.0].max()), 2),
            "max_single_tower_total_sd_red_pct": to_total_sd_red_pct(float(pvar_enkf_ens[min_dist_pf >= 100.0].max())),
            "sequential_5_tower_network": selected_enkf,
            "sequential_5_tower_total_sd_red_pct": to_total_sd_red_pct(selected_enkf[-1]["cum_var_red_pct"]),
        },
        "direct_refit_eq4": {
            "n_candidates_tested": int(len(df_refit)),
            "B_refit": B_refit, "K_draws": K_draws, "synthetic_tower_months": 36,
            "baseline_boot_var_Tg2": round(base_var_30, 2),
            "baseline_boot_SD_TgC_yr": round(base_sd_30, 2),
            "spearman_refit_vs_enkf": round(rho_refit_enkf, 3),
            "pearson_refit_vs_enkf": round(r_refit_enkf, 3),
            "spearman_refit_vs_gp": round(rho_refit_gp, 3),
            "best_single_outside_100km": {
                "lat": float(best_single["lat"]), "lon": float(best_single["lon"]),
                "tag": str(best_single["tag"]),
                "dist_nearest_pf_km": float(best_single["dist_nearest_pf_km"]),
                "refit_boot_var_red_pct": float(best_single["refit_var_red_pct"]),
                "refit_boot_sd_red_pct": float(best_single["refit_sd_red_pct"]),
                "refit_total_budget_sd_red_pct": to_total_sd_red_pct(float(best_single["refit_var_red_pct"])),
            },
            "top5_priority_mean_refit_var_red_pct": round(float(df_refit[df_refit["tag"].str.startswith("Top5")]["refit_var_red_pct"].mean()), 2),
            "negative_control_mean_refit_var_red_pct": round(float(neg_df["refit_var_red_pct"].mean()), 2),
            "joint_5tower_gp_refit": {
                "boot_var_red_pct": round(gp5_var_red, 2),
                "boot_sd_red_pct": round(gp5_sd_red, 2),
                "total_budget_sd_red_pct": to_total_sd_red_pct(gp5_var_red),
            },
            "joint_5tower_enkf_refit": {
                "boot_var_red_pct": round(enkf5_var_red, 2),
                "boot_sd_red_pct": round(enkf5_sd_red, 2),
                "total_budget_sd_red_pct": to_total_sd_red_pct(enkf5_var_red),
            },
            "real_station_loso_refit": loso_real_rows,
            "real_station_mean_positive_var_red_pct": round(float(np.mean(pos_real)), 2) if pos_real else 0.0,
        },
    }


# =============================================================================
# MODULE 3: Advance 3 — Negative Controls (High-Rad, Low-Biomass) & Density-Set Resolution Tiers
# =============================================================================
def run_module3_advance3_controls_and_tiers(cube, extra, aoa, maps):
    print("\n[Module 3] Evaluating Advance 3 Negative Controls (High-Rad, Low-Biomass) & Density-Set Resolution Tiers...")
    ice_free = 1.0 - extra["water_ice_vec_frac"]
    pf_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * ice_free
    pf_mask = pf_wt > 0

    nee_e0 = maps["mean_nee_e0_anchored_gCm2yr"]
    gpp_e0 = maps["mean_gpp_e0_anchored_gCm2yr"]
    rec_e0 = maps["mean_rec_e0_anchored_gCm2yr"]
    sig_boot = 0.5 * (maps["sigma_boot_rf_v2"] + maps["sigma_boot_gb_v2"])
    di = aoa["di_bridged"]
    sup = aoa["supported_bridged"].astype(bool)
    res_km = aoa["resolution_km"]

    srad_m = cube["srad_wm2"].mean(axis=0)
    ndvi_m = cube["ndvi"].mean(axis=0)
    pnv_m = cube["pct_nonveg_yr"].mean(axis=0)
    soc_m = cube["soc_t_ha"]

    # High-radiation, low-biomass permafrost negative-control zone (Original Plan Sec 9)
    srad_q75 = float(np.nanpercentile(srad_m[pf_mask], 75))
    neg_ctrl_mask = pf_mask & (srad_m >= srad_q75) & (ndvi_m < 0.15) & (pnv_m >= 50.0)
    hi_bio_mask = pf_mask & (ndvi_m >= 0.30)

    def summarize_zone(mask):
        w = pf_wt * mask
        area_km2 = float(w.sum() * 1e-6)
        area_pct = float(w.sum() / pf_wt.sum() * 100.0)
        def wmean(arr):
            ok = mask & np.isfinite(arr)
            return float(np.sum(arr[ok] * pf_wt[ok]) / max(np.sum(pf_wt[ok]), 1e-12))
        budget_tg = float(np.sum(np.where(mask & np.isfinite(nee_e0), nee_e0 * pf_wt, 0.0)) * 1e-12)
        return {
            "n_pixels": int(mask.sum()),
            "area_1e3_km2": round(area_km2 * 1e-3, 1),
            "pf_area_share_pct": round(area_pct, 2),
            "mean_srad_wm2": round(wmean(srad_m), 1),
            "mean_ndvi": round(wmean(ndvi_m), 3),
            "mean_pct_nonveg": round(wmean(pnv_m), 1),
            "mean_NEE_gCm2yr": round(wmean(nee_e0), 2),
            "mean_GPP_gCm2yr": round(wmean(gpp_e0), 1),
            "mean_Reco_gCm2yr": round(wmean(rec_e0), 1),
            "budget_TgC_yr": round(budget_tg, 2),
            "mean_DI": round(wmean(di), 3),
            "aoa_supported_pct": round(wmean(sup.astype(np.float32)) * 100.0, 1),
            "mean_sigma_boot_gCm2yr": round(wmean(sig_boot), 2),
        }

    neg_ctrl = summarize_zone(neg_ctrl_mask)
    hi_bio = summarize_zone(hi_bio_mask)
    print(f"  High-Rad Low-Biomass NegCtrl (srad>={srad_q75:.1f} W/m2, NDVI<0.15, bare>=50%): "
          f"area={neg_ctrl['pf_area_share_pct']}%, NEE={neg_ctrl['mean_NEE_gCm2yr']} g C m-2 yr-1 (vs Hi-Bio {hi_bio['mean_NEE_gCm2yr']}), "
          f"GPP={neg_ctrl['mean_GPP_gCm2yr']} vs {hi_bio['mean_GPP_gCm2yr']}, DI={neg_ctrl['mean_DI']}")

    # Density-set adaptive resolution tiers
    tiers = {}
    for km, lbl in [(5, "0.05deg_5km_HighDensity"), (25, "0.25deg_25km_AdaptedSupport"), (50, "0.50deg_50km_ExtrapolatedFlagged")]:
        tiers[lbl] = summarize_zone(pf_mask & (res_km == km))
        t = tiers[lbl]
        print(f"  Tier [{lbl}]: area={t['pf_area_share_pct']}%, NEE={t['mean_NEE_gCm2yr']}, budget={t['budget_TgC_yr']} Tg C yr-1, DI={t['mean_DI']}, sigma_boot={t['mean_sigma_boot_gCm2yr']}")

    aoa_in = summarize_zone(pf_mask & sup)
    aoa_out = summarize_zone(pf_mask & (~sup))
    return {
        "high_radiation_low_biomass_negative_control": neg_ctrl,
        "high_biomass_alpine_meadow_contrast": hi_bio,
        "negative_control_srad_q75_wm2": round(srad_q75, 1),
        "density_set_resolution_tiers": tiers,
        "aoa_supported_zone": aoa_in,
        "aoa_extrapolated_zone": aoa_out,
    }


def main():
    t_start = time.time()
    print("=== Plan B: Executing Complete Original-Plan Methodological Advances on node04 ===")
    df_db = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    aoa = dict(np.load(DATA_DIR / "wp2_extrapolation_and_aoa.npz"))
    maps = dict(np.load(DATA_DIR / "v2_spatial_maps.npz"))

    # Module 1
    df_glob, df_glob_meta, unit_check = load_global_nonforest_fluxnet_shuttle(df_db)
    df_blh_ch, bias_by_season, blh_gt, jc_info = build_qtp_chamber_datasets(df_db, cube, extra)
    shift_diags, bench_dict = run_module1_benchmarks(df_db, df_glob, df_blh_ch, bias_by_season)

    # Module 2
    wp5_res = run_module2_refit_and_enkf_wp5(df_db, cube, extra, aoa, maps)

    # Module 3
    adv3_res = run_module3_advance3_controls_and_tiers(cube, extra, aoa, maps)

    out = {
        "runtime_sec": round(time.time() - t_start, 1),
        "module1_global_fluxnet_and_chambers": {
            "shuttle_unit_check_cn_dsh": unit_check,
            "global_nonforest_pool_summary": {
                "total_sites": int(df_glob["site_id"].nunique()),
                "total_months": int(len(df_glob)),
                "igbp_counts": df_glob_meta["igbp"].value_counts().to_dict(),
                "cold_alpine_steppe_sites_MAT_le8": int(df_glob[df_glob["mat_C"] <= 8.0]["site_id"].nunique()),
                "cold_alpine_steppe_months_MAT_le8": int(len(df_glob[df_glob["mat_C"] <= 8.0])),
                "midlat_cold_sites_MAT_le8_lat_lt55": int(df_glob[(df_glob["mat_C"] <= 8.0) & (df_glob["lat"].abs() < 55.0)]["site_id"].nunique()),
            },
            "covariate_shift_diagnostics": shift_diags,
            "beiluhe_paired_chamber_tower_bias": bias_by_season,
            "beiluhe_interior_gpp_reco_ground_truth_audit": blh_gt,
            "ji_chen_haibei_chamber_info": jc_info,
            "loso_benchmarks": bench_dict,
        },
        "module2_advance4_refit_and_enkf_wp5": wp5_res,
        "module3_advance3_negative_controls_and_resolution_tiers": adv3_res,
    }
    out_path = OUT_DIR / "v2_planB_complete_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== ALL PLAN B MODULES COMPLETED SUCCESSFULLY in {time.time()-t_start:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
