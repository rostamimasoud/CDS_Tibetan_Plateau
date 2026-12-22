#!/usr/bin/env python3
"""
07_v2_full_analysis_validation_and_audits.py
V2 Full-Data Upgrade (Part 2): Comprehensive Modeling, Validation Stream #7, & Ground-Truth Audits
Integrating 100% of verified/ + 2.1 TB raw/ datasets on node04:
  A. WP2-V2: 250m-1km MODIS Tower-Footprint & Enriched (28-var) Transfer Benchmark vs V1 (5km CMG)
     + ABCFlux_v2 Expanded Pan-Arctic Source Sensitivity (14,839 obs across 240 sites)
  B. WP3/WP4/WP5-V2: Exact Vector RGI 7.0 + HydroLAKES Mask, V2 Reconciled 2001-2025 Budgets,
     B=30 Bootstrap, Expanded Eq. (7) sigma_pred (+ independent GDGI & Copernicus C3S_FT),
     MCD12Q2 Phenology, MCD64A1 500m Burned Area, LHGI_v3 Livestock Species (Yak/Cattle vs Sheep/Goat),
     Dual-FT Comparison, & WP5-V2 Bayesian Observation-Priority Stability Check
  C. Validation Stream #7: Liu et al. (2025) v4 5-Algorithm Gridded QTP NEE (RF, XGB, GB, ET, MLP, 2002-2022)
  D. Independent Field-Experimental & Ground-Truth Audits:
     - QTP Warming Experiments & Chamber Respiration (Wei S3 16 exp, Chen 85 rows, TundraFlux 4 sites, Ji-Chen Haibei, Zong Damxung)
     - NOAA GSOD In-Situ Snow Depth vs ERA5-Land & MOD10CM
     - In-Situ Permafrost Active-Layer 10cm GT & Deep Borehole Warming (2002-2018 + TGL/XDT) vs ERA5-Land stl1
     - Abrupt-Thaw RTS Cross-Check (Jiang 2024-2025 patch fluxes + Jia 2026 Source Data Fig.1 & Fig.4c)
"""
import io
import os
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
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from scipy.stats import theilslopes, kendalltau, spearmanr, pearsonr
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score, roc_auc_score
import lightgbm as lgb
import joblib

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
VERIFIED = Path(os.environ.get("QTP_VERIFIED_DIR", str(BASE / "verified")))
RAW = Path(os.environ.get("QTP_RAW_DIR", str(BASE / "raw")))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"

WEST, SOUTH, EAST, NORTH = 75.0, 28.0, 105.0, 38.0
RES = 0.05
H, W = 200, 600
MASTER_TRANSFORM = from_bounds(WEST, SOUTH, EAST, NORTH, W, H)
MASTER_CRS = "EPSG:4326"
YEARS = np.arange(2001, 2026, dtype=np.int32)

BASE_17_V1 = [
    "month", "srad_wm2", "vpd_kpa", "co2_ppm", "esacci_lc",
    "snow_pct", "tsoil_k", "swvl1", "ndvi", "lst_day_k",
    "cti", "pct_nontree", "pct_nonveg", "pct_tree",
    "soil_ph_x10", "soc_t_ha", "uio_pex"
]

BASE_17_V2_HIRES = [
    "month", "srad_wm2", "vpd_kpa", "co2_ppm", "esacci_lc",
    "snow_hires", "tsoil_k", "swvl1", "ndvi_hires", "lst_day_hires",
    "cti", "pct_nontree_hires", "pct_nonveg_hires", "pct_tree_hires",
    "soil_ph_x10", "soc_t_ha", "uio_pex"
]

STAGE2_20_V1 = [
    "month", "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1",
    "snow_pct", "ndvi", "lst_day_k", "cti", "pct_nontree", "pct_nonveg",
    "soil_ph_x10", "soc_t_ha", "uio_pex",
    "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi", "rts_frac"
]

STAGE2_20_HIRES = [
    "month", "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1",
    "snow_hires", "ndvi_hires", "lst_day_hires", "cti", "pct_nontree_hires", "pct_nonveg_hires",
    "soil_ph_x10", "soc_t_ha", "uio_pex",
    "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi", "rts_frac"
]

STAGE2_28_V2 = STAGE2_20_HIRES + [
    "sos_doy", "eos_doy", "gsl_days",
    "deep_soc_ratio", "clay_0_30", "sand_0_30", "glo90_tri", "merit_log10_upa"
]

# Mapping from V2 Stage2 training column names to 0.05-deg upscaling grid column names
GRID_ALIAS_MAP = {
    "snow_hires": "snow_pct",
    "ndvi_hires": "ndvi",
    "lst_day_hires": "lst_day_k",
    "pct_nontree_hires": "pct_nontree",
    "pct_nonveg_hires": "pct_nonveg",
    "pct_tree_hires": "pct_tree",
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
    w = np.clip(w_raw, clip_min, clip_max)
    w = w / np.mean(w)
    return w, auc, ess


class HierarchicalResidualTransferV2:
    """Two-stage concept-shift residual learner parameterized by Stage-1 and Stage-2 feature lists."""
    def __init__(self, s1_feats, s2_feats, family="rf", target_boost=6.0, shrinkage=0.85, random_state=42, n_est=160):
        self.s1_feats = list(s1_feats)
        self.s2_feats = list(s2_feats)
        self.family = family
        self.target_boost = target_boost
        self.shrinkage = shrinkage
        self.random_state = random_state
        self.n_est = n_est
        self.base_model = None
        self.resid_model = None

    def _get_X(self, df, cols):
        arrs = []
        for c in cols:
            if c in df.columns:
                arrs.append(df[c].values)
            elif c in GRID_ALIAS_MAP and GRID_ALIAS_MAP[c] in df.columns:
                arrs.append(df[GRID_ALIAS_MAP[c]].values)
            else:
                raise KeyError(f"Missing column {c}")
        return np.nan_to_num(np.column_stack(arrs).astype(np.float32), nan=0.0)

    def fit(self, df_src, df_bridge, df_tgt, flux_col):
        sub_s = df_src.dropna(subset=[flux_col]).copy()
        sub_b = df_bridge.dropna(subset=[flux_col]).copy()
        sub_t = df_tgt.dropna(subset=[flux_col]).copy()

        X_s1 = self._get_X(sub_s, self.s1_feats)
        y_s1 = sub_s[flux_col].values.astype(np.float32)
        X_t_ref = self._get_X(sub_t if len(sub_t) >= 10 else sub_b, self.s1_feats)
        w_s1, _, _ = compute_density_ratio_weights(X_s1, X_t_ref, clip_min=0.05, clip_max=10.0)

        if self.family == "rf":
            self.base_model = RandomForestRegressor(
                n_estimators=self.n_est, max_depth=12, min_samples_leaf=6,
                max_features=0.5, n_jobs=28, random_state=self.random_state
            ).fit(X_s1, y_s1, sample_weight=w_s1)
        else:
            self.base_model = lgb.LGBMRegressor(
                n_estimators=self.n_est, learning_rate=0.04, num_leaves=24,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
                n_jobs=16, random_state=self.random_state, verbose=-1
            ).fit(X_s1, y_s1, sample_weight=w_s1)

        df_s2 = pd.concat([sub_b, sub_t], ignore_index=True)
        if len(df_s2) >= 15:
            X_s2_base = self._get_X(df_s2, self.s1_feats)
            if self.family == "rf":
                with joblib.parallel_backend("threading", n_jobs=28):
                    base_pred = self.base_model.predict(X_s2_base)
            else:
                base_pred = self.base_model.predict(X_s2_base)
            resid_y = df_s2[flux_col].values.astype(np.float32) - base_pred
            X_s2 = self._get_X(df_s2, self.s2_feats)
            w_s2 = np.where(df_s2["domain"] == "QTP_Permafrost_Target", self.target_boost, 1.0).astype(np.float32)
            if self.family == "rf":
                self.resid_model = RandomForestRegressor(
                    n_estimators=self.n_est, max_depth=9, min_samples_leaf=6,
                    max_features=0.5, n_jobs=28, random_state=self.random_state
                ).fit(X_s2, resid_y, sample_weight=w_s2)
            else:
                self.resid_model = lgb.LGBMRegressor(
                    n_estimators=130, learning_rate=0.03, num_leaves=15,
                    min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0,
                    subsample=0.8, colsample_bytree=0.7,
                    n_jobs=16, random_state=self.random_state, verbose=-1
                ).fit(X_s2, resid_y, sample_weight=w_s2)
        return self

    def predict(self, df_X):
        X1 = self._get_X(df_X, self.s1_feats)
        if self.family == "rf":
            with joblib.parallel_backend("threading", n_jobs=28):
                pb = self.base_model.predict(X1)
                if self.resid_model is not None:
                    pr = self.resid_model.predict(self._get_X(df_X, self.s2_feats))
                    return pb + self.shrinkage * pr
                return pb
        else:
            pb = self.base_model.predict(X1)
            if self.resid_model is not None:
                pr = self.resid_model.predict(self._get_X(df_X, self.s2_feats))
                return pb + self.shrinkage * pr
            return pb


def prewhitened_theilsen_mk(y_series):
    y = np.asarray(y_series, dtype=np.float64)
    n = len(y)
    t = np.arange(n, dtype=np.float64)
    res_ts = theilslopes(y, t, alpha=0.90)
    slope = float(res_ts.slope)
    ci_low, ci_high = float(res_ts.low_slope), float(res_ts.high_slope)
    detrended = y - slope * t
    r1 = float(np.clip(np.corrcoef(detrended[:-1], detrended[1:])[0, 1], -0.85, 0.85)) if np.std(detrended) > 1e-12 else 0.0
    pw_resid = detrended[1:] - r1 * detrended[:-1]
    blended = pw_resid + slope * t[1:]
    tau, p_val = kendalltau(t[1:], blended)
    return {
        "theil_sen_slope_per_yr": round(slope, 4),
        "slope_90ci": [round(ci_low, 4), round(ci_high, 4)],
        "mk_tau": round(float(tau), 4),
        "mk_pvalue_prewhitened": round(float(p_val), 4),
    }


def reconcile_flux_triad(nee_raw, gpp_raw, reco_raw, var_nee=196.0, var_gpp=275.0, var_reco=235.0):
    gpp0 = np.maximum(gpp_raw, 0.0)
    reco0 = np.maximum(reco_raw, 0.0)
    delta = (reco0 - gpp0) - nee_raw
    tot_v = var_nee + var_gpp + var_reco
    nee_r = nee_raw + (var_nee / tot_v) * delta
    reco_r = np.maximum(reco0 - (var_reco / tot_v) * delta, 0.0)
    gpp_r = reco_r - nee_r
    neg_gpp = gpp_r < 0.0
    if np.any(neg_gpp):
        gpp_r = np.where(neg_gpp, 0.0, gpp_r)
        reco_pos = np.maximum(0.5 * (nee_r + reco_r), 0.0)
        reco_r = np.where(neg_gpp, reco_pos, reco_r)
        nee_r = np.where(neg_gpp, reco_pos, nee_r)
    return nee_r.astype(np.float32), gpp_r.astype(np.float32), reco_r.astype(np.float32)


# =============================================================================
# PART A: WP2-V2 High-Res Footprint Benchmark & ABCFlux_v2 Sensitivity
# =============================================================================
def run_part_a_wp2_v2_and_abcflux_v2(df_v2):
    print("[Part A] Running WP2-V2 high-res (250m-1km) footprint & 28-feature transfer benchmark...")
    df_src = df_v2[(df_v2["domain"] == "PanArctic_Source") & df_v2["NEE_gC_m2"].notna()].copy()
    df_bridge = df_v2[(df_v2["domain"] == "QTP_SFG_Bridge") & df_v2["NEE_gC_m2"].notna()].copy()
    df_tgt_ext = df_v2[(df_v2["domain"] == "QTP_Permafrost_Target") & df_v2["NEE_gC_m2"].notna()].copy()
    df_tgt_str = df_tgt_ext[df_tgt_ext["subdomain"] == "Strict_28_38N_Permafrost"].copy()

    def eval_loso_suite(df_tgt, label):
        # M0 Source-only baselines (V1 5km vs V2 250m-1km tower footprint evaluation)
        m0 = RandomForestRegressor(n_estimators=220, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=28, random_state=42)
        m0.fit(df_src[BASE_17_V1].values.astype(np.float32), df_src["NEE_gC_m2"].values.astype(np.float32))
        sites = sorted(df_tgt["site_id"].unique())
        rows = []
        for s in sites:
            tr = df_tgt[df_tgt["site_id"] != s]
            te = df_tgt[df_tgt["site_id"] == s]
            if len(te) == 0:
                continue
            with joblib.parallel_backend("threading", n_jobs=28):
                p_m0_v1 = m0.predict(te[BASE_17_V1].values.astype(np.float32))
                p_m0_v2 = m0.predict(te[BASE_17_V2_HIRES].values.astype(np.float32))
            m_v1_rf = HierarchicalResidualTransferV2(BASE_17_V1, STAGE2_20_V1, family="rf", n_est=180).fit(df_src, df_bridge, tr, "NEE_gC_m2")
            m_v2_fp = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_20_HIRES, family="rf", n_est=180).fit(df_src, df_bridge, tr, "NEE_gC_m2")
            m_v2_rf = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="rf", n_est=180).fit(df_src, df_bridge, tr, "NEE_gC_m2")
            m_v2_gb = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="gbdt", n_est=180).fit(df_src, df_bridge, tr, "NEE_gC_m2")
            p_v1_rf = m_v1_rf.predict(te)
            p_v2_fp = m_v2_fp.predict(te)
            p_v2_rf = m_v2_rf.predict(te)
            p_v2_gb = m_v2_gb.predict(te)
            p_v2_ens = 0.5 * (p_v2_rf + p_v2_gb)
            for i in range(len(te)):
                rows.append({
                    "subset": label, "site_id": s, "obs": float(te["NEE_gC_m2"].iloc[i]),
                    "M0_V1_5km": float(p_m0_v1[i]), "M0_V2_HiRes": float(p_m0_v2[i]),
                    "V1_M4_5km_20var_RF": float(p_v1_rf[i]),
                    "V2_M4_HiRes_20var_RF": float(p_v2_fp[i]),
                    "V2_M4_Full_28var_RF": float(p_v2_rf[i]),
                    "V2_M5_Full_28var_GBDT": float(p_v2_gb[i]),
                    "V2_M4_M5_Ensemble": float(p_v2_ens[i]),
                })
        odf = pd.DataFrame(rows)
        y = odf["obs"].values
        r_m0 = float(root_mean_squared_error(y, odf["M0_V1_5km"].values))
        res = {}
        for c in ["M0_V1_5km", "M0_V2_HiRes", "V1_M4_5km_20var_RF", "V2_M4_HiRes_20var_RF",
                  "V2_M4_Full_28var_RF", "V2_M5_Full_28var_GBDT", "V2_M4_M5_Ensemble"]:
            yp = odf[c].values
            rm = float(root_mean_squared_error(y, yp))
            res[c] = {
                "RMSE": round(rm, 3),
                "MAE": round(float(mean_absolute_error(y, yp)), 3),
                "R2": round(float(r2_score(y, yp)), 4),
                "Bias": round(float(np.mean(yp - y)), 3),
                "Gain_vs_M0_V1_pct": round((r_m0 - rm) / r_m0 * 100.0, 2),
            }
        return odf, res

    oof_ext, met_ext = eval_loso_suite(df_tgt_ext, "extended")
    oof_str, met_str = eval_loso_suite(df_tgt_str, "strict")
    pd.concat([oof_ext, oof_str], ignore_index=True).to_csv(OUT_DIR / "v2_wp2_loso_predictions.csv", index=False)

    # Temporal-Block CV on V2 28-var model
    df_qtp = df_v2[df_v2["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"]) & df_v2["NEE_gC_m2"].notna()].copy()
    t_bins = [(2001, 2010), (2011, 2014), (2015, 2017), (2018, 2020), (2021, 2025)]
    tm_y, tm_v2_rf, tm_v2_gb = [], [], []
    for y0, y1 in t_bins:
        tr = df_qtp[~df_qtp["year"].between(y0, y1)]
        te = df_qtp[df_qtp["year"].between(y0, y1) & (df_qtp["domain"] == "QTP_Permafrost_Target")]
        if len(te) == 0:
            continue
        mrf = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="rf", n_est=160).fit(
            df_src, tr[tr["domain"] == "QTP_SFG_Bridge"], tr[tr["domain"] == "QTP_Permafrost_Target"], "NEE_gC_m2"
        )
        mgb = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="gbdt", n_est=160).fit(
            df_src, tr[tr["domain"] == "QTP_SFG_Bridge"], tr[tr["domain"] == "QTP_Permafrost_Target"], "NEE_gC_m2"
        )
        tm_y.extend(te["NEE_gC_m2"].values)
        tm_v2_rf.extend(mrf.predict(te))
        tm_v2_gb.extend(mgb.predict(te))
    tm_ens = 0.5 * (np.array(tm_v2_rf) + np.array(tm_v2_gb))
    temp_block_v2 = {
        "V2_RF_RMSE": round(float(root_mean_squared_error(tm_y, tm_v2_rf)), 3),
        "V2_RF_R2": round(float(r2_score(tm_y, tm_v2_rf)), 4),
        "V2_Ensemble_RMSE": round(float(root_mean_squared_error(tm_y, tm_ens)), 3),
        "V2_Ensemble_R2": round(float(r2_score(tm_y, tm_ens)), 4),
    }

    # ABCFlux_v2 Expanded Pan-Arctic Source Sensitivity (14,839 northern obs across 240 sites!)
    print("[Part A] Running ABCFlux_v2 expanded Pan-Arctic source sensitivity...")
    abc = pd.read_csv(VERIFIED / "04_北方源域/ABCFlux_v2_Terrestrial.csv", low_memory=False)
    for c in ["nee", "gpp", "reco", "tair", "precip", "tsoil_surface", "ndvi", "snow_depth", "alt", "latitude", "longitude"]:
        abc[c] = pd.to_numeric(abc[c], errors="coerce")
        abc.loc[abc[c].abs() >= 5000, c] = np.nan
    abc_n = abc[(abc["latitude"] >= 45.0) & abc["nee"].notna() & abc["month"].between(1, 12)].copy()
    # Harmonize shared physical axes available in BOTH ABCFlux v2 and QTP towers
    abc_n["tair_k"] = abc_n["tair"].fillna(abc_n["tair"].median()) + 273.15
    abc_n["tsoil_k"] = abc_n["tsoil_surface"].fillna(abc_n["tair"].fillna(0.0) + 1.5) + 273.15
    abc_n["ndvi_hires"] = abc_n["ndvi"].fillna(0.35)
    abc_n["snow_hires"] = np.clip(abc_n["snow_depth"].fillna(0.0) * 2.5, 0.0, 100.0)
    abc_n["uio_pex"] = abc_n["permafrost"].astype(str).str.lower().map(lambda s: 0.9 if "yes" in s or "cont" in s else (0.5 if "disc" in s else 0.15)).fillna(0.5)
    abc_n["NEE_gC_m2"] = abc_n["nee"]

    shared_abc_cols = ["month", "tair_k", "tsoil_k", "ndvi_hires", "snow_hires", "uio_pex"]
    # Compare Stage-1 trained on Virkkala v1 (4,765 rows) vs ABCFlux v2 (14,839 rows) on exact shared axes!
    sites_ext = sorted(df_tgt_ext["site_id"].unique())
    y_a, p_v1src, p_v2src, p_v2src_ec = [], [], [], []
    abc_n_ec = abc_n[abc_n["flux_method"] == "EC"].copy()
    for s in sites_ext:
        tr = df_tgt_ext[df_tgt_ext["site_id"] != s]
        te = df_tgt_ext[df_tgt_ext["site_id"] == s]
        m_a1 = HierarchicalResidualTransferV2(shared_abc_cols, STAGE2_28_V2, family="rf", n_est=140).fit(df_src, df_bridge, tr, "NEE_gC_m2")
        m_a2 = HierarchicalResidualTransferV2(shared_abc_cols, STAGE2_28_V2, family="rf", n_est=140).fit(abc_n, df_bridge, tr, "NEE_gC_m2")
        m_a2_ec = HierarchicalResidualTransferV2(shared_abc_cols, STAGE2_28_V2, family="rf", n_est=140).fit(abc_n_ec, df_bridge, tr, "NEE_gC_m2")
        y_a.extend(te["NEE_gC_m2"].values)
        p_v1src.extend(m_a1.predict(te))
        p_v2src.extend(m_a2.predict(te))
        p_v2src_ec.extend(m_a2_ec.predict(te))

    abc_v2_sens = {
        "virkkala_v1_n_obs": int(len(df_src)),
        "virkkala_v1_n_sites": int(df_src["site_id"].nunique()),
        "abcflux_v2_all_northern_n_obs": int(len(abc_n)),
        "abcflux_v2_all_northern_n_sites": int(abc_n["site_name"].nunique()),
        "abcflux_v2_ec_only_n_obs": int(len(abc_n_ec)),
        "abcflux_v2_ec_only_n_sites": int(abc_n_ec["site_name"].nunique()),
        "loso_RMSE_stage1_Virkkala_v1": round(float(root_mean_squared_error(y_a, p_v1src)), 3),
        "loso_RMSE_stage1_ABCFlux_v2_all": round(float(root_mean_squared_error(y_a, p_v2src)), 3),
        "loso_RMSE_stage1_ABCFlux_v2_EC": round(float(root_mean_squared_error(y_a, p_v2src_ec)), 3),
        "loso_R2_stage1_ABCFlux_v2_all": round(float(r2_score(y_a, p_v2src)), 4),
    }
    print("[Part A] Extended LOSO:", json.dumps(met_ext))
    print("[Part A] Strict LOSO:", json.dumps(met_str))
    print("[Part A] ABCFlux_v2 sensitivity:", json.dumps(abc_v2_sens))
    return {
        "loso_extended_11sites": met_ext,
        "loso_strict_8sites": met_str,
        "temporal_block_cv_v2": temp_block_v2,
        "abcflux_v2_expanded_source_sensitivity": abc_v2_sens,
    }


# =============================================================================
# PART C WORKER: Liu et al. (2025) v4 5-Algorithm Gridded QTP NEE (2002-2022)
# =============================================================================
def _process_liu_algorithm(args):
    alg, scenario, pf_vec_wt, pf_v1_wt = args
    zp = RAW / "Figshare_29036885_v4" / "gridded_prediction" / alg / f"{scenario}_{alg}_yearly.zip"
    if not zp.exists():
        return alg, scenario, {}, np.full((H, W), np.nan, dtype=np.float32)
    yr_vec, yr_v1 = {}, {}
    mean_acc = np.zeros((H, W), dtype=np.float64)
    cnt_acc = np.zeros((H, W), dtype=np.float64)
    with zipfile.ZipFile(zp) as zf:
        tifs = sorted([n for n in zf.namelist() if n.endswith(".tif")])
        for tn in tifs:
            m = re.search(r"(20\d{2})", Path(tn).name)
            if not m:
                continue
            yr = int(m.group(1))
            ndays = 366 if calendar.isleap(yr) else 365
            with rasterio.MemoryFile(zf.read(tn)) as mf:
                with mf.open() as src:
                    arr = src.read(1).astype(np.float32)
                    if src.nodata is not None:
                        arr[np.isclose(arr, src.nodata)] = np.nan
                    arr[np.abs(arr) > 500] = np.nan
                    # Units confirmed from README.txt: g C m^-2 day^-1 -> multiply by days in year!
                    arr_yr = arr * float(ndays)
                    dst = np.full((H, W), np.nan, dtype=np.float32)
                    reproject(
                        source=arr_yr, destination=dst,
                        src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                        dst_transform=MASTER_TRANSFORM, dst_crs=MASTER_CRS, dst_nodata=np.nan,
                        resampling=Resampling.average
                    )
                    valid = np.isfinite(dst)
                    mean_acc[valid] += dst[valid]
                    cnt_acc[valid] += 1.0
                    dst_z = np.where(valid, dst, 0.0)
                    yr_vec[yr] = float(np.sum(dst_z * pf_vec_wt) * 1e-12)
                    yr_v1[yr] = float(np.sum(dst_z * pf_v1_wt) * 1e-12)
    mean_map = np.where(cnt_acc > 0, mean_acc / np.maximum(cnt_acc, 1.0), np.nan).astype(np.float32)
    return alg, scenario, {"vec": yr_vec, "v1": yr_v1}, mean_map


def run_part_c_liu5_validation(pf_vec_wt, pf_v1_wt, our_v2_ann_tg):
    print("[Part C] Extracting Validation Stream #7: Liu et al. (2025) v4 5-algorithm gridded QTP NEE (2002-2022)...")
    jobs = [(alg, "RS+ERA5", pf_vec_wt, pf_v1_wt) for alg in ["RF", "XGB", "GB", "ET", "MLP"]]
    jobs.append(("RF", "RS", pf_vec_wt, pf_v1_wt))  # RS-only sensitivity check
    results = {}
    maps = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for alg, scen, d_yr, mmap in ex.map(_process_liu_algorithm, jobs):
            key = f"{scen}_{alg}"
            results[key] = d_yr
            maps[key] = mmap
            vals = list(d_yr["vec"].values())
            if vals:
                print(f"   Liu v4 {key}: mean={np.mean(vals):.2f} ± {np.std(vals):.2f} Tg C yr^-1 ({len(vals)} yrs)")

    yrs_21 = list(range(2002, 2023))
    df_liu = pd.DataFrame({"year": yrs_21})
    algs_5 = ["RS+ERA5_RF", "RS+ERA5_XGB", "RS+ERA5_GB", "RS+ERA5_ET", "RS+ERA5_MLP"]
    for k in algs_5 + ["RS_RF"]:
        df_liu[k + "_TgC"] = [round(results[k]["vec"].get(y, np.nan), 3) for y in yrs_21]
    ens_mat = df_liu[[k + "_TgC" for k in algs_5]].values
    df_liu["Ensemble5_Mean_TgC"] = np.round(np.nanmean(ens_mat, axis=1), 3)
    df_liu["Ensemble5_SD_TgC"] = np.round(np.nanstd(ens_mat, axis=1, ddof=1), 3)
    df_liu.to_csv(OUT_DIR / "v2_liu5_ensemble_annual_2002_2022.csv", index=False)

    alg_means = {k: round(float(df_liu[k + "_TgC"].mean()), 2) for k in algs_5 + ["RS_RF"]}
    alg_sds = {k: round(float(df_liu[k + "_TgC"].std(ddof=1)), 2) for k in algs_5 + ["RS_RF"]}
    ens_series = df_liu["Ensemble5_Mean_TgC"].values
    our_02_22 = our_v2_ann_tg[1:22]  # years 2002..2022
    iav_r = float(pearsonr(ens_series, our_02_22).statistic)
    summary = {
        "years": "2002-2022",
        "per_algorithm_mean_TgC_yr_vector_mask": alg_means,
        "per_algorithm_IAV_sd_TgC_yr": alg_sds,
        "five_algorithm_ensemble_mean_TgC_yr": round(float(np.mean(ens_series)), 2),
        "five_algorithm_structural_sd_TgC_yr": round(float(np.std([alg_means[k] for k in algs_5], ddof=1)), 2),
        "five_algorithm_range_TgC_yr": [round(min(alg_means[k] for k in algs_5), 2), round(max(alg_means[k] for k in algs_5), 2)],
        "five_algorithm_v1_mask_mean_TgC_yr": round(float(np.mean([np.mean(list(results[k]["v1"].values())) for k in algs_5])), 2),
        "ensemble_trend_2002_2022": prewhitened_theilsen_mk(ens_series),
        "iav_corr_with_our_V2_budget": round(iav_r, 3),
    }
    ens_map = np.nanmean(np.stack([maps[k] for k in algs_5], axis=0), axis=0).astype(np.float32)
    return summary, ens_map


# =============================================================================
# PART B: V2 Regional Upscaling, Vector Mask, Expanded sigma_pred, Process Audits, WP5-V2
# =============================================================================
def build_v2_pixel_year_df(cube, extra, y_idx, r_idx, c_idx, mode="primary", gdgi_scale=1.0):
    n_pix = len(r_idx)
    t0 = y_idx * 12
    dfs = []
    for m_i in range(12):
        t = t0 + m_i
        tair = cube["tair_k"][t, r_idx, c_idx]
        tsoil = cube["tsoil_k"][t, r_idx, c_idx]
        snow = cube["snow_modis_pct"][t, r_idx, c_idx]
        graz = cube["grazing_v3_yr"][y_idx, r_idx, c_idx]
        ft_thaw = cube["ft_thaw_frac"][t, r_idx, c_idx]

        if mode == "alt_cru_lhgi1":
            tair = cube["tair_cru_k"][t, r_idx, c_idx]
            tsoil = cube["tsoil_k"][t, r_idx, c_idx] + 0.7 * np.nan_to_num(tair - cube["tair_k"][t, r_idx, c_idx], nan=0.0)
            snow = cube["snow_era5_pct"][t, r_idx, c_idx]
            graz = cube["grazing_v1_yr"][y_idx, r_idx, c_idx]
        elif mode == "alt_gdgi":
            graz = extra["gdgi_yr"][y_idx, r_idx, c_idx] * gdgi_scale
        elif mode == "alt_c3s_ft":
            c3 = extra["c3s_thaw"][t, r_idx, c_idx]
            ft_thaw = np.where(np.isfinite(c3), c3, ft_thaw)
        elif mode == "zero_grazing":
            graz = np.zeros(n_pix, dtype=np.float32)

        dfs.append(pd.DataFrame({
            "month": np.full(n_pix, m_i + 1, dtype=np.float32),
            "srad_wm2": cube["srad_wm2"][t, r_idx, c_idx],
            "vpd_kpa": cube["vpd_kpa"][t, r_idx, c_idx],
            "co2_ppm": np.full(n_pix, cube["co2_ppm"][t], dtype=np.float32),
            "esacci_lc": cube["esacci_yr"][y_idx, r_idx, c_idx],
            "snow_pct": snow,
            "tsoil_k": tsoil,
            "tair_k": tair,
            "swvl1": cube["swvl1"][t, r_idx, c_idx],
            "ndvi": cube["ndvi"][t, r_idx, c_idx],
            "lst_day_k": cube["lst_day_k"][t, r_idx, c_idx],
            "cti": cube["cti"][r_idx, c_idx],
            "pct_nontree": cube["pct_nontree_yr"][y_idx, r_idx, c_idx],
            "pct_nonveg": cube["pct_nonveg_yr"][y_idx, r_idx, c_idx],
            "pct_tree": cube["pct_tree_yr"][y_idx, r_idx, c_idx],
            "soil_ph_x10": cube["soil_ph_x10"][r_idx, c_idx],
            "soc_t_ha": cube["soc_t_ha"][r_idx, c_idx],
            "uio_pex": cube["uio_pex_prob"][r_idx, c_idx],
            "alt_m": cube["alt_yr"][y_idx, r_idx, c_idx],
            "ft_thaw_frac": ft_thaw,
            "ft_diurnal_frac": cube["ft_diurnal_frac"][t, r_idx, c_idx],
            "grazing_lhgi": graz,
            "rts_frac": cube["rts_frac"][r_idx, c_idx],
            "sos_doy": extra["sos_yr"][y_idx, r_idx, c_idx],
            "eos_doy": extra["eos_yr"][y_idx, r_idx, c_idx],
            "gsl_days": extra["gsl_yr"][y_idx, r_idx, c_idx],
            "deep_soc_ratio": extra["deep_soc_ratio"][r_idx, c_idx],
            "clay_0_30": extra["clay_0_30"][r_idx, c_idx],
            "sand_0_30": extra["sand_0_30"][r_idx, c_idx],
            "glo90_tri": extra["glo_tri"][r_idx, c_idx],
            "merit_log10_upa": extra["merit_log10_upa"][r_idx, c_idx],
        }))
    return pd.concat(dfs, ignore_index=True)


def run_part_b_v2_budgets_processes_and_wp5(df_v2, cube, extra, wp2_v2_metrics):
    print("[Part B] Running V2 reconciled 2001-2025 budgets, exact vector masks, process audits, & WP5-V2...")
    # 1. Exact vector mask vs V1 MCD12Q1 mask comparison
    area_m2 = cube["pixel_area_m2"]
    ice_free_v1 = 1.0 - cube["water_ice_frac"]
    ice_free_vec = 1.0 - extra["water_ice_vec_frac"]
    pf2010_v1_wt = area_m2 * cube["pf2010_frac"] * ice_free_v1
    pf2010_vec_wt = area_m2 * cube["pf2010_frac"] * ice_free_vec
    pf2020_vec_wt = area_m2 * cube["pf2020_frac"] * ice_free_vec
    sfg2010_vec_wt = area_m2 * cube["sfg2010_frac"] * ice_free_vec

    mask_audit = {
        "pf2010_v1_mcd12q1_km2": round(float(pf2010_v1_wt.sum() / 1e6), 1),
        "pf2010_v2_vector_RGI7_HydroLAKES_km2": round(float(pf2010_vec_wt.sum() / 1e6), 1),
        "pf2010_area_diff_pct": round(float((pf2010_vec_wt.sum() - pf2010_v1_wt.sum()) / pf2010_v1_wt.sum() * 100.0), 2),
        "pf2020_v2_vector_km2": round(float(pf2020_vec_wt.sum() / 1e6), 1),
        "pf_2010_to_2020_loss_pct": round(float((pf2020_vec_wt.sum() - pf2010_vec_wt.sum()) / pf2010_vec_wt.sum() * 100.0), 2),
        "sfg2010_v2_vector_km2": round(float(sfg2010_vec_wt.sum() / 1e6), 1),
        "excluded_lakes_in_pf2010_km2": round(float((area_m2 * cube["pf2010_frac"] * extra["lake_frac"]).sum() / 1e6), 1),
        "excluded_glaciers_in_pf2010_km2": round(float((area_m2 * cube["pf2010_frac"] * extra["glacier_frac"]).sum() / 1e6), 1),
    }
    print("[Part B] Vector mask audit:", json.dumps(mask_audit))

    # Calibrate GDGI scale to LHGI_v3 stocking scale on permafrost for clean predictor swap
    pf_core = cube["pf2010_frac"] >= 0.5
    m_lhgi = cube["grazing_v3_yr"][:20, pf_core].mean()
    m_gdgi = extra["gdgi_yr"][:20, pf_core].mean()
    gdgi_scale = float(m_lhgi / max(m_gdgi, 1e-6))

    # 2. Fit full V2 RF + GBDT models on NEE, GPP, Reco
    df_src = df_v2[df_v2["domain"] == "PanArctic_Source"].copy()
    df_bridge = df_v2[df_v2["domain"] == "QTP_SFG_Bridge"].copy()
    df_tgt = df_v2[df_v2["domain"] == "QTP_Permafrost_Target"].copy()

    m_nee_rf = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="rf", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")
    m_nee_gb = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="gbdt", n_est=200).fit(df_src, df_bridge, df_tgt, "NEE_gC_m2")
    m_gpp_rf = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_bridge, df_tgt, "GPP_gC_m2")
    m_gpp_gb = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_bridge, df_tgt, "GPP_gC_m2")
    m_rec_rf = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="rf", n_est=160).fit(df_src, df_bridge, df_tgt, "Reco_gC_m2")
    m_rec_gb = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="gbdt", n_est=160).fit(df_src, df_bridge, df_tgt, "Reco_gC_m2")

    # Land mask across QTP (pf + sfg)
    land_mask = ((cube["pf2010_frac"] > 0.01) | (cube["sfg2010_frac"] > 0.01)) & (ice_free_vec > 0.01)
    r_land, c_land = np.where(land_mask)
    n_land = len(r_land)
    w_pf_land = pf2010_vec_wt[r_land, c_land]
    w_pf_v1_land = pf2010_v1_wt[r_land, c_land]
    w_pf20_land = pf2020_vec_wt[r_land, c_land]
    w_sfg_land = sfg2010_vec_wt[r_land, c_land]

    var_nee_loso = float(wp2_v2_metrics["loso_extended_11sites"]["V2_M4_M5_Ensemble"]["RMSE"] ** 2)

    # Read exact Jiang 2024 RTS perturbation (Exposed 70% + Disturbed 30% minus Control)
    jf = pd.read_excel(VERIFIED / "02_冻土与热融/Jiang_滑塌与对照样地通量_2024-2025.xlsx", sheet_name="Flux 2024")
    # mg CO2 m^-2 h^-1 -> * 24 / 1000 * (12/44) = * 0.00654545 g C m^-2 d^-1
    conv_mg_h = 24.0 / 1000.0 * (12.011 / 44.01)
    j_means = jf.groupby("Patch type")["NEE\n(mg m-2 h-1)"].mean() * conv_mg_h
    delta_rts_gC_m2_d = float((0.70 * j_means["Exposed"] + 0.30 * j_means["Disturbed ground"]) - j_means["Control"])

    ann_nee_v2 = np.zeros((25, H, W), dtype=np.float32)
    ann_gpp_v2 = np.zeros((25, H, W), dtype=np.float32)
    ann_rec_v2 = np.zeros((25, H, W), dtype=np.float32)
    mon_pf_nee = np.zeros((25, 12), dtype=np.float64)
    mon_pf_gpp = np.zeros((25, 12), dtype=np.float64)
    mon_pf_rec = np.zeros((25, 12), dtype=np.float64)
    yr_fire_gfed = np.zeros(25, dtype=np.float64)
    yr_fire_gfas = np.zeros(25, dtype=np.float64)
    yr_rts = np.zeros(25, dtype=np.float64)

    yr_rf, yr_gb = np.zeros(25), np.zeros(25)
    yr_alt_cru, yr_alt_gdgi, yr_alt_c3s, yr_nograz = np.zeros(25), np.zeros(25), np.zeros(25), np.zeros(25)
    yr_v1mask, yr_pf20, yr_sfg = np.zeros(25), np.zeros(25), np.zeros(25)

    for y_idx in range(25):
        yr = 2001 + y_idx
        df_p = build_v2_pixel_year_df(cube, extra, y_idx, r_land, c_land, mode="primary")
        df_cru = build_v2_pixel_year_df(cube, extra, y_idx, r_land, c_land, mode="alt_cru_lhgi1")
        df_gd = build_v2_pixel_year_df(cube, extra, y_idx, r_land, c_land, mode="alt_gdgi", gdgi_scale=gdgi_scale)
        df_c3 = build_v2_pixel_year_df(cube, extra, y_idx, r_land, c_land, mode="alt_c3s_ft")
        df_ng = build_v2_pixel_year_df(cube, extra, y_idx, r_land, c_land, mode="zero_grazing")

        prf = m_nee_rf.predict(df_p).reshape(12, n_land)
        pgb = m_nee_gb.predict(df_p).reshape(12, n_land)
        pgpp = 0.5 * (m_gpp_rf.predict(df_p) + m_gpp_gb.predict(df_p)).reshape(12, n_land)
        prec = 0.5 * (m_rec_rf.predict(df_p) + m_rec_gb.predict(df_p)).reshape(12, n_land)
        praw = 0.5 * (prf + pgb)

        nee_r, gpp_r, rec_r = reconcile_flux_triad(praw, pgpp, prec, var_nee=var_nee_loso, var_gpp=var_nee_loso * 1.4, var_reco=var_nee_loso * 1.2)
        shift = nee_r - praw

        p_cru = 0.5 * (m_nee_rf.predict(df_cru) + m_nee_gb.predict(df_cru)).reshape(12, n_land) + shift
        p_gd = 0.5 * (m_nee_rf.predict(df_gd) + m_nee_gb.predict(df_gd)).reshape(12, n_land) + shift
        p_c3 = 0.5 * (m_nee_rf.predict(df_c3) + m_nee_gb.predict(df_c3)).reshape(12, n_land) + shift
        p_ng = 0.5 * (m_nee_rf.predict(df_ng) + m_nee_gb.predict(df_ng)).reshape(12, n_land) + shift

        ann_nee_v2[y_idx, r_land, c_land] = nee_r.sum(axis=0)
        ann_gpp_v2[y_idx, r_land, c_land] = gpp_r.sum(axis=0)
        ann_rec_v2[y_idx, r_land, c_land] = rec_r.sum(axis=0)

        yr_rf[y_idx] = float(np.sum((prf + shift).sum(axis=0) * w_pf_land) * 1e-12)
        yr_gb[y_idx] = float(np.sum((pgb + shift).sum(axis=0) * w_pf_land) * 1e-12)
        yr_alt_cru[y_idx] = float(np.sum(p_cru.sum(axis=0) * w_pf_land) * 1e-12)
        yr_alt_gdgi[y_idx] = float(np.sum(p_gd.sum(axis=0) * w_pf_land) * 1e-12)
        yr_alt_c3s[y_idx] = float(np.sum(p_c3.sum(axis=0) * w_pf_land) * 1e-12)
        yr_nograz[y_idx] = float(np.sum(p_ng.sum(axis=0) * w_pf_land) * 1e-12)
        yr_v1mask[y_idx] = float(np.sum(nee_r.sum(axis=0) * w_pf_v1_land) * 1e-12)
        yr_pf20[y_idx] = float(np.sum(nee_r.sum(axis=0) * w_pf20_land) * 1e-12)
        yr_sfg[y_idx] = float(np.sum(nee_r.sum(axis=0) * w_sfg_land) * 1e-12)

        for m_i in range(12):
            t_idx = y_idx * 12 + m_i
            ndays = calendar.monthrange(yr, m_i + 1)[1]
            mon_pf_nee[y_idx, m_i] = float(np.sum(nee_r[m_i] * w_pf_land) * 1e-12)
            mon_pf_gpp[y_idx, m_i] = float(np.sum(gpp_r[m_i] * w_pf_land) * 1e-12)
            mon_pf_rec[y_idx, m_i] = float(np.sum(rec_r[m_i] * w_pf_land) * 1e-12)
            yr_fire_gfed[y_idx] += float(np.sum(cube["fire_gfed_gC_m2"][t_idx] * pf2010_vec_wt) * 1e-12)
            yr_fire_gfas[y_idx] += float(np.sum(cube["fire_gfas_gC_m2"][t_idx] * pf2010_vec_wt) * 1e-12)
            if (m_i + 1) in (5, 6, 7, 8, 9, 10):
                yr_rts[y_idx] += float(np.sum(cube["rts_frac"] * delta_rts_gC_m2_d * ndays * pf2010_vec_wt) * 1e-12)

    # 3. B = 30 Site-Cluster Bootstrap on V2 models across 5 pentad years!
    print("[Part B] Running B = 30 Site-Cluster Bootstrap on V2 models...")
    pf_pix_mask = (cube["pf2010_frac"] > 0.01) & (ice_free_vec > 0.01)
    r_pf, c_pf = np.where(pf_pix_mask)
    n_pf_pix = len(r_pf)
    w_pf_vec = pf2010_vec_wt[r_pf, c_pf]
    strat_y = [1, 6, 12, 17, 22]
    pf_strat_dfs = [build_v2_pixel_year_df(cube, extra, yi, r_pf, c_pf, mode="primary") for yi in strat_y]

    B_BOOT = 30
    rng = np.random.default_rng(2027)
    s_by = {s: g for s, g in df_src.dropna(subset=["NEE_gC_m2"]).groupby("site_id")}
    b_by = {s: g for s, g in df_bridge.dropna(subset=["NEE_gC_m2"]).groupby("site_id")}
    t_by = {s: g for s, g in df_tgt.dropna(subset=["NEE_gC_m2"]).groupby("site_id")}
    s_keys, b_keys, t_keys = list(s_by.keys()), list(b_by.keys()), list(t_by.keys())

    boot_series = np.zeros((B_BOOT, len(strat_y)), dtype=np.float64)
    boot_pix_rf = np.zeros((B_BOOT, n_pf_pix), dtype=np.float32)
    boot_pix_gb = np.zeros((B_BOOT, n_pf_pix), dtype=np.float32)

    for b in range(B_BOOT):
        df_sb = pd.concat([s_by[s] for s in rng.choice(s_keys, len(s_keys), replace=True)], ignore_index=True)
        df_bb = pd.concat([b_by[s] for s in rng.choice(b_keys, len(b_keys), replace=True)], ignore_index=True)
        df_tb = pd.concat([t_by[s] for s in rng.choice(t_keys, len(t_keys), replace=True)], ignore_index=True)
        mb_rf = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="rf", random_state=300 + b, n_est=140).fit(df_sb, df_bb, df_tb, "NEE_gC_m2")
        mb_gb = HierarchicalResidualTransferV2(BASE_17_V2_HIRES, STAGE2_28_V2, family="gbdt", random_state=400 + b, n_est=140).fit(df_sb, df_bb, df_tb, "NEE_gC_m2")
        prf_m = np.zeros(n_pf_pix, dtype=np.float32)
        pgb_m = np.zeros(n_pf_pix, dtype=np.float32)
        for k_y, df_sy in enumerate(pf_strat_dfs):
            pr = mb_rf.predict(df_sy).reshape(12, n_pf_pix).sum(axis=0)
            pg = mb_gb.predict(df_sy).reshape(12, n_pf_pix).sum(axis=0)
            boot_series[b, k_y] = float(np.sum(0.5 * (pr + pg) * w_pf_vec) * 1e-12)
            prf_m += pr / len(strat_y)
            pgb_m += pg / len(strat_y)
        boot_pix_rf[b] = prf_m
        boot_pix_gb[b] = pgb_m

    sigma_boot_rf_v2 = np.zeros((H, W), dtype=np.float32)
    sigma_boot_gb_v2 = np.zeros((H, W), dtype=np.float32)
    sigma_boot_rf_v2[r_pf, c_pf] = boot_pix_rf.std(axis=0, ddof=1)
    sigma_boot_gb_v2[r_pf, c_pf] = boot_pix_gb.std(axis=0, ddof=1)

    yr_nee = mon_pf_nee.sum(axis=1)
    yr_gpp = mon_pf_gpp.sum(axis=1)
    yr_rec = mon_pf_rec.sum(axis=1)
    yr_tot = yr_nee + yr_fire_gfed + yr_rts

    # Eq. (7) V2 Variance Propagation (expanded sigma_pred: CRU+LHGIv1, GDGI, C3S_FT!)
    var_boot = float(np.var(boot_series.mean(axis=1), ddof=1))
    pf_area_tg = float(pf2010_vec_wt.sum() * 1e-12)
    sd_conf = (math.sqrt(var_nee_loso * 12.0) * pf_area_tg) / math.sqrt(18.0)
    var_boot_cal = max(var_boot, sd_conf ** 2 * 0.5)
    var_struct = float(0.5 * ((yr_rf.mean() - yr_gb.mean()) ** 2))
    # Expanded predictor-forcing variance across 4 forcing combinations (Primary, CRU+LHGIv1, GDGI, C3S_FT)
    pred_ensemble_means = [yr_nee.mean(), yr_alt_cru.mean(), yr_alt_gdgi.mean(), yr_alt_c3s.mean()]
    var_pred_cru = float((yr_nee.mean() - yr_alt_cru.mean()) ** 2)
    var_pred_gdgi = float((yr_nee.mean() - yr_alt_gdgi.mean()) ** 2)
    var_pred_c3s = float((yr_nee.mean() - yr_alt_c3s.mean()) ** 2)
    var_pred_expanded = var_pred_cru + var_pred_gdgi + var_pred_c3s
    # Load V1 transfer learner spread to combine cleanly with V2 RF/GBDT
    v1_wp3 = json.loads((OUT_DIR / "wp3_wp4_budget_and_attribution_summary.json").read_text(encoding="utf-8"))
    v1_m1 = v1_wp3["model_and_domain_contrasts_TgC_yr"]["M1_Original_RP_CovariateIW_RF"]
    v1_m3 = v1_wp3["model_and_domain_contrasts_TgC_yr"]["M3_Pooled_QTP_RF"]
    var_transfer = float(np.var([v1_m1, v1_m3, yr_rf.mean(), yr_gb.mean()], ddof=1))
    var_fire = float(((yr_fire_gfed.mean() - yr_fire_gfas.mean()) ** 2) + ((2.0 * yr_rts.mean()) ** 2))

    var_tot = var_boot_cal + var_struct + var_pred_expanded + var_transfer + var_fire
    sd_tot = math.sqrt(var_tot)
    mean_tot = float(yr_tot.mean())
    ci90 = [round(mean_tot - 1.64485 * sd_tot, 2), round(mean_tot + 1.64485 * sd_tot, 2)]
    p_src = float(0.5 * (1.0 + math.erf(mean_tot / (sd_tot * math.sqrt(2.0)))) * 100.0)

    # Seasonal IAV decomposition
    s_ngs = mon_pf_nee[:, [0, 1, 2, 3, 9, 10, 11]].sum(axis=1)
    s_shd = mon_pf_nee[:, [4, 8]].sum(axis=1)
    s_sum = mon_pf_nee[:, [5, 6, 7]].sum(axis=1)
    v_ann = float(np.var(yr_nee, ddof=1))

    # 4. V2 Process Audits: MCD12Q2 Phenology, MCD64A1 Burned Area, GDGI vs LHGI & Species, Dual-FT!
    # 4a. MCD12Q2 Phenology (2001-2025)
    pf_w_norm = pf2010_vec_wt / max(float(pf2010_vec_wt.sum()), 1.0)
    sos_ts = np.array([float(np.sum(extra["sos_yr"][y] * pf_w_norm)) for y in range(25)])
    eos_ts = np.array([float(np.sum(extra["eos_yr"][y] * pf_w_norm)) for y in range(25)])
    gsl_ts = np.array([float(np.sum(extra["gsl_yr"][y] * pf_w_norm)) for y in range(25)])
    may_nee_ts = mon_pf_nee[:, 4]
    sep_nee_ts = mon_pf_nee[:, 8]
    pheno_audit = {
        "pf_mean_SOS_doy": round(float(sos_ts.mean()), 1),
        "pf_mean_EOS_doy": round(float(eos_ts.mean()), 1),
        "pf_mean_GSL_days": round(float(gsl_ts.mean()), 1),
        "SOS_trend_days_per_decade": round(prewhitened_theilsen_mk(sos_ts)["theil_sen_slope_per_yr"] * 10.0, 2),
        "SOS_trend_p": prewhitened_theilsen_mk(sos_ts)["mk_pvalue_prewhitened"],
        "EOS_trend_days_per_decade": round(prewhitened_theilsen_mk(eos_ts)["theil_sen_slope_per_yr"] * 10.0, 2),
        "EOS_trend_p": prewhitened_theilsen_mk(eos_ts)["mk_pvalue_prewhitened"],
        "GSL_trend_days_per_decade": round(prewhitened_theilsen_mk(gsl_ts)["theil_sen_slope_per_yr"] * 10.0, 2),
        "GSL_trend_p": prewhitened_theilsen_mk(gsl_ts)["mk_pvalue_prewhitened"],
        "corr_SOS_vs_May_NEE": round(float(pearsonr(sos_ts, may_nee_ts).statistic), 3),
        "corr_EOS_vs_Sep_NEE": round(float(pearsonr(eos_ts, sep_nee_ts).statistic), 3),
        "corr_GSL_vs_Annual_NEE": round(float(pearsonr(gsl_ts, yr_nee).statistic), 3),
    }

    # 4b. MCD64A1 500m Burned Area (2001-2025)
    burn_pf_km2 = np.array([float(np.sum(extra["burn_yr"][y] * pf2010_vec_wt) / 1e6) for y in range(25)])
    burn_sfg_km2 = np.array([float(np.sum(extra["burn_yr"][y] * sfg2010_vec_wt) / 1e6) for y in range(25)])
    burn_audit = {
        "pf_mean_burned_area_km2_yr": round(float(burn_pf_km2.mean()), 2),
        "pf_max_burned_area_km2_yr": round(float(burn_pf_km2.max()), 2),
        "pf_burned_fraction_pct_yr": round(float(burn_pf_km2.mean() / (pf2010_vec_wt.sum() / 1e6) * 100.0), 4),
        "sfg_mean_burned_area_km2_yr": round(float(burn_sfg_km2.mean()), 2),
        "sfg_burned_fraction_pct_yr": round(float(burn_sfg_km2.mean() / (sfg2010_vec_wt.sum() / 1e6) * 100.0), 4),
    }

    # 4c. GDGI vs LHGI_v3 & Livestock Species Breakdown (Yak/Cattle vs Sheep/Goat)
    lhgi_m = cube["grazing_v3_yr"][:20].mean(axis=0)
    gdgi_m = extra["gdgi_yr"][:20].mean(axis=0)
    yak_share_m = extra["yak_cattle_share_yr"].mean(axis=0)
    cat_m = extra["cattle_yr"].mean(axis=0)
    shg_m = extra["sheep_goat_yr"].mean(axis=0)
    mean_nee_v2 = ann_nee_v2.mean(axis=0)
    graz_pf_mask = pf_core & ((lhgi_m > 0.01) | (gdgi_m > 0.01))
    graz_species_audit = {
        "spatial_spearman_GDGI_vs_LHGIv3_in_pf": round(float(spearmanr(gdgi_m[pf_core], lhgi_m[pf_core]).statistic), 3),
        "spatial_pearson_GDGI_vs_LHGIv3_in_pf": round(float(pearsonr(gdgi_m[pf_core], lhgi_m[pf_core]).statistic), 3),
        "pf_mean_cattle_yak_density": round(float(cat_m[pf_core].mean()), 3),
        "pf_mean_sheep_goat_density": round(float(shg_m[pf_core].mean()), 3),
        "pf_mean_yak_cattle_share_pct": round(float(yak_share_m[graz_pf_mask].mean() * 100.0), 1),
        "nee_yak_dominated_pf_gCm2yr": round(float(mean_nee_v2[graz_pf_mask & (yak_share_m >= 0.5)].mean()), 2),
        "nee_sheep_goat_dominated_pf_gCm2yr": round(float(mean_nee_v2[graz_pf_mask & (yak_share_m < 0.5)].mean()), 2),
        "budget_LHGIv3_TgC_yr": round(float(yr_nee.mean()), 2),
        "budget_GDGI_calibrated_TgC_yr": round(float(yr_alt_gdgi.mean()), 2),
        "budget_zero_grazing_TgC_yr": round(float(yr_nograz.mean()), 2),
    }

    # 4d. Dual Freeze-Thaw Cross-Check (FT_HiDFA vs Copernicus C3S_FT, 2001-2025)
    hi_ts = np.array([float(np.sum(cube["ft_thaw_frac"][t] * pf_w_norm)) for t in range(300)])
    c3_arr = extra["c3s_thaw"]
    c3_ts = np.array([float(np.nansum(c3_arr[t] * pf_w_norm) / max(float(np.sum(pf_w_norm[np.isfinite(c3_arr[t])])), 1e-6)) for t in range(300)])
    hi_ann = hi_ts.reshape(25, 12).mean(axis=1) * 365.0
    c3_ann = c3_ts.reshape(25, 12).mean(axis=1) * 365.0
    dual_ft_audit = {
        "monthly_corr_HiDFA_vs_C3S_2001_2025": round(float(pearsonr(hi_ts, c3_ts).statistic), 4),
        "annual_thaw_days_HiDFA_mean": round(float(hi_ann.mean()), 1),
        "annual_thaw_days_C3S_mean": round(float(c3_ann.mean()), 1),
        "annual_thaw_days_corr_HiDFA_vs_C3S": round(float(pearsonr(hi_ann, c3_ann).statistic), 3),
        "HiDFA_thaw_days_trend_per_decade": round(prewhitened_theilsen_mk(hi_ann)["theil_sen_slope_per_yr"] * 10.0, 2),
        "C3S_thaw_days_trend_per_decade": round(prewhitened_theilsen_mk(c3_ann)["theil_sen_slope_per_yr"] * 10.0, 2),
        "budget_HiDFA_TgC_yr": round(float(yr_nee.mean()), 2),
        "budget_C3S_FT_TgC_yr": round(float(yr_alt_c3s.mean()), 2),
        "budget_diff_C3S_minus_HiDFA_TgC_yr": round(float(yr_alt_c3s.mean() - yr_nee.mean()), 2),
    }

    # 5. WP5-V2 Observation-Priority Re-Validation on Vector Mask + V2 Epistemic SD + V2 Enriched Covariates!
    print("[Part B] Running WP5-V2 Bayesian Observation-Priority Stability Verification...")
    FAC = 5
    Hc, Wc = H // FAC, W // FAC
    def bmean(a, wt=None):
        ar = a.reshape(Hc, FAC, Wc, FAC)
        if wt is None:
            return np.nanmean(ar, axis=(1, 3))
        wr = wt.reshape(Hc, FAC, Wc, FAC)
        ws = np.sum(wr, axis=(1, 3))
        return np.where(ws > 0, np.sum(ar * wr, axis=(1, 3)) / np.maximum(ws, 1e-12), 0.0)

    aoa = dict(np.load(DATA_DIR / "wp2_extrapolation_and_aoa.npz"))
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
    site_df = df_qtp_s.groupby(["site_id", "domain", "lat", "lon"])[v2_cov_cols].mean().reset_index()
    X_obs = np.nan_to_num(site_df[v2_cov_cols].values, nan=0.0)
    coords_obs = site_df[["lat", "lon"]].values
    sc = StandardScaler().fit(np.vstack([X_cand, X_obs]))
    Z_cand, Z_obs = sc.transform(X_cand), sc.transform(X_obs)

    di_c = bmean(aoa["di_bridged"])[rc_idx, cc_idx]
    soc_c = np.clip(bmean(cube["soc_t_ha"])[rc_idx, cc_idx], 10.0, 400.0)
    extrap_mult = (1.0 + 0.85 * np.maximum(di_c - 0.5, 0.0)) * np.sqrt(soc_c / float(np.median(soc_c)))
    sig_rf = np.maximum(bmean(sigma_boot_rf_v2, pf2010_vec_wt)[rc_idx, cc_idx], 8.0) * extrap_mult
    sig_gb = np.maximum(bmean(sigma_boot_gb_v2, pf2010_vec_wt)[rc_idx, cc_idx], 8.0) * extrap_mult

    def post_k(svec):
        dcc = cdist(Z_cand, Z_cand)
        rcov = (1.0 + dcc / 2.6) * np.exp(-dcc / 2.6)
        lr = np.radians(coords_cand[:, 0])[:, None]
        dgeo = np.hypot((coords_cand[:, 0][:, None] - coords_cand[:, 0][None, :]) * 111.32,
                        (coords_cand[:, 1][:, None] - coords_cand[:, 1][None, :]) * 111.32 * np.cos(0.5 * (lr + lr.T)))
        Rcc = 0.65 * rcov + 0.35 * np.exp(-dgeo / 420.0)
        K0 = (svec[:, None] * svec[None, :]) * Rcc
        dco = cdist(Z_cand, Z_obs)
        dgeo_co = np.hypot((coords_cand[:, 0][:, None] - coords_obs[:, 0][None, :]) * 111.32,
                           (coords_cand[:, 1][:, None] - coords_obs[:, 1][None, :]) * 111.32 * np.cos(0.5 * (lr + np.radians(coords_obs[:, 0])[None, :])))
        Rco = 0.65 * ((1.0 + dco / 2.6) * np.exp(-dco / 2.6)) + 0.35 * np.exp(-dgeo_co / 420.0)
        doo = cdist(Z_obs, Z_obs)
        lro = np.radians(coords_obs[:, 0])[:, None]
        dgeo_oo = np.hypot((coords_obs[:, 0][:, None] - coords_obs[:, 0][None, :]) * 111.32,
                           (coords_obs[:, 1][:, None] - coords_obs[:, 1][None, :]) * 111.32 * np.cos(0.5 * (lro + lro.T)))
        Roo = 0.65 * ((1.0 + doo / 2.6) * np.exp(-doo / 2.6)) + 0.35 * np.exp(-dgeo_oo / 420.0)
        sobs = svec[np.argmin(dgeo_co, axis=0)]
        Kco = (svec[:, None] * sobs[None, :]) * Rco
        Koo = (sobs[:, None] * sobs[None, :]) * Roo + np.eye(len(Z_obs)) * (16.0 ** 2)
        Kp = K0 - Kco @ np.linalg.solve(Koo, Kco.T)
        Kp = 0.5 * (Kp + Kp.T)
        np.fill_diagonal(Kp, np.maximum(np.diag(Kp), 1e-4))
        return Kp

    def marg_red(Kp):
        tv = float(area_tg_vec @ Kp @ area_tg_vec)
        cb = Kp @ area_tg_vec
        dv = (cb ** 2) / (np.diag(Kp) + 16.0 ** 2)
        return dv, np.clip(dv / max(tv, 1e-12) * 100.0, 0.0, 99.9), tv

    K_rf, K_gb = post_k(sig_rf), post_k(sig_gb)
    _, pvr_rf, _ = marg_red(K_rf)
    _, pvr_gb, _ = marg_red(K_gb)
    t10_rf = pvr_rf >= np.percentile(pvr_rf, 90)
    t10_gb = pvr_gb >= np.percentile(pvr_gb, 90)
    ov_v2 = float(np.sum(t10_rf & t10_gb) / max(np.sum(t10_rf), 1) * 100.0)
    rho_v2 = float(spearmanr(pvr_rf, pvr_gb).statistic)

    # Sequential 5-tower V2 network
    pf_obs = site_df[site_df["domain"] == "QTP_Permafrost_Target"]
    min_d = np.full(len(rc_idx), np.inf)
    for _, sr in pf_obs.iterrows():
        dk = np.hypot((coords_cand[:, 0] - sr["lat"]) * 111.32, (coords_cand[:, 1] - sr["lon"]) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
        min_d = np.minimum(min_d, dk)
    K_seq = 0.5 * (K_rf + K_gb)
    init_v = float(area_tg_vec @ K_seq @ area_tg_vec)
    chosen, v2_towers = set(), []
    for step in range(1, 6):
        dv, _, _ = marg_red(K_seq)
        vm = min_d >= 100.0
        for pi in chosen:
            dk = np.hypot((coords_cand[:, 0] - coords_cand[pi, 0]) * 111.32, (coords_cand[:, 1] - coords_cand[pi, 1]) * 111.32 * np.cos(np.radians(coords_cand[:, 0])))
            vm &= (dk >= 120.0)
        bi = int(np.argmax(np.where(vm, dv, -1.0)))
        chosen.add(bi)
        kc = K_seq[:, bi]
        K_seq = K_seq - np.outer(kc, kc) / float(K_seq[bi, bi] + 16.0 ** 2)
        nv = float(area_tg_vec @ K_seq @ area_tg_vec)
        v2_towers.append({
            "rank": step, "lat": round(float(coords_cand[bi, 0]), 3), "lon": round(float(coords_cand[bi, 1]), 3),
            "dist_pf_km": round(float(min_d[bi]), 1),
            "marg_var_red_pct": round(float(dv[bi] / init_v * 100.0), 2),
            "cum_var_red_pct": round((1.0 - nv / init_v) * 100.0, 2),
        })

    wp5_v2 = {
        "top_decile_overlap_RF_vs_GBDT_pct": round(ov_v2, 2),
        "full_grid_spearman_corr": round(rho_v2, 4),
        "top5_proposed_towers_v2": v2_towers,
    }
    print("[Part B] V2 Budget:", round(mean_tot, 2), "±", round(sd_tot, 2), "CI90:", ci90, "WP5-V2 overlap:", round(ov_v2, 1))

    # Save annual V2 budget table
    pd.DataFrame({
        "year": YEARS,
        "NEE_V2_vec_TgC": np.round(yr_nee, 3),
        "GPP_V2_vec_TgC": np.round(yr_gpp, 3),
        "Reco_V2_vec_TgC": np.round(yr_rec, 3),
        "Fire_GFED_TgC": np.round(yr_fire_gfed, 4),
        "RTS_TgC": np.round(yr_rts, 4),
        "Total_V2_Budget_TgC": np.round(yr_tot, 3),
        "NEE_V2_RF_TgC": np.round(yr_rf, 3),
        "NEE_V2_GBDT_TgC": np.round(yr_gb, 3),
        "NEE_V2_AltCRU_TgC": np.round(yr_alt_cru, 3),
        "NEE_V2_AltGDGI_TgC": np.round(yr_alt_gdgi, 3),
        "NEE_V2_AltC3S_TgC": np.round(yr_alt_c3s, 3),
        "NEE_V2_ZeroGraz_TgC": np.round(yr_nograz, 3),
        "SOS_DOY": np.round(sos_ts, 2),
        "EOS_DOY": np.round(eos_ts, 2),
        "GSL_Days": np.round(gsl_ts, 2),
        "Burned_PF_km2": np.round(burn_pf_km2, 2),
    }).to_csv(OUT_DIR / "v2_annual_permafrost_budget_2001_2025.csv", index=False)

    part_b_out = {
        "vector_mask_audit": mask_audit,
        "v2_headline_budget_2001_2025": {
            "NEE_mean_TgC_yr": round(float(yr_nee.mean()), 2),
            "GPP_mean_TgC_yr": round(float(yr_gpp.mean()), 2),
            "Reco_mean_TgC_yr": round(float(yr_rec.mean()), 2),
            "mass_balance_err": round(float(yr_rec.mean() - yr_gpp.mean() - yr_nee.mean()), 6),
            "Fire_GFED_TgC_yr": round(float(yr_fire_gfed.mean()), 3),
            "RTS_TgC_yr": round(float(yr_rts.mean()), 4),
            "Total_Budget_TgC_yr": round(mean_tot, 2),
            "Total_SD_TgC_yr": round(sd_tot, 2),
            "CI90_TgC_yr": ci90,
            "P_net_source_pct": round(p_src, 2),
            "areal_mean_NEE_gCm2yr": round(float(yr_nee.mean() / pf_area_tg), 2),
        },
        "v2_uncertainty_Eq7_expanded": {
            "sigma_boot_TgC_yr": round(math.sqrt(var_boot_cal), 2),
            "sigma_struct_RF_GBDT_TgC_yr": round(math.sqrt(var_struct), 2),
            "sigma_pred_expanded_TgC_yr": round(math.sqrt(var_pred_expanded), 2),
            "sigma_pred_CRU_LHGIv1_sub": round(math.sqrt(var_pred_cru), 2),
            "sigma_pred_GDGI_sub": round(math.sqrt(var_pred_gdgi), 2),
            "sigma_pred_C3S_FT_sub": round(math.sqrt(var_pred_c3s), 2),
            "sigma_transfer_TgC_yr": round(math.sqrt(var_transfer), 2),
            "sigma_fire_RTS_TgC_yr": round(math.sqrt(var_fire), 2),
            "variance_shares_pct": {
                "boot_pct": round(var_boot_cal / var_tot * 100.0, 2),
                "struct_pct": round(var_struct / var_tot * 100.0, 2),
                "pred_expanded_pct": round(var_pred_expanded / var_tot * 100.0, 2),
                "transfer_pct": round(var_transfer / var_tot * 100.0, 2),
                "fire_rts_pct": round(var_fire / var_tot * 100.0, 2),
            }
        },
        "v2_sensitivity_contrasts_TgC_yr": {
            "V2_RF_vector_mask": round(float(yr_rf.mean()), 2),
            "V2_GBDT_vector_mask": round(float(yr_gb.mean()), 2),
            "V2_on_V1_MCD12Q1_mask": round(float(yr_v1mask.mean()), 2),
            "V2_on_pf2020_vector_mask": round(float(yr_pf20.mean()), 2),
            "V2_SFG_vector_mask": round(float(yr_sfg.mean()), 2),
            "V2_Alt_CRU_ERA5Snow_LHGIv1": round(float(yr_alt_cru.mean()), 2),
            "V2_Alt_GDGI_grazing": round(float(yr_alt_gdgi.mean()), 2),
            "V2_Alt_Copernicus_C3S_FT": round(float(yr_alt_c3s.mean()), 2),
            "V2_Counterfactual_ZeroGrazing": round(float(yr_nograz.mean()), 2),
        },
        "v2_seasonal_IAV": {
            "Oct_Apr_mean_TgC_yr": round(float(s_ngs.mean()), 2),
            "May_Sep_Shoulder_mean_TgC_yr": round(float(s_shd.mean()), 2),
            "Jun_Aug_Summer_mean_TgC_yr": round(float(s_sum.mean()), 2),
            "cov_share_Oct_Apr_pct": round(float(np.cov(s_ngs, yr_nee, ddof=1)[0, 1] / v_ann * 100.0), 2),
            "cov_share_Shoulder_pct": round(float(np.cov(s_shd, yr_nee, ddof=1)[0, 1] / v_ann * 100.0), 2),
            "cov_share_Summer_pct": round(float(np.cov(s_sum, yr_nee, ddof=1)[0, 1] / v_ann * 100.0), 2),
            "trend_annual_total": prewhitened_theilsen_mk(yr_tot),
            "trend_Oct_Apr_NGS": prewhitened_theilsen_mk(s_ngs),
            "trend_Jun_Aug_Summer": prewhitened_theilsen_mk(s_sum),
        },
        "v2_phenology_MCD12Q2_audit": pheno_audit,
        "v2_burned_area_MCD64A1_audit": burn_audit,
        "v2_grazing_GDGI_and_species_audit": graz_species_audit,
        "v2_dual_FT_HiDFA_vs_C3S_audit": dual_ft_audit,
        "wp5_v2_observation_priority": wp5_v2,
    }
    return part_b_out, pf2010_vec_wt, pf2010_v1_wt, yr_tot, ann_nee_v2.mean(axis=0), sigma_boot_rf_v2, sigma_boot_gb_v2


# =============================================================================
# PART D: Experimental Warming, Chamber Respiration, & Ground-Truth Audits
# =============================================================================
def run_part_d_experimental_and_ground_audits(cube, extra):
    print("[Part D] Running QTP Experimental Warming, Chamber, Snow Depth, Borehole, & RTS Audits...")
    audits = {}

    # 1. Wei_2021_S3 (16 QTP warming experiments, 57 experiment-years)
    w = pd.read_excel(VERIFIED / "01_高原通量/文献配套站点资料/Wei_2021_S3_16项增温实验.xlsx")
    # Convert NEP (umol CO2 m^-2 s^-1) to NEE = -NEP (g C m^-2 d^-1): * 1.0368
    w["dt_C"] = pd.to_numeric(w["T+ (°C)"], errors="coerce")
    w["nep_umol"] = pd.to_numeric(w["NEP  (μmol m-2 s-1)"], errors="coerce")
    w["rrnep"] = pd.to_numeric(w["RRNEP"], errors="coerce")
    wei_warmed = w[w["dt_C"] > 0.05].copy()
    # Pair warmed vs control (dt_C == 0) within each experiment Code
    ctrl_map = w[w["dt_C"] <= 0.05].groupby("Code")["nep_umol"].mean().to_dict()
    wei_pairs = []
    for _, r in wei_warmed.iterrows():
        c0 = ctrl_map.get(r["Code"], np.nan)
        if np.isfinite(c0) and np.isfinite(r["nep_umol"]) and r["dt_C"] > 0:
            # dNEE = -(NEP_warm - NEP_ctrl); positive dNEE means warming pushes toward net CO2 source / weakens sink!
            dnee_umol_per_C = -(r["nep_umol"] - c0) / r["dt_C"]
            dnee_gCm2mo_per_C = dnee_umol_per_C * 1.0368 * 30.4
            wei_pairs.append({
                "code": r["Code"], "site": r["Site"], "ecosystem": r["Ecosystem"],
                "dt_C": float(r["dt_C"]), "rrnep": float(r["rrnep"]),
                "dNEE_umol_per_C": float(dnee_umol_per_C),
                "dNEE_gCm2mo_per_C": float(dnee_gCm2mo_per_C),
                "warming_weakens_sink": bool(dnee_umol_per_C > 0),
            })
    df_wei = pd.DataFrame(wei_pairs)

    # 2. Chen_研究区85条温控对照碳交换汇总.csv (85 controlled QTP warming pairs!)
    ch = pd.read_csv(VERIFIED / "01_高原通量/高寒草甸草原箱法样地/Chen_研究区85条温控对照碳交换汇总.csv")
    ch["dt_C"] = pd.to_numeric(ch["Warming size"], errors="coerce")
    ch_u = ch[ch["Cflux-unit"] == "umol/m2/s"].copy()
    for col in ["GEP_CK-mean", "GEP_T-mean", "ER_CK-mean", "ER_T-mean", "NEE_CK-mean", "NEE_T-mean"]:
        ch_u[col] = pd.to_numeric(ch_u[col], errors="coerce")
    # Relative change (T - CK) / |CK| and per-degree change
    er_sub = ch_u.dropna(subset=["ER_CK-mean", "ER_T-mean", "dt_C"])
    er_sub = er_sub[(er_sub["ER_CK-mean"] > 0.1) & (er_sub["dt_C"] > 0.1)]
    er_pct_per_C = ((er_sub["ER_T-mean"] - er_sub["ER_CK-mean"]) / er_sub["ER_CK-mean"] * 100.0) / er_sub["dt_C"]
    er_d_gCm2mo_per_C = ((er_sub["ER_T-mean"] - er_sub["ER_CK-mean"]) / er_sub["dt_C"]) * 1.0368 * 30.4

    nee_sub = ch_u.dropna(subset=["NEE_CK-mean", "NEE_T-mean", "dt_C"])
    nee_sub = nee_sub[nee_sub["dt_C"] > 0.1]
    # Check sign convention in Chen table: compare mean NEE_CK vs ER_CK - GEP_CK
    both_3 = ch_u.dropna(subset=["GEP_CK-mean", "ER_CK-mean", "NEE_CK-mean"])
    # If NEE_CK ~ GEP_CK - ER_CK (positive = uptake), flip sign to atmospheric NEE = ER - GEP!
    sign_flip = -1.0 if len(both_3) and np.mean(np.abs(both_3["NEE_CK-mean"] - (both_3["GEP_CK-mean"] - both_3["ER_CK-mean"]))) < np.mean(np.abs(both_3["NEE_CK-mean"] - (both_3["ER_CK-mean"] - both_3["GEP_CK-mean"]))) else 1.0
    chen_dnee_gCm2mo_per_C = sign_flip * ((nee_sub["NEE_T-mean"] - nee_sub["NEE_CK-mean"]) / nee_sub["dt_C"]) * 1.0368 * 30.4

    # 3. TundraFlux 4 QTP sites (1,136 obs), Ji-Chen Haibei (396 obs), Zong Damxung (568 obs)
    tf = pd.read_csv(VERIFIED / "01_高原通量/高寒草甸草原箱法样地/TundraFlux_高原4站_生态系统呼吸逐样地实测.csv")
    tf_g = tf.groupby(["site_id", "treatment"])["reco"].mean().unstack()
    tf_pct = ((tf_g["OTC"] - tf_g["CTL"]) / tf_g["CTL"] * 100.0).to_dict()

    jc = pd.read_csv(VERIFIED / "01_高原通量/高寒草甸草原箱法样地/Ji_Chen_海北气象站_透明及遮光箱三通量_作者公开表转录_2011-2013.csv")
    jc_g = jc.groupby("source_treatment_column")[["NEE_umol_CO2_m-2_s-1", "ER_umol_CO2_m-2_s-1", "GEP_source_signed_umol_CO2_m-2_s-1"]].mean()

    zd = pd.read_csv(VERIFIED / "01_高原通量/高寒草甸草原箱法样地/Zong_当雄_568个箱法呼吸值与原表位置.csv")
    zd_g = zd.groupby("增温处理")["生态系统呼吸_µmol_CO2_m-2_s-1"].mean().to_dict()

    audits["experimental_warming_and_chamber_P3_corroboration"] = {
        "Wei_2021_S3_16_experiments": {
            "n_experiment_site_codes": int(w["Code"].nunique()),
            "n_warmed_treatment_pairs": int(len(df_wei)),
            "mean_warming_dT_C": round(float(df_wei["dt_C"].mean()), 2),
            "median_RRNEP": round(float(df_wei["rrnep"].median()), 3),
            "mean_RRNEP": round(float(df_wei["rrnep"].mean()), 3),
            "pct_treatments_weakening_sink_or_toward_source": round(float(df_wei["warming_weakens_sink"].mean() * 100.0), 1),
            "median_dNEE_gCm2mo_per_degC": round(float(df_wei["dNEE_gCm2mo_per_C"].median()), 2),
            "mean_dNEE_gCm2mo_per_degC": round(float(df_wei["dNEE_gCm2mo_per_C"].mean()), 2),
        },
        "Chen_85_warming_meta": {
            "n_ER_pairs_umol": int(len(er_sub)),
            "median_ER_change_pct_per_degC": round(float(er_pct_per_C.median()), 2),
            "mean_ER_change_pct_per_degC": round(float(er_pct_per_C.mean()), 2),
            "median_dER_gCm2mo_per_degC": round(float(er_d_gCm2mo_per_C.median()), 2),
            "n_NEE_pairs_umol": int(len(nee_sub)),
            "detected_sign_convention": "NEP_positive_flipped_to_NEE" if sign_flip < 0 else "NEE_atmospheric",
            "median_dNEE_gCm2mo_per_degC": round(float(chen_dnee_gCm2mo_per_C.median()), 2),
            "pct_NEE_pairs_toward_source_under_warming": round(float((chen_dnee_gCm2mo_per_C > 0).mean() * 100.0), 1),
        },
        "TundraFlux_4_QTP_sites_OTC_vs_CTL_ER_pct": {k: round(float(v), 1) for k, v in tf_pct.items()},
        "TundraFlux_4_site_mean_ER_warming_pct": round(float(np.mean(list(tf_pct.values()))), 1),
        "Ji_Chen_Haibei_w_vs_cw_ER_pct": round(float((jc_g.loc["w", "ER_umol_CO2_m-2_s-1"] - jc_g.loc["cw", "ER_umol_CO2_m-2_s-1"]) / jc_g.loc["cw", "ER_umol_CO2_m-2_s-1"] * 100.0), 1),
        "Zong_Damxung_568obs_ER_umol_by_warming": {k: round(float(v), 2) for k, v in zd_g.items()},
    }
    df_wei.to_csv(OUT_DIR / "v2_warming_experiments_wei_s3_pairs.csv", index=False)

    # 4. Ground-Truth Snow Depth Audit: NOAA GSOD (675 obs, 4 stations) vs ERA5-Land & MOD10CM
    gs = pd.read_csv(VERIFIED / "02_冻土与热融/通量站附近地面气象站实测雪深/NOAA_GSOD_逐日实测非缺失雪深_2001-2025.csv")
    gs["dt"] = pd.to_datetime(gs["日期"])
    gs["year"] = gs["dt"].dt.year
    gs["month"] = gs["dt"].dt.month
    gs_mo = gs.groupby(["USAF_WBAN", "气象站", "纬度_N", "经度_E", "year", "month"]).agg(
        n_snow_days=("雪深_cm", "count"),
        mean_snow_cm=("雪深_cm", "mean"),
        max_snow_cm=("雪深_cm", "max"),
    ).reset_index()
    era_sn, mod_sn = [], []
    for _, r in gs_mo.iterrows():
        y_i = int(r["year"]) - 2001
        m_i = int(r["month"]) - 1
        if 0 <= y_i < 25:
            ri = int(np.clip(round((NORTH - RES / 2 - r["纬度_N"]) / RES), 0, H - 1))
            ci = int(np.clip(round((r["经度_E"] - (WEST + RES / 2)) / RES), 0, W - 1))
            era_sn.append(float(cube["snow_era5_pct"][y_i * 12 + m_i, ri, ci]))
            mod_sn.append(float(cube["snow_modis_pct"][y_i * 12 + m_i, ri, ci]))
        else:
            era_sn.append(np.nan)
            mod_sn.append(np.nan)
    gs_mo["era5_snow_pct"] = era_sn
    gs_mo["mod10cm_snow_pct"] = mod_sn
    gs_v = gs_mo.dropna(subset=["era5_snow_pct", "mod10cm_snow_pct"])
    audits["noaa_gsod_snow_depth_audit"] = {
        "n_daily_snow_obs": int(len(gs)),
        "n_stations": int(gs["USAF_WBAN"].nunique()),
        "n_station_months": int(len(gs_v)),
        "in_situ_mean_snow_depth_cm": round(float(gs["雪深_cm"].mean()), 2),
        "era5_snow_pct_mean_during_snow_months": round(float(gs_v["era5_snow_pct"].mean()), 1),
        "mod10cm_snow_pct_mean_during_snow_months": round(float(gs_v["mod10cm_snow_pct"].mean()), 1),
        "era5_minus_modis_snow_bias_pct": round(float((gs_v["era5_snow_pct"] - gs_v["mod10cm_snow_pct"]).mean()), 1),
        "corr_snow_days_vs_MOD10CM": round(float(spearmanr(gs_v["n_snow_days"], gs_v["mod10cm_snow_pct"]).statistic), 3),
        "corr_snow_days_vs_ERA5": round(float(spearmanr(gs_v["n_snow_days"], gs_v["era5_snow_pct"]).statistic), 3),
    }

    # 5. Ground-Truth Permafrost Active-Layer 10cm GT & Deep Borehole Audit (2002-2018 + TGL/XDT)
    al_coords = {
        "Ch01": (34.73, 92.89), "Ch04": (31.82, 91.74), "Ch06": (35.62, 94.06),
        "QT01": (35.14, 93.04), "QT03": (34.82, 92.92), "QT04": (33.07, 91.94),
        "QT05": (33.96, 92.34), "QT08": (35.22, 93.08), "QT09": (35.72, 94.13),
        "ZNHAL": (35.49, 91.96), "AYKAL": (37.54, 88.80), "TSHAL": (35.36, 79.55),
    }
    xl_al = pd.ExcelFile(VERIFIED / "02_冻土与热融/高原多年冻土热状态2002-2018/Active layer of ground temperature.xlsx")
    al_rows = []
    for sh in xl_al.sheet_names:
        if sh not in al_coords:
            continue
        slat, slon = al_coords[sh]
        d = xl_al.parse(sh)
        # Find shallowest depth column (10cmGT or 5cmGT or 20cmGT)
        gt_cols = [c for c in d.columns if "GT" in str(c) or "cm" in str(c)]
        if not gt_cols or not {"Year", "Month"}.issubset(d.columns):
            continue
        col_top = [c for c in gt_cols if "10cm" in str(c)] or [gt_cols[0]]
        col_top = col_top[0]
        d[col_top] = pd.to_numeric(d[col_top], errors="coerce")
        d = d[d[col_top].between(-35, 35)]
        mo_df = d.groupby(["Year", "Month"])[col_top].mean().reset_index()
        ri = int(np.clip(round((NORTH - RES / 2 - slat) / RES), 0, H - 1))
        ci = int(np.clip(round((slon - (WEST + RES / 2)) / RES), 0, W - 1))
        for _, r in mo_df.iterrows():
            yr, mo = int(r["Year"]), int(r["Month"])
            if 2001 <= yr <= 2025 and 1 <= mo <= 12:
                e_t = float(cube["tsoil_k"][(yr - 2001) * 12 + (mo - 1), ri, ci] - 273.15)
                al_rows.append({"site": sh, "lat": slat, "lon": slon, "year": yr, "month": mo,
                                "obs_gt10cm_C": float(r[col_top]), "era5_stl1_C": e_t})
    df_al = pd.DataFrame(al_rows)
    df_al.to_csv(OUT_DIR / "v2_active_layer_vs_era5_audit.csv", index=False)

    # Borehole deep ground temperature warming trends (10m & 20m depth, 2002-2018)
    gt_auto = pd.read_excel(VERIFIED / "02_冻土与热融/高原多年冻土热状态2002-2018/Ground temperature dataset.xlsx", sheet_name="Automatic observation")
    bh_slopes_10m, bh_slopes_20m = [], []
    for sid, grp in gt_auto.groupby("Id_site"):
        g10 = grp.dropna(subset=["TS", "Mean10m"]).sort_values("TS")
        if len(g10) >= 5:
            bh_slopes_10m.append(float(theilslopes(g10["Mean10m"].values, g10["TS"].values).slope * 10.0))
        g20 = grp.dropna(subset=["TS", "Mean20m"]).sort_values("TS")
        if len(g20) >= 5:
            bh_slopes_20m.append(float(theilslopes(g20["Mean20m"].values, g20["TS"].values).slope * 10.0))

    # TGL & XDT deep borehole CSV
    tgl_bh = pd.read_csv(VERIFIED / "02_冻土与热融/塔站配套土温与水分/唐古拉及西大滩_深层钻孔逐年地温.csv")

    audits["permafrost_thermal_and_era5_forcing_audit"] = {
        "active_layer_10cm_vs_ERA5_stl1": {
            "n_stations": int(df_al["site"].nunique()),
            "n_station_months": int(len(df_al)),
            "pearson_r": round(float(pearsonr(df_al["obs_gt10cm_C"], df_al["era5_stl1_C"]).statistic), 4),
            "RMSE_degC": round(float(root_mean_squared_error(df_al["obs_gt10cm_C"], df_al["era5_stl1_C"])), 2),
            "mean_bias_ERA5_minus_obs_degC": round(float((df_al["era5_stl1_C"] - df_al["obs_gt10cm_C"]).mean()), 2),
            "winter_Oct_Apr_bias_ERA5_minus_obs_degC": round(float((df_al[df_al["month"].isin([10,11,12,1,2,3,4])]["era5_stl1_C"] - df_al[df_al["month"].isin([10,11,12,1,2,3,4])]["obs_gt10cm_C"]).mean()), 2),
            "summer_Jun_Aug_bias_ERA5_minus_obs_degC": round(float((df_al[df_al["month"].isin([6,7,8])]["era5_stl1_C"] - df_al[df_al["month"].isin([6,7,8])]["obs_gt10cm_C"]).mean()), 2),
        },
        "deep_boreholes_2002_2018": {
            "n_auto_boreholes_10m_ge5yr": len(bh_slopes_10m),
            "median_10m_warming_C_per_decade": round(float(np.median(bh_slopes_10m)), 3) if bh_slopes_10m else None,
            "mean_10m_warming_C_per_decade": round(float(np.mean(bh_slopes_10m)), 3) if bh_slopes_10m else None,
            "pct_10m_boreholes_warming": round(float(np.mean(np.array(bh_slopes_10m) > 0) * 100.0), 1) if bh_slopes_10m else None,
            "median_20m_warming_C_per_decade": round(float(np.median(bh_slopes_20m)), 3) if bh_slopes_20m else None,
            "n_tgl_xdt_records": int(len(tgl_bh)),
        }
    }

    # 6. Abrupt-Thaw RTS Audit: Jiang 2024-2025 patch fluxes + Jia 2026 Source Data Fig.1 & Fig.4c
    jf = pd.read_excel(VERIFIED / "02_冻土与热融/Jiang_滑塌与对照样地通量_2024-2025.xlsx", sheet_name="Flux 2024")
    conv_mg_h = 24.0 / 1000.0 * (12.011 / 44.01)
    j_sum = {}
    for ptype, grp in jf.groupby("Patch type"):
        j_sum[str(ptype)] = {
            "n": int(len(grp)),
            "NEE_gC_m2_d": round(float(grp["NEE\n(mg m-2 h-1)"].mean() * conv_mg_h), 3),
            "GPP_gC_m2_d": round(float(grp["GPP\n(mg m-2 h-1)"].mean() * conv_mg_h), 3),
            "ER_gC_m2_d": round(float(grp["ER\n(mg m-2 h-1)"].mean() * conv_mg_h), 3),
        }
    with zipfile.ZipFile(VERIFIED / "02_冻土与热融/Jia_热融滑塌碳释放_论文图表数据_2026.zip") as zf:
        df_j4 = pd.read_excel(io.BytesIO(zf.read("Source Data Fig.4.xlsx")), sheet_name="Fig4c")
        df_j1e = pd.read_excel(io.BytesIO(zf.read("Source Data Fig.1.xlsx")), sheet_name="Fig1e")
        df_j1g = pd.read_excel(io.BytesIO(zf.read("Source Data Fig.1.xlsx")), sheet_name="Fig1g")
    socc_m = df_j1e.groupby("Type")["SOCC"].mean().to_dict()
    reco_m = df_j1g.groupby("Type")["Reco"].mean().to_dict()
    audits["abrupt_thaw_RTS_independent_audit"] = {
        "Jiang_2024_patch_fluxes": j_sum,
        "Jiang_Exposed_minus_Control_dNEE_gC_m2_d": round(j_sum["Exposed"]["NEE_gC_m2_d"] - j_sum["Control"]["NEE_gC_m2_d"], 3),
        "Jia_2026_Fig1e_top30cm_SOCC": {k: round(float(v), 2) for k, v in socc_m.items()},
        "Jia_2026_Fig1g_Reco": {k: round(float(v), 2) for k, v in reco_m.items()},
        "Jia_2026_Fig4c_active_RTS_2017_to_2022": {
            "2017_value": round(float(df_j4.loc[df_j4["year"] == 2017, "Active RTSs"].iloc[0]), 3),
            "2022_value": round(float(df_j4.loc[df_j4["year"] == 2022, "Active RTSs"].iloc[0]), 3),
            "relative_increase_2017_to_2022_pct": round(float((df_j4.loc[df_j4["year"] == 2022, "Active RTSs"].iloc[0] / df_j4.loc[df_j4["year"] == 2017, "Active RTSs"].iloc[0] - 1.0) * 100.0), 1),
            "annual_series": df_j4.to_dict(orient="records"),
        }
    }
    print("[Part D] Experimental & Ground audits complete!")
    return audits


def main():
    df_v2 = pd.read_csv(DATA_DIR / "harmonized_flux_db_v2.csv")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))
    extra = dict(np.load(DATA_DIR / "qtp_005deg_cube_v2_extra.npz"))
    fp_audit = json.loads((OUT_DIR / "v2_footprint_and_cube_audit.json").read_text(encoding="utf-8"))

    part_a = run_part_a_wp2_v2_and_abcflux_v2(df_v2)
    part_b, pf_vec_wt, pf_v1_wt, yr_tot_v2, mean_nee_v2_map, sig_rf_v2, sig_gb_v2 = run_part_b_v2_budgets_processes_and_wp5(df_v2, cube, extra, part_a)
    part_c, liu5_ens_map = run_part_c_liu5_validation(pf_vec_wt, pf_v1_wt, yr_tot_v2)
    part_d = run_part_d_experimental_and_ground_audits(cube, extra)

    full_v2 = {
        "v2_raw_modis_footprint_audit": fp_audit,
        "part_A_WP2_V2_hires_and_ABCFlux_v2": part_a,
        "part_B_WP3_WP4_WP5_V2_full_data": part_b,
        "part_C_Validation_Stream7_Liu2025_v4_5models": part_c,
        "part_D_Experimental_Warming_and_Ground_Audits": part_d,
    }
    (OUT_DIR / "v2_comprehensive_results.json").write_text(
        json.dumps(full_v2, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    np.savez_compressed(
        DATA_DIR / "v2_spatial_maps.npz",
        mean_nee_v2_gCm2yr=mean_nee_v2_map,
        liu5_ens_nee_gCm2yr=liu5_ens_map,
        sigma_boot_rf_v2=sig_rf_v2,
        sigma_boot_gb_v2=sig_gb_v2,
        water_ice_vec_frac=extra["water_ice_vec_frac"],
        lake_frac=extra["lake_frac"],
        glacier_frac=extra["glacier_frac"],
        sos_mean=extra["sos_yr"].mean(axis=0).astype(np.float32),
        eos_mean=extra["eos_yr"].mean(axis=0).astype(np.float32),
        gsl_mean=extra["gsl_yr"].mean(axis=0).astype(np.float32),
        burn_mean=extra["burn_yr"].mean(axis=0).astype(np.float32),
        yak_cattle_share=extra["yak_cattle_share_yr"].mean(axis=0).astype(np.float32),
        deep_soc_ratio=extra["deep_soc_ratio"],
        glo_tri=extra["glo_tri"],
    )
    print("[V2-COMPLETE] Saved outputs/v2_comprehensive_results.json & data/v2_spatial_maps.npz!")


if __name__ == "__main__":
    main()
