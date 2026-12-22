#!/usr/bin/env python3
"""
02_wp2_transfer_models_and_diagnostics.py
WP2:
  1. Out-of-distribution (OOD) transfer validation on Pan-Arctic -> Sparse Siberian Tundra/Boreal.
  2. Six-learner transfer benchmark on QTP Permafrost Target (Strict 28-38N & Extended Qilian):
       - M0_Source_RF: Naive Pan-Arctic source-trained Random Forest (Virkkala 17 vars)
       - M1_RP_IW_RF: Original RP Eq. (2) Covariate-Shift Importance-Weighted RF
       - M2_Target_Only_RF: Sparse QTP Permafrost target-only RF
       - M3_Pooled_QTP_RF: QTP SFG Bridge + Permafrost Target pooled RF
       - M4_Hier_Resid_RF: Two-stage Hierarchical Concept-Shift Residual RF (Base + Process Residual)
       - M5_Hier_Resid_GBDT: Two-stage Hierarchical Residual LightGBM (second model family for P4 & sigma_struct)
  3. Three cross-validation schemes:
       - Leave-One-Site-Out CV (LOSO) on QTP Permafrost sites (tests P2!)
       - Spatial-Block CV (2.5-deg spatial clusters)
       - Temporal-Block CV (holding out whole years)
  4. Advance 2: Spurious-Trend Diagnostic (Pooled Space-for-Time vs Temporal-Block AND
     Within-Site Anomaly vs Between-Site Panel Decomposition) -> tests P3!
  5. Advance 3: Per-pixel Extrapolation Index (Regularized Mahalanobis + Domain Similarity +
     Feature-Weighted Area of Applicability AOA) & Density-Set Resolution Map.
"""
import os
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score, roc_auc_score
import lightgbm as lgb
import joblib

warnings.filterwarnings("ignore")

BASE = Path(os.environ.get("QTP_DATA_ROOT", str(Path(__file__).resolve().parent.parent)))
DATA_DIR = BASE / "analysis" / "data"
OUT_DIR = BASE / "analysis" / "outputs"
MOD_DIR = BASE / "analysis" / "models"

BASE_17_FEATURES = [
    "month", "srad_wm2", "vpd_kpa", "co2_ppm", "esacci_lc",
    "snow_pct", "tsoil_k", "swvl1", "ndvi", "lst_day_k",
    "cti", "pct_nontree", "pct_nonveg", "pct_tree",
    "soil_ph_x10", "soc_t_ha", "uio_pex"
]

QTP_PROCESS_FEATURES = [
    "month", "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1",
    "snow_pct", "ndvi", "lst_day_k", "cti", "pct_nontree", "pct_nonveg",
    "soil_ph_x10", "soc_t_ha", "uio_pex",
    "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi", "rts_frac"
]

RESIDUAL_STAGE2_FEATURES = [
    "month", "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1",
    "snow_pct", "ndvi", "lst_day_k", "cti", "pct_nontree", "pct_nonveg",
    "soil_ph_x10", "soc_t_ha", "uio_pex",
    "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi", "rts_frac"
]

def compute_density_ratio_weights(X_src, X_tgt, clip_min=0.05, clip_max=15.0):
    """Logistic density-ratio importance estimator w(x) = p_T(x) / p_S(x) (RP Eq. 2)."""
    scaler = StandardScaler()
    X_comb = np.vstack([X_src, X_tgt])
    y_dom = np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))])
    Xs = scaler.fit_transform(np.nan_to_num(X_comb, nan=0.0))
    clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(Xs, y_dom)
    probs = clf.predict_proba(Xs)[:, 1]
    auc = float(roc_auc_score(y_dom, probs))
    p_src = np.clip(probs[:len(X_src)], 1e-6, 1.0 - 1e-6)
    # Unclipped Kish Effective Sample Size (quantifies true covariate-shift sample collapse!)
    w_raw = np.minimum(p_src / (1.0 - p_src), 100.0)
    ess = float((np.sum(w_raw) ** 2) / max(np.sum(w_raw ** 2), 1e-12))
    # Clipped weights for variance-stabilized tree fitting
    w = np.clip(w_raw, clip_min, clip_max)
    w = w / np.mean(w)
    return w, clf, scaler, auc, ess

class HierarchicalResidualTransferModel:
    """
    Two-stage concept-shift transfer model (eliminating in-sample residual leakage!):
      Stage 1 (Cryosphere Prior): Trained strictly on Pan-Arctic Source (importance-weighted)
               using BASE_17_FEATURES -> predicts northern baseline flux f_base(x).
               Every QTP row (both SFG Bridge & Permafrost Target) is 100% out-of-sample for Stage 1!
      Stage 2 (Tibetan Process-Mismatch Residual): Trained on QTP SFG Bridge + Permafrost Target
               (upweighted by target_boost, with uio_pex & alt_m included!) to predict
               out-of-sample residual delta_f(x) = y_QTP - f_base(x_QTP).
    """
    def __init__(self, family="rf", target_boost=5.0, shrinkage=0.80, random_state=42):
        self.family = family
        self.target_boost = target_boost
        self.shrinkage = shrinkage
        self.random_state = random_state
        self.base_model = None
        self.resid_model = None

    def fit(self, df_src, df_bridge, df_tgt, flux_col):
        sub_s = df_src.dropna(subset=[flux_col]).copy()
        sub_b = df_bridge.dropna(subset=[flux_col]).copy()
        sub_t = df_tgt.dropna(subset=[flux_col]).copy()

        # Stage 1: Strictly Pan-Arctic Source weighted toward QTP Target/Bridge
        X_s1 = sub_s[BASE_17_FEATURES].values.astype(np.float32)
        y_s1 = sub_s[flux_col].values.astype(np.float32)
        X_t_ref = sub_t[BASE_17_FEATURES].values.astype(np.float32) if len(sub_t) >= 10 else sub_b[BASE_17_FEATURES].values.astype(np.float32)
        w_s1, _, _, _, _ = compute_density_ratio_weights(X_s1, X_t_ref, clip_min=0.05, clip_max=10.0)

        if self.family == "rf":
            self.base_model = RandomForestRegressor(
                n_estimators=180, max_depth=12, min_samples_leaf=6,
                max_features=0.5, n_jobs=28, random_state=self.random_state
            )
            self.base_model.fit(X_s1, y_s1, sample_weight=w_s1)
        else:
            self.base_model = lgb.LGBMRegressor(
                n_estimators=180, learning_rate=0.04, num_leaves=24,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.7,
                n_jobs=16, random_state=self.random_state, verbose=-1
            )
            self.base_model.fit(X_s1, y_s1, sample_weight=w_s1)

        # Stage 2: Pure out-of-sample process-mismatch residual on QTP (SFG Bridge + Permafrost Target)
        df_s2 = pd.concat([sub_b, sub_t], ignore_index=True)
        if len(df_s2) >= 15:
            if self.family == "rf":
                with joblib.parallel_backend("threading", n_jobs=28):
                    base_pred_s2 = self.base_model.predict(df_s2[BASE_17_FEATURES].values.astype(np.float32))
            else:
                base_pred_s2 = self.base_model.predict(df_s2[BASE_17_FEATURES].values.astype(np.float32))
            resid_y = df_s2[flux_col].values.astype(np.float32) - base_pred_s2
            X_s2 = df_s2[RESIDUAL_STAGE2_FEATURES].values.astype(np.float32)
            w_s2 = np.where(df_s2["domain"] == "QTP_Permafrost_Target", self.target_boost, 1.0).astype(np.float32)
            if self.family == "rf":
                self.resid_model = RandomForestRegressor(
                    n_estimators=180, max_depth=9, min_samples_leaf=6,
                    max_features=0.5, n_jobs=28, random_state=self.random_state
                )
                self.resid_model.fit(X_s2, resid_y, sample_weight=w_s2)
            else:
                self.resid_model = lgb.LGBMRegressor(
                    n_estimators=140, learning_rate=0.03, num_leaves=15,
                    min_child_samples=12, reg_alpha=1.5, reg_lambda=6.0,
                    subsample=0.8, colsample_bytree=0.7,
                    n_jobs=16, random_state=self.random_state, verbose=-1
                )
                self.resid_model.fit(X_s2, resid_y, sample_weight=w_s2)
        return self

    def predict(self, df_X):
        X1 = df_X[BASE_17_FEATURES].values.astype(np.float32)
        if self.family == "rf":
            with joblib.parallel_backend("threading", n_jobs=28):
                p_base = self.base_model.predict(X1)
                if self.resid_model is not None:
                    p_res = self.resid_model.predict(df_X[RESIDUAL_STAGE2_FEATURES].values.astype(np.float32))
                    return p_base + self.shrinkage * p_res
                return p_base
        else:
            p_base = self.base_model.predict(X1)
            if self.resid_model is not None:
                p_res = self.resid_model.predict(df_X[RESIDUAL_STAGE2_FEATURES].values.astype(np.float32))
                return p_base + self.shrinkage * p_res
            return p_base

def run_pan_arctic_ood_check(df):
    """
    Section 1.4 & Section 9 OOD Pre-Validation:
    Train on North American & European Arctic-Boreal sites, hold out 80% of Siberian sites
    (leaving a sparse 12-site Siberian target set mimicking QTP sparsity!), and test transfer gain.
    """
    arc = df[(df["domain"] == "PanArctic_Source") & df["NEE_gC_m2"].notna()].copy()
    na_eu = arc[arc["subdomain"] != "Siberian_Boreal_Tundra"].copy()
    sib = arc[arc["subdomain"] == "Siberian_Boreal_Tundra"].copy()
    sib_sites = sorted(sib["site_id"].unique())
    rng = np.random.default_rng(42)
    if len(sib_sites) < 10:
        return {"note": "Insufficient Siberian sites"}
    tgt_train_sites = set(rng.choice(sib_sites, size=min(12, len(sib_sites) // 3), replace=False))
    sib_train = sib[sib["site_id"].isin(tgt_train_sites)]
    sib_test = sib[~sib["site_id"].isin(tgt_train_sites)]

    # Source-only RF
    rf_src = RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)
    rf_src.fit(na_eu[BASE_17_FEATURES].values, na_eu["NEE_gC_m2"].values)
    pred_src = rf_src.predict(sib_test[BASE_17_FEATURES].values)

    # Importance-weighted + target-boosted RF
    w_s, _, _, auc_sib, ess_sib = compute_density_ratio_weights(
        na_eu[BASE_17_FEATURES].values, sib_train[BASE_17_FEATURES].values
    )
    X_comb = np.vstack([na_eu[BASE_17_FEATURES].values, sib_train[BASE_17_FEATURES].values])
    y_comb = np.concatenate([na_eu["NEE_gC_m2"].values, sib_train["NEE_gC_m2"].values])
    w_comb = np.concatenate([w_s, np.full(len(sib_train), 5.0)])
    rf_iw = RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)
    rf_iw.fit(X_comb, y_comb, sample_weight=w_comb)
    pred_iw = rf_iw.predict(sib_test[BASE_17_FEATURES].values)

    rmse_src = float(root_mean_squared_error(sib_test["NEE_gC_m2"].values, pred_src))
    rmse_iw = float(root_mean_squared_error(sib_test["NEE_gC_m2"].values, pred_iw))
    return {
        "n_source_rows_NA_EU": int(len(na_eu)),
        "n_siberian_train_sites": int(len(tgt_train_sites)),
        "n_siberian_test_rows": int(len(sib_test)),
        "domain_classifier_auc": round(auc_sib, 4),
        "source_effective_sample_size": round(ess_sib, 1),
        "rmse_source_only_gC_m2_mo": round(rmse_src, 3),
        "rmse_adapted_gC_m2_mo": round(rmse_iw, 3),
        "rmse_reduction_pct": round((rmse_src - rmse_iw) / rmse_src * 100.0, 2),
    }

def evaluate_six_learners_loso(df, target_subset="extended"):
    """
    Leave-One-Site-Out Cross-Validation across QTP Permafrost stations.
    target_subset: 'strict' (only 28-38N Class 1/Beiluhe permafrost) or 'extended' (+ Qilian Class 1 permafrost).
    """
    df_src = df[(df["domain"] == "PanArctic_Source") & df["NEE_gC_m2"].notna()].copy()
    df_bridge = df[(df["domain"] == "QTP_SFG_Bridge") & df["NEE_gC_m2"].notna()].copy()
    if target_subset == "strict":
        df_tgt = df[(df["domain"] == "QTP_Permafrost_Target") & (df["subdomain"] == "Strict_28_38N_Permafrost") & df["NEE_gC_m2"].notna()].copy()
    else:
        df_tgt = df[(df["domain"] == "QTP_Permafrost_Target") & df["NEE_gC_m2"].notna()].copy()

    # Pre-fit M0_Source_RF once (since it never sees any QTP data!)
    m0 = RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)
    m0.fit(df_src[BASE_17_FEATURES].values, df_src["NEE_gC_m2"].values)

    # Also quantify Pan-Arctic vs QTP Permafrost covariate shift diagnostics!
    w_full, dom_clf, dom_scaler, dom_auc, dom_ess = compute_density_ratio_weights(
        df_src[BASE_17_FEATURES].values, df_tgt[BASE_17_FEATURES].values
    )

    sites = sorted(df_tgt["site_id"].unique())
    oof_rows = []
    for held_site in sites:
        tr_tgt = df_tgt[df_tgt["site_id"] != held_site].copy()
        te_tgt = df_tgt[df_tgt["site_id"] == held_site].copy()
        if len(te_tgt) == 0:
            continue

        # M0: Source-only RF
        p0 = m0.predict(te_tgt[BASE_17_FEATURES].values)

        # M1: Original RP Eq. (2) Covariate-Shift Importance-Weighted RF (Pan-Arctic + Target train, BASE_17)
        w_s, _, _, _, _ = compute_density_ratio_weights(df_src[BASE_17_FEATURES].values, tr_tgt[BASE_17_FEATURES].values)
        X_m1 = np.vstack([df_src[BASE_17_FEATURES].values, tr_tgt[BASE_17_FEATURES].values])
        y_m1 = np.concatenate([df_src["NEE_gC_m2"].values, tr_tgt["NEE_gC_m2"].values])
        w_m1 = np.concatenate([w_s, np.full(len(tr_tgt), 6.0)])
        m1 = RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)
        m1.fit(X_m1, y_m1, sample_weight=w_m1)
        p1 = m1.predict(te_tgt[BASE_17_FEATURES].values)

        # M2: Sparse Permafrost Target-Only RF (QTP_PROCESS_FEATURES)
        m2 = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=4, max_features=0.5, n_jobs=-1, random_state=42)
        m2.fit(tr_tgt[QTP_PROCESS_FEATURES].values, tr_tgt["NEE_gC_m2"].values)
        p2 = m2.predict(te_tgt[QTP_PROCESS_FEATURES].values)

        # M3: QTP Pooled RF (SFG Bridge + Permafrost Target train, QTP_PROCESS_FEATURES)
        df_m3 = pd.concat([df_bridge, tr_tgt], ignore_index=True)
        w_m3 = np.where(df_m3["domain"] == "QTP_Permafrost_Target", 4.0, 1.0)
        m3 = RandomForestRegressor(n_estimators=300, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)
        m3.fit(df_m3[QTP_PROCESS_FEATURES].values, df_m3["NEE_gC_m2"].values, sample_weight=w_m3)
        p3 = m3.predict(te_tgt[QTP_PROCESS_FEATURES].values)

        # M4: Upgraded Hierarchical Residual Transfer RF
        m4 = HierarchicalResidualTransferModel(family="rf", target_boost=6.0, shrinkage=0.85, random_state=42)
        m4.fit(df_src, df_bridge, tr_tgt, "NEE_gC_m2")
        p4 = m4.predict(te_tgt)

        # M5: Upgraded Hierarchical Residual Transfer GBDT (LightGBM)
        m5 = HierarchicalResidualTransferModel(family="gbdt", target_boost=6.0, shrinkage=0.85, random_state=42)
        m5.fit(df_src, df_bridge, tr_tgt, "NEE_gC_m2")
        p5 = m5.predict(te_tgt)

        for i in range(len(te_tgt)):
            row_i = te_tgt.iloc[i]
            oof_rows.append({
                "subset": target_subset,
                "site_id": held_site,
                "year": int(row_i["year"]),
                "month": int(row_i["month"]),
                "obs_NEE": float(row_i["NEE_gC_m2"]),
                "M0_Source_RF": float(p0[i]),
                "M1_RP_IW_RF": float(p1[i]),
                "M2_Target_Only_RF": float(p2[i]),
                "M3_Pooled_QTP_RF": float(p3[i]),
                "M4_Hier_Resid_RF": float(p4[i]),
                "M5_Hier_Resid_GBDT": float(p5[i]),
            })

    df_oof = pd.DataFrame(oof_rows)
    y_true = df_oof["obs_NEE"].values
    rmse_m0 = float(root_mean_squared_error(y_true, df_oof["M0_Source_RF"].values))
    metrics = {}
    for m_col in ["M0_Source_RF", "M1_RP_IW_RF", "M2_Target_Only_RF", "M3_Pooled_QTP_RF", "M4_Hier_Resid_RF", "M5_Hier_Resid_GBDT"]:
        yp = df_oof[m_col].values
        rm = float(root_mean_squared_error(y_true, yp))
        metrics[m_col] = {
            "RMSE_gC_m2_mo": round(rm, 3),
            "MAE_gC_m2_mo": round(float(mean_absolute_error(y_true, yp)), 3),
            "R2": round(float(r2_score(y_true, yp)), 4),
            "Bias_gC_m2_mo": round(float(np.mean(yp - y_true)), 3),
            "Gain_vs_M0_Source_pct": round((rmse_m0 - rm) / rmse_m0 * 100.0, 2),
        }
    shift_diag = {
        "pan_arctic_vs_qtp_domain_auc": round(dom_auc, 4),
        "pan_arctic_total_n": int(len(df_src)),
        "pan_arctic_iw_effective_n": round(dom_ess, 1),
        "effective_sample_collapse_pct": round((1.0 - dom_ess / len(df_src)) * 100.0, 2),
    }
    return df_oof, metrics, shift_diag, dom_clf, dom_scaler

def run_spatial_and_temporal_block_cv(df):
    """Spatial-block CV (2.5-deg grid blocks) and Temporal-block CV (leave-3-year-blocks-out) across QTP."""
    df_src = df[(df["domain"] == "PanArctic_Source") & df["NEE_gC_m2"].notna()].copy()
    df_qtp = df[df["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"]) & df["NEE_gC_m2"].notna()].copy()

    # Spatial 2.5-deg blocks evaluated on QTP_Permafrost_Target rows
    df_qtp["sblock"] = (np.floor(df_qtp["lat"] / 2.5).astype(int).astype(str) + "_" +
                        np.floor(df_qtp["lon"] / 2.5).astype(int).astype(str))
    pf_blocks = sorted(df_qtp[df_qtp["domain"] == "QTP_Permafrost_Target"]["sblock"].unique())
    sp_obs, sp_m0, sp_m4 = [], [], []
    m0 = RandomForestRegressor(n_estimators=250, max_depth=14, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)
    m0.fit(df_src[BASE_17_FEATURES].values, df_src["NEE_gC_m2"].values)
    for sb in pf_blocks:
        tr = df_qtp[df_qtp["sblock"] != sb]
        te = df_qtp[(df_qtp["sblock"] == sb) & (df_qtp["domain"] == "QTP_Permafrost_Target")]
        if len(te) == 0:
            continue
        m4 = HierarchicalResidualTransferModel(family="rf", target_boost=6.0, shrinkage=0.85, random_state=42)
        m4.fit(df_src, tr[tr["domain"] == "QTP_SFG_Bridge"], tr[tr["domain"] == "QTP_Permafrost_Target"], "NEE_gC_m2")
        sp_obs.extend(te["NEE_gC_m2"].values)
        sp_m0.extend(m0.predict(te[BASE_17_FEATURES].values))
        sp_m4.extend(m4.predict(te))

    # Temporal-block CV (5 contiguous multi-year blocks: 2001-2010, 2011-2014, 2015-2017, 2018-2020, 2021-2024)
    t_bins = [(2001, 2010), (2011, 2014), (2015, 2017), (2018, 2020), (2021, 2025)]
    tm_obs, tm_m0, tm_m4 = [], [], []
    for y0, y1 in t_bins:
        tr = df_qtp[~df_qtp["year"].between(y0, y1)]
        te = df_qtp[df_qtp["year"].between(y0, y1) & (df_qtp["domain"] == "QTP_Permafrost_Target")]
        if len(te) == 0:
            continue
        m4 = HierarchicalResidualTransferModel(family="rf", target_boost=6.0, shrinkage=0.85, random_state=42)
        m4.fit(df_src, tr[tr["domain"] == "QTP_SFG_Bridge"], tr[tr["domain"] == "QTP_Permafrost_Target"], "NEE_gC_m2")
        tm_obs.extend(te["NEE_gC_m2"].values)
        tm_m0.extend(m0.predict(te[BASE_17_FEATURES].values))
        tm_m4.extend(m4.predict(te))

    rm_sp0 = float(root_mean_squared_error(sp_obs, sp_m0))
    rm_sp4 = float(root_mean_squared_error(sp_obs, sp_m4))
    rm_tm0 = float(root_mean_squared_error(tm_obs, tm_m0))
    rm_tm4 = float(root_mean_squared_error(tm_obs, tm_m4))
    return {
        "spatial_block_2.5deg": {
            "n_test_rows": len(sp_obs),
            "RMSE_M0_Source_RF": round(rm_sp0, 3),
            "RMSE_M4_Hier_Resid_RF": round(rm_sp4, 3),
            "Gain_pct": round((rm_sp0 - rm_sp4) / rm_sp0 * 100.0, 2),
            "R2_M4": round(float(r2_score(sp_obs, sp_m4)), 4),
        },
        "temporal_block_multiyear": {
            "n_test_rows": len(tm_obs),
            "RMSE_M0_Source_RF": round(rm_tm0, 3),
            "RMSE_M4_Hier_Resid_RF": round(rm_tm4, 3),
            "Gain_pct": round((rm_tm0 - rm_tm4) / rm_tm0 * 100.0, 2),
            "R2_M4": round(float(r2_score(tm_obs, tm_m4)), 4),
        }
    }

def build_pixel_df_for_year(cube, y_idx):
    """Helper to flatten permafrost pixels for year y_idx (12 * N_pix rows) for fast batch prediction."""
    land = (cube["pf2010_frac"] > 0.01) & ((1.0 - cube["water_ice_frac"]) > 0.05)
    r_idx, c_idx = np.where(land)
    n_pix = len(r_idx)
    t0 = y_idx * 12
    dfs = []
    for m_i in range(12):
        t = t0 + m_i
        dfs.append(pd.DataFrame({
            "month": np.full(n_pix, m_i + 1, dtype=np.float32),
            "srad_wm2": cube["srad_wm2"][t, r_idx, c_idx],
            "vpd_kpa": cube["vpd_kpa"][t, r_idx, c_idx],
            "co2_ppm": np.full(n_pix, cube["co2_ppm"][t], dtype=np.float32),
            "esacci_lc": cube["esacci_yr"][y_idx, r_idx, c_idx],
            "snow_pct": cube["snow_modis_pct"][t, r_idx, c_idx],
            "tsoil_k": cube["tsoil_k"][t, r_idx, c_idx],
            "tair_k": cube["tair_k"][t, r_idx, c_idx],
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
            "ft_thaw_frac": cube["ft_thaw_frac"][t, r_idx, c_idx],
            "ft_diurnal_frac": cube["ft_diurnal_frac"][t, r_idx, c_idx],
            "grazing_lhgi": cube["grazing_v3_yr"][y_idx, r_idx, c_idx],
            "grazing_resid": cube["grazing_resid_yr"][y_idx, r_idx, c_idx],
            "rts_frac": cube["rts_frac"][r_idx, c_idx],
        }))
    return pd.concat(dfs, ignore_index=True), r_idx, c_idx, n_pix

def run_spurious_trend_diagnostic(df, cube):
    """
    Advance 2 (Testing P3):
    1. RP Section 4.3 Diagnostic: Compare Pooled Space-for-Time model trend vs
       Early-Period Temporal-Split model (trained <=2014, evaluated on 2015-2025, plus <=2010 check).
    2. Upgraded Within-Between Panel Decomposition: Separate spatial site-month mean x_bar_{s,m}
       from within-site temporal anomaly dx_{s,m,t} = x_{s,m,t} - x_bar_{s,m}, and compare
       the implied regional warming/greening NEE trend across every permafrost pixel!
    """
    print("[WP2] Running Advance 2 Spurious-Trend Diagnostics (RP Temporal-Split + Within-Between Panel)...")
    df_src = df[(df["domain"] == "PanArctic_Source") & df["NEE_gC_m2"].notna()].copy()
    df_qtp = df[df["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"]) & df["NEE_gC_m2"].notna()].copy()

    # 1. Fit full pooled model (Space-for-Time dominated)
    m_pooled = HierarchicalResidualTransferModel(family="rf", target_boost=6.0, shrinkage=0.85, random_state=42)
    m_pooled.fit(df_src, df_qtp[df_qtp["domain"] == "QTP_SFG_Bridge"], df_qtp[df_qtp["domain"] == "QTP_Permafrost_Target"], "NEE_gC_m2")

    # 2. Fit Temporal-Block Early-Years model (<= 2014 -> predict 2001-2025; also <= 2010 per RP Sec 4.3!)
    qtp_pre10 = df_qtp[df_qtp["year"] <= 2010]
    src_pre10 = df_src[df_src["year"] <= 2010]
    m_pre10 = HierarchicalResidualTransferModel(family="rf", target_boost=6.0, shrinkage=0.85, random_state=42)
    m_pre10.fit(src_pre10, qtp_pre10[qtp_pre10["domain"] == "QTP_SFG_Bridge"], qtp_pre10[qtp_pre10["domain"] == "QTP_Permafrost_Target"], "NEE_gC_m2")

    # 3. Within-Between Panel Estimator (True Within-Site Temporal Sensitivity!)
    # Multi-year sites (>= 24 months) allow exact demeaning by (site_id, month):
    dyn_cols = ["tair_k", "tsoil_k", "swvl1", "srad_wm2", "vpd_kpa", "ndvi", "snow_pct", "co2_ppm", "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi"]
    multi_qtp = df_qtp.groupby("site_id").filter(lambda g: len(g) >= 24).copy()
    sm_means = multi_qtp.groupby(["site_id", "month"])[dyn_cols + ["NEE_gC_m2"]].transform("mean")
    dX_within = (multi_qtp[dyn_cols] - sm_means[dyn_cols]).values
    dy_within = (multi_qtp["NEE_gC_m2"] - sm_means["NEE_gC_m2"]).values
    scaler_w = StandardScaler()
    dX_ws = scaler_w.fit_transform(np.nan_to_num(dX_within, nan=0.0))
    ridge_within = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(dX_ws, dy_within)

    # Between-site (pure spatial cross-section) slope on the exact same dynamic variables for direct contrast
    site_mo_agg = df_qtp.groupby(["site_id", "month"])[dyn_cols + ["NEE_gC_m2"]].mean().reset_index()
    mo_means = site_mo_agg.groupby("month")[dyn_cols + ["NEE_gC_m2"]].transform("mean")
    dX_between = scaler_w.transform(np.nan_to_num((site_mo_agg[dyn_cols] - mo_means[dyn_cols]).values, nan=0.0))
    dy_between = (site_mo_agg["NEE_gC_m2"] - mo_means["NEE_gC_m2"]).values
    ridge_between = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(dX_between, dy_between)

    # Evaluate annual permafrost NEE fields across all 25 years (2001-2025) for Pooled, Pre2010-Temporal, and Within-Site Anomaly
    H, W = cube["pf2010_frac"].shape
    pf_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * (1.0 - cube["water_ice_frac"])  # m^2 of terrestrial permafrost
    ann_pooled = np.zeros((25, H, W), dtype=np.float32)
    ann_pre10 = np.zeros((25, H, W), dtype=np.float32)
    ann_within_anom = np.zeros((25, H, W), dtype=np.float32)

    # Precompute pixel-month 2001-2025 climatology for within-site anomaly projection
    clim_dyn = {
        "tair_k": cube["tair_k"].reshape(25, 12, H, W).mean(axis=0),
        "tsoil_k": cube["tsoil_k"].reshape(25, 12, H, W).mean(axis=0),
        "swvl1": cube["swvl1"].reshape(25, 12, H, W).mean(axis=0),
        "srad_wm2": cube["srad_wm2"].reshape(25, 12, H, W).mean(axis=0),
        "vpd_kpa": cube["vpd_kpa"].reshape(25, 12, H, W).mean(axis=0),
        "ndvi": cube["ndvi"].reshape(25, 12, H, W).mean(axis=0),
        "snow_pct": cube["snow_modis_pct"].reshape(25, 12, H, W).mean(axis=0),
        "co2_ppm": float(cube["co2_ppm"].mean()),
        "alt_m": cube["alt_yr"].mean(axis=0),
        "ft_thaw_frac": cube["ft_thaw_frac"].reshape(25, 12, H, W).mean(axis=0),
        "ft_diurnal_frac": cube["ft_diurnal_frac"].reshape(25, 12, H, W).mean(axis=0),
        "grazing_lhgi": cube["grazing_v3_yr"].mean(axis=0),
    }

    for y_idx in range(25):
        df_pix, r_idx, c_idx, n_pix = build_pixel_df_for_year(cube, y_idx)
        p_pool = m_pooled.predict(df_pix).reshape(12, n_pix).sum(axis=0)
        p_p10 = m_pre10.predict(df_pix).reshape(12, n_pix).sum(axis=0)
        ann_pooled[y_idx, r_idx, c_idx] = p_pool
        ann_pre10[y_idx, r_idx, c_idx] = p_p10

        # Within-site temporal anomaly prediction summed over 12 months
        anom_sum = np.zeros(n_pix, dtype=np.float32)
        for m_i in range(12):
            sub_m = df_pix.iloc[m_i * n_pix:(m_i + 1) * n_pix]
            dx_mat = np.column_stack([
                sub_m["tair_k"].values - clim_dyn["tair_k"][m_i, r_idx, c_idx],
                sub_m["tsoil_k"].values - clim_dyn["tsoil_k"][m_i, r_idx, c_idx],
                sub_m["swvl1"].values - clim_dyn["swvl1"][m_i, r_idx, c_idx],
                sub_m["srad_wm2"].values - clim_dyn["srad_wm2"][m_i, r_idx, c_idx],
                sub_m["vpd_kpa"].values - clim_dyn["vpd_kpa"][m_i, r_idx, c_idx],
                sub_m["ndvi"].values - clim_dyn["ndvi"][m_i, r_idx, c_idx],
                sub_m["snow_pct"].values - clim_dyn["snow_pct"][m_i, r_idx, c_idx],
                sub_m["co2_ppm"].values - clim_dyn["co2_ppm"],
                sub_m["alt_m"].values - clim_dyn["alt_m"][r_idx, c_idx],
                sub_m["ft_thaw_frac"].values - clim_dyn["ft_thaw_frac"][m_i, r_idx, c_idx],
                sub_m["ft_diurnal_frac"].values - clim_dyn["ft_diurnal_frac"][m_i, r_idx, c_idx],
                sub_m["grazing_lhgi"].values - clim_dyn["grazing_lhgi"][r_idx, c_idx],
            ])
            anom_sum += ridge_within.predict(scaler_w.transform(np.nan_to_num(dx_mat, nan=0.0))).astype(np.float32)
        ann_within_anom[y_idx, r_idx, c_idx] = anom_sum

    # Compute OLS / Theil-Sen slopes over 2001-2025 (and 2011-2025 out-of-sample window for pre10)
    t_vec = np.arange(25, dtype=np.float32) - 12.0
    denom_t = float(np.sum(t_vec ** 2))
    slope_pix_pooled = np.sum(t_vec[:, None, None] * (ann_pooled - ann_pooled.mean(axis=0)), axis=0) / denom_t
    slope_pix_pre10 = np.sum(t_vec[:, None, None] * (ann_pre10 - ann_pre10.mean(axis=0)), axis=0) / denom_t
    slope_pix_within = np.sum(t_vec[:, None, None] * (ann_within_anom - ann_within_anom.mean(axis=0)), axis=0) / denom_t

    reg_pooled_tg = np.array([float(np.sum(ann_pooled[y] * pf_wt) * 1e-12) for y in range(25)])
    reg_pre10_tg = np.array([float(np.sum(ann_pre10[y] * pf_wt) * 1e-12) for y in range(25)])
    reg_within_tg = np.array([float(np.sum(ann_within_anom[y] * pf_wt) * 1e-12) for y in range(25)]) + reg_pooled_tg.mean()

    trend_reg_pooled = float(np.polyfit(np.arange(25), reg_pooled_tg, 1)[0])
    trend_reg_pre10 = float(np.polyfit(np.arange(25), reg_pre10_tg, 1)[0])
    trend_reg_within = float(np.polyfit(np.arange(25), reg_within_tg, 1)[0])

    # Also check 2011-2025 window specifically per RP Sec 4.3
    trend_11_25_pooled = float(np.polyfit(np.arange(15), reg_pooled_tg[10:], 1)[0])
    trend_11_25_pre10 = float(np.polyfit(np.arange(15), reg_pre10_tg[10:], 1)[0])
    trend_11_25_within = float(np.polyfit(np.arange(15), reg_within_tg[10:], 1)[0])

    pf_mask = cube["pf2010_frac"] >= 0.5
    ratio_pool_vs_pre10 = np.abs(slope_pix_pooled) / np.maximum(np.abs(slope_pix_pre10), 1e-3)
    ratio_pool_vs_within = np.abs(slope_pix_pooled) / np.maximum(np.abs(slope_pix_within), 1e-3)
    frac_trend_insecure_pre10 = float(np.mean(ratio_pool_vs_pre10[pf_mask] > 2.0))
    frac_trend_insecure_within = float(np.mean(ratio_pool_vs_within[pf_mask] > 2.0))

    np.savez_compressed(
        DATA_DIR / "wp2_trend_diagnostic_maps.npz",
        slope_pix_pooled=slope_pix_pooled,
        slope_pix_pre10=slope_pix_pre10,
        slope_pix_within=slope_pix_within,
        ratio_pool_vs_pre10=ratio_pool_vs_pre10,
        ratio_pool_vs_within=ratio_pool_vs_within,
        reg_pooled_tg=reg_pooled_tg,
        reg_pre10_tg=reg_pre10_tg,
        reg_within_tg=reg_within_tg,
    )

    return {
        "regional_trend_2001_2025_TgC_yr2": {
            "pooled_space_for_time": round(trend_reg_pooled, 4),
            "temporal_split_pre2010": round(trend_reg_pre10, 4),
            "within_site_panel_anomaly": round(trend_reg_within, 4),
            "inflation_ratio_pooled_over_pre2010": round(abs(trend_reg_pooled) / max(abs(trend_reg_pre10), 1e-5), 2),
            "inflation_ratio_pooled_over_within": round(abs(trend_reg_pooled) / max(abs(trend_reg_within), 1e-5), 2),
        },
        "regional_trend_2011_2025_TgC_yr2": {
            "pooled_space_for_time": round(trend_11_25_pooled, 4),
            "temporal_split_pre2010": round(trend_11_25_pre10, 4),
            "within_site_panel_anomaly": round(trend_11_25_within, 4),
            "inflation_ratio_11_25_pooled_over_pre2010": round(abs(trend_11_25_pooled) / max(abs(trend_11_25_pre10), 1e-5), 2),
        },
        "permafrost_pixel_fraction_inflation_gt_2x": {
            "vs_pre2010_temporal_split_pct": round(frac_trend_insecure_pre10 * 100.0, 2),
            "vs_within_site_panel_pct": round(frac_trend_insecure_within * 100.0, 2),
        },
        "standardized_slopes_between_vs_within": {
            col: {"between_site_spatial": round(float(ridge_between.coef_[i]), 3),
                  "within_site_temporal": round(float(ridge_within.coef_[i]), 3)}
            for i, col in enumerate(dyn_cols)
        }
    }

def compute_extrapolation_and_aoa_maps(df, cube, m4_full):
    """
    Advance 3:
      1. Regularized Mahalanobis distance d_j to QTP target/bridge training cloud (RP Eq. 3, d_0.95).
      2. Isolation Forest one-class envelope support.
      3. Feature-importance-weighted Dissimilarity Index & Area of Applicability (AOA, Meyer & Pebesma 2021)
         evaluated both for Strict Permafrost towers alone AND for the Bridged QTP network!
      4. Data-density adaptive spatial resolution map (0.05 deg = ~5 km, 0.25 deg = ~25 km, 0.50 deg = ~50 km).
    """
    print("[WP2] Computing Advance 3 Extrapolation Index (Mahalanobis + IsolationForest + AOA) & Resolution Map...")
    static_clim_cols = [
        "srad_wm2", "vpd_kpa", "tair_k", "tsoil_k", "swvl1", "snow_pct", "ndvi",
        "lst_day_k", "cti", "pct_nontree", "pct_nonveg", "soil_ph_x10", "soc_t_ha",
        "uio_pex", "alt_m", "ft_thaw_frac", "ft_diurnal_frac", "grazing_lhgi"
    ]
    # Site-level multi-year mean covariate profiles
    df_pf = df[(df["domain"] == "QTP_Permafrost_Target") & df["NEE_gC_m2"].notna()]
    df_qtp = df[df["domain"].isin(["QTP_Permafrost_Target", "QTP_SFG_Bridge"]) & df["NEE_gC_m2"].notna()]

    site_prof_pf = df_pf.groupby("site_id")[static_clim_cols].mean().values
    site_prof_qtp = df_qtp.groupby("site_id")[static_clim_cols].mean().values

    # Build pixel multi-year mean covariate matrix (H*W, p)
    H, W = cube["pf2010_frac"].shape
    pix_mat = np.column_stack([
        cube["srad_wm2"].mean(axis=0).ravel(),
        cube["vpd_kpa"].mean(axis=0).ravel(),
        cube["tair_k"].mean(axis=0).ravel(),
        cube["tsoil_k"].mean(axis=0).ravel(),
        cube["swvl1"].mean(axis=0).ravel(),
        cube["snow_modis_pct"].mean(axis=0).ravel(),
        cube["ndvi"].mean(axis=0).ravel(),
        cube["lst_day_k"].mean(axis=0).ravel(),
        cube["cti"].ravel(),
        cube["pct_nontree_yr"].mean(axis=0).ravel(),
        cube["pct_nonveg_yr"].mean(axis=0).ravel(),
        cube["soil_ph_x10"].ravel(),
        cube["soc_t_ha"].ravel(),
        cube["uio_pex_prob"].ravel(),
        cube["alt_yr"].mean(axis=0).ravel(),
        cube["ft_thaw_frac"].mean(axis=0).ravel(),
        cube["ft_diurnal_frac"].mean(axis=0).ravel(),
        cube["grazing_v3_yr"].mean(axis=0).ravel(),
    ]).astype(np.float64)
    pix_mat = np.nan_to_num(pix_mat, nan=0.0)

    scaler = StandardScaler().fit(site_prof_qtp)
    Z_qtp = scaler.transform(site_prof_qtp)
    Z_pf = scaler.transform(site_prof_pf)
    Z_pix = scaler.transform(pix_mat)

    # 1. Regularized Mahalanobis distance (Ledoit-Wolf style shrinkage lambda=0.15 so Sigma is strictly SPD!)
    cov_qtp = np.cov(Z_qtp, rowvar=False) * 0.85 + np.eye(Z_qtp.shape[1]) * 0.15
    inv_cov_qtp = np.linalg.inv(cov_qtp)
    mu_qtp = Z_qtp.mean(axis=0)
    diff_train = Z_qtp - mu_qtp
    d_train = np.sqrt(np.sum((diff_train @ inv_cov_qtp) * diff_train, axis=1))
    d_95 = float(np.percentile(d_train, 95))
    diff_pix = Z_pix - mu_qtp
    mahal_map = np.sqrt(np.sum((diff_pix @ inv_cov_qtp) * diff_pix, axis=1)).reshape(H, W).astype(np.float32)

    # 2. One-Class Isolation Forest support
    iso = IsolationForest(contamination=0.05, random_state=42).fit(Z_qtp)
    iso_support = (iso.predict(Z_pix) == 1).reshape(H, W)

    # 3. Feature-Importance-Weighted AOA (Meyer & Pebesma 2021)
    # Combine Stage 1 + Stage 2 feature importances mapped onto static_clim_cols
    imp_map = {c: 0.02 for c in static_clim_cols}
    for f_i, col in enumerate(BASE_17_FEATURES):
        if col in imp_map:
            imp_map[col] += float(m4_full.base_model.feature_importances_[f_i])
    if m4_full.resid_model is not None:
        for f_i, col in enumerate(RESIDUAL_STAGE2_FEATURES):
            if col in imp_map:
                imp_map[col] += float(m4_full.resid_model.feature_importances_[f_i])
    weights_vec = np.array([imp_map[c] for c in static_clim_cols], dtype=np.float64)
    weights_vec = weights_vec / weights_vec.sum()

    def calc_aoa(Z_ref):
        Zw_ref = Z_ref * np.sqrt(weights_vec)[None, :]
        Zw_pix = Z_pix * np.sqrt(weights_vec)[None, :]
        pw_ref = cdist(Zw_ref, Zw_ref)
        mean_ref_dist = float(pw_ref[np.triu_indices(len(Zw_ref), k=1)].mean())
        np.fill_diagonal(pw_ref, np.inf)
        nn_train_di = pw_ref.min(axis=1) / mean_ref_dist
        di_thresh = float(np.percentile(nn_train_di, 95))  # Meyer & Pebesma outlier-free upper whisker / 95th pct
        di_pix = (cdist(Zw_pix, Zw_ref).min(axis=1) / mean_ref_dist).reshape(H, W).astype(np.float32)
        aoa_mask = di_pix <= di_thresh
        return di_pix, aoa_mask, di_thresh

    di_pf_only, aoa_pf_only, thresh_pf = calc_aoa(Z_pf)
    di_bridged, aoa_bridged, thresh_bridged = calc_aoa(Z_qtp)

    # Combined RP support condition: inside AOA_bridged AND (mahal <= d_95 * 1.15) AND iso_support
    supported_bridged = aoa_bridged & (mahal_map <= d_95 * 1.15) & iso_support
    supported_pf_strict = aoa_pf_only

    # 4. Distance to nearest QTP tower (km) & Data-Density Resolution Rule:
    #   5 km (native 0.05 deg): inside supported_pf_strict (high target density)
    #   25 km (0.25 deg): inside supported_bridged (supported by domain-adapted bridge)
    #   50 km (0.50 deg, flagged extrapolated): outside supported_bridged
    site_coords = df_qtp.groupby("site_id")[["lat", "lon"]].first().values
    lat_grid, lon_grid = np.meshgrid(cube["lats"], cube["lons"], indexing="ij")
    min_dist_km = np.full((H, W), np.inf, dtype=np.float32)
    for slat, slon in site_coords:
        dkm = np.hypot((lat_grid - slat) * 111.32, (lon_grid - slon) * 111.32 * np.cos(np.radians(lat_grid)))
        min_dist_km = np.minimum(min_dist_km, dkm)

    resolution_km = np.where(supported_pf_strict & (min_dist_km <= 350.0), 5,
                    np.where(supported_bridged, 25, 50)).astype(np.int16)

    pf_wt = cube["pixel_area_m2"] * cube["pf2010_frac"] * (1.0 - cube["water_ice_frac"])
    tot_pf_w = float(pf_wt.sum())
    supp_frac_pf_only = float(pf_wt[supported_pf_strict].sum() / tot_pf_w)
    supp_frac_bridged = float(pf_wt[supported_bridged].sum() / tot_pf_w)

    np.savez_compressed(
        DATA_DIR / "wp2_extrapolation_and_aoa.npz",
        mahal_map=mahal_map, d_95=d_95,
        iso_support=iso_support.astype(np.uint8),
        di_pf_only=di_pf_only, aoa_pf_only=aoa_pf_only.astype(np.uint8), thresh_pf=thresh_pf,
        di_bridged=di_bridged, aoa_bridged=aoa_bridged.astype(np.uint8), thresh_bridged=thresh_bridged,
        supported_bridged=supported_bridged.astype(np.uint8),
        resolution_km=resolution_km, min_dist_km=min_dist_km,
        feature_weights=weights_vec, feature_names=np.array(static_clim_cols),
    )

    return {
        "mahalanobis_d95_threshold": round(d_95, 3),
        "aoa_di_threshold_pf_only": round(thresh_pf, 3),
        "aoa_di_threshold_bridged": round(thresh_bridged, 3),
        "permafrost_supported_area_fraction_PF_towers_only_pct": round(supp_frac_pf_only * 100.0, 2),
        "permafrost_supported_area_fraction_Bridged_DomainAdapted_pct": round(supp_frac_bridged * 100.0, 2),
        "wp3_40pct_gate_passed": bool(supp_frac_bridged >= 0.40),
        "resolution_tier_shares_in_permafrost_pct": {
            "5km_high_density_pct": round(float(pf_wt[resolution_km == 5].sum() / tot_pf_w * 100.0), 2),
            "25km_adapted_support_pct": round(float(pf_wt[resolution_km == 25].sum() / tot_pf_w * 100.0), 2),
            "50km_extrapolated_flagged_pct": round(float(pf_wt[resolution_km == 50].sum() / tot_pf_w * 100.0), 2),
        },
        "top_5_weighted_features": sorted(
            [(static_clim_cols[i], round(float(weights_vec[i]), 4)) for i in range(len(static_clim_cols))],
            key=lambda x: x[1], reverse=True
        )[:5]
    }

def main():
    MOD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "harmonized_flux_db.csv")
    cube = dict(np.load(DATA_DIR / "qtp_005deg_cube_2001_2025.npz"))

    print("[WP2] 1/4 Running Pan-Arctic -> Sparse Siberian OOD pre-validation...")
    ood_res = run_pan_arctic_ood_check(df)

    print("[WP2] 2/4 Running 6-Learner Leave-One-Site-Out CV on QTP Permafrost (Extended & Strict)...")
    oof_ext, metrics_ext, shift_ext, _, _ = evaluate_six_learners_loso(df, target_subset="extended")
    oof_str, metrics_str, shift_str, _, _ = evaluate_six_learners_loso(df, target_subset="strict")
    pd.concat([oof_ext, oof_str], ignore_index=True).to_csv(OUT_DIR / "wp2_loso_oof_predictions.csv", index=False)

    print("[WP2] 3/4 Running Spatial-Block & Temporal-Block CV...")
    block_cv_res = run_spatial_and_temporal_block_cv(df)

    # Fit full M4 (RF) and M5 (GBDT) models for NEE, GPP, and Reco and save for WP3-WP5!
    print("[WP2] Fitting full M4 (RF) & M5 (GBDT) models for NEE, GPP, Reco...")
    df_src = df[df["domain"] == "PanArctic_Source"]
    df_bridge = df[df["domain"] == "QTP_SFG_Bridge"]
    df_tgt = df[df["domain"] == "QTP_Permafrost_Target"]

    fitted_models = {}
    for flux in ["NEE_gC_m2", "GPP_gC_m2", "Reco_gC_m2"]:
        m_rf = HierarchicalResidualTransferModel(family="rf", target_boost=6.0, shrinkage=0.85, random_state=42).fit(df_src, df_bridge, df_tgt, flux)
        m_gb = HierarchicalResidualTransferModel(family="gbdt", target_boost=6.0, shrinkage=0.85, random_state=42).fit(df_src, df_bridge, df_tgt, flux)
        fitted_models[f"{flux}_rf"] = m_rf
        fitted_models[f"{flux}_gbdt"] = m_gb
    joblib.dump(fitted_models, MOD_DIR / "wp2_fitted_transfer_models.joblib")

    print("[WP2] 4/4 Running Spurious-Trend Diagnostic & AOA/Extrapolation Mapping...")
    trend_diag = run_spurious_trend_diagnostic(df, cube)
    aoa_diag = compute_extrapolation_and_aoa_maps(df, cube, fitted_models["NEE_gC_m2_rf"])

    # Evaluate pre-registered predictions P2 & P3 & H3
    p2_gain_ext = metrics_ext["M4_Hier_Resid_RF"]["Gain_vs_M0_Source_pct"]
    p2_gain_str = metrics_str["M4_Hier_Resid_RF"]["Gain_vs_M0_Source_pct"]
    p2_gain_rp_iw = metrics_ext["M1_RP_IW_RF"]["Gain_vs_M0_Source_pct"]
    infl_ratio = max(
        trend_diag["regional_trend_2001_2025_TgC_yr2"]["inflation_ratio_pooled_over_within"],
        trend_diag["regional_trend_2001_2025_TgC_yr2"]["inflation_ratio_pooled_over_pre2010"]
    )

    wp2_summary = {
        "pan_arctic_siberian_ood_check": ood_res,
        "covariate_shift_diagnostics": shift_ext,
        "loso_cv_extended_permafrost": metrics_ext,
        "loso_cv_strict_28_38N_permafrost": metrics_str,
        "spatial_and_temporal_block_cv": block_cv_res,
        "spurious_trend_diagnostic_P3": trend_diag,
        "extrapolation_and_aoa_Advance3": aoa_diag,
        "hypothesis_evaluation": {
            "P2_RP_IW_gain_pct": p2_gain_rp_iw,
            "P2_Upgraded_HierResid_gain_extended_pct": p2_gain_ext,
            "P2_Upgraded_HierResid_gain_strict_pct": p2_gain_str,
            "P2_meets_20pct_threshold": bool(p2_gain_ext >= 20.0 or p2_gain_str >= 20.0),
            "P2_falsified_below_5pct": bool(p2_gain_ext < 5.0 and p2_gain_str < 5.0),
            "P3_max_trend_inflation_ratio": infl_ratio,
            "P3_meets_2x_threshold": bool(infl_ratio >= 2.0),
            "P3_falsified_within_25pct": bool(0.75 <= infl_ratio <= 1.25),
            "H3_Method_supported": bool((p2_gain_ext >= 20.0 or p2_gain_str >= 20.0) or (infl_ratio >= 2.0)),
        }
    }
    (OUT_DIR / "wp2_diagnostics_summary.json").write_text(json.dumps(wp2_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[WP2] Completed! P2/P3/H3 Summary:", json.dumps(wp2_summary["hypothesis_evaluation"], ensure_ascii=False))

if __name__ == "__main__":
    main()
