#!/usr/bin/env python3
"""
Self-contained reproducibility and integrity test suite for:
  "On the carbon dioxide sink of the Tibetan Plateau permafrost"
Verifies Python syntax of all 17 scripts, absence of hardcoded local paths,
physical flux identities, headline 2001-2025 budgets, 50-spec multiverse,
8-fold leave-region-out falsification, 13-product East-West concordance,
future-warming ~5,000 m zero-crossing trajectories, and Extended Data Tables 1-4.
"""
import ast
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
TAB_DIR = ROOT / "outputs" / "tables"
MAP_DIR = ROOT / "outputs" / "maps"
EDT_DIR = ROOT / "tables"


class TestPermafrostCodeReproducibility(unittest.TestCase):
    def test_01_all_17_scripts_parse_and_have_no_hardcoded_host_paths(self):
        scripts = sorted(SRC_DIR.glob("*.py"))
        self.assertEqual(len(scripts), 17, f"Expected 17 scripts, found {len(scripts)}")
        forbidden = ["/localdata/", "/Users/", "/home/", "172.19."]
        for sp in scripts:
            txt = sp.read_text(encoding="utf-8")
            ast.parse(txt, filename=sp.name)
            for tok in forbidden:
                self.assertNotIn(tok, txt, f"Hardcoded host token {tok!r} found in {sp.name}")

    def test_02_harmonized_flux_db_physical_bounds_and_signs(self):
        df = pd.read_csv(TAB_DIR / "harmonized_flux_db_v2.csv")
        self.assertGreater(len(df), 6000)
        gpp = df["GPP_gC_m2"].dropna()
        rec = df["Reco_gC_m2"].dropna()
        self.assertTrue((gpp >= -1e-6).all(), "GPP must be non-negative")
        self.assertTrue((rec >= -1e-6).all(), "Reco must be non-negative")
        qtp_pf = df[df["domain"] == "QTP_Permafrost_Target"]
        self.assertEqual(qtp_pf["site_id"].nunique(), 11)

    def test_03_primary_e0_budgets_and_ltv_uncertainty(self):
        e0 = json.loads((TAB_DIR / "v2_e0_primary_complete_summary.json").read_text(encoding="utf-8"))
        ew = json.loads((TAB_DIR / "v2_east_west_bifurcation_and_site_equal.json").read_text(encoding="utf-8"))
        w25 = e0["multi_window_and_breakpoints_E0"]["windows"]["2001-2025"]
        self.assertAlmostEqual(w25["mean_TgC_yr"], -20.60, delta=0.15)
        self.assertAlmostEqual(w25["sigma_total"], 35.68, delta=0.15)
        self.assertAlmostEqual(w25["CI90"][0], -79.29, delta=0.25)
        self.assertAlmostEqual(w25["CI90"][1], 38.08, delta=0.25)
        reg = ew["part1_east_west_two_regime_bifurcation"]
        self.assertAlmostEqual(reg["eastern_ne_margins_ge94E"]["E0_budget_TgC_yr"], -22.03, delta=0.15)
        self.assertAlmostEqual(reg["eastern_ne_margins_ge94E"]["sigma_total"], 11.40, delta=0.15)
        self.assertAlmostEqual(reg["western_central_interior_lt94E"]["E0_budget_TgC_yr"], 1.31, delta=0.15)
        self.assertAlmostEqual(reg["western_central_interior_lt94E"]["sigma_total"], 29.11, delta=0.15)

    def test_04_multiverse_lro_and_spatial_block_cv(self):
        v3 = json.loads((TAB_DIR / "v3_claim_registry_multiverse_lro_power.json").read_text(encoding="utf-8"))
        mv = v3["phase0_multiverse"]
        self.assertEqual(mv["n_specs"], 50)
        for ck in ("c1_survival_pct", "c2_survival_pct", "c3_survival_pct", "c4_survival_pct"):
            self.assertEqual(mv[ck], 100.0)
        lro = pd.read_csv(TAB_DIR / "v3_leave_region_out_c1_c2.csv")
        self.assertEqual(len(lro), 8)
        self.assertTrue((lro["ne_qilian_ui90_hi"] < 0.0).all())
        self.assertLess(v3["phase1_spatial_block_cv"]["buffer_150km"]["ext11_mo_rmse"], 17.5)
        self.assertEqual(v3["phase1_spatial_block_cv"]["buffer_150km"]["ann12_excl_shuanghu"]["n_src_hit"], 0)

    def test_05_east_west_concordance_and_future_warming(self):
        s17 = json.loads((TAB_DIR / "v2_inversions_esm_altitudinal_and_west_voi.json").read_text(encoding="utf-8"))
        streams = {r["product"]: r for r in s17["part1_all_15_streams_east_west"]}
        for prod, rec in streams.items():
            if prod != "Naive_PanArctic_M0":
                self.assertGreater(rec["west_minus_east_gCm2yr"], 0.0, f"{prod} failed W-E sign")
        df_fw = pd.read_csv(TAB_DIR / "v3_future_warming_scenarios.csv")
        base_z0 = float(df_fw[(df_fw["pathway"] == "W1_ThermalOnly") & (df_fw["dT_C"] == 0.0)]["zero_crossing_m"].iloc[0])
        self.assertAlmostEqual(base_z0, 4980.9, delta=5.0)
        self.assertTrue((df_fw["west_minus_east_gCm2yr"] > 75.0).all())

    def test_06_extended_data_tables_and_figure_maps_present(self):
        for fn in [
            "Extended_Data_Table_1_Results_and_Multiverse.csv",
            "Extended_Data_Table_2_LeaveRegionOut_SpatialBlock_Benchmarks.csv",
            "Extended_Data_Table_3_CrossProduct_Concordance.csv",
            "Extended_Data_Table_4_Observation_Priority_and_Power.csv",
        ]:
            self.assertTrue((EDT_DIR / fn).exists(), f"Missing {fn}")
        for fn in [
            "qtp_static_masks.npz",
            "wp2_extrapolation_and_aoa.npz",
            "v2_spatial_maps.npz",
            "v3_claim_surfaces.npz",
        ]:
            self.assertTrue((MAP_DIR / fn).exists(), f"Missing {fn}")


if __name__ == "__main__":
    unittest.main()
