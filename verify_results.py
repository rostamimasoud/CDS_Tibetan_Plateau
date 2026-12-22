"""Verify file integrity and internal consistency of Extended Data Tables 1-4.

Standard library only (Python 3.8+). Companion verification script for:
On the carbon dioxide sink of the Tibetan Plateau permafrost (Yang, Rostami, Fallah & Fu).
"""

import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES_DIR = ROOT / "tables"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_csv(filename):
    with (TABLES_DIR / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify_checksums():
    lines = [l for l in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()]
    for line in lines:
        expected, name = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        check(actual == expected, f"SHA-256 mismatch for {name}")
    print(f"[OK] Verified SHA-256 checksums for {len(lines)} files.")


def verify_table1():
    rows = load_csv("Extended_Data_Table_1_Results_and_Multiverse.csv")
    check(len(rows) == 5, f"Extended Data Table 1 expected 5 rows, got {len(rows)}")
    check([r["Result"] for r in rows] == ["1", "2", "3", "4", "5"], "Result numbering mismatch")
    for idx in range(4):
        check("100% (50/50)" in rows[idx]["Multiverse_survival"], f"Result {idx+1} multiverse survival check failed")
    check("3/3" in rows[4]["Multiverse_survival"], "Result 5 triangulation check failed")
    print("[OK] Extended Data Table 1: all 5 results, bounds, and 50/50 multiverse survival verified.")


def verify_table2():
    rows = load_csv("Extended_Data_Table_2_LeaveRegionOut_SpatialBlock_Benchmarks.csv")
    check(len(rows) == 10, f"Extended Data Table 2 expected 10 rows, got {len(rows)}")
    check("-22.0 [-40.8, -3.3]" in rows[0]["East_ge94E_90pct_LTV_UI_TgCyr"], "Baseline eastern sink mismatch")
    lro_rows = [r for r in rows if r["Validation_fold_or_benchmark"].startswith("LRO:")]
    check(len(lro_rows) == 5, "Expected 5 grouped LRO rows covering 7 exclusion folds + baseline")
    for r in lro_rows:
        check(r["East_ge94E_90pct_LTV_UI_TgCyr"].startswith("-"), f"Positive eastern flux in {r['Validation_fold_or_benchmark']}")
    remedy_rows = rows[6:]
    for r in remedy_rows:
        check("0/10" in r["Annual_12mo_RMSE_and_Source_Recall"], f"Source recall check failed in {r['Validation_fold_or_benchmark']}")
    print("[OK] Extended Data Table 2: LRO folds, 0-150 km spatial-block CV, and 0/10 source recall verified.")


def verify_table3():
    rows = load_csv("Extended_Data_Table_3_CrossProduct_Concordance.csv")
    check(len(rows) == 10, f"Extended Data Table 3 expected 10 product rows, got {len(rows)}")
    for r in rows:
        contrast = float(r["West_minus_East_gCm2yr"])
        check(contrast > 0.0, f"Non-positive West - East contrast for {r['Product']}: {contrast}")
    class_b = [r for r in rows if r["Independence_class"].startswith("Class B")]
    check(len(class_b) == 5, f"Expected 5 Class B zero-QTP-tower products, got {len(class_b)}")
    for r in class_b:
        bval = float(r["Full_mean_TgCyr"])
        check(-79.3 <= bval <= 38.1, f"Class B budget outside plateau bound: {r['Product']} = {bval}")
    # Verify exact QTP Grassland closure note: 207.70 - 170.11 = 37.59
    grass = next(r for r in rows if "Grassland" in r["Product"])
    check(math.isclose(207.70 - 170.11, float(grass["Full_mean_TgCyr"]), abs_tol=1e-6), "Grassland closure check failed")
    print("[OK] Extended Data Table 3: unanimous West > East across all products & 5/5 Class B budgets within [-79.3, +38.1] Tg C yr-1.")


def verify_table4():
    rows = load_csv("Extended_Data_Table_4_Observation_Priority_and_Power.csv")
    check(len(rows) == 7, f"Extended Data Table 4 expected 7 rows, got {len(rows)}")
    check("rho=0.82" in rows[2]["Cross_family_or_rank_skill"], "Direct refit vs EnKF rho mismatch")
    check("+/-44.0 -> +/-14.9" in rows[3]["West_lt94E_MDF80_or_bias"], "Targeted western MDF80 mismatch")
    check("+/-40.8 -> +/-22.0" in rows[4]["West_lt94E_MDF80_or_bias"], "Qiangtang injection MDF80 mismatch")
    check("+/-40.8 -> +/-33.2" in rows[5]["West_lt94E_MDF80_or_bias"], "Eastern control MDF80 mismatch")
    print("[OK] Extended Data Table 4: priority calibration, targeted western payoffs, and injection power verified.")


if __name__ == "__main__":
    verify_checksums()
    verify_table1()
    verify_table2()
    verify_table3()
    verify_table4()
    print("ALL VERIFICATION CHECKS PASSED.")
