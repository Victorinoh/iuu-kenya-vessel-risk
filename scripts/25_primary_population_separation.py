"""
25_primary_population_separation.py - supervisor comment (Objective Four interpretation).
Uses the FROZEN scores only (no refitting). For objects with sufficient data, reports the share rated
High or Very High by GFW vessel class and for the EEZ primary population, and the AUC with which the frozen
score separates the primary population from all other objects.
    python scripts\\25_primary_population_separation.py > outputs\\25_log.txt
"""
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

FEAT = Path(__file__).resolve().parent.parent / "data" / "features"
pd.set_option("display.width", 200)
for sp, lab in (("dev", "Development 2021-2024"), ("test", "Assessment 2025")):
    r = pd.read_csv(FEAT / f"risk_scores_{sp}_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
    pp = set(pd.read_csv(FEAT / f"eez_primary_population_{sp}.csv", dtype={"vessel_id": str})["vessel_id"])
    s = r[r["data_sufficiency"] == "Sufficient"].copy()
    s["high"] = s["risk_score_stratified"] >= 80
    s["primary"] = s["vessel_id"].isin(pp)
    print(f"\n{lab}: {len(s):,} objects with sufficient data")
    g = s.groupby(s["gfw_shiptype"].fillna("UNKNOWN")).agg(n=("high", "size"), pct_high_or_very_high=("high", "mean"),
                                                            median_score=("risk_score_stratified", "median"))
    g["pct_high_or_very_high"] = (100 * g["pct_high_or_very_high"]).round(1)
    print(g.sort_values("n", ascending=False).round(1).to_string())
    k, n = int(s.loc[s["primary"], "high"].sum()), int(s["primary"].sum())
    print(f"Primary population: {k} of {n} High or Very High ({100 * k / n:.0f}%); "
          f"binomial p vs nominal 20% = {binomtest(k, n, 0.2, alternative='greater').pvalue:.1e}")
    print(f"AUC, frozen score separating primary population from all other objects: "
          f"{roc_auc_score(s['primary'], s['risk_score_stratified']):.3f}")
print("Done.")
