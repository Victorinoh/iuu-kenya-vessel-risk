"""31_sensitivity_eligible_cohort.py - re-expresses the buoy-exclusion (15) and temporal-split (16) results for the
eligible 2025 cohort (naval patrol vessel E17 / KNS SHUPAVU excluded). Uses the saved per-identity outputs of 15 and 16
and the corrected R1 ratings; vessels are matched on name + frozen score (unique). Reproduces the original n = 18 / 30
values first as a check.  Run from the project root:  python scripts\\31_sensitivity_eligible_cohort.py > outputs\\31_log.txt"""
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr

T = Path(__file__).resolve().parent.parent / "outputs" / "tables"
STATE = "KNS SHUPAVU"
rv = pd.read_csv(T / "06n_review_with_key_R1.csv", dtype={"vessel_id": str})
rv["key"] = rv["name"].fillna("").astype(str) + "|" + rv["risk_score_stratified"].round(2).astype(str)


def one(x, y):
    r = spearmanr(x, y, alternative="greater")
    return f"{r.correlation:.3f} (p = {r.pvalue:.3f}, n = {len(x)})"


for f, c, lab in (("15_buoy_exclusion_primary_population_2025.csv", "nb_strat", "Buoys excluded"),
                  ("16_temporal_split_primary_population_2025.csv", "t_strat", "Temporal split")):
    d = pd.read_csv(T / f)
    d["key"] = d["name"].fillna("").astype(str) + "|" + d["risk_score_stratified"].round(2).astype(str)
    m = rv.merge(d[["key", c]], on="key", how="left")
    print(f"\n{lab} (unmatched reviewed vessels: {int(m[c].isna().sum())})")
    for cohort, x, p in (("original", m, d), ("eligible", m[m["name"] != STATE], d[d["name"] != STATE])):
        s = x[x["data_sufficiency"] == "Sufficient"]
        ps = p[p["data_sufficiency"] == "Sufficient"]
        band = c.replace("strat", "band")
        top = len(set(p.nlargest(10, "risk_score_stratified").index) & set(p.nlargest(10, c).index))
        print(f"  {cohort:<9} primary rho {spearmanr(p['risk_score_stratified'], p[c]).correlation:.3f}; top ten {top} of 10; "
              f"High/VH sufficient: frozen {ps['band_reported'].isin(['High', 'Very High']).sum()} of {len(ps)}, "
              f"alternative {ps[band].isin(['High', 'Very High']).sum()} of {len(ps)}; "
              f"Very High {int((ps['band_reported'] == 'Very High').sum())} -> {int((ps[band] == 'Very High').sum())}")
        print(f"            analyst, sufficient: frozen {one(s['risk_score_stratified'], s['R1'])}; alternative {one(s[c], s['R1'])}")
        print(f"            analyst, all:        frozen {one(x['risk_score_stratified'], x['R1'])}; alternative {one(x[c], x['R1'])}")
print("Done.")
