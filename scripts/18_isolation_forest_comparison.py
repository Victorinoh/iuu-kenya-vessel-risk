"""18: Isolation Forest alone (and LOF, DBSCAN alone) vs the frozen ensemble, 2025 assessment.
Each single-model development percentile is re-ranked within the same four exposure strata as the ensemble,
then compared with months observed and with the corrected analyst ratings (one-sided Spearman).
Run from the project root: python scripts\\18_isolation_forest_comparison.py ."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
D = Path(sys.argv[1] if len(sys.argv) > 1 else "."); F = D / "data" / "features"
dv = pd.read_csv(F / "risk_scores_dev_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
ts = pd.read_csv(F / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
B, L = [0, 1, 3, 6, 10_000], ["1", "2-3", "4-6", "7+"]
gd = pd.cut(dv.ref_exposure_months.fillna(1), B, labels=L).astype(str)
gt = pd.cut(ts.ref_exposure_months.fillna(1), B, labels=L).astype(str)
def strat(col):
    ref = {g: np.sort(dv.loc[gd == g, col].values) for g in L}
    return np.array([100 * np.searchsorted(ref[g], v, side="right") / len(ref[g]) for g, v in zip(gt, ts[col])])
def rho1(x, y):
    a, p = spearmanr(x, y); return a, (p / 2 if a > 0 else 1 - p / 2)
cols = {"Isolation Forest": "pct_IsolationForest", "LOF": "pct_LOF", "DBSCAN distance": "pct_DBSCAN"}
for k, c in cols.items():
    ts[k] = strat(c)
ts["Ensemble (frozen)"] = ts["risk_score_stratified"]
rv = pd.read_csv(D / "outputs/tables/06n_review_with_key_R1.csv", dtype={"vessel_id": str})
r = rv[["vessel_id", "R1", "data_sufficiency"]].merge(ts, on="vessel_id", suffixes=("", "_t"))
r = r[pd.to_numeric(r.R1, errors="coerce").notna()].astype({"R1": float}); s18 = r[r.data_sufficiency.eq("Sufficient")]
pp = pd.read_csv(F / "eez_primary_population_test.csv", dtype={"vessel_id": str})[["vessel_id"]].merge(ts, on="vessel_id")
suf = pp.data_sufficiency.eq("Sufficient")
print(f"{'Model':<20} {'rho months':>10} {'analyst n=18':>20} {'analyst n=30':>20} {'High/VH of 20':>14}")
for k in list(cols) + ["Ensemble (frozen)"]:
    a, b = rho1(s18[k], s18.R1), rho1(r[k], r.R1)
    print(f"{k:<20} {spearmanr(ts[k], ts.active_months)[0]:>10.3f} {a[0]:>9.3f} (p={a[1]:.3f}) {b[0]:>9.3f} (p={b[1]:.3f}) {int((pp.loc[suf, k] >= 80).sum()):>14}")
