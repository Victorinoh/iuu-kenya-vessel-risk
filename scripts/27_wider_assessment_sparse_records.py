"""
27_wider_assessment_sparse_records.py - supervisor comment: does the n = 29/30 analyst result depend on
insufficient-data vessels? Uses the corrected R1 ratings and frozen scores; KNS SHUPAVU (E17) excluded as ineligible.
Reports ratings and scores by data sufficiency, rho within the insufficient group, the association of sufficiency
itself with ratings and scores, and a permutation test that shuffles scores only WITHIN sufficiency groups.
    python scripts\\27_wider_assessment_sparse_records.py > outputs\\27_log.txt
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TAB = Path(__file__).resolve().parent.parent / "outputs" / "tables"
r = pd.read_csv(TAB / "06n_review_with_key_R1.csv")
r = r[r["Review ID"] != "E17"].reset_index(drop=True)            # naval vessel, not eligible
suff = (r["data_sufficiency"] == "Sufficient").values
sc, R = r["score"].values.astype(float), r["R1"].values.astype(float)
print(f"Vessels: {len(r)} | sufficient {suff.sum()} | insufficient {(~suff).sum()}")
for lab, m in (("sufficient", suff), ("insufficient", ~suff)):
    print(f"  {lab:<12} mean rating {R[m].mean():.2f} | median score {np.median(sc[m]):.2f} | "
          f"High or Very High {int(r.loc[m, 'risk_band_stratified'].isin(['High', 'Very High']).sum())}")
print(f"Insufficient-data vessels tied at the same score: {pd.Series(sc[~suff]).value_counts().max()}")
rho_i = spearmanr(sc[~suff], R[~suff])
print(f"rho within the insufficient-data group: {rho_i.correlation:.3f} (p = {rho_i.pvalue:.3f})")
print(f"rho of data sufficiency (1/0) with ratings: {spearmanr(suff.astype(int), R).correlation:.3f}; "
      f"with scores: {spearmanr(suff.astype(int), sc).correlation:.3f}")
low = ~r["risk_band_stratified"].isin(["High", "Very High"]).values
print(f"Low/Medium group: {low.sum()} vessels, of which {int((low & ~suff).sum())} have insufficient data")
obs = spearmanr(sc, R).correlation
rng = np.random.default_rng(42)
cnt = 0
for _ in range(10000):
    s = sc.copy()
    for g in (True, False):
        idx = np.where(suff == g)[0]
        s[idx] = rng.permutation(s[idx])
    cnt += spearmanr(s, R).correlation >= obs
print(f"Observed rho (all {len(r)}): {obs:.3f}; one-sided p, scores shuffled within sufficiency groups (10,000): {(cnt + 1) / 10001:.3f}")
print("Done.")
