"""
06i_two_model_sensitivity.py
Sensitivity check: would the results change if the ensemble used only the two unsupervised
models named in the proposal (Isolation Forest + DBSCAN), without Local Outlier Factor?

The frozen primary model is NOT changed. This script rebuilds the score both ways from the
per-model percentiles already saved by 06 (risk_scores_*_v2.csv), applies exactly the same
steps (dev-referenced ensemble percentile -> exposure-stratified ranking -> bands -> the
data-sufficiency flag), and compares:
  1. reconstruction check: the 3-model rebuild must reproduce the frozen score
  2. agreement between the 3-model (frozen) and 2-model scores, all vessels
  3. band changes and the Very High list
  4. the 2025 fishing/carrier/bunker population used for the blind review
  5. the external case vessels

Run from project root, one line at a time:
    python scripts\\06i_two_model_sensitivity.py > outputs\\06i_log.txt
    type outputs\\06i_log.txt
Output: outputs\\tables\\06i_two_model_sensitivity.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent.parent
FEAT, TABLES, REVIEW = BASE / "data" / "features", BASE / "outputs" / "tables", BASE / "outputs" / "review"
TABLES.mkdir(parents=True, exist_ok=True)
EXPO_BINS, EXPO_LABELS = [0, 1, 3, 6, 10_000], ["1", "2-3", "4-6", "7+"]
BANDS = ["Low", "Medium", "High", "Very High"]
FULL, PROPOSAL = ["IsolationForest", "LOF", "DBSCAN"], ["IsolationForest", "DBSCAN"]
ELIGIBLE = {"FISHING", "CARRIER", "BUNKER"}
pd.set_option("display.width", 200)


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


# ---------------------------------------------------------------- load
data = {}
for split in ("dev", "test"):
    v2 = pd.read_csv(FEAT / f"risk_scores_{split}_v2.csv", dtype={"vessel_id": str}, low_memory=False)
    fl = pd.read_csv(FEAT / f"risk_scores_{split}_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False,
                     usecols=lambda c: c in {"vessel_id", "ref_exposure_months", "risk_score_stratified",
                                             "risk_band_stratified", "data_sufficiency", "band_reported",
                                             "gfw_shiptype"})
    d = v2[["vessel_id"] + [f"pct_{m}" for m in FULL] + [c for c in ("iuu_listed", "iuu_name") if c in v2.columns]] \
        .merge(fl, on="vessel_id", how="inner")
    d["ref_exposure_months"] = pd.to_numeric(d["ref_exposure_months"], errors="coerce").fillna(1)
    d["exposure_group"] = pd.cut(d["ref_exposure_months"], EXPO_BINS, labels=EXPO_LABELS).astype(str)
    data[split] = d
dev, test = data["dev"], data["test"]
print(f"Vessels: dev {len(dev):,} | test {len(test):,}")


def build(models):
    """Same steps as 06 (ensemble percentile vs dev) and 06c (rank within dev exposure group)."""
    raw_d = dev[[f"pct_{m}" for m in models]].mean(axis=1).values
    raw_t = test[[f"pct_{m}" for m in models]].mean(axis=1).values
    ens_d, ens_t = to_pct(raw_d, raw_d), to_pct(raw_d, raw_t)
    ref = {g: np.sort(ens_d[(dev["exposure_group"] == g).values]) for g in EXPO_LABELS}

    def strat(groups, ens):
        return np.array([100.0 * np.searchsorted(ref[g], s, side="right") / len(ref[g]) for g, s in zip(groups, ens)])
    return {"dev": strat(dev["exposure_group"], ens_d), "test": strat(test["exposure_group"], ens_t)}


three, two = build(FULL), build(PROPOSAL)

# ---------------------------------------------------------------- 1. reconstruction
line("1. RECONSTRUCTION CHECK (3-model rebuild vs frozen score on disk)")
for s, d in data.items():
    diff = np.abs(three[s] - d["risk_score_stratified"].astype(float).values)
    print(f"  {s}: max difference {diff.max():.2f} | mean {diff.mean():.3f} percentile points "
          f"(small differences come from 2-decimal rounding of the saved percentiles)")
print("  The comparison below uses the FROZEN score for the 3-model version.")

# ---------------------------------------------------------------- 2-3. agreement and bands
line("2. AGREEMENT: FROZEN 3-MODEL vs 2-MODEL (Isolation Forest + DBSCAN)")
rows = []
for s, d in data.items():
    d["score_3"] = d["risk_score_stratified"].astype(float)
    d["score_2"] = np.round(two[s], 2)
    d["band_3"], d["band_2"] = band(d["score_3"]), band(d["score_2"])
    suff = d["data_sufficiency"] == "Sufficient"
    d["reported_2"] = np.where(suff, d["band_2"], "Insufficient data")
    rho = spearmanr(d["score_3"], d["score_2"]).correlation
    same = (d["band_3"] == d["band_2"]).mean()
    idx = {b: i for i, b in enumerate(BANDS)}
    jump = (np.abs(d["band_3"].map(idx) - d["band_2"].map(idx)) >= 2).sum()
    vh3, vh2 = set(d.loc[suff & (d["band_3"] == "Very High"), "vessel_id"]), set(d.loc[suff & (d["band_2"] == "Very High"), "vessel_id"])
    jac = len(vh3 & vh2) / max(1, len(vh3 | vh2))
    rho_exp = spearmanr(d["score_2"], d["ref_exposure_months"]).correlation
    print(f"\n{s.upper()} (n = {len(d):,})")
    print(f"  Spearman rho between the two scores: {rho:.3f}")
    print(f"  Same band: {same:.1%} | moved by two or more bands: {jump}")
    print(f"  Reported Very High (sufficient data): 3-model {len(vh3)} | 2-model {len(vh2)} | "
          f"in both {len(vh3 & vh2)} (Jaccard {jac:.2f})")
    print(f"  Correlation with months observed: 3-model "
          f"{spearmanr(d['score_3'], d['ref_exposure_months']).correlation:+.3f} | 2-model {rho_exp:+.3f}")
    ct = pd.crosstab(pd.Categorical(d["band_3"], BANDS), pd.Categorical(d["band_2"], BANDS),
                     rownames=["3-model"], colnames=["2-model"])
    print("  Band cross-tabulation (rows = frozen 3-model, columns = 2-model):")
    print("  " + ct.to_string().replace("\n", "\n  "))
    rows.append({"split": s, "n": len(d), "spearman": round(rho, 3), "same_band": round(same, 3),
                 "moved_2plus_bands": int(jump), "very_high_3": len(vh3), "very_high_2": len(vh2),
                 "very_high_both": len(vh3 & vh2), "very_high_jaccard": round(jac, 2),
                 "exposure_rho_3": round(spearmanr(d["score_3"], d["ref_exposure_months"]).correlation, 3),
                 "exposure_rho_2": round(rho_exp, 3)})

# ---------------------------------------------------------------- 4. blind review population
line("4. 2025 FISHING / CARRIER / BUNKER VESSELS WITH SUFFICIENT DATA (blind review population)")
el = test[test["gfw_shiptype"].isin(ELIGIBLE) & (test["data_sufficiency"] == "Sufficient")].copy()
for k in ("3", "2"):
    el[f"fish_{k}"] = el.groupby("exposure_group")[f"score_{k}"].rank(pct=True) * 100
rho_f = spearmanr(el["fish_3"], el["fish_2"]).correlation
top3 = set(el.nlargest(20, "fish_3")["vessel_id"])
top2 = set(el.nlargest(20, "fish_2")["vessel_id"])
print(f"Vessels: {len(el)} | Spearman rho (re-ranked within this population): {rho_f:.3f}")
print(f"Top 20 under the frozen model also in the 2-model top 20: {len(top3 & top2)} of 20")
key = REVIEW / "ANSWER_KEY_v2_do_not_share.csv"
if key.exists():
    k = pd.read_csv(key, dtype={"vessel_id": str}).merge(el[["vessel_id", "fish_2"]], on="vessel_id", how="left")
    hi, ct = k[k["group"] == "high_risk"], k[k["group"] == "control"]
    print(f"Blind review sample: high-risk group mean under 2-model {hi['fish_2'].mean():.1f} "
          f"(min {hi['fish_2'].min():.1f}) | controls mean {ct['fish_2'].mean():.1f} "
          f"(max {ct['fish_2'].max():.1f}) | controls that would score >= 50 under 2-model: "
          f"{int((ct['fish_2'] >= 50).sum())} of {len(ct)}")
rows.append({"split": "test_fishing_sufficient", "n": len(el), "spearman": round(rho_f, 3),
             "very_high_both": len(top3 & top2), "same_band": np.nan})

# ---------------------------------------------------------------- 5. case vessels
line("5. EXTERNAL CASE VESSELS UNDER BOTH VERSIONS")
cases = []
for s, d in data.items():
    if "iuu_listed" in d.columns:
        for _, r in d[d["iuu_listed"].astype(str).str.lower() == "true"].iterrows():
            cases.append((s, "IUU-listed", r.get("iuu_name", ""), r["vessel_id"]))
osl = FEAT / "open_source_labels.csv"
if osl.exists():
    for _, r in pd.read_csv(osl, dtype=str).iterrows():
        cases.append((r["split"], "Alleged in media", r["vessel_name"], r["vessel_id"]))
rav = FEAT / "rav_labels.csv"
if rav.exists():
    rl = pd.read_csv(rav, dtype=str)
    for _, r in rl[rl["confidence"].str.contains("standard", na=False)].iterrows():
        cases.append((r["split"], "Not on IOTC RAV", r["vessel_name"], r["vessel_id"]))
out = []
for s, grp, name, vid in cases:
    d = data.get(s)
    if d is None:
        continue
    m = d[d["vessel_id"] == vid]
    if len(m):
        r = m.iloc[0]
        out.append({"split": s, "group": grp, "vessel": name, "score_3model": r["score_3"], "band_3model": r["band_3"],
                    "score_2model": r["score_2"], "band_2model": r["band_2"], "data": r["data_sufficiency"]})
cv = pd.DataFrame(out).drop_duplicates()
print(cv.to_string(index=False) if len(cv) else "No case vessels found.")
if len(cv):
    print(f"\nMean percentile of case vessels: 3-model {cv['score_3model'].mean():.1f} | "
          f"2-model {cv['score_2model'].mean():.1f}")

pd.DataFrame(rows).to_csv(TABLES / "06i_two_model_sensitivity.csv", index=False)
if len(cv):
    cv.to_csv(TABLES / "06i_case_vessels_two_model.csv", index=False)
print("\nSaved outputs\\tables\\06i_two_model_sensitivity.csv")
print("The frozen 3-model score remains the primary result; this is a sensitivity analysis only.")
print("Done.")
