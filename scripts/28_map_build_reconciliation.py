"""
28_map_build_reconciliation.py - why the public map built on 19 November 2026 showed 22 primary-population
vessels (9 Very High) for January-October 2026 when the thesis reports 25 (18 Very High).

The 19 November build was made after GFW's cell-level fishing-effort endpoint began returning 404 (3 November)
and before the totals fallback was added to 09 (3 December), so that period had NO fishing data.
This script re-scores the January-October 2026 run with the frozen model twice - with its fishing data and with
all fishing indicators set to zero - and rebuilds the primary population without fishing-only qualifiers.
It also compares the thesis source (12_kenya_2026_comparison.csv, run of 1 November) with the 3 December re-run.
    python scripts\\28_map_build_reconciliation.py > outputs\\28_log.txt
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
L = BASE / "live" / "2026-01-01_2026-10-31"
B = joblib.load(BASE / "outputs" / "models" / "06_frozen_primary_model.joblib")
feat, med, sc = B["features"], B["medians"], B["scaler"]


def tr(d):
    X = d[feat].astype(float).fillna(med)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return np.clip(sc.transform(X), -50, 50)


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


def score(d):
    X = tr(d)
    raw = {"IsolationForest": -B["isolation_forest"].score_samples(X), "LOF": -B["lof"].score_samples(X),
           "DBSCAN": B["dbscan_core_nn"].kneighbors(B["pca"].transform(X))[0][:, 0]}
    ens = np.round(to_pct(B["ensemble_dev_ref"], np.mean([to_pct(B["dev_scores"][m], raw[m]) for m in raw], axis=0)), 2)
    ref = {g: np.sort(np.round(to_pct(B["ensemble_dev_ref"], v), 2)) for g, v in B["ensemble_dev_ref_by_exposure"].items()}
    g = pd.cut(pd.to_numeric(d["ref_exposure_months"], errors="coerce").fillna(1), B["exposure_bins"],
               labels=B["exposure_labels"]).astype(str)
    return np.array([100.0 * np.searchsorted(ref[k], s, side="right") / len(ref[k]) for k, s in zip(g, ens)])


band = lambda x: np.select([x >= 95, x >= 80, x >= 50], ["Very High", "High", "Medium"], "Low")
f = pd.read_csv(L / "data" / "features" / "vessel_features_test_v2.csv", low_memory=False, dtype={"vessel_id": str})
fl = pd.read_csv(L / "data" / "features" / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
pp = pd.read_csv(L / "data" / "features" / "eez_primary_population_test.csv", dtype={"vessel_id": str})
f0 = f.copy()
f0[[c for c in feat if c.startswith("fishing_")]] = 0
d = pd.DataFrame({"vessel_id": f["vessel_id"], "with_fishing": score(f), "no_fishing": score(f0)}) \
    .merge(fl[["vessel_id", "data_sufficiency"]], on="vessel_id")
p = pp.merge(d, on="vessel_id")
suff = p["data_sufficiency"] == "Sufficient"
for col in ("with_fishing", "no_fishing"):
    p[f"band_{col}"] = np.where(suff, band(p[col]), "Insufficient data")
nf = p[p["events_in_eez"].fillna(0) > 0]
print(f"January-October 2026 run of 3 December (fishing source: effort totals)")
print(f"  with fishing data: {len(p)} vessels | {p['band_with_fishing'].value_counts().to_dict()}")
print(f"  without fishing data (fishing indicators zero; fishing-only qualifiers dropped): {len(nf)} vessels | "
      f"{nf['band_no_fishing'].value_counts().to_dict()}")
print("  (upper bound on size: vessels of non-fishing GFW class that qualified only through fishing hours would also drop)")
print(nf.sort_values("no_fishing", ascending=False)[["name", "with_fishing", "no_fishing", "band_no_fishing",
                                                     "fishing_hours_eez"]].round(1).to_string(index=False))
a = pd.read_csv(BASE / "outputs" / "tables" / "12_kenya_2026_comparison.csv", dtype={"vessel_id": str})
print(f"\nThesis source, run of 1 November (cell-level effort): {len(a)} vessels | {a['band_reported'].value_counts().to_dict()}")
b = pd.read_csv(BASE / "outputs" / "tables" / "09_primary_population_2026-01-01_2026-10-31.csv", dtype={"vessel_id": str})
m = a.merge(b, on="vessel_id", how="outer", suffixes=("_1nov", "_3dec"), indicator=True)
print(f"Re-run of 3 December (effort totals): {len(b)} vessels | {b['band_reported'].value_counts().to_dict()}")
print(m[m["_merge"] != "both"][["vessel_id", "name_1nov", "name_3dec", "band_reported_1nov", "band_reported_3dec", "_merge"]].to_string(index=False))
c = m[m["_merge"] == "both"]
print(f"Common vessels: {len(c)} | max score difference {np.abs(c['risk_score_stratified_1nov'] - c['risk_score_stratified_3dec']).max():.2f}")
print("Done.")
