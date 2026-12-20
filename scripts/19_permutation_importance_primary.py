"""19: permutation importance within the primary fishing-related population (supervisor comment 29).
Same method as 06l (shuffle one indicator, re-score with the frozen ensemble, importance = 1 - Spearman between
original and permuted ensemble percentiles), but shuffling and ranking only within the primary population,
200 repetitions because the groups are small. Run from the project root: python scripts\\19_permutation_importance_primary.py ."""
import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import spearmanr
D = Path(sys.argv[1] if len(sys.argv) > 1 else "."); F = D / "data" / "features"
B = joblib.load(D / "outputs/models/06_frozen_primary_model.joblib"); feat, med = B["features"], B["medians"]
GROUP = {}
for f in feat:
    GROUP[f] = ("AIS gaps" if f.startswith("gap_") else "Loitering" if f.startswith("loitering_") else
                "Encounters" if f.startswith("encounter_") else "Port visits" if f.startswith("port_") else
                "Apparent fishing" if f.startswith("fishing_") else "Vessel context")
def transform(d):
    X = d[feat].astype(float).fillna(med)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X
def to_pct(ref, x):
    ref = np.sort(ref); return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)
def ensemble(Xs):
    raw = {"IsolationForest": -B["isolation_forest"].score_samples(Xs), "LOF": -B["lof"].score_samples(Xs),
           "DBSCAN": B["dbscan_core_nn"].kneighbors(B["pca"].transform(Xs))[0][:, 0]}
    return to_pct(B["ensemble_dev_ref"], np.mean([to_pct(B["dev_scores"][m], raw[m]) for m in raw], axis=0))
out = []
for split, lab in (("dev", "Development 2021-2024"), ("test", "Assessment 2025")):
    d = pd.read_csv(F / f"vessel_features_{split}_v2.csv", low_memory=False, dtype={"vessel_id": str})
    pp = pd.read_csv(F / f"eez_primary_population_{split}.csv", dtype={"vessel_id": str})
    d = d[d.vessel_id.isin(pp.vessel_id)].reset_index(drop=True)
    X = np.clip(B["scaler"].transform(transform(d)), -50, 50)
    base = ensemble(X); rng = np.random.default_rng(42)
    for j, f in enumerate(feat):
        v = []
        for _ in range(200):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            r = spearmanr(base, ensemble(Xp)).correlation
            v.append(0.0 if np.isnan(r) else 1 - r)
        out.append({"population": lab, "n": len(d), "indicator": f, "group": GROUP[f],
                    "nonzero_or_varying": int(pd.Series(X[:, j]).nunique() > 1),
                    "importance": float(np.mean(v))})
res = pd.DataFrame(out)
res["share_pct"] = 100 * res.importance / res.groupby("population").importance.transform("sum")
pd.set_option("display.width", 200)
for lab, g in res.groupby("population", sort=False):
    print(f"\n=== {lab} primary population (n = {g.n.iloc[0]})")
    print(g.sort_values("importance", ascending=False)[["indicator", "group", "importance", "share_pct"]]
          .round(3).to_string(index=False))
    print("  grouped share of importance (%):", g.groupby("group").share_pct.sum().round(1).sort_values(ascending=False).to_dict())
res.to_csv(Path(sys.argv[2]) / "19_permutation_importance_primary.csv" if len(sys.argv) > 2 else
           D / "outputs/tables/19_permutation_importance_primary.csv", index=False)
