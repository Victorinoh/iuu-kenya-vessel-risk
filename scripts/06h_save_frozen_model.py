"""
06h_save_frozen_model.py
Saves the FROZEN primary model (06 --v2 ensemble + 06c exposure-stratified ranking) as a
reusable file, WITHOUT changing any frozen result.

How: it refits exactly the 06 --v2 pipeline on the same development data, then checks that
the refitted model reproduces the frozen scores already on disk (risk_scores_*_v2.csv).
The model is saved ONLY if the scores match; otherwise it stops and tells you.

Run from project root (NOT ext):
    python scripts\\06h_save_frozen_model.py > outputs\\06h_log.txt
    type outputs\\06h_log.txt
Output: outputs\\models\\06_frozen_primary_model.joblib
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler

SEED = 42
BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
MODELS = BASE / "outputs" / "models"
MODELS.mkdir(parents=True, exist_ok=True)
EXCLUDED = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
            "is_flag_of_convenience", "foreign_port_pct", "loitering_count"]
ID_COLS = ["vessel_id", "mmsi", "ssvid", "vessel_ssvid"]
LABEL_HINTS = ("label", "tier", "risk", "target", "class", "split", "is_positive", "iuu")
EXPO_BINS, EXPO_LABELS = [0, 1, 3, 6, 10_000], ["1", "2-3", "4-6", "7+"]
if BASE.name.lower() == "ext":
    raise SystemExit("Run this from the project root, not from ext.")

dev = pd.read_csv(FEATURES / "vessel_features_dev_v2.csv", low_memory=False)
test = pd.read_csv(FEATURES / "vessel_features_test_v2.csv", low_memory=False)
numeric = [c for c in dev.select_dtypes(include=[np.number]).columns
           if c in test.columns and c not in ID_COLS and c not in EXCLUDED and not c.startswith("ref_")
           and not any(h in c.lower() for h in LABEL_HINTS)]
feat = [c for c in numeric if dev[c].nunique(dropna=True) > 1]


def transform(df, medians):
    X = df[feat].astype(float).fillna(medians)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


medians = dev[feat].median()
scaler = RobustScaler().fit(transform(dev, medians))
Xd = np.clip(scaler.transform(transform(dev, medians)), -50, 50)
Xt = np.clip(scaler.transform(transform(test, medians)), -50, 50)
iso = IsolationForest(n_estimators=500, contamination="auto", random_state=SEED, n_jobs=1).fit(Xd)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1).fit(Xd)
pca = PCA(n_components=0.95, random_state=SEED).fit(Xd)
Pd, Pt = pca.transform(Xd), pca.transform(Xt)
kdist = NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1]
eps = float(np.percentile(kdist, 95))
db = DBSCAN(eps=eps, min_samples=10).fit(Pd)
nn_core = NearestNeighbors(n_neighbors=1).fit(Pd[db.core_sample_indices_])
d2 = nn_core.kneighbors(Pd, n_neighbors=2)[0]
is_core = np.zeros(len(Pd), bool)
is_core[db.core_sample_indices_] = True
sd = {"IsolationForest": -iso.score_samples(Xd), "LOF": -lof.negative_outlier_factor_,
      "DBSCAN": np.where(is_core, d2[:, 1], d2[:, 0])}
st = {"IsolationForest": -iso.score_samples(Xt), "LOF": -lof.score_samples(Xt),
      "DBSCAN": nn_core.kneighbors(Pt)[0][:, 0]}


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


ens_ref = np.mean([to_pct(sd[m], sd[m]) for m in sd], axis=0)
ens_t = to_pct(ens_ref, np.mean([to_pct(sd[m], st[m]) for m in sd], axis=0))

print("CHECK: does the refitted model reproduce the frozen scores on disk?")
ok = True
for split, df, scores in (("test", test, ens_t), ("dev", dev, to_pct(ens_ref, ens_ref))):
    frozen = pd.read_csv(FEATURES / f"risk_scores_{split}_v2.csv", low_memory=False, dtype={"vessel_id": str})
    col = "pct_Ensemble" if "pct_Ensemble" in frozen.columns else "risk_score"
    mine = pd.DataFrame({"vessel_id": df["vessel_id"].astype(str).values, "refit": np.round(scores, 2)})
    m = frozen[["vessel_id", col]].merge(mine, on="vessel_id", how="inner")   # frozen file is sorted by risk
    if len(m) != len(frozen):
        print(f"  {split}: only {len(m)} of {len(frozen)} vessels matched by id")
        ok = False
    diff = np.abs(m[col].astype(float).values - m["refit"].values)
    print(f"  {split}: max difference {diff.max():.3f} percentile points over {len(diff):,} vessels")
    ok &= diff.max() <= 0.05
if not ok:
    raise SystemExit("Scores do NOT match the frozen files (library versions may differ). Nothing saved - "
                     "paste this log. The frozen RESULTS remain valid; only the model file is missing.")

expo = pd.cut(pd.to_numeric(dev.get("ref_exposure_months"), errors="coerce").fillna(1),
              EXPO_BINS, labels=EXPO_LABELS).astype(str)
bundle = {"design": "Frozen primary model: 06 --v2 ensemble (IF, LOF, DBSCAN-distance), 06c exposure-stratified "
                    "ranking, bands Low <50, Medium 50-80, High 80-95, Very High >=95",
          "seed": SEED, "features": feat, "medians": medians, "scaler": scaler,
          "isolation_forest": iso, "lof": lof, "pca": pca, "dbscan_core_nn": nn_core, "dbscan_eps": eps,
          "dev_scores": sd, "ensemble_dev_ref": ens_ref,
          "ensemble_dev_ref_by_exposure": {g: ens_ref[(expo == g).values] for g in EXPO_LABELS},
          "exposure_bins": EXPO_BINS, "exposure_labels": EXPO_LABELS,
          "bands": [(0, 50, "Low"), (50, 80, "Medium"), (80, 95, "High"), (95, 100.01, "Very High")]}
joblib.dump(bundle, MODELS / "06_frozen_primary_model.joblib")
print(f"\nMATCH - frozen model saved: outputs\\models\\06_frozen_primary_model.joblib ({len(feat)} features)")
print("Done.")
