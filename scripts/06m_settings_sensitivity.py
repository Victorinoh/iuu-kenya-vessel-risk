"""
06m_settings_sensitivity.py
Sensitivity of the results to the MODEL SETTINGS (proposal Table 3.3: "stability, sensitivity").
The frozen model is not changed: each variant refits ONE setting on the 2021-2024 development
data, keeps everything else as in the frozen model, rebuilds the final score the same way
(ensemble percentile -> exposure-stratified ranking -> bands) and compares it with the frozen score.

Variants (baseline in brackets)
  Isolation Forest  trees 100, 250, 1000            [500]
  LOF               neighbours 10, 35, 50           [20]
  DBSCAN            radius = 90th / 97.5th pct of k-NN distance   [95th]
                    min_samples 5, 20               [10]
  PCA before DBSCAN 90% / 99% of variance           [95%]
A 'baseline' refit is included first: it must reproduce the frozen score (difference ~0).

Compared on 2025 (and development): rank agreement, same band, Very High overlap (sufficient data),
and - for the primary population (fishing-related vessels active in Kenya's EEZ) - rank agreement and
top-10 overlap.

Run from project root, one line at a time (takes a few minutes):
    python scripts\\06m_settings_sensitivity.py > outputs\\06m_log.txt
    type outputs\\06m_log.txt
Output: outputs\\tables\\06m_settings_sensitivity.csv
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

SEED = 42
BASE = Path(__file__).resolve().parent.parent
FEAT, TABLES = BASE / "data" / "features", BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
B = joblib.load(BASE / "outputs" / "models" / "06_frozen_primary_model.joblib")
feat, medians, scaler = B["features"], B["medians"], B["scaler"]
EB, EL = B["exposure_bins"], B["exposure_labels"]
pd.set_option("display.width", 220)


def transform(d):                                 # identical to 06 / 06h
    X = d[feat].astype(float).fillna(medians)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


data = {}
for split in ("dev", "test"):
    d = pd.read_csv(FEAT / f"vessel_features_{split}_v2.csv", low_memory=False, dtype={"vessel_id": str})
    fl = pd.read_csv(FEAT / f"risk_scores_{split}_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False,
                     usecols=lambda c: c in {"vessel_id", "risk_score_stratified", "data_sufficiency"})
    d = d.merge(fl, on="vessel_id", how="left")
    pp_f = FEAT / f"eez_primary_population_{split}.csv"
    pp = set(pd.read_csv(pp_f, dtype={"vessel_id": str})["vessel_id"]) if pp_f.exists() else set()
    data[split] = {"X": np.clip(scaler.transform(transform(d)), -50, 50),
                   "grp": pd.cut(pd.to_numeric(d["ref_exposure_months"], errors="coerce").fillna(1), EB, labels=EL).astype(str).values,
                   "frozen": d["risk_score_stratified"].astype(float).values,
                   "suff": (d["data_sufficiency"] == "Sufficient").values,
                   "pp": d["vessel_id"].isin(pp).values}
Xd, Xt = data["dev"]["X"], data["test"]["X"]


def build(trees=500, k_lof=20, eps_pct=95, min_samples=10, pca_var=0.95):
    iso = IsolationForest(n_estimators=trees, contamination="auto", random_state=SEED, n_jobs=1).fit(Xd)
    lof = LocalOutlierFactor(n_neighbors=k_lof, novelty=True, n_jobs=1).fit(Xd)
    pca = PCA(n_components=pca_var, random_state=SEED).fit(Xd)
    Pd, Pt = pca.transform(Xd), pca.transform(Xt)
    kdist = NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1]
    db = DBSCAN(eps=float(np.percentile(kdist, eps_pct)), min_samples=min_samples).fit(Pd)
    if len(db.core_sample_indices_) < 2:
        return None
    nn = NearestNeighbors(n_neighbors=1).fit(Pd[db.core_sample_indices_])
    d2 = nn.kneighbors(Pd, n_neighbors=2)[0]
    core = np.zeros(len(Pd), bool)
    core[db.core_sample_indices_] = True
    sd = {"IF": -iso.score_samples(Xd), "LOF": -lof.negative_outlier_factor_, "DB": np.where(core, d2[:, 1], d2[:, 0])}
    st = {"IF": -iso.score_samples(Xt), "LOF": -lof.score_samples(Xt), "DB": nn.kneighbors(Pt)[0][:, 0]}
    ens_ref = np.mean([to_pct(sd[m], sd[m]) for m in sd], axis=0)
    out = {}
    for split, raw in (("dev", ens_ref), ("test", np.mean([to_pct(sd[m], st[m]) for m in sd], axis=0))):
        ens = np.round(to_pct(ens_ref, raw), 2)
        dev_pct = np.round(to_pct(ens_ref, ens_ref), 2)
        ref = {g: np.sort(dev_pct[data["dev"]["grp"] == g]) for g in EL}
        out[split] = np.array([100.0 * np.searchsorted(ref[g], s, side="right") / len(ref[g])
                               for g, s in zip(data[split]["grp"], ens)])
    clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    return out, clusters, float((db.labels_ == -1).mean())


VARIANTS = [("baseline (frozen settings)", {})] + \
    [(f"Isolation Forest trees = {v}", {"trees": v}) for v in (100, 250, 1000)] + \
    [(f"LOF neighbours = {v}", {"k_lof": v}) for v in (10, 35, 50)] + \
    [(f"DBSCAN radius = {v}th pct", {"eps_pct": v}) for v in (90, 97.5)] + \
    [(f"DBSCAN min_samples = {v}", {"min_samples": v}) for v in (5, 20)] + \
    [(f"PCA variance = {int(v * 100)}%", {"pca_var": v}) for v in (0.90, 0.99)]

rows = []
for name, kw in VARIANTS:
    res = build(**kw)
    if res is None:
        print(f"{name}: DBSCAN found no core points - skipped")
        continue
    sc, ncl, noise = res
    r = {"variant": name, "dbscan_clusters": ncl, "dbscan_noise_pct": round(100 * noise, 1)}
    for split in ("dev", "test"):
        D = data[split]
        f, v = D["frozen"], sc[split]
        bf, bv = band(f), band(v)
        vhf = set(np.where((bf == "Very High") & D["suff"])[0])
        vhv = set(np.where((bv == "Very High") & D["suff"])[0])
        tag = "dev" if split == "dev" else "2025"
        r[f"{tag}_rho"] = round(spearmanr(f, v).correlation, 3)
        r[f"{tag}_same_band_pct"] = round(100 * (bf == bv).mean(), 1)
        r[f"{tag}_veryhigh_jaccard"] = round(len(vhf & vhv) / max(1, len(vhf | vhv)), 2)
        r[f"{tag}_max_diff"] = round(float(np.abs(f - v).max()), 2)
        if D["pp"].sum() > 2:
            fp, vp = f[D["pp"]], v[D["pp"]]
            r[f"{tag}_primary_rho"] = round(spearmanr(fp, vp).correlation, 3)
            k = min(10, len(fp))
            r[f"{tag}_primary_top10_overlap"] = len(set(np.argsort(-fp)[:k]) & set(np.argsort(-vp)[:k]))
    rows.append(r)
    print(f"done: {name}", flush=True)

res = pd.DataFrame(rows)
print("\n" + "=" * 80 + "\nSENSITIVITY OF THE FINAL SCORE TO MODEL SETTINGS (each variant vs the frozen model)\n" + "=" * 80)
cols = ["variant", "dbscan_clusters", "dbscan_noise_pct", "2025_rho", "2025_same_band_pct", "2025_veryhigh_jaccard",
        "2025_primary_rho", "2025_primary_top10_overlap", "dev_rho", "dev_same_band_pct"]
print(res[[c for c in cols if c in res.columns]].to_string(index=False))
b = res.iloc[0]
print(f"\nBaseline check: max difference from the frozen score {b['2025_max_diff']} (2025) / {b['dev_max_diff']} (dev) "
      "- should be about 0 (small values come from 2-decimal rounding of the frozen percentiles).")
v = res.iloc[1:]
print(f"Across the {len(v)} variants: 2025 rank agreement {v['2025_rho'].min():.3f}-{v['2025_rho'].max():.3f}; "
      f"same band {v['2025_same_band_pct'].min():.1f}-{v['2025_same_band_pct'].max():.1f}%; "
      + (f"primary-population rank agreement {v['2025_primary_rho'].min():.3f}-{v['2025_primary_rho'].max():.3f}."
         if "2025_primary_rho" in v else ""))
res.to_csv(TABLES / "06m_settings_sensitivity.csv", index=False)
print("Saved outputs\\tables\\06m_settings_sensitivity.csv")
print("The frozen model remains the primary result; these variants are a sensitivity analysis only.")
print("Done.")
