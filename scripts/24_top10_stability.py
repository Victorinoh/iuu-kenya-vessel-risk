"""
24_top10_stability.py - follow-up to 06m (supervisor comment on LOF k = 10).
For the 2025 primary population, re-builds the final score under all 12 setting variants of 06m and reports,
per vessel: frozen score and rank, score and rank with LOF k = 10, the min/max score across variants, and the
number of variants (of 13, incl. baseline) in which it is Very High, High-or-above and in the top ten.
Writes only outputs\\tables\\24_top10_stability.csv. The frozen model is not changed.
    python scripts\\24_top10_stability.py > outputs\\24_log.txt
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



V = [("baseline", {})] + [(f"trees={v}", {"trees": v}) for v in (100, 250, 1000)] + \
    [(f"lof_k={v}", {"k_lof": v}) for v in (10, 35, 50)] + [(f"eps={v}", {"eps_pct": v}) for v in (90, 97.5)] + \
    [(f"min_samples={v}", {"min_samples": v}) for v in (5, 20)] + [(f"pca={v}", {"pca_var": v}) for v in (0.90, 0.99)]
D = data["test"]
idx = np.where(D["pp"])[0]
ids = pd.read_csv(FEAT / "vessel_features_test_v2.csv", low_memory=False, dtype={"vessel_id": str},
                  usecols=["vessel_id"])["vessel_id"].values
S = {}
for name, kw in V:
    S[name] = build(**kw)[0]["test"][idx]
    print("done:", name, flush=True)
A = np.array(list(S.values()))
T = pd.DataFrame({"vessel_id": ids[idx], "frozen": D["frozen"][idx], "sufficient": D["suff"][idx],
                  "lof_k10": S["lof_k=10"], "min_all": A.min(0), "max_all": A.max(0),
                  "n_very_high": (A >= 95).sum(0), "n_high_or_above": (A >= 80).sum(0)})
T["rank_frozen"] = T["frozen"].rank(ascending=False, method="min").astype(int)
T["rank_k10"] = T["lof_k10"].rank(ascending=False, method="min").astype(int)
T["n_top10"] = 0
for s in A:
    T.loc[np.argsort(-s)[:10], "n_top10"] += 1
pp = pd.read_csv(FEAT / "eez_primary_population_test.csv", dtype={"vessel_id": str})
T = T.merge(pp[["vessel_id", "name", "flag"]], on="vessel_id", how="left").sort_values("frozen", ascending=False)
pd.set_option("display.width", 220)
print(T.round(2).to_string(index=False))
top = T.head(10)
print(f"\nFrozen top ten: score range {top['frozen'].min():.2f}-{top['frozen'].max():.2f}; "
      f"kept in top ten with k = 10: {(top['rank_k10'] <= 10).sum()}; still High or above with k = 10: {(top['lof_k10'] >= 80).sum()}")
print(f"High-or-above (frozen): {(T['frozen'] >= 80).sum()} | also High-or-above with k = 10: {((T['frozen'] >= 80) & (T['lof_k10'] >= 80)).sum()}")
print(f"Very High (frozen): {(T['frozen'] >= 95).sum()} | with k = 10: {(T['lof_k10'] >= 95).sum()} | both: {((T['frozen'] >= 95) & (T['lof_k10'] >= 95)).sum()}")
T.to_csv(BASE / "outputs" / "tables" / "24_top10_stability.csv", index=False)
print("Saved outputs\\tables\\24_top10_stability.csv")
print("Done.")
