"""
06o_port_visit_sensitivity.py
Sensitivity of the 2025 results to the PORT-VISIT indicator (data-drift check).

Port visits per month is the single most influential indicator, and GFW's port-visit counts rose
about threefold from mid-2025, probably through a processing change. This script refits the same
ensemble WITHOUT the port-visit indicator (20 indicators; every other setting as frozen) on the
2021-2024 development data, rebuilds the final score the same way, and compares it with the frozen
score: rank agreement, same band, Very High overlap, primary-population ranking and - if the
analyst review has been scored by 06n - the correlation with the analyst's ratings.
The frozen model is not changed; this is a sensitivity analysis only.

Run from project root, one line at a time (a few minutes):
    python scripts\\06o_port_visit_sensitivity.py > outputs\\06o_log.txt
    type outputs\\06o_log.txt
Output: outputs\\tables\\06o_port_visit_sensitivity.csv

(Based on 06m_settings_sensitivity.py.)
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
import sys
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
DROP = "port_visit_count_per_month"
j = feat.index(DROP)
keep = [i for i in range(len(feat)) if i != j]
FULL = {s: data[s]["X"] for s in data}
Xd, Xt = data["dev"]["X"][:, keep], data["test"]["X"][:, keep]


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



res = build()
if res is None:
    sys.exit("DBSCAN found no core points without the port-visit indicator.")
sc, ncl, noise = res
rows = []
for split in ("dev", "test"):
    D = data[split]
    f, v = D["frozen"], sc[split]
    bf, bv = band(f), band(v)
    vhf = set(np.where((bf == "Very High") & D["suff"])[0])
    vhv = set(np.where((bv == "Very High") & D["suff"])[0])
    r = {"period": "2021-2024" if split == "dev" else "2025", "rho_vs_frozen": round(spearmanr(f, v).correlation, 3),
         "same_band_pct": round(100 * (bf == bv).mean(), 1),
         "very_high_frozen": len(vhf), "very_high_without_port": len(vhv), "very_high_both": len(vhf & vhv),
         "very_high_jaccard": round(len(vhf & vhv) / max(1, len(vhf | vhv)), 2)}
    if D["pp"].sum() > 2:
        fp, vp = f[D["pp"]], v[D["pp"]]
        r["primary_rho"] = round(spearmanr(fp, vp).correlation, 3)
        k = min(10, len(fp))
        r["primary_top10_in_common"] = len(set(np.argsort(-fp)[:k]) & set(np.argsort(-vp)[:k]))
        r["primary_mean_frozen"] = round(float(fp.mean()), 1)
        r["primary_mean_without_port"] = round(float(vp.mean()), 1)
    rows.append(r)
res_t = pd.DataFrame(rows)
print("=" * 80 + "\nFROZEN SCORE vs SCORE REFITTED WITHOUT THE PORT-VISIT INDICATOR\n" + "=" * 80)
print(f"DBSCAN without port visits: {ncl} clusters, {100 * noise:.1f}% noise")
print(res_t.to_string(index=False))

# analyst ratings (from 06n), if available
rk = TABLES / "06n_review_with_key_R1.csv"
if rk.exists():
    rv = pd.read_csv(rk, dtype={"vessel_id": str})
    test_ids = pd.read_csv(FEAT / "vessel_features_test_v2.csv", usecols=["vessel_id"], dtype=str)["vessel_id"]
    newscore = pd.Series(sc["test"], index=test_ids.values)
    rv["score_without_port"] = rv["vessel_id"].map(newscore)
    print("\n" + "=" * 80 + "\nANALYST RATINGS vs EACH SCORE (ratings as in the last 06n run)\n" + "=" * 80)
    out = []
    for name, d in (("sufficient data (pre-declared)", rv[rv["data_sufficiency"] == "Sufficient"]), ("all vessels", rv)):
        d = d.dropna(subset=["R1"])
        for col, lab in (("score", "frozen"), ("score_without_port", "without port visits")):
            rho, p2 = spearmanr(d[col], d["R1"])
            p1 = p2 / 2 if rho > 0 else 1 - p2 / 2
            out.append({"vessels": name, "score": lab, "n": len(d), "spearman_rho": round(rho, 3), "p_one_sided": round(p1, 4)})
    print(pd.DataFrame(out).to_string(index=False))
    print("Note: 06n_review_with_key_R1.csv holds the ratings of the LAST 06n run (frozen or --set corrected).")
else:
    print("\n(06n_review_with_key_R1.csv not found - run 06n first to add the analyst comparison.)")
res_t.to_csv(TABLES / "06o_port_visit_sensitivity.csv", index=False)
print("\nReading: high agreement means the 2025 results do not depend on the port-visit indicator (and so are")
print("robust to the mid-2025 port-visit drift); low agreement means port visits drive the ranking and the")
print("drift must be treated as a material limitation.")
print("Saved outputs\\tables\\06o_port_visit_sensitivity.csv")
print("Done.")
