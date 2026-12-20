"""Temporal-split sensitivity (supervisor comment 24).
Study split: objects with any 2025 record were removed from development (object-level split).
Alternative: purely temporal split - all objects' 2021-2024 records form the development set.
The 2025 assessment features are identical under both splits; only the reference population changes.
Args: <study project folder> <temporal-split workspace> <output folder>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler

D, W, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
F = D / "data" / "features"
SEED = 42
EXCLUDED = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
            "is_flag_of_convenience", "foreign_port_pct", "loitering_count"]
ID_COLS = ["vessel_id", "mmsi", "ssvid", "vessel_ssvid"]
LABEL_HINTS = ("label", "tier", "risk", "target", "class", "split", "is_positive", "iuu")
BINS, LABS = [0, 1, 3, 6, 10_000], ["1", "2-3", "4-6", "7+"]

_dev = pd.read_csv(F / "vessel_features_dev_v2.csv", low_memory=False)
_test = pd.read_csv(F / "vessel_features_test_v2.csv", low_memory=False)
numeric = [c for c in _dev.select_dtypes(include=[np.number]).columns
           if c in _test.columns and c not in ID_COLS and c not in EXCLUDED and not c.startswith("ref_")
           and not any(h in c.lower() for h in LABEL_HINTS)]
feat_all = [c for c in numeric if _dev[c].nunique(dropna=True) > 1]


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


def fit_score(dref, dtest):
    feat = [c for c in feat_all if dref[c].nunique(dropna=True) > 1]
    med = dref[feat].median()

    def tf(df):
        X = df[feat].astype(float).fillna(med)
        for c in feat:
            if (X[c] >= 0).all() or (X[c].min() > -1):
                X[c] = np.log1p(X[c].clip(lower=0))
        return X
    sc = RobustScaler().fit(tf(dref))
    Xd = np.clip(sc.transform(tf(dref)), -50, 50)
    Xt = np.clip(sc.transform(tf(dtest)), -50, 50)
    iso = IsolationForest(n_estimators=500, contamination="auto", random_state=SEED, n_jobs=1).fit(Xd)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1).fit(Xd)
    pca = PCA(n_components=0.95, random_state=SEED).fit(Xd)
    Pd, Pt = pca.transform(Xd), pca.transform(Xt)
    kd = NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1]
    eps = float(np.percentile(kd, 95))
    db = DBSCAN(eps=eps, min_samples=10).fit(Pd)
    nn = NearestNeighbors(n_neighbors=1).fit(Pd[db.core_sample_indices_])
    d2 = nn.kneighbors(Pd, n_neighbors=2)[0]
    core = np.zeros(len(Pd), bool); core[db.core_sample_indices_] = True
    sd = {"IF": -iso.score_samples(Xd), "LOF": -lof.negative_outlier_factor_,
          "DB": np.where(core, d2[:, 1], d2[:, 0])}
    st = {"IF": -iso.score_samples(Xt), "LOF": -lof.score_samples(Xt), "DB": nn.kneighbors(Pt)[0][:, 0]}
    ens_ref = np.mean([to_pct(sd[m], sd[m]) for m in sd], axis=0)
    ens_t = np.round(to_pct(ens_ref, np.mean([to_pct(sd[m], st[m]) for m in sd], axis=0)), 2)
    g_ref = pd.cut(pd.to_numeric(dref["ref_exposure_months"], errors="coerce").fillna(1), BINS, labels=LABS).astype(str)
    ref_g = {g: np.sort(np.round(to_pct(ens_ref, ens_ref[(g_ref == g).values]), 2)) for g in LABS}
    g_t = pd.cut(pd.to_numeric(dtest["ref_exposure_months"], errors="coerce").fillna(1), BINS, labels=LABS).astype(str)
    strat = np.array([100.0 * np.searchsorted(ref_g[g], s, side="right") / len(ref_g[g]) for g, s in zip(g_t, ens_t)])
    return pd.DataFrame({"vessel_id": dtest["vessel_id"].values, "ens": ens_t, "strat": np.round(strat, 2)}), len(feat), eps




def rho1(x, y):
    rr, p2 = spearmanr(x, y)
    return rr, (p2 / 2 if rr > 0 else 1 - p2 / 2)


ident = pd.concat([pd.read_csv(F / f"vessel_identity_{s}.csv", dtype={"vessel_id": str},
                               usecols=["vessel_id", "gfw_shiptype"]) for s in ("dev", "test")]).drop_duplicates("vessel_id")
def cls(s):
    return s.fillna("UNKNOWN").replace({"CARRIER": "CARRIER/BUNKER", "BUNKER": "CARRIER/BUNKER",
                                        "SEISMIC_VESSEL": "OTHER", "DISCREPANCY": "OTHER", "PASSENGER": "OTHER"})
GROUPS = [(0, 1, "1"), (1, 3, "2-3"), (3, 6, "4-6"), (6, 10_000, "7+")]
def months_group(a):
    return pd.cut(a, [0, 1, 3, 6, 10_000], labels=["1", "2-3", "4-6", "7+"]).astype(str)

sets = {
    "Study development (2021-24, object split)": (pd.read_csv(F / "vessel_features_dev_v2.csv", dtype={"vessel_id": str}, low_memory=False),
                                                   pd.read_csv(F / "vessel_activity_dev.csv", dtype={"vessel_id": str})),
    "Temporal development (2021-24, all objects)": (pd.read_csv(W / "data/features/vessel_features_dev_v2.csv", dtype={"vessel_id": str}, low_memory=False),
                                                     pd.read_csv(W / "data/features/vessel_activity_dev.csv", dtype={"vessel_id": str})),
    "Assessment (2025)": (pd.read_csv(F / "vessel_features_test_v2.csv", dtype={"vessel_id": str}, low_memory=False),
                          pd.read_csv(F / "vessel_activity_test.csv", dtype={"vessel_id": str})),
}
test_ids = set(sets["Assessment (2025)"][0]["vessel_id"])
both = set(sets["Temporal development (2021-24, all objects)"][0]["vessel_id"]) & test_ids
print("1. COMPOSITION")
print(f"   Objects active in both 2021-2024 and 2025 (excluded from the study's development set): {len(both):,}")
rows = []
for name, (f, act) in sets.items():
    c = cls(f[["vessel_id"]].merge(ident, on="vessel_id", how="left")["gfw_shiptype"]).value_counts(normalize=True) * 100
    a = f[["vessel_id"]].merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")["active_months"].fillna(1)
    g = months_group(a).value_counts(normalize=True) * 100
    r = {"Population": name, "Objects": len(f)}
    for k in ["GEAR", "CARGO", "FISHING", "CARRIER/BUNKER", "OTHER", "UNKNOWN"]:
        r[f"{k} %"] = round(c.get(k, 0), 1)
    for k in ["1", "2-3", "4-6", "7+"]:
        r[f"{k} mo %"] = round(g.get(k, 0), 1)
    r["median months"] = float(a.median())
    rows.append(r)
# the 'both' group itself
f, act = sets["Temporal development (2021-24, all objects)"]
fb = f[f.vessel_id.isin(both)]
c = cls(fb[["vessel_id"]].merge(ident, on="vessel_id", how="left")["gfw_shiptype"]).value_counts(normalize=True) * 100
a = fb[["vessel_id"]].merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")["active_months"].fillna(1)
g = months_group(a).value_counts(normalize=True) * 100
r = {"Population": "Excluded objects (2021-24 records of objects also active in 2025)", "Objects": len(fb)}
for k in ["GEAR", "CARGO", "FISHING", "CARRIER/BUNKER", "OTHER", "UNKNOWN"]:
    r[f"{k} %"] = round(c.get(k, 0), 1)
for k in ["1", "2-3", "4-6", "7+"]:
    r[f"{k} mo %"] = round(g.get(k, 0), 1)
r["median months"] = float(a.median())
rows.append(r)
comp = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(comp.to_string(index=False))
comp.to_csv(O / "16_split_composition.csv", index=False)

print("\n2. REFIT WITH THE TEMPORAL DEVELOPMENT SET (same procedure as the frozen model)")
dev_s, dev_t, test = sets["Study development (2021-24, object split)"][0], sets["Temporal development (2021-24, all objects)"][0], sets["Assessment (2025)"][0]
fz = pd.read_csv(F / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
chk, _, _ = fit_score(dev_s, test)
c0 = fz[["vessel_id", "risk_score_stratified"]].merge(chk, on="vessel_id")
print(f"   check, study split reproduces frozen 2025 scores: max |diff| {(c0.risk_score_stratified - c0.strat).abs().max():.3f}")
ts, nf, eps = fit_score(dev_t, test)
print(f"   temporal reference: {len(dev_t):,} objects, {nf} features, DBSCAN eps {eps:.3f}")
m = fz[["vessel_id", "risk_score_stratified", "band_reported", "data_sufficiency"]].merge(ts.rename(columns={"strat": "t_strat"}), on="vessel_id")
m["t_band"] = np.where(m.data_sufficiency.eq("Insufficient data"), "Insufficient data", band(m.t_strat))
order = ["Very High", "High", "Medium", "Low", "Insufficient data"]
print(f"   all 2025 objects (n={len(m):,}): rho {spearmanr(m.risk_score_stratified, m.t_strat)[0]:.3f}; same band {(m.band_reported == m.t_band).mean():.1%}")
print("   bands, study split:", m.band_reported.value_counts().reindex(order).fillna(0).astype(int).to_dict())
print("   bands, temporal   :", m.t_band.value_counts().reindex(order).fillna(0).astype(int).to_dict())
pp = pd.read_csv(F / "eez_primary_population_test.csv", dtype={"vessel_id": str})[["vessel_id", "name"]].merge(m, on="vessel_id")
suf = pp.data_sufficiency.eq("Sufficient")
print(f"\n3. 2025 PRIMARY POPULATION (n={len(pp)}, {int(suf.sum())} sufficient)")
print(f"   rho {spearmanr(pp.risk_score_stratified, pp.t_strat)[0]:.3f}; top-ten overlap "
      f"{len(set(pp.nlargest(10, 'risk_score_stratified').vessel_id) & set(pp.nlargest(10, 't_strat').vessel_id))} of 10")
print("   bands, study split:", pp.band_reported.value_counts().reindex(order).fillna(0).astype(int).to_dict())
print("   bands, temporal   :", pp.t_band.value_counts().reindex(order).fillna(0).astype(int).to_dict())
print(f"   sufficient-data High/Very High: study {pp.loc[suf,'band_reported'].isin(['High','Very High']).sum()} of {int(suf.sum())}, "
      f"temporal {pp.loc[suf,'t_band'].isin(['High','Very High']).sum()} of {int(suf.sum())}")
rv = pd.read_csv(D / "outputs/tables/06n_review_with_key_R1.csv", dtype={"vessel_id": str})
r = rv[["vessel_id", "R1", "data_sufficiency"]].merge(m[["vessel_id", "risk_score_stratified", "t_strat"]], on="vessel_id")
r = r[pd.to_numeric(r.R1, errors="coerce").notna()].astype({"R1": float})
print("\n4. AGREEMENT WITH CORRECTED 2025 ANALYST RATINGS (one-sided Spearman)")
for lab, sub in (("sufficient data", r[r.data_sufficiency.eq("Sufficient")]), ("all vessels", r)):
    a, b = rho1(sub.risk_score_stratified, sub.R1), rho1(sub.t_strat, sub.R1)
    print(f"   {lab:<16} n={len(sub):>2}  study split rho={a[0]:.3f} (p={a[1]:.3f})   temporal rho={b[0]:.3f} (p={b[1]:.3f})")
pp[["name", "data_sufficiency", "risk_score_stratified", "band_reported", "t_strat", "t_band"]].sort_values(
    "t_strat", ascending=False).to_csv(O / "16_temporal_split_primary_population_2025.csv", index=False)
print("\nSaved 16_split_composition.csv and 16_temporal_split_primary_population_2025.csv")
