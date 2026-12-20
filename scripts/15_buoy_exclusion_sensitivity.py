"""Buoy-exclusion sensitivity: refit the frozen primary pipeline (06h) with GFW 'GEAR' objects
removed from the development reference population; everything else identical."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler

D = Path(sys.argv[1])            # .../iuu_kenya
F, T = D / "data" / "features", D / "outputs" / "tables"
SEED = 42
EXCLUDED = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
            "is_flag_of_convenience", "foreign_port_pct", "loitering_count"]
ID_COLS = ["vessel_id", "mmsi", "ssvid", "vessel_ssvid"]
LABEL_HINTS = ("label", "tier", "risk", "target", "class", "split", "is_positive", "iuu")
BINS, LABS = [0, 1, 3, 6, 10_000], ["1", "2-3", "4-6", "7+"]

dev = pd.read_csv(F / "vessel_features_dev_v2.csv", low_memory=False, dtype={"vessel_id": str})
test = pd.read_csv(F / "vessel_features_test_v2.csv", low_memory=False, dtype={"vessel_id": str})
numeric = [c for c in dev.select_dtypes(include=[np.number]).columns
           if c in test.columns and c not in ID_COLS and c not in EXCLUDED and not c.startswith("ref_")
           and not any(h in c.lower() for h in LABEL_HINTS)]
feat_all = [c for c in numeric if dev[c].nunique(dropna=True) > 1]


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


# ---- 0. check: reproduce the frozen 2025 stratified scores with the full reference
fz = pd.read_csv(F / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
full, nf_full, eps_full = fit_score(dev, test)
chk = fz[["vessel_id", "risk_score_stratified"]].merge(full, on="vessel_id")
print(f"0. Reproduction of frozen 2025 scores: n={len(chk)}, max |diff| = "
      f"{(chk['risk_score_stratified'] - chk['strat']).abs().max():.3f}, "
      f"rho = {spearmanr(chk['risk_score_stratified'], chk['strat'])[0]:.4f} ({nf_full} features, eps {eps_full:.3f})")

# ---- 1. refit without GEAR objects in the reference population
idd = pd.read_csv(F / "vessel_identity_dev.csv", dtype={"vessel_id": str}, usecols=["vessel_id", "gfw_shiptype"])
dev2 = dev.merge(idd, on="vessel_id", how="left")
keep = dev2["gfw_shiptype"].fillna("UNKNOWN").ne("GEAR").values
print(f"\n1. Reference population: {len(dev):,} objects; GEAR removed {int((~keep).sum()):,}; kept {int(keep.sum()):,}")
nb, nf_nb, eps_nb = fit_score(dev[keep].reset_index(drop=True), test)
print(f"   features {nf_nb}, DBSCAN eps {eps_nb:.3f}")

m = fz[["vessel_id", "risk_score_stratified", "data_sufficiency", "band_reported", "gfw_shiptype"]].merge(
    nb.rename(columns={"strat": "nb_strat"}), on="vessel_id")
m["nb_band"] = np.where(m["data_sufficiency"].eq("Insufficient data"), "Insufficient data", band(m["nb_strat"]))
nonbuoy = m["gfw_shiptype"].fillna("").ne("GEAR")
print("\n2. 2025 objects: agreement with the frozen model")
print(f"   all objects (n={len(m):,}): rho = {spearmanr(m.risk_score_stratified, m.nb_strat)[0]:.3f}; "
      f"same reported band {(m.band_reported == m.nb_band).mean():.1%}")
print(f"   non-buoy objects (n={int(nonbuoy.sum()):,}): rho = "
      f"{spearmanr(m.loc[nonbuoy, 'risk_score_stratified'], m.loc[nonbuoy, 'nb_strat'])[0]:.3f}; "
      f"same band {(m.loc[nonbuoy, 'band_reported'] == m.loc[nonbuoy, 'nb_band']).mean():.1%}")
order = ["Very High", "High", "Medium", "Low", "Insufficient data"]
print("   reported bands, all 2025 objects   frozen:", m.band_reported.value_counts().reindex(order).fillna(0).astype(int).to_dict())
print("                                      no-buoy:", m.nb_band.value_counts().reindex(order).fillna(0).astype(int).to_dict())

pp = pd.read_csv(F / "eez_primary_population_test.csv", dtype={"vessel_id": str})
p = pp[["vessel_id", "name"]].merge(m, on="vessel_id")
suf = p["data_sufficiency"].eq("Sufficient")
print(f"\n3. 2025 primary population (n={len(p)} identities, {int(suf.sum())} sufficient data)")
print(f"   rho with frozen (all identities): {spearmanr(p.risk_score_stratified, p.nb_strat)[0]:.3f}")
print("   reported bands  frozen:", p.band_reported.value_counts().reindex(order).fillna(0).astype(int).to_dict())
print("                   no-buoy:", p.nb_band.value_counts().reindex(order).fillna(0).astype(int).to_dict())
hv_f = p.loc[suf, "band_reported"].isin(["High", "Very High"]).sum()
hv_n = p.loc[suf, "nb_band"].isin(["High", "Very High"]).sum()
print(f"   sufficient-data identities High/Very High: frozen {hv_f} of {int(suf.sum())}, no-buoy {hv_n} of {int(suf.sum())}")
t10f = set(p.nlargest(10, "risk_score_stratified").vessel_id); t10n = set(p.nlargest(10, "nb_strat").vessel_id)
print(f"   top-ten overlap: {len(t10f & t10n)} of 10")

rv = pd.read_csv(T / "06n_review_with_key_R1.csv", dtype={"vessel_id": str})
r = rv[["Review ID", "vessel_id", "R1", "data_sufficiency"]].merge(
    m[["vessel_id", "risk_score_stratified", "nb_strat", "nb_band"]], on="vessel_id", how="left")
r = r[pd.to_numeric(r["R1"], errors="coerce").notna()]
r["R1"] = r["R1"].astype(float)
print(f"\n4. Agreement with corrected 2025 analyst ratings (one-sided Spearman)")


def rho1(x, y):
    rr, p2 = spearmanr(x, y)
    return rr, (p2 / 2 if rr > 0 else 1 - p2 / 2)


for lab, sub in (("sufficient data", r[r.data_sufficiency.eq("Sufficient")]), ("all vessels", r)):
    a = rho1(sub.risk_score_stratified, sub.R1); b = rho1(sub.nb_strat, sub.R1)
    print(f"   {lab:<16} n={len(sub):>2}  frozen rho={a[0]:.3f} (p={a[1]:.3f})   no-buoy rho={b[0]:.3f} (p={b[1]:.3f})")
hv = r["nb_band"].isin(["High", "Very High"]); lo = r["nb_band"].isin(["Low", "Medium"])
if hv.sum() and lo.sum():
    u = mannwhitneyu(r.loc[hv, "R1"], r.loc[lo, "R1"], alternative="greater")
    print(f"   no-buoy Mann-Whitney (High/VH n={int(hv.sum())} vs Low/Med n={int(lo.sum())}): "
          f"means {r.loc[hv,'R1'].mean():.2f} vs {r.loc[lo,'R1'].mean():.2f}, p={u.pvalue:.3f}")
p[["name", "data_sufficiency", "risk_score_stratified", "band_reported", "nb_strat", "nb_band"]].sort_values(
    "nb_strat", ascending=False).to_csv(Path(sys.argv[2]) / "buoy_exclusion_primary_population_2025.csv", index=False)
print("\nSaved buoy_exclusion_primary_population_2025.csv")
