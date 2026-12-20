"""20: remove the binary fishing-vessel indicator from the anomaly features (supervisor comment 38);
the indicator is still used to select the primary population. Same procedure as the frozen model.
Helper code shared with script 17 (reinstate the six variables excluded after the rule-labelled experiment (supervisor comment 26).
Counts are converted to per-active-month rates, as for the other indicators; constant variables are dropped
automatically. Everything else as the frozen model. Run: python scripts\\20_without_fishing_flag.py ."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler
D = Path(sys.argv[1]); F = D / "data" / "features"
SEED = 42; BINS, LABS = [0, 1, 3, 6, 10_000], ["1", "2-3", "4-6", "7+"]
SIX = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
       "is_flag_of_convenience", "foreign_port_pct", "loitering_count"]
RATE = {"gap_intentional_count", "encounter_with_carrier_count", "loitering_count"}
dev = pd.read_csv(F / "vessel_features_dev_v2.csv", low_memory=False, dtype={"vessel_id": str})
test = pd.read_csv(F / "vessel_features_test_v2.csv", low_memory=False, dtype={"vessel_id": str})
# Foreign-port share: 04 looked for port-country columns that the retrieved records do not use, so it was 0 for
# every object. Recomputed here from the anchorage flag of each port visit (start anchorage), Kenya = KEN/KE.
P = Path(sys.argv[2]) if len(sys.argv) > 2 else D / "data" / "processed"
for d, split in ((dev, "dev"), (test, "test")):
    pv = pd.read_csv(P / f"port_visits_{split}.csv", usecols=["vessel_id", "port_visit_start_anchorage.flag"],
                     dtype=str, low_memory=False)
    fl = pv["port_visit_start_anchorage.flag"].fillna("UNKNOWN")
    pv["foreign"] = (~fl.isin({"KEN", "KE", "UNKNOWN"})).astype(int)
    pv = pv[fl.ne("UNKNOWN")]
    share = pv.groupby("vessel_id")["foreign"].mean()
    d["foreign_port_pct"] = d["vessel_id"].map(share).fillna(0)
import joblib
BASEFEAT = joblib.load(D / "outputs/models/06_frozen_primary_model.joblib")["features"]
for d in (dev, test):
    M = pd.to_numeric(d["ref_exposure_months"], errors="coerce").fillna(1).clip(lower=1)
    for c in RATE:
        d[c + "_per_month"] = pd.to_numeric(d[c], errors="coerce").fillna(0) / M
EXTRA = [c + "_per_month" if c in RATE else c for c in SIX]

def to_pct(ref, x):
    ref = np.sort(ref); return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)
def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")
def rho1(x, y):
    r, p2 = spearmanr(x, y); return r, (p2 / 2 if r > 0 else 1 - p2 / 2)

def fit_score(feat_in):
    feat = [c for c in feat_in if dev[c].nunique(dropna=True) > 1]
    med = dev[feat].median()
    def tf(df):
        X = df[feat].astype(float).fillna(med)
        for c in feat:
            if (X[c] >= 0).all() or (X[c].min() > -1):
                X[c] = np.log1p(X[c].clip(lower=0))
        return X
    sc = RobustScaler().fit(tf(dev))
    Xd = np.clip(sc.transform(tf(dev)), -50, 50); Xt = np.clip(sc.transform(tf(test)), -50, 50)
    iso = IsolationForest(n_estimators=500, contamination="auto", random_state=SEED, n_jobs=1).fit(Xd)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1).fit(Xd)
    pca = PCA(n_components=0.95, random_state=SEED).fit(Xd); Pd, Pt = pca.transform(Xd), pca.transform(Xt)
    eps = float(np.percentile(NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1], 95))
    db = DBSCAN(eps=eps, min_samples=10).fit(Pd)
    nn = NearestNeighbors(n_neighbors=1).fit(Pd[db.core_sample_indices_]); d2 = nn.kneighbors(Pd, n_neighbors=2)[0]
    core = np.zeros(len(Pd), bool); core[db.core_sample_indices_] = True
    sd = {"IF": -iso.score_samples(Xd), "LOF": -lof.negative_outlier_factor_, "DB": np.where(core, d2[:, 1], d2[:, 0])}
    st = {"IF": -iso.score_samples(Xt), "LOF": -lof.score_samples(Xt), "DB": nn.kneighbors(Pt)[0][:, 0]}
    er = np.mean([to_pct(sd[m], sd[m]) for m in sd], axis=0)
    et = np.round(to_pct(er, np.mean([to_pct(sd[m], st[m]) for m in sd], axis=0)), 2)
    gr = pd.cut(pd.to_numeric(dev["ref_exposure_months"], errors="coerce").fillna(1), BINS, labels=LABS).astype(str)
    rg = {g: np.sort(np.round(to_pct(er, er[(gr == g).values]), 2)) for g in LABS}
    gt = pd.cut(pd.to_numeric(test["ref_exposure_months"], errors="coerce").fillna(1), BINS, labels=LABS).astype(str)
    s = np.array([100.0 * np.searchsorted(rg[g], v, side="right") / len(rg[g]) for g, v in zip(gt, et)])
    return pd.DataFrame({"vessel_id": test["vessel_id"].values, "s": np.round(s, 2)}), feat


fz = pd.read_csv(F / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
base, bf = fit_score(BASEFEAT)
c0 = fz[["vessel_id", "risk_score_stratified"]].merge(base, on="vessel_id")
print(f"CHECK: frozen features reproduce frozen 2025 scores, max |diff| {(c0.risk_score_stratified - c0.s).abs().max():.3f}")
print(f"is_fishing_vessel = 1 for {dev.is_fishing_vessel.mean():.1%} of development objects")
pp0 = pd.read_csv(F / "eez_primary_population_test.csv", dtype={"vessel_id": str})[["vessel_id"]]
rv = pd.read_csv(D / "outputs/tables/06n_review_with_key_R1.csv", dtype={"vessel_id": str})
order = ["Very High", "High", "Medium", "Low", "Insufficient data"]
s, used = fit_score([f for f in BASEFEAT if f != "is_fishing_vessel"])
m = fz[["vessel_id", "risk_score_stratified", "band_reported", "data_sufficiency", "gfw_shiptype"]].merge(s, on="vessel_id")
m["b"] = np.where(m.data_sufficiency.eq("Insufficient data"), "Insufficient data", band(m.s))
print(f"\nWITHOUT THE FISHING-VESSEL INDICATOR: {len(used)} features")
print(f"  all 2025 objects: rho {spearmanr(m.risk_score_stratified, m.s)[0]:.3f}; same band {(m.band_reported == m.b).mean():.1%}")
fv = m.gfw_shiptype.eq("FISHING")
print(f"  GFW fishing vessels (n={int(fv.sum())}): mean score frozen {m.loc[fv,'risk_score_stratified'].mean():.1f}, without flag {m.loc[fv,'s'].mean():.1f}")
pp = pp0.merge(m, on="vessel_id"); suf = pp.data_sufficiency.eq("Sufficient")
print(f"  primary population (n={len(pp)}): rho {spearmanr(pp.risk_score_stratified, pp.s)[0]:.3f}; mean score frozen {pp.risk_score_stratified.mean():.1f}, without flag {pp.s.mean():.1f}; "
      f"top-ten overlap {len(set(pp.nlargest(10,'risk_score_stratified').vessel_id) & set(pp.nlargest(10,'s').vessel_id))}")
print("  bands frozen      :", pp.band_reported.value_counts().reindex(order).fillna(0).astype(int).to_dict())
print("  bands without flag:", pp.b.value_counts().reindex(order).fillna(0).astype(int).to_dict())
print(f"  High/Very High, sufficient data: frozen {pp.loc[suf,'band_reported'].isin(['High','Very High']).sum()} of {int(suf.sum())}, without flag {pp.loc[suf,'b'].isin(['High','Very High']).sum()} of {int(suf.sum())}")
r = rv[["vessel_id", "R1", "data_sufficiency"]].merge(m[["vessel_id", "s"]], on="vessel_id")
r = r[pd.to_numeric(r.R1, errors="coerce").notna()].astype({"R1": float})
for l2, sub in (("sufficient data", r[r.data_sufficiency.eq("Sufficient")]), ("all vessels", r)):
    a = rho1(sub.s, sub.R1); print(f"  analyst agreement, {l2:<15} n={len(sub)}: rho {a[0]:.3f} (p={a[1]:.3f})")
