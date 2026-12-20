"""16b: strictly object-disjoint split - the 184 objects with records in both periods removed from development.
Run: python scripts\\16b_object_disjoint_split.py ."""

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

D = Path(sys.argv[1])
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



dev=pd.read_csv(F/"vessel_features_dev_v2.csv",dtype={"vessel_id":str},low_memory=False)
test=pd.read_csv(F/"vessel_features_test_v2.csv",dtype={"vessel_id":str},low_memory=False)
ov=set(dev.vessel_id)&set(test.vessel_id); d2=dev[~dev.vessel_id.isin(ov)].reset_index(drop=True)
fz=pd.read_csv(F/"risk_scores_test_final_flagged.csv",dtype={"vessel_id":str},low_memory=False)
s,nf,eps=fit_score(d2,test)
m=fz[["vessel_id","risk_score_stratified","band_reported","data_sufficiency"]].merge(s,on="vessel_id")
m["b"]=np.where(m.data_sufficiency.eq("Insufficient data"),"Insufficient data",band(m.strat))
print("dev objects",len(d2),"removed",len(ov))
print("all 2025 rho %.3f same band %.1f%%"%(spearmanr(m.risk_score_stratified,m.strat)[0],100*(m.band_reported==m.b).mean()))
pp=pd.read_csv(F/"eez_primary_population_test.csv",dtype={"vessel_id":str})[["vessel_id"]].merge(m,on="vessel_id")
suf=pp.data_sufficiency.eq("Sufficient"); o=["Very High","High","Medium","Low","Insufficient data"]
print("pp rho %.3f top10 %d"%(spearmanr(pp.risk_score_stratified,pp.strat)[0],len(set(pp.nlargest(10,'risk_score_stratified').vessel_id)&set(pp.nlargest(10,'strat').vessel_id))))
print("pp bands",pp.b.value_counts().reindex(o).fillna(0).astype(int).to_dict(),"HVH suff",pp.loc[suf,'b'].isin(['High','Very High']).sum())
rv=pd.read_csv(D/"outputs/tables/06n_review_with_key_R1.csv",dtype={"vessel_id":str})
r=rv[["vessel_id","R1","data_sufficiency"]].merge(m[["vessel_id","strat"]],on="vessel_id"); r=r[pd.to_numeric(r.R1,errors='coerce').notna()].astype({"R1":float})
for lab,sub in (("suff",r[r.data_sufficiency.eq("Sufficient")]),("all",r)):
    a=rho1(sub.strat,sub.R1); print(lab,len(sub),"rho %.3f p %.3f"%a)
