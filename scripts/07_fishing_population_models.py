"""
07_fishing_population_models.py
Secondary, PRE-DECLARED analysis: models trained on fishing vessels only, using the
extended development data (2019-2024). The frozen primary model (06/06c) is untouched.

Run from INSIDE the ext folder:
    cd ext
    python scripts\\07_fishing_population_models.py > outputs\\07_log.txt
    type outputs\\07_log.txt
    cd ..

--------------------------------------------------------------------------------
PRE-DECLARED DESIGN (fixed before any result was seen)
--------------------------------------------------------------------------------
Population   FISHING / CARRIER / BUNKER vessels (GFW class, 03c).
Split        development = 2019-2024 vessels (ext), test = 2025 vessels (unchanged).
Features     the same v2 per-month features and exclusions as the frozen model (06).

A. UNSUPERVISED (main)
   Trained on dev fishing vessels with SUFFICIENT data (06f rule: not [<=1 month and
   <=2 events]). Isolation Forest (500 trees), LOF (k=20), DBSCAN distance (PCA 95%,
   eps = 95th pct of 10-NN distance) - same settings as 06. Ensemble = mean of the three
   dev percentiles. PRIMARY score = ensemble ranked within exposure group
   (1 / 2-3 / 4-6 / 7+ months) against dev vessels of that group, as in 06c.

B. SUPERVISED / PU (feasibility comparison)
   Positives: 11 IOTC-unauthorised dev identities (05d; 10 distinct vessels).
   Unlabelled: all other dev fishing vessels. Six predictors after the reference study.
   Matched P-vs-U: 10 unlabelled per positive, nearest on log fishing hours per month.
   Leave-one-VESSEL-out evaluation (identities of one hull held out together).
   Models: Logistic Regression and Random Forest (main), SVM and XGBoost (exploratory).
   Sensitivity: only the 5 positives with >= 24 flagged fishing hours.

C. EVALUATION ON 2025 (same for every model, incl. the frozen model re-ranked)
   Percentile within 2025 fishing vessels of:
     - IOTC-unauthorised test vessels (05c, standard confidence)  -> mean, p, share >= 80
     - matched control: unauthorised vs authorised (ON_RAV) test vessels -> AUC
     - alleged / IUU-listed test vessels where present
   Reported for all 2025 fishing vessels and for those with sufficient data.
--------------------------------------------------------------------------------
"""
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

SEED = 42
BASE = Path(__file__).resolve().parent.parent            # ext\
MAIN = BASE.parent                                        # project root (for alleged/listed labels)
FEATURES, PROCESSED = BASE / "data" / "features", BASE / "data" / "processed"
TABLES = BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
ELIGIBLE = {"FISHING", "CARRIER", "BUNKER"}
EXCLUDED = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
            "is_flag_of_convenience", "foreign_port_pct", "loitering_count"]
ID_COLS = ["vessel_id", "mmsi", "ssvid", "vessel_ssvid"]
LABEL_HINTS = ("label", "tier", "risk", "target", "class", "split", "is_positive", "iuu")
SUP_FEATS = ["encounter_count_per_month", "gap_count_per_month", "gap_total_hours_per_month",
             "gap_max_duration_hours", "port_visit_count_per_month", "fishing_hours_per_month"]
MATCH_COL = "fishing_hours_total_per_month"
N_MATCH, STRONG_HOURS = 10, 24
EXPO_BINS, EXPO_LAB = [0, 1, 3, 6, 1e9], ["1", "2-3", "4-6", "7+"]
rng = np.random.default_rng(SEED)
pd.set_option("display.width", 230)

if BASE.name.lower() != "ext":
    sys.exit("Run this from the ext folder:  cd ext  then  python scripts\\07_fishing_population_models.py")


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def clean(s):
    return str(s).replace(".0", "").strip()


# ============================================================ 1. data
line("1. DATA")
dev = pd.read_csv(FEATURES / "vessel_features_dev_v2.csv", low_memory=False, dtype={"vessel_id": str})
test = pd.read_csv(FEATURES / "vessel_features_test_v2.csv", low_memory=False, dtype={"vessel_id": str})


def add_meta(df, split):
    idt = pd.read_csv(FEATURES / f"vessel_identity_{split}.csv", dtype=str,
                      usecols=lambda c: c in {"vessel_id", "gfw_shiptype", "ais_name", "ais_flag"})
    df = df.merge(idt, on="vessel_id", how="left")
    act = pd.read_csv(FEATURES / f"vessel_activity_{split}.csv", dtype={"vessel_id": str})
    df = df.merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")
    df["active_months"] = pd.to_numeric(df["active_months"], errors="coerce").fillna(1)
    n_ev = pd.Series(0.0, index=df["vessel_id"].unique())
    for ev in ("gaps", "loitering", "encounters", "port_visits", "fishing"):
        p = PROCESSED / f"{ev}_{split}.csv"
        if p.exists():
            n_ev = n_ev.add(pd.read_csv(p, usecols=["vessel_id"], dtype=str)["vessel_id"].value_counts(),
                            fill_value=0)
    df["n_events"] = df["vessel_id"].map(n_ev).fillna(0)
    df["sufficient"] = ~((df["active_months"] <= 1) & (df["n_events"] <= 2))
    df["eligible"] = df["gfw_shiptype"].isin(ELIGIBLE)
    df["expo"] = pd.cut(df["active_months"], EXPO_BINS, labels=EXPO_LAB).astype(str)
    return df


dev, test = add_meta(dev, "dev"), add_meta(test, "test")
dfc, tfc = dev[dev["eligible"]].reset_index(drop=True), test[test["eligible"]].reset_index(drop=True)
dtr = dfc[dfc["sufficient"]].reset_index(drop=True)
print(f"Dev vessels {len(dev):,} -> fishing/carrier/bunker {len(dfc):,} -> with sufficient data {len(dtr):,}")
print(f"Test vessels {len(test):,} -> fishing/carrier/bunker {len(tfc):,} "
      f"(sufficient {int(tfc['sufficient'].sum())})")

numeric = [c for c in dev.select_dtypes(include=[np.number]).columns
           if c in test.columns and c not in ID_COLS and c not in EXCLUDED and not c.startswith("ref_")
           and c not in ("active_months", "n_events") and not any(h in c.lower() for h in LABEL_HINTS)]
feat = [c for c in numeric if dtr[c].nunique(dropna=True) > 1]
print(f"Features ({len(feat)}): {feat}")


def transform(df, cols, med):
    X = df[cols].astype(float).fillna(med)
    for c in cols:
        if X[c].min() > -1:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


med = dtr[feat].median()
sc = RobustScaler().fit(transform(dtr, feat, med))
Xd = np.clip(sc.transform(transform(dtr, feat, med)), -50, 50)
Xt = np.clip(sc.transform(transform(tfc, feat, med)), -50, 50)


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


# ============================================================ 2. unsupervised
line("2. UNSUPERVISED MODELS (trained on dev fishing vessels with sufficient data)")
sd, st = {}, {}
iso = IsolationForest(n_estimators=500, random_state=SEED, n_jobs=-1).fit(Xd)
sd["IsolationForest"], st["IsolationForest"] = -iso.score_samples(Xd), -iso.score_samples(Xt)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(Xd)
sd["LOF"], st["LOF"] = -lof.negative_outlier_factor_, -lof.score_samples(Xt)
pca = PCA(n_components=0.95, random_state=SEED).fit(Xd)
Pd, Pt = pca.transform(Xd), pca.transform(Xt)
kd = NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1]
eps = float(np.percentile(kd, 95))
db = DBSCAN(eps=eps, min_samples=10).fit(Pd)
core = Pd[db.core_sample_indices_]
nn = NearestNeighbors(n_neighbors=2).fit(core)
d2 = nn.kneighbors(Pd)[0]
is_core = np.zeros(len(Pd), bool)
is_core[db.core_sample_indices_] = True
sd["DBSCAN"] = np.where(is_core, d2[:, 1], d2[:, 0])
st["DBSCAN"] = nn.kneighbors(Pt, n_neighbors=1)[0][:, 0]
print(f"IF 500 trees | LOF k=20 | DBSCAN PCA {pca.n_components_} comps, eps={eps:.3f}, "
      f"clusters={len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)}, noise={np.mean(db.labels_ == -1):.1%}")
pd_, pt_ = {m: to_pct(sd[m], sd[m]) for m in sd}, {m: to_pct(sd[m], st[m]) for m in sd}
ens_ref = np.mean([pd_[m] for m in sd], axis=0)
ens_t = np.mean([pt_[m] for m in sd], axis=0)
pt_["Ensemble"] = to_pct(ens_ref, ens_t)
strat = np.zeros(len(tfc))
for g in EXPO_LAB:
    ref = ens_ref[(dtr["expo"] == g).values]
    m = (tfc["expo"] == g).values
    if m.any():
        strat[m] = to_pct(ref if len(ref) >= 20 else ens_ref, ens_t[m])
pt_["Ensemble_stratified (PRIMARY)"] = strat
test_scores = pd.DataFrame({"vessel_id": tfc["vessel_id"]})
SAVED = {"design": "07 fishing-population models (pre-declared)", "seed": SEED,
         "features": feat, "medians": med, "scaler": sc,
         "isolation_forest": iso, "lof": lof, "pca": pca, "dbscan_core_nn": nn,
         "dev_scores": sd, "ensemble_dev_ref": ens_ref,
         "ensemble_dev_ref_by_exposure": {g: ens_ref[(dtr["expo"] == g).values] for g in EXPO_LAB},
         "exposure_bins": EXPO_BINS, "exposure_labels": EXPO_LAB, "supervised": {}}
for k, v in pt_.items():
    test_scores[f"unsup_{k}"] = v

# ============================================================ 3. supervised / PU
line("3. SUPERVISED / PU COMPARISON")
pos_tab = pd.read_csv(FEATURES / "training_positives_dev.csv", dtype=str)
pos_tab["hours"] = pd.to_numeric(pos_tab.get("flagged_hours"), errors="coerce").fillna(0)
pos_tab["group"] = pos_tab["vessel_name"].fillna("").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
sfe = [c for c in SUP_FEATS if c in dfc.columns]
print(f"Predictors ({len(sfe)}): {sfe}")
smed = dfc[sfe].median()
ssc = RobustScaler().fit(transform(dfc, sfe, smed))
Sd = ssc.transform(transform(dfc, sfe, smed))
St = ssc.transform(transform(tfc, sfe, smed))
mvar = np.log1p(pd.to_numeric(dfc.get(MATCH_COL, 0), errors="coerce").fillna(0).clip(lower=0)).values


def models():
    m = {"LogisticRegression": lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000),
         "RandomForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                        class_weight="balanced", random_state=SEED, n_jobs=1),
         "SVM (exploratory)": lambda: SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=SEED)}
    if HAVE_XGB:
        m["XGBoost (exploratory)"] = lambda: XGBClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.05, scale_pos_weight=N_MATCH,
            random_state=SEED, eval_metric="logloss", verbosity=0)
    return m


def score(clf, X):
    return clf.decision_function(X) if hasattr(clf, "decision_function") else clf.predict_proba(X)[:, 1]


def matched_u(p_idx, u_pool):
    chosen = set()
    for i in p_idx:
        cand = np.array([u for u in u_pool if u not in chosen])
        near = cand[np.argsort(np.abs(mvar[cand] - mvar[i]), kind="stable")[:N_MATCH]]
        chosen.update(near.tolist())
    return np.array(sorted(chosen))


def run_pu(label, ptab):
    ids = set(ptab["vessel_id"])
    p_idx = np.where(dfc["vessel_id"].isin(ids))[0]
    if len(p_idx) < 3:
        print(f"{label}: only {len(p_idx)} positives found in dev fishing vessels - skipped")
        return None
    grp = dfc["vessel_id"].map(dict(zip(ptab["vessel_id"], ptab["group"])))
    u_all = np.setdiff1d(np.arange(len(dfc)), p_idx)
    groups = grp.iloc[p_idx].unique()
    print(f"\n{label}: {len(p_idx)} positive identities ({len(groups)} vessels), "
          f"{len(u_all)} unlabelled; matched {N_MATCH} U per positive")
    rows = []
    for g in groups:                                   # leave-one-VESSEL-out
        held = p_idx[(grp.iloc[p_idx] == g).values]
        tr_p = np.setdiff1d(p_idx, held)
        u_hold = rng.choice(u_all, size=max(50, len(u_all) // 5), replace=False)
        u_tr = matched_u(tr_p, np.setdiff1d(u_all, u_hold))
        X = np.vstack([Sd[tr_p], Sd[u_tr]])
        y = np.r_[np.ones(len(tr_p)), np.zeros(len(u_tr))]
        for name, make in models().items():
            clf = make().fit(X, y)
            s_u, s_h = score(clf, Sd[u_hold]), score(clf, Sd[held])
            for h, sh in zip(held, s_h):
                rows.append({"model": name, "held_out": g, "pct_vs_unlabelled": 100 * np.mean(s_u < sh)})
    cv = pd.DataFrame(rows)
    summ = cv.groupby("model")["pct_vs_unlabelled"].agg(["mean", "median", "min", "max"]).round(1)
    summ["n_held_out"] = cv.groupby("model").size()
    print("Leave-one-vessel-out: percentile of the held-out positive among held-out unlabelled vessels "
          "(50 = chance)")
    print(summ.to_string())
    cv.to_csv(TABLES / f"07_pu_lovo_{label}.csv", index=False)
    u_fin = matched_u(p_idx, u_all)                    # final fit on all positives -> score 2025
    X = np.vstack([Sd[p_idx], Sd[u_fin]])
    y = np.r_[np.ones(len(p_idx)), np.zeros(len(u_fin))]
    for name, make in models().items():
        clf = make().fit(X, y)
        test_scores[f"sup_{label}_{name}"] = to_pct(score(clf, Sd), score(clf, St))   # vs dev fishing vessels
        SAVED["supervised"][f"{label}_{name}"] = {"model": clf, "dev_scores": score(clf, Sd)}
    SAVED["supervised_preprocessing"] = {"features": sfe, "medians": smed, "scaler": ssc}
    return summ


s_all = run_pu("all11", pos_tab)
s_strong = run_pu("strong", pos_tab[pos_tab["hours"] >= STRONG_HOURS])

# ============================================================ 4. 2025 evaluation
line("4. EVALUATION ON 2025 FISHING VESSELS (same checks for every model)")
rav = pd.read_csv(FEATURES / "rav_labels.csv", dtype=str).fillna("")
vm = pd.read_csv(FEATURES / "rav_vessel_months.csv", dtype=str).fillna("")
unauth = set(rav.loc[(rav["split"] == "test") & rav["confidence"].str.contains("standard"), "vessel_id"])
auth = set(vm.loc[(vm["status"] == "ON_RAV") & (vm["month"].str[:4] == "2025"), "vessel_id"]) - unauth
other = {}
for f, grpn in (("open_source_labels.csv", "alleged"), ("iuu_positive_labels.csv", "iuu_listed")):
    p = MAIN / "data" / "features" / f
    if p.exists():
        d = pd.read_csv(p, dtype=str).fillna("")
        for c in ("vessel_id", "vessel_ids"):
            if c in d.columns:
                for v in d[c]:
                    for x in str(v).split(";"):
                        if clean(x):
                            other[clean(x)] = grpn
fz = MAIN / "data" / "features" / "risk_scores_test_fishing.csv"
if fz.exists():
    f0 = pd.read_csv(fz, dtype={"vessel_id": str}, usecols=lambda c: c in {"vessel_id", "risk_score_fishing"})
    test_scores = test_scores.merge(f0.rename(columns={"risk_score_fishing": "frozen_model_reranked"}),
                                    on="vessel_id", how="left")
test_scores = test_scores.merge(tfc[["vessel_id", "sufficient", "ais_name", "ais_flag", "active_months"]],
                                on="vessel_id", how="left")
score_cols = [c for c in test_scores.columns if c.startswith(("unsup_", "sup_", "frozen_"))]
print(f"IOTC-unauthorised 2025 fishing vessels: {len(unauth & set(tfc['vessel_id']))} | "
      f"authorised comparison: {len(auth & set(tfc['vessel_id']))} | alleged/listed: "
      f"{len(set(other) & set(tfc['vessel_id']))}")

rows = []
for popname, popmask in (("all 2025 fishing", np.ones(len(test_scores), bool)),
                         ("sufficient data only", test_scores["sufficient"].fillna(False).values.astype(bool))):
    T = test_scores[popmask].reset_index(drop=True)
    for c in score_cols:
        s = T[c].rank(pct=True) * 100                  # percentile within this 2025 population
        u = s[T["vessel_id"].isin(unauth)].dropna()
        a = s[T["vessel_id"].isin(auth)].dropna()
        if len(u) == 0:
            continue
        null = np.array([s.sample(len(u), random_state=i).mean() for i in range(2000)])
        auc = p_mc = np.nan
        if len(a):
            mw = mannwhitneyu(u, a, alternative="greater")
            auc, p_mc = mw.statistic / (len(u) * len(a)), mw.pvalue
        o = s[T["vessel_id"].map(clean).isin(other)]
        rows.append({"population": popname, "score": c, "n_unauth": len(u), "mean_pct_unauth": round(u.mean(), 1),
                     "p_vs_chance": round((np.sum(null >= u.mean()) + 1) / 2001, 4),
                     "unauth_pct>=80": f"{int((u >= 80).sum())}/{len(u)}",
                     "n_auth": len(a), "AUC_unauth_vs_auth": round(auc, 3), "p_matched": round(p_mc, 4),
                     "alleged_listed_mean": round(o.mean(), 1) if len(o) else np.nan})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(TABLES / "07_test_evaluation.csv", index=False)
test_scores.to_csv(FEATURES / "fishing_model_scores_test.csv", index=False)

import joblib  # noqa: E402
MODELS_DIR = BASE / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(SAVED, MODELS_DIR / "07_fishing_population_models.joblib")
print(f"\nTrained models saved: {(MODELS_DIR / '07_fishing_population_models.joblib').relative_to(BASE)} "
      f"({len(SAVED['supervised'])} supervised + IF/LOF/DBSCAN + preprocessing)")

line("5. HOW TO READ THIS")
print("* PRIMARY = unsup_Ensemble_stratified (PRIMARY), 'all 2025 fishing' rows.")
print("* 'p_vs_chance': do unauthorised vessels rank above a random set of 2025 fishing vessels?")
print("* 'AUC_unauth_vs_auth': do they rank above AUTHORISED vessels with the same activity? (0.5 = no)")
print("* Supervised rows are feasibility results (10 vessels, 5 strong): indicative, not performance.")
print("* frozen_model_reranked = the original frozen model, re-ranked within 2025 fishing vessels (06e).")
print("\nSaved data/features/fishing_model_scores_test.csv and outputs/tables/07_*.csv")
print("Done.")
