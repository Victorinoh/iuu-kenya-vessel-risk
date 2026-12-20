"""
26_exclude_state_vessels.py - supervisor comment: exclude government and naval vessels from the scored population.

State vessels are identified with the same rule as the risk map (08): name pattern (KNS, KCGS, USNS, HMS, INS,
NAVY, COAST GUARD, GOVERNMENT VESSEL) or, for unnamed objects only, a listed state MMSI.
The frozen model is NOT changed. The script
  A. lists the state objects in each dataset;
  B. checks that removing them from the development reference would not change the scores (refit without them);
  C. recomputes every reported primary-population result with state vessels excluded, beside the original value.
Run from the project root:  python scripts\\26_exclude_state_vessels.py > outputs\\26_log.txt
Writes outputs\\tables\\26_state_vessel_exclusion.csv only.
"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, spearmanr
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

BASE = Path(__file__).resolve().parent.parent
FEAT, TAB = BASE / "data" / "features", BASE / "outputs" / "tables"
STATE_MMSI = {"634145000": "KNS SHUPAVU (Kenya Navy)", "369999999": "US GOV VESSEL"}
STATE_NAME_RE = re.compile(r"^(KNS|KCGS|USNS|HMS|INS)\s|\bNAVY\b|\bCOAST\s*GUARD\b|\bGOV(ERNMENT)?\s+VESSEL\b", re.I)
B = joblib.load(BASE / "outputs" / "models" / "06_frozen_primary_model.joblib")
feat, med, scaler = B["features"], B["medians"], B["scaler"]
SEED = 42
pd.set_option("display.width", 220)
ROWS = []


def line(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


def rec(result, original, excluded, note=""):
    ROWS.append({"result": result, "original": original, "state_vessels_excluded": excluded, "note": note})
    print(f"  {result:<70} {str(original):>16}  ->  {str(excluded):<16} {note}")


def mmsi(x):
    s = str(x).strip()
    return re.sub(r"\.0$", "", s) if s not in ("", "nan", "None") else ""


def state_ids(split):
    """State objects among the scored objects of a split, using AIS and identity names."""
    idt = pd.read_csv(FEAT / f"vessel_identity_{split}.csv", dtype=str).fillna("")
    sc = pd.read_csv(FEAT / f"risk_scores_{split}_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False,
                     usecols=lambda c: c in {"vessel_id", "mmsi", "ssvid"})
    name_cols = [c for c in idt.columns if "name" in c.lower()]
    names = idt.groupby("vessel_id")[name_cols].agg(lambda s: " | ".join(sorted(set(v for v in s if v))))
    names = names.apply(lambda r: " | ".join(v for v in r if v), axis=1)
    out = {}
    for _, r in sc.iterrows():
        nm = names.get(r["vessel_id"], "")
        parts = [p.strip() for p in nm.split("|") if p.strip()]
        mm = mmsi(r.get("mmsi")) or mmsi(r.get("ssvid"))
        if any(STATE_NAME_RE.search(p) for p in parts) or (not parts and mm in STATE_MMSI):
            out[r["vessel_id"]] = f"{nm or STATE_MMSI.get(mm, '(no name)')} ({mm})"
    return out


def transform(d):
    X = d[feat].astype(float).fillna(med)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


def sp(x, y):
    r = spearmanr(x, y, alternative="greater")
    return f"{r.correlation:.3f} (p={r.pvalue:.3f}, n={len(x)})"


# ------------------------------------------------------------------ A
line("A. STATE OBJECTS IDENTIFIED")
ST = {s: state_ids(s) for s in ("dev", "test")}
for s, d in ST.items():
    print(f"  {s}: {len(d)} -> " + "; ".join(d.values()))
pp = {s: pd.read_csv(FEAT / f"eez_primary_population_{s}.csv", dtype={"vessel_id": str}) for s in ("dev", "test")}
for s in pp:
    hit = pp[s][pp[s]["vessel_id"].isin(ST[s])]
    print(f"  in the {s} primary population: {len(hit)} -> {hit[['name', 'MMSI', 'score', 'band_reported']].to_dict('records')}")
STATE_2025 = set(ST["test"])

# ------------------------------------------------------------------ B
line("B. DEVELOPMENT REFERENCE: refit without the development state objects (check only; frozen model unchanged)")
dev = pd.read_csv(FEAT / "vessel_features_dev_v2.csv", low_memory=False, dtype={"vessel_id": str})
test = pd.read_csv(FEAT / "vessel_features_test_v2.csv", low_memory=False, dtype={"vessel_id": str})
fl = pd.read_csv(FEAT / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
test = test.merge(fl[["vessel_id", "risk_score_stratified", "data_sufficiency", "gfw_shiptype"]], on="vessel_id", how="left")
keep = ~dev["vessel_id"].isin(ST["dev"])
Xd = np.clip(scaler.transform(transform(dev[keep])), -50, 50)
Xt = np.clip(scaler.transform(transform(test)), -50, 50)
iso = IsolationForest(n_estimators=500, contamination="auto", random_state=SEED, n_jobs=1).fit(Xd)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1).fit(Xd)
pca = PCA(n_components=0.95, random_state=SEED).fit(Xd)
Pd, Pt = pca.transform(Xd), pca.transform(Xt)
eps = float(np.percentile(NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1], 95))
db = DBSCAN(eps=eps, min_samples=10).fit(Pd)
nn = NearestNeighbors(n_neighbors=1).fit(Pd[db.core_sample_indices_])
d2 = nn.kneighbors(Pd, n_neighbors=2)[0]
core = np.zeros(len(Pd), bool)
core[db.core_sample_indices_] = True
sd = {"IF": -iso.score_samples(Xd), "LOF": -lof.negative_outlier_factor_, "DB": np.where(core, d2[:, 1], d2[:, 0])}
stt = {"IF": -iso.score_samples(Xt), "LOF": -lof.score_samples(Xt), "DB": nn.kneighbors(Pt)[0][:, 0]}
ens_ref = np.mean([to_pct(sd[m], sd[m]) for m in sd], axis=0)
ens_t = np.round(to_pct(ens_ref, np.mean([to_pct(sd[m], stt[m]) for m in sd], axis=0)), 2)
dev_pct = np.round(to_pct(ens_ref, ens_ref), 2)
EB, EL = B["exposure_bins"], B["exposure_labels"]
gd = pd.cut(pd.to_numeric(dev.loc[keep, "ref_exposure_months"], errors="coerce").fillna(1), EB, labels=EL).astype(str).values
gt = pd.cut(pd.to_numeric(test["ref_exposure_months"], errors="coerce").fillna(1), EB, labels=EL).astype(str).values
ref = {g: np.sort(dev_pct[gd == g]) for g in EL}
new = np.array([100.0 * np.searchsorted(ref[g], s, side="right") / len(ref[g]) for g, s in zip(gt, ens_t)])
band = lambda p: np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")
old = test["risk_score_stratified"].astype(float).values
print(f"  removed from the reference: {int((~keep).sum())} of {len(dev):,} development objects")
print(f"  2025 scores, refit vs frozen: Spearman {spearmanr(old, new).correlation:.4f}; same band {100 * (band(old) == band(new)).mean():.1f}%; "
      f"max |difference| {np.abs(old - new).max():.2f} points")
mpp = test["vessel_id"].isin(pp["test"]["vessel_id"]) & ~test["vessel_id"].isin(STATE_2025)
print(f"  primary population (state excluded, n={int(mpp.sum())}): Spearman {spearmanr(old[mpp], new[mpp]).correlation:.4f}; "
      f"same band {100 * (band(old[mpp]) == band(new[mpp])).mean():.1f}%")

# ------------------------------------------------------------------ C
line("C. REPORTED RESULTS: original -> state vessels excluded")
p25 = pp["test"]
for lab, P in (("original", p25), ("excluded", p25[~p25["vessel_id"].isin(STATE_2025)])):
    pass
P0, P1 = p25, p25[~p25["vessel_id"].isin(STATE_2025)]
S0, S1 = P0[P0["data_sufficiency"] == "Sufficient"], P1[P1["data_sufficiency"] == "Sufficient"]
hv = lambda s: int(s["band_reported"].isin(["High", "Very High"]).sum())
rec("2025 primary population: objects", len(P0), len(P1))
rec("2025 primary population: objects with sufficient data", len(S0), len(S1))
rec("2025: High or Very High among sufficient", f"{hv(S0)} of {len(S0)}", f"{hv(S1)} of {len(S1)}",
    f"({100 * hv(S1) / len(S1):.0f}%; binomial p vs 20% = {binomtest(hv(S1), len(S1), 0.2, alternative='greater').pvalue:.1e})")
rec("2025: Very High among sufficient", int((S0["band_reported"] == "Very High").sum()), int((S1["band_reported"] == "Very High").sum()))
suff = test["data_sufficiency"] == "Sufficient"
inpp0 = test["vessel_id"].isin(P0["vessel_id"])
rec("2025: AUC primary population vs other sufficient objects",
    round(roc_auc_score(inpp0[suff], old[suff]), 3),
    round(roc_auc_score(inpp0[suff & ~test["vessel_id"].isin(STATE_2025)], old[suff & ~test["vessel_id"].isin(STATE_2025)]), 3))
fish = suff & test["gfw_shiptype"].eq("FISHING")
f1 = fish & ~test["vessel_id"].isin(STATE_2025)
rec("2025: GFW-classified fishing objects (sufficient) High or Very High",
    f"{100 * (old[fish] >= 80).mean():.1f}% of {int(fish.sum())}", f"{100 * (old[f1] >= 80).mean():.1f}% of {int(f1.sum())}")

# Table 17 primary-population column (2025)
Z = pd.DataFrame(np.clip(scaler.transform(transform(test)), -50, 50), columns=feat)
for lab, c in (("AIS gaps per month", "gap_count_per_month"), ("Longest AIS gap", "gap_max_duration_hours"),
               ("Port visits per month", "port_visit_count_per_month"), ("Fishing hours per month", "fishing_hours_per_month"),
               ("Encounter hours per month", "encounter_total_hours_per_month")):
    m0, m1 = test["vessel_id"].isin(P0["vessel_id"]), test["vessel_id"].isin(P1["vessel_id"])
    rec(f"Table 17, 2025 primary population: {lab} unusual (%)", round(100 * (Z.loc[m0, c].abs() >= 1).mean(), 1),
        round(100 * (Z.loc[m1, c].abs() >= 1).mean(), 1))

# analyst assessment (Tables 13 and 14) and Mann-Whitney
r = pd.read_csv(TAB / "06n_review_with_key_R1.csv", dtype={"vessel_id": str})
k = pd.read_csv(TAB / "12_kenya_2025_comparison.csv", dtype={"vessel_id": str})
e = pd.read_csv(TAB / "14_primary_population_comparison.csv", dtype={"vessel_id": str})
r = r.merge(k[["vessel_id", "bench", "bench_np", "loc", "loc_p", "bench_band"]], on="vessel_id", how="left") \
     .merge(e[["vessel_id", "eez_score"]], on="vessel_id", how="left")
st_ids = r.loc[r["vessel_id"].isin(STATE_2025), "Review ID"].tolist()
print(f"  state vessels among the reviewed vessels: {st_ids}")
r1 = r[~r["vessel_id"].isin(STATE_2025)]
for grp, f in (("sufficient data (pre-declared)", lambda d: d[d["data_sufficiency"] == "Sufficient"]),
               ("all vessels", lambda d: d), ("fished inside the EEZ", lambda d: d[d["fished_in_eez"] == True]),
               ("any at-sea activity in the EEZ", lambda d: d[d["at_sea_in_eez"] == True])):
    for col, lab in (("score", "frozen"), ("bench_np", "benchmark, no port"), ("loc", "benchmark + location (main)"),
                     ("loc_p", "benchmark + location, with port"), ("eez_score", "EEZ-only model")):
        a, b = f(r), f(r1)
        rec(f"Analyst rho, {grp}: {lab}", sp(a[col], a["R1"]), sp(b[col], b["R1"]))
for lab, d in (("original", r), ("excluded", r1)):
    h = d[d["risk_band_stratified"].isin(["High", "Very High"])]["R1"]
    l = d[~d["risk_band_stratified"].isin(["High", "Very High"])]["R1"]
    ROWS.append({"result": f"Mean rating High/VH vs Low/Medium ({lab})", "original": "", "state_vessels_excluded":
                 f"{h.mean():.2f} (n={len(h)}) vs {l.mean():.2f} (n={len(l)}); MW p={mannwhitneyu(h, l, alternative='greater').pvalue:.3f}"})
    print(f"  Mean rating High/VH vs Low/Medium, {lab}: {h.mean():.2f} (n={len(h)}) vs {l.mean():.2f} (n={len(l)}); "
          f"Mann-Whitney p={mannwhitneyu(h, l, alternative='greater').pvalue:.3f}")

# fishing-vessel benchmark and EEZ-only bands (2025, sufficient data)
k0, k1 = k[k["data_sufficiency"] == "Sufficient"], k[(k["data_sufficiency"] == "Sufficient") & ~k["vessel_id"].isin(STATE_2025)]
rec("Fishing-vessel benchmark: Very High among sufficient", int((k0["bench_band"] == "Very High").sum()), int((k1["bench_band"] == "Very High").sum()))
e0 = e[(e["data_sufficiency"] == "Sufficient") & (e["eez_band"] != "Insufficient data")]
e1 = e0[~e0["vessel_id"].isin(STATE_2025)]
rec("EEZ-only model: High or Very High among sufficient", f"{e0['eez_band'].isin(['High', 'Very High']).sum()} of {len(e0)}",
    f"{e1['eez_band'].isin(['High', 'Very High']).sum()} of {len(e1)}")

# 2026 (prototype, January-October)
k6 = pd.read_csv(TAB / "12_kenya_2026_comparison.csv", dtype={"vessel_id": str})
st26 = k6["name"].fillna("").apply(lambda n: bool(STATE_NAME_RE.search(n)))
for col, lab in (("band_reported", "frozen"), ("loc_band", "benchmark + location, no port"), ("loc_p_band", "benchmark + location, with port")):
    rec(f"2026: Very High ({lab})", f"{int((k6[col] == 'Very High').sum())} of {len(k6)}",
        f"{int((k6.loc[~st26, col] == 'Very High').sum())} of {int((~st26).sum())}")

# ------------------------------------------------------------------ D
line("D. SETTINGS SENSITIVITY IN THE 2025 PRIMARY POPULATION (Table 10 columns; k = 10 top-ten analysis)")
dfull = pd.read_csv(FEAT / "vessel_features_dev_v2.csv", low_memory=False, dtype={"vessel_id": str})
XD = np.clip(scaler.transform(transform(dfull)), -50, 50)
XT = np.clip(scaler.transform(transform(test)), -50, 50)
GD = pd.cut(pd.to_numeric(dfull["ref_exposure_months"], errors="coerce").fillna(1), EB, labels=EL).astype(str).values


def build(trees=500, k_lof=20, eps_pct=95, min_samples=10, pca_var=0.95):       # as 06m
    i_ = IsolationForest(n_estimators=trees, contamination="auto", random_state=SEED, n_jobs=1).fit(XD)
    l_ = LocalOutlierFactor(n_neighbors=k_lof, novelty=True, n_jobs=1).fit(XD)
    p_ = PCA(n_components=pca_var, random_state=SEED).fit(XD)
    pd_, pt_ = p_.transform(XD), p_.transform(XT)
    kd = NearestNeighbors(n_neighbors=10).fit(pd_).kneighbors(pd_)[0][:, -1]
    db_ = DBSCAN(eps=float(np.percentile(kd, eps_pct)), min_samples=min_samples).fit(pd_)
    nn_ = NearestNeighbors(n_neighbors=1).fit(pd_[db_.core_sample_indices_])
    dd = nn_.kneighbors(pd_, n_neighbors=2)[0]
    cc = np.zeros(len(pd_), bool)
    cc[db_.core_sample_indices_] = True
    a = {"IF": -i_.score_samples(XD), "LOF": -l_.negative_outlier_factor_, "DB": np.where(cc, dd[:, 1], dd[:, 0])}
    b = {"IF": -i_.score_samples(XT), "LOF": -l_.score_samples(XT), "DB": nn_.kneighbors(pt_)[0][:, 0]}
    er = np.mean([to_pct(a[m], a[m]) for m in a], axis=0)
    ens = np.round(to_pct(er, np.mean([to_pct(a[m], b[m]) for m in a], axis=0)), 2)
    dp = np.round(to_pct(er, er), 2)
    rf = {g: np.sort(dp[GD == g]) for g in EL}
    return np.array([100.0 * np.searchsorted(rf[g], x, side="right") / len(rf[g]) for g, x in zip(gt, ens)])


VAR = [("baseline", {})] + [(f"Isolation Forest trees = {v}", {"trees": v}) for v in (100, 250, 1000)] + \
      [(f"LOF neighbours = {v}", {"k_lof": v}) for v in (10, 35, 50)] + \
      [(f"DBSCAN radius = {v}th pct", {"eps_pct": v}) for v in (90, 97.5)] + \
      [(f"DBSCAN min_samples = {v}", {"min_samples": v}) for v in (5, 20)] + \
      [(f"PCA variance = {int(v * 100)}%", {"pca_var": v}) for v in (0.90, 0.99)]
m0 = test["vessel_id"].isin(P0["vessel_id"]).values
m1 = test["vessel_id"].isin(P1["vessel_id"]).values
SC = {n: build(**kw) for n, kw in VAR}
for n, _ in VAR[1:]:
    out = []
    for m in (m0, m1):
        f_, v_ = old[m], SC[n][m]
        out.append(f"rho {spearmanr(f_, v_).correlation:.3f}, top-10 kept {len(set(np.argsort(-f_)[:10]) & set(np.argsort(-v_)[:10]))}")
    rec(f"Table 10 primary population, {n}", out[0], out[1])
f1_, k1_ = old[m1], SC["LOF neighbours = 10"][m1]
su1 = (test["data_sufficiency"] == "Sufficient").values[m1]
nm1 = test.loc[m1, "vessel_id"].map(dict(zip(p25["vessel_id"], p25["name"]))).values
top = np.argsort(-f1_)[:10]
ntop = np.zeros(len(f1_), int)
for n, _ in VAR:
    ntop[np.argsort(-SC[n][m1])[:10]] += 1
print(f"  frozen top ten (state excluded): {', '.join(str(x) for x in nm1[top])}")
print(f"  score range {f1_[top].min():.2f}-{f1_[top].max():.2f}; kept with k = 10: {len(set(top) & set(np.argsort(-k1_)[:10]))}; "
      f"still High or above with k = 10: {int((k1_[top] >= 80).sum())}; insufficient data among the frozen top ten: {int((~su1[top]).sum())}")
print(f"  entrants with k = 10: {', '.join(str(nm1[i]) + ('' if su1[i] else ' (insufficient)') for i in np.argsort(-k1_)[:10] if i not in set(top))}")
print(f"  frozen top-ten objects: in the top ten in {ntop[top].min()}-{ntop[top].max()} of {len(VAR)} configurations")
for lab, mask in (("all", np.ones(len(f1_), bool)), ("sufficient", su1)):
    a, b = f1_[mask], k1_[mask]
    print(f"  {lab}: High+ frozen {int((a >= 80).sum())}, kept with k = 10 {int(((a >= 80) & (b >= 80)).sum())}; "
          f"Very High frozen {int((a >= 95).sum())}, with k = 10 {int((b >= 95).sum())}")

# ------------------------------------------------------------------ E
line("E. PERMUTATION IMPORTANCE, 2025 PRIMARY POPULATION (as script 19, 200 repetitions)")
GROUP = {f: ("AIS gaps" if f.startswith("gap_") else "Loitering" if f.startswith("loitering_") else
             "Encounters" if f.startswith("encounter_") else "Port visits" if f.startswith("port_") else
             "Apparent fishing" if f.startswith("fishing_") else "Vessel context") for f in feat}


def ens_frozen(Xs):
    raw = {"IsolationForest": -B["isolation_forest"].score_samples(Xs), "LOF": -B["lof"].score_samples(Xs),
           "DBSCAN": B["dbscan_core_nn"].kneighbors(B["pca"].transform(Xs))[0][:, 0]}
    return to_pct(B["ensemble_dev_ref"], np.mean([to_pct(B["dev_scores"][m], raw[m]) for m in raw], axis=0))


for lab, ids in (("original", P0["vessel_id"]), ("excluded", P1["vessel_id"])):
    d = test[test["vessel_id"].isin(ids)].reset_index(drop=True)
    X = np.clip(scaler.transform(transform(d)), -50, 50)
    base = ens_frozen(X)
    rng = np.random.default_rng(42)
    imp = {}
    for j, f in enumerate(feat):
        v = []
        for _ in range(200):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            rr = spearmanr(base, ens_frozen(Xp)).correlation
            v.append(0.0 if np.isnan(rr) else 1 - rr)
        imp[f] = np.mean(v)
    tot = sum(imp.values())
    g = pd.Series({f: 100 * x / tot for f, x in imp.items()}).groupby(GROUP).sum().round(1).sort_values(ascending=False)
    print(f"  {lab} (n = {len(d)}): {g.to_dict()}")
    ROWS.append({"result": f"Permutation importance 2025 primary population ({lab}, n={len(d)})", "original": "",
                 "state_vessels_excluded": "; ".join(f"{k} {v}%" for k, v in g.items())})

pd.DataFrame(ROWS).to_csv(TAB / "26_state_vessel_exclusion.csv", index=False)
print("\nSaved outputs\\tables\\26_state_vessel_exclusion.csv. The frozen model and its score files are unchanged.")
print("Done.")
