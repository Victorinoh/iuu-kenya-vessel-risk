"""
14_eez_restricted_sensitivity.py
Sensitivity of the frozen model to its GEOGRAPHICAL SCOPE.

The frozen model's indicators were built from every GFW event in the retrieval rectangle (38.5-47.5 E,
5.5-0.5 S); only apparent fishing effort was restricted to Kenya's EEZ. Most gaps and loitering events in
the rectangle lie outside the EEZ (GFW region attribution). The proposal defines Kenya's EEZ as the
analytical study area, so this script asks: how different would the model be if it saw ONLY events that GFW
attributes to Kenya's EEZ (MRGID 8349)?

    raw events kept only if GFW's 'regions' attribute lists EEZ 8349   (fishing effort is already EEZ-only)
      -> the study's own preparation code, unchanged (03, 06b, 04, 04b)
      -> the same ensemble and settings as the frozen model (06/06h), refitted on 2021-2024
         (same 21 indicators where they still vary; exposure stratification; bands; sufficiency rule)
      -> 2025 scored; compared with the frozen model for the whole fleet, the primary population and
         the analyst ratings of both reviews (06n 2025 review; 13 blind 2021-2024 review)

The frozen model, its results and the map are not changed. Outputs: outputs\\tables\\14_*.csv,
outputs\\models\\14_eez_only_model.joblib, workspace eez_only\\.

Reading (stated before running): rank agreement with the frozen score of rho >= 0.8 in the primary population
means the geographical scope matters little for the vessels of interest; below 0.5 means the frozen ranking
depends substantially on behaviour outside the EEZ. This is a sensitivity analysis, not a new primary model.

Run from project root, one line at a time (about 10 minutes, no API calls):
    python scripts\\14_eez_restricted_sensitivity.py > outputs\\14_log.txt
    type outputs\\14_log.txt
"""
import os
import re
import shutil
import subprocess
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
from sklearn.preprocessing import RobustScaler

SEED = 42
BASE = Path(__file__).resolve().parent.parent
if BASE.name.lower() in ("ext", "live", "regional", "eez_only"):
    raise SystemExit("Run this from the project root.")
RAW, FEAT, TABLES, MODELS = BASE / "data" / "raw", BASE / "data" / "features", BASE / "outputs" / "tables", BASE / "outputs" / "models"
WS = BASE / "eez_only"
FROZEN = MODELS / "06_frozen_primary_model.joblib"
EVENTS = ["events_gaps.csv", "events_loitering.csv", "events_encounters.csv", "events_port_visits.csv"]
PIPELINE = ["03_data_preparation.py", "06b_diagnostics.py", "04_feature_engineering.py",
            "04b_exposure_normalised_features.py"]
KENYA = re.compile(r"'eez':\s*\[[^\]]*'?8349\b")
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)


def line(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90, flush=True)


def read_csv(p, **kw):
    try:
        return pd.read_csv(p, low_memory=False, **kw)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


for p in [FROZEN] + [RAW / f for f in EVENTS + ["fishing_effort.csv"]] + [BASE / "scripts" / s for s in PIPELINE]:
    if not p.exists():
        raise SystemExit(f"{p.relative_to(BASE)} not found.")

# ====================================================================== 1. filter to Kenya's EEZ
line("1. EVENTS ATTRIBUTED BY GFW TO KENYA'S EEZ (MRGID 8349), 2021-2025")
if WS.exists():
    shutil.rmtree(WS)
for d in ("data/raw", "data/processed", "data/features", "scripts", "logs", "outputs/tables", "outputs/figures"):
    (WS / d).mkdir(parents=True, exist_ok=True)
rows = []
for f in EVENTS:
    d = read_csv(RAW / f)
    yr = pd.to_datetime(d["start"], utc=True, errors="coerce").dt.year
    d = d[yr.between(2021, 2025)]
    keep = d["regions"].astype(str).str.contains(KENYA)
    d[keep].to_csv(WS / "data" / "raw" / f, index=False)
    rows.append({"events": f.replace("events_", "").replace(".csv", ""), "retrieval_area": len(d),
                 "inside_kenya_eez": int(keep.sum()), "share_pct": round(100 * keep.mean(), 1)})
shutil.copy2(RAW / "fishing_effort.csv", WS / "data" / "raw" / "fishing_effort.csv")
if (RAW / "vessel_identity.csv").exists():
    shutil.copy2(RAW / "vessel_identity.csv", WS / "data" / "raw" / "vessel_identity.csv")
scope = pd.DataFrame(rows)
print("  " + scope.to_string(index=False).replace("\n", "\n  "))
print("  Apparent fishing effort: already restricted to Kenya's EEZ at retrieval (unchanged).")

# ====================================================================== 2. same preparation code
line("2. PREPARATION (03 -> 06b -> 04 -> 04b, study code unchanged)")
env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
for s in PIPELINE:
    t = (BASE / "scripts" / s).read_text(encoding="utf-8")
    if s == "06b_diagnostics.py":   # print-only guard for an empty event file, as in 09
        t = t.replace('print(f"  {p.name:<28} date col', 'if len(df): print(f"  {p.name:<28} date col', 1)
    (WS / "scripts" / s).write_text(t, encoding="utf-8")
for s in PIPELINE:
    r = subprocess.run([sys.executable, str(WS / "scripts" / s)], cwd=WS, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WS / "logs" / f"{Path(s).stem}.txt").write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
    ok = r.returncode == 0 or (s == "06b_diagnostics.py" and (WS / "data/features/vessel_activity_test.csv").exists())
    print(f"  {s:<40} {'ok' if ok else 'FAILED'}   (log: eez_only\\logs\\{Path(s).stem}.txt)", flush=True)
    if not ok:
        tail = "\n".join((r.stderr or r.stdout or "").strip().splitlines()[-12:])
        raise SystemExit(f"{s} failed:\n{tail}")


def load(split):
    f = read_csv(WS / "data" / "features" / f"vessel_features_{split}_v2.csv", dtype={"vessel_id": str})
    act = read_csv(WS / "data" / "features" / f"vessel_activity_{split}.csv", dtype={"vessel_id": str})
    f = f.merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")
    f["active_months"] = pd.to_numeric(f["active_months"], errors="coerce").fillna(1)
    n_ev = pd.Series(0, index=f["vessel_id"].unique(), dtype=float)
    for ev in ("gaps", "loitering", "encounters", "port_visits", "fishing"):
        d = read_csv(WS / "data" / "processed" / f"{ev}_{split}.csv", usecols=["vessel_id"], dtype=str)
        if len(d):
            n_ev = n_ev.add(d["vessel_id"].value_counts(), fill_value=0)
    f["n_events"] = f["vessel_id"].map(n_ev).fillna(0).astype(int)
    f["sufficient"] = ~((f["active_months"] <= 1) & (f["n_events"] <= 2))
    return f


dev, test = load("dev"), load("test")
fz_dev = read_csv(FEAT / "risk_scores_dev_final_flagged.csv", dtype={"vessel_id": str})
fz_test = read_csv(FEAT / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str})
print(f"\n  Vessels modelled: development {len(dev):,} (frozen model: {len(fz_dev):,}) | "
      f"2025 {len(test):,} (frozen model: {len(fz_test):,})")

# ====================================================================== 3. refit the same ensemble
line("3. SAME ENSEMBLE AND SETTINGS AS THE FROZEN MODEL, REFITTED ON EEZ-ONLY INDICATORS")
FZ = joblib.load(FROZEN)
EB, EL = FZ["exposure_bins"], FZ["exposure_labels"]
feat = [c for c in FZ["features"] if c in dev.columns and dev[c].astype(float).nunique(dropna=True) > 1]
dropped = [c for c in FZ["features"] if c not in feat]
print(f"  Indicators: {len(feat)} of 21" + (f" | constant or absent inside the EEZ, so not usable: {dropped}" if dropped else ""))
nz = {c: round(100 * (dev[c].astype(float) > 0).mean(), 1) for c in feat if "gap" in c}
if nz:
    print(f"  Development vessels with any non-zero gap indicator (%): {nz}")
medians = dev[feat].astype(float).median()


def tf(d):                                              # identical to 06 / 06h
    X = d.reindex(columns=feat).astype(float).fillna(medians)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def to_pct(r, x):
    r = np.sort(r)
    return 100.0 * np.searchsorted(r, x, side="right") / len(r)


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


scaler = RobustScaler().fit(tf(dev))
Xd, Xt = np.clip(scaler.transform(tf(dev)), -50, 50), np.clip(scaler.transform(tf(test)), -50, 50)
iso = IsolationForest(n_estimators=500, contamination="auto", random_state=SEED, n_jobs=1).fit(Xd)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1).fit(Xd)
pca = PCA(n_components=0.95, random_state=SEED).fit(Xd)
Pd, Pt = pca.transform(Xd), pca.transform(Xt)
kd = NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1]
eps = float(np.percentile(kd, 95))
db = DBSCAN(eps=eps, min_samples=10).fit(Pd)
nn = NearestNeighbors(n_neighbors=1).fit(Pd[db.core_sample_indices_])
d2 = nn.kneighbors(Pd, n_neighbors=2)[0]
core = np.zeros(len(Pd), bool)
core[db.core_sample_indices_] = True
sd = {"IF": -iso.score_samples(Xd), "LOF": -lof.negative_outlier_factor_, "DB": np.where(core, d2[:, 1], d2[:, 0])}
st = {"IF": -iso.score_samples(Xt), "LOF": -lof.score_samples(Xt), "DB": nn.kneighbors(Pt)[0][:, 0]}
ens_ref = np.mean([to_pct(sd[k], sd[k]) for k in sd], axis=0)
gd = pd.cut(dev["active_months"], EB, labels=EL).astype(str).values
dev_pct = np.round(to_pct(ens_ref, ens_ref), 2)
by_g = {g: np.sort(dev_pct[gd == g]) for g in EL}


def strat(ens, grp):
    out = []
    for g, s in zip(grp, ens):
        r = by_g.get(g, np.array([]))
        r = r if len(r) else np.sort(dev_pct)
        out.append(100.0 * np.searchsorted(r, s, side="right") / len(r))
    return np.round(out, 2)


dev["eez_score"] = strat(dev_pct, gd)
test["eez_score"] = strat(np.round(to_pct(ens_ref, np.mean([to_pct(sd[k], st[k]) for k in sd], axis=0)), 2),
                          pd.cut(test["active_months"], EB, labels=EL).astype(str).values)
for d in (dev, test):
    d["eez_band"] = np.where(d["sufficient"], band(d["eez_score"]), "Insufficient data")
ncl = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
print(f"  PCA {pca.n_components_} components | DBSCAN eps {eps:.3f}, {ncl} clusters, {100 * (db.labels_ == -1).mean():.1f}% noise")
joblib.dump({"design": "Frozen-model settings refitted on events attributed to Kenya's EEZ only (14)", "features": feat,
             "medians": medians, "scaler": scaler, "isolation_forest": iso, "lof": lof, "pca": pca, "dbscan_core_nn": nn,
             "dbscan_eps": eps, "dev_scores": sd, "ensemble_dev_ref": ens_ref, "ensemble_dev_ref_by_exposure": by_g,
             "exposure_bins": EB, "exposure_labels": EL}, MODELS / "14_eez_only_model.joblib")
print("  Saved outputs\\models\\14_eez_only_model.joblib (the frozen model is unchanged)")

# ====================================================================== 4. comparisons
line("4. EEZ-ONLY SCORE vs FROZEN SCORE")
ORDER = ["Very High", "High", "Medium", "Low", "Insufficient data"]


def bands(s):
    v = pd.Series(s).value_counts()
    return {b: int(v.get(b, 0)) for b in ORDER}


m = fz_test[["vessel_id", "risk_score_stratified", "band_reported"]].merge(test[["vessel_id", "eez_score", "eez_band"]], on="vessel_id")
r_all = spearmanr(m["risk_score_stratified"], m["eez_score"]).correlation
print(f"  2025 vessels in both: {len(m):,} | rank agreement rho {r_all:.2f} | same band {100 * (m['band_reported'] == m['eez_band']).mean():.1f}%")
pp = read_csv(FEAT / "eez_primary_population_test.csv", dtype={"vessel_id": str})
k = pp[["vessel_id", "name", "flag", "score", "band_reported", "data_sufficiency"]].merge(
    test[["vessel_id", "eez_score", "eez_band", "active_months", "n_events"]], on="vessel_id", how="left")
print(f"\n  2025 primary population: {len(k)} identities, {int(k['eez_score'].notna().sum())} with EEZ-only records")
summ = pd.DataFrame({"frozen (retrieval area)": bands(k["band_reported"]),
                     "EEZ only": bands(k["eez_band"].fillna("missing"))}).T
print("  " + summ.to_string().replace("\n", "\n  "))
kk = k.dropna(subset=["eez_score"])
r_pp = spearmanr(kk["score"], kk["eez_score"]).correlation
top = min(10, len(kk))
ov = len(set(kk.nlargest(top, "score")["vessel_id"]) & set(kk.nlargest(top, "eez_score")["vessel_id"]))
print(f"  Rank agreement in the primary population: rho {r_pp:.2f} | top {top} in common: {ov}")
verdict = ("scope matters little for the vessels of interest" if r_pp >= 0.8 else
           "the frozen ranking depends substantially on behaviour outside the EEZ" if r_pp < 0.5 else
           "scope matters moderately")
print(f"  Reading (stated in advance): {verdict}")
show = kk.sort_values("eez_score", ascending=False)[["name", "flag", "score", "band_reported", "eez_score", "eez_band", "n_events"]].copy()
show["name"] = show["name"].astype(str).str[:22]
show.columns = ["name", "flag", "frozen", "frozen_band", "eez_only", "eez_band", "EEZ events"]
print("\n  " + show.round(1).to_string(index=False).replace("\n", "\n  "))
k.to_csv(TABLES / "14_primary_population_comparison.csv", index=False)


def rho1(x, y):
    r, p2 = spearmanr(x, y)
    return r, (p2 / 2 if r > 0 else 1 - p2 / 2)


line("5. ANALYST RATINGS vs EACH SCORE (both reviews; descriptive)")
res = []
rv = read_csv(TABLES / "06n_review_with_key_R1.csv", dtype={"vessel_id": str})
if len(rv):
    a = rv.merge(test[["vessel_id", "eez_score"]], on="vessel_id", how="left").dropna(subset=["R1"])
    a["R1"] = pd.to_numeric(a["R1"], errors="coerce")
    a = a.dropna(subset=["R1"])
    for g, d in (("2025: sufficient data", a[a["data_sufficiency"] == "Sufficient"]), ("2025: all", a),
                 ("2025: fished in the EEZ", a[a["fished_in_eez"].astype(str).str.lower() == "true"])):
        d = d.dropna(subset=["eez_score"])
        if len(d) >= 4:
            rf, pf = rho1(d["score"], d["R1"])
            re_, pe = rho1(d["eez_score"], d["R1"])
            res.append({"review": g, "n": len(d), "rho_frozen": round(rf, 3), "p_frozen": round(pf, 4),
                        "rho_eez_only": round(re_, 3), "p_eez_only": round(pe, 4)})
else:
    print("  (06n_review_with_key_R1.csv not found - 2025 review skipped)")
r13 = read_csv(TABLES / "13_dev_review_with_scores.csv", dtype={"vessel_id": str})
if len(r13):
    b = r13.merge(dev[["vessel_id", "eez_score"]], on="vessel_id", how="left")
    b = b[pd.to_numeric(b["rating"], errors="coerce").notna()]
    b["rating"] = pd.to_numeric(b["rating"])
    for g, d in (("2021-2024 blind: sufficient data", b[b["data_sufficiency"] == "Sufficient"]), ("2021-2024 blind: all", b)):
        d = d.dropna(subset=["eez_score", "frozen"])
        if len(d) >= 4:
            rf, pf = rho1(d["frozen"], d["rating"])
            re_, pe = rho1(d["eez_score"], d["rating"])
            res.append({"review": g, "n": len(d), "rho_frozen": round(rf, 3), "p_frozen": round(pf, 4),
                        "rho_eez_only": round(re_, 3), "p_eez_only": round(pe, 4)})
else:
    print("  (13_dev_review_with_scores.csv not found - 2021-2024 review skipped)")
res = pd.DataFrame(res)
if len(res):
    print("  " + res.to_string(index=False).replace("\n", "\n  "))
    res.to_csv(TABLES / "14_analyst_comparison.csv", index=False)
print("  Note: 2021-2024 scores are in-sample for both models (those vessels are in the development data).")

scope.to_csv(TABLES / "14_event_scope.csv", index=False)
pd.DataFrame([{"vessels_dev_frozen": len(fz_dev), "vessels_dev_eez_only": len(dev), "vessels_2025_frozen": len(fz_test),
               "vessels_2025_eez_only": len(test), "indicators_used": len(feat), "indicators_dropped": "; ".join(dropped),
               "rho_2025_all": round(r_all, 3), "rho_primary_population": round(r_pp, 3), "top10_in_common": ov}]).to_csv(
    TABLES / "14_eez_only_summary.csv", index=False)
print("\nTables: outputs\\tables\\14_event_scope.csv, 14_eez_only_summary.csv, 14_primary_population_comparison.csv, "
      "14_analyst_comparison.csv")
print("Done.")
