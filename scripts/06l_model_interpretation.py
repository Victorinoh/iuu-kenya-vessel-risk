"""
06l_model_interpretation.py
Explains WHY vessels receive their risk score (proposal Section 3.8.5: "feature importance or
explanations appropriate to the selected algorithm"). The frozen model is not changed.

Method (model-agnostic, applied to the whole ensemble)
  Global importance - permutation: each indicator in turn is shuffled across development vessels
    (keeping its realistic distribution) and the ensemble is re-scored; importance = 1 - Spearman
    correlation between the original and the permuted ranking (0 = the ranking ignores it).
  Vessel-level drivers - deviation profile: the indicators on which the vessel differs most from the
    typical development vessel (robust z-score after the model's own log transform and robust
    scaling; |z| = 1 is one inter-quartile range). These are the inputs that make it unusual.
  Ensemble scores are the percentile against the development fleet (before exposure stratification,
  which only re-ranks within exposure groups).

Outputs
  1. Global drivers of High / Very High scores (development and 2025)
  2. Drivers in the primary population (fishing-related vessels active in Kenya's EEZ)
  3. Top three drivers for every 2025 primary-population vessel and every case vessel
  outputs/tables/06l_global_drivers.csv, 06l_vessel_drivers_test.csv, 06l_vessel_drivers_dev.csv

Run from project root, one line at a time:
    python scripts\\06l_model_interpretation.py > outputs\\06l_log.txt
    type outputs\\06l_log.txt
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent.parent
FEAT, TABLES = BASE / "data" / "features", BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
B = joblib.load(BASE / "outputs" / "models" / "06_frozen_primary_model.joblib")
feat, medians = B["features"], B["medians"]
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 120)

NICE = {"gap_max_duration_hours": "longest AIS gap", "gap_avg_duration_hours": "average AIS gap",
        "loitering_max_hours": "longest loitering", "loitering_avg_speed_knots": "loitering speed",
        "loitering_avg_shore_dist_km": "loitering distance from shore (avg)",
        "loitering_min_shore_dist_km": "loitering distance from shore (min)",
        "fishing_hours_max_month": "busiest fishing month", "fishing_hours_per_month": "fishing hours per month",
        "flag_is_known": "flag known", "is_fishing_vessel": "fishing vessel", "gap_count_per_month": "AIS gaps per month",
        "gap_total_hours_per_month": "AIS gap hours per month", "gap_total_distance_km_per_month": "distance dark per month",
        "gap_near_eez_count_per_month": "gaps near EEZ per month", "loitering_total_hours_per_month": "loitering hours per month",
        "loitering_total_distance_km_per_month": "loitering distance per month",
        "port_visit_count_per_month": "port visits per month", "fishing_hours_total_per_month": "fishing hours (total) per month",
        "encounter_count_per_month": "encounters per month", "encounter_total_hours_per_month": "encounter hours per month",
        "fishing_month_share": "share of months fishing"}


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def transform(d):                                 # identical to 06 / 06h
    X = d[feat].astype(float).fillna(medians)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


def ensemble(Xs):
    raw = {"IsolationForest": -B["isolation_forest"].score_samples(Xs), "LOF": -B["lof"].score_samples(Xs),
           "DBSCAN": B["dbscan_core_nn"].kneighbors(B["pca"].transform(Xs))[0][:, 0]}
    return to_pct(B["ensemble_dev_ref"], np.mean([to_pct(B["dev_scores"][m], raw[m]) for m in raw], axis=0))


def scaled(split):
    d = pd.read_csv(FEAT / f"vessel_features_{split}_v2.csv", low_memory=False, dtype={"vessel_id": str})
    X = np.clip(B["scaler"].transform(transform(d)), -50, 50)
    return d, X


def drivers(row_x, k=3, min_z=0.5):
    idx = np.argsort(-np.abs(row_x))[:k]
    txt = "; ".join(f"{NICE.get(feat[j], feat[j])} ({'high' if row_x[j] > 0 else 'low'}, z={row_x[j]:+.1f})"
                    for j in idx if abs(row_x[j]) >= min_z)
    return txt or "no single indicator far from typical - unusual combination of values"


line("1. GLOBAL IMPORTANCE OF EACH INDICATOR (permutation, development set)")
d_dev, X_dev = scaled("dev")
base_dev = ensemble(X_dev)
rng = np.random.default_rng(42)
imp = []
for j, f in enumerate(feat):
    vals = []
    for _ in range(3):
        Xp = X_dev.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        vals.append(1 - spearmanr(base_dev, ensemble(Xp)).correlation)
    imp.append({"indicator": NICE.get(f, f), "feature": f, "importance": round(float(np.mean(vals)), 4)})
imp = pd.DataFrame(imp).sort_values("importance", ascending=False)
imp["share_pct"] = (100 * imp["importance"] / imp["importance"].sum()).round(1)
print(imp[["indicator", "importance", "share_pct"]].to_string(index=False))
imp.to_csv(TABLES / "06l_permutation_importance.csv", index=False)

rows, per_vessel = [], {}
for split in ("dev", "test"):
    d, X = (d_dev, X_dev) if split == "dev" else scaled(split)
    fl = pd.read_csv(FEAT / f"risk_scores_{split}_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False,
                     usecols=lambda c: c in {"vessel_id", "risk_score_stratified", "band_reported", "risk_band_stratified"})
    d = d[["vessel_id"]].merge(fl, on="vessel_id", how="left")
    pp_f = FEAT / f"eez_primary_population_{split}.csv"
    pp = pd.read_csv(pp_f, dtype={"vessel_id": str}) if pp_f.exists() else pd.DataFrame(columns=["vessel_id", "name"])
    groups = {"All vessels": np.ones(len(d), bool),
              "High / Very High (model band)": d["risk_band_stratified"].isin(["High", "Very High"]).values,
              "Primary population": d["vessel_id"].isin(pp["vessel_id"]).values}
    line(f"2. {split.upper()}: HOW HIGH-RISK VESSELS DIFFER FROM TYPICAL (share of vessels with |z| >= 1, i.e. unusual)")
    tab = {}
    for gname, m in groups.items():
        if m.sum():
            tab[f"{gname} (n={int(m.sum())})"] = (100 * (np.abs(X[m]) >= 1).mean(axis=0)).round(1)
            for j, f in enumerate(feat):
                rows.append({"split": split, "group": gname, "indicator": NICE.get(f, f), "feature": f,
                             "share_unusual_pct": round(100 * float((np.abs(X[m][:, j]) >= 1).mean()), 1),
                             "median_z": round(float(np.median(X[m][:, j])), 2)})
    tab = pd.DataFrame(tab, index=[NICE.get(f, f) for f in feat])
    print(tab.sort_values(tab.columns[1] if tab.shape[1] > 1 else tab.columns[0], ascending=False).head(12).to_string())
    out = d.copy()
    out["ensemble_pct"] = (base_dev if split == "dev" else ensemble(X)).round(2)
    out["top_drivers"] = [drivers(X[i]) for i in range(len(out))]
    if "name" in pp.columns:
        out = out.merge(pp[["vessel_id", "name"]], on="vessel_id", how="left")
    out["in_primary_population"] = out["vessel_id"].isin(pp["vessel_id"])
    per_vessel[split] = out
    out[out["risk_band_stratified"].isin(["High", "Very High"]) | out["in_primary_population"]].to_csv(
        TABLES / f"06l_vessel_drivers_{split}.csv", index=False)
    per_vessel[split + "_X"] = (d["vessel_id"].values, X)

line("2025 PRIMARY POPULATION: TOP DRIVERS FOR EACH VESSEL")
t = per_vessel["test"]
t = t[t["in_primary_population"]].sort_values("risk_score_stratified", ascending=False)
print(t[["name", "risk_score_stratified", "band_reported", "top_drivers"]].to_string(index=False))

line("CASE VESSELS")
case_ids = {}
for f, grp in (("iuu_positive_labels.csv", "IUU-listed"), ("open_source_labels.csv", "Alleged in media"),
               ("rav_labels.csv", "Not on IOTC RAV")):
    p = FEAT / f
    if p.exists():
        dd = pd.read_csv(p, dtype=str).fillna("")
        if "confidence" in dd.columns:
            dd = dd[dd["confidence"].str.contains("standard")]
        for c in ("vessel_id", "vessel_ids"):
            if c in dd.columns:
                for v in dd[c]:
                    for x in v.split(";"):
                        if x.strip():
                            case_ids[x.strip()] = grp
for split in ("dev", "test"):
    ids, X = per_vessel[split + "_X"]
    for i, vid in enumerate(ids):
        if vid in case_ids:
            print(f"  [{split}] {case_ids[vid]:<17} {vid[:12]}... | {drivers(X[i])}")

pd.DataFrame(rows).to_csv(TABLES / "06l_global_drivers.csv", index=False)
print("\nReading: permutation importance shows which indicators the ensemble ranking depends on; the deviation")
print("profile shows on which indicators a vessel is unusual ('high'/'low' = above/below the typical development")
print("value; z = inter-quartile ranges). They explain why behaviour is unusual - not that IUU fishing occurred.")
print("Saved outputs\\tables\\06l_permutation_importance.csv, 06l_global_drivers.csv, 06l_vessel_drivers_dev/test.csv")
print("Done.")
