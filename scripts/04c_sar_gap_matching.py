"""
04c_sar_gap_matching.py
Links DARK radar detections (Sentinel-1, no AIS match) to AIS gaps and builds
radar-based vessel features.

Method (space-time prism)
-------------------------
A vessel that switches AIS off at point A (time t0) and back on at point B (t1)
can only have been where it could reach from A and still get to B in time.
A dark detection D at time t (t0 <= t <= t1) is CONSISTENT with that gap if
    dist(A, D) <= v_max * (t - t0)   and   dist(D, B) <= v_max * (t1 - t)
with v_max = 15 knots. A gap is "radar-covered" if ANY radar detection
(dark or matched) falls in its prism - i.e. the satellite was looking there.

Safeguards
----------
* Port areas (10 km around Kenyan ports) are excluded - harbour craft without
  AIS would otherwise inflate dark counts.
* A time-shift null model (radar times moved +/- 14 and 28 days) shows how many
  matches arise by chance. Only an excess over the null is meaningful.
* Pipeline drift (dark share fell from ~35% to ~17% when GFW changed pipeline in
  2025) is handled by expressing each vessel's matches relative to the
  match rate of its gap's YEAR (ratio to expected, ~1 = typical).

Inputs : data/processed/sar_kenya_detections.csv      (01b_sar_detections.py)
         data/processed/gaps_{dev,test}.csv
         data/features/vessel_features_{dev,test}_v2.csv
         data/features/sar_vessel_counts_{dev,test}.csv  (optional)
Outputs: data/features/sar_gap_matches_{dev,test}.csv    (one row per matched gap)
         data/features/vessel_features_{dev,test}_v3.csv (v2 + radar features)
         outputs/tables/04c_*.csv

Run from project root:
    python scripts\\04c_sar_gap_matching.py > outputs\\04c_log.txt
    type outputs\\04c_log.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
PROCESSED = BASE / "data" / "processed"
FEATURES = BASE / "data" / "features"
TABLES = BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

V_MAX_KMH = 15 * 1.852            # 15 knots
TIME_PAD_H = 1.0                  # tolerance on gap start/end times (hours)
PORT_RADIUS_KM = 10.0
NULL_SHIFTS_DAYS = [-28, -14, 14, 28]
# Approximate port positions (lat, lon)
PORTS = {"Mombasa": (-4.06, 39.67), "Lamu": (-2.27, 40.90), "Malindi": (-3.22, 40.12),
         "Kilifi": (-3.63, 39.85), "Shimoni": (-4.65, 39.38), "Vanga": (-4.66, 39.22)}
OFF_LAT, OFF_LON = "gap_off_position.lat", "gap_off_position.lon"
ON_LAT, ON_LON = "gap_on_position.lat", "gap_on_position.lon"


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def hav(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ------------------------------------------------------------------ radar data
line("1. RADAR DETECTIONS")
sar = pd.read_csv(PROCESSED / "sar_kenya_detections.csv", low_memory=False)
sar["timestamp"] = pd.to_datetime(sar["timestamp"], utc=True, format="mixed")
sar["dark"] = sar["dark"].astype(str).str.lower().eq("true")
near_port = np.zeros(len(sar), dtype=bool)
for name, (plat, plon) in PORTS.items():
    hit = hav(sar["lat"].values, sar["lon"].values, plat, plon) <= PORT_RADIUS_KM
    if hit.any():
        print(f"  {name:<8} {int(hit.sum()):>5} detections within {PORT_RADIUS_KM:.0f} km "
              f"({int((hit & sar['dark'].values).sum())} dark)")
    near_port |= hit
sar = sar[~near_port].reset_index(drop=True)
print(f"After excluding port areas: {len(sar):,} detections, {int(sar['dark'].sum()):,} dark")

T_ALL = sar["timestamp"].values.astype("datetime64[s]").astype(np.int64) / 3600.0  # hours
LAT_ALL, LON_ALL, DARK = sar["lat"].values, sar["lon"].values, sar["dark"].values
order = np.argsort(T_ALL)
T_ALL, LAT_ALL, LON_ALL, DARK = T_ALL[order], LAT_ALL[order], LON_ALL[order], DARK[order]


def match_gaps(g, shift_h=0.0):
    """For each gap return (#radar detections in prism, #dark detections in prism)."""
    t = T_ALL + shift_h
    n_any = np.zeros(len(g), dtype=np.int32)
    n_dark = np.zeros(len(g), dtype=np.int32)
    t0s, t1s = g["t0"].values, g["t1"].values
    alat, alon, blat, blon = (g[OFF_LAT].values, g[OFF_LON].values,
                              g[ON_LAT].values, g[ON_LON].values)
    lo = np.searchsorted(t, t0s - TIME_PAD_H, side="left")
    hi = np.searchsorted(t, t1s + TIME_PAD_H, side="right")
    for i in np.nonzero(hi > lo)[0]:
        sl = slice(lo[i], hi[i])
        dt0 = np.clip(t[sl] - t0s[i], 0, None) + TIME_PAD_H
        dt1 = np.clip(t1s[i] - t[sl], 0, None) + TIME_PAD_H
        ok = ((hav(alat[i], alon[i], LAT_ALL[sl], LON_ALL[sl]) <= V_MAX_KMH * dt0)
              & (hav(LAT_ALL[sl], LON_ALL[sl], blat[i], blon[i]) <= V_MAX_KMH * dt1))
        n_any[i] = ok.sum()
        n_dark[i] = (ok & DARK[sl]).sum()
    return n_any, n_dark


# ------------------------------------------------------------------ per split
year_rate = {}
results = {}
for split in ("dev", "test"):
    line(f"2. GAP MATCHING - {split.upper()}")
    g = pd.read_csv(PROCESSED / f"gaps_{split}.csv", low_memory=False,
                    usecols=lambda c: c in {"start", "end", "vessel_id", "gap_intentional_disabling",
                                            "gap_duration_hours", OFF_LAT, OFF_LON, ON_LAT, ON_LON})
    g = g.dropna(subset=["start", "end", "vessel_id", OFF_LAT, OFF_LON, ON_LAT, ON_LON]).copy()
    g["vessel_id"] = g["vessel_id"].astype(str)
    ts = pd.to_datetime(g["start"], utc=True, format="mixed")
    te = pd.to_datetime(g["end"], utc=True, format="mixed")
    g["t0"] = ts.values.astype("datetime64[s]").astype(np.int64) / 3600.0
    g["t1"] = te.values.astype("datetime64[s]").astype(np.int64) / 3600.0
    g["year"] = ts.dt.year
    g = g[g["t1"] >= g["t0"]].reset_index(drop=True)

    g["sar_any"], g["sar_dark"] = match_gaps(g)
    g["covered"] = g["sar_any"] > 0
    g["dark_match"] = g["sar_dark"] > 0
    cov, dm = int(g["covered"].sum()), int(g["dark_match"].sum())
    print(f"Gaps: {len(g):,} | radar-covered: {cov:,} ({100 * cov / max(1, len(g)):.1f}%) | "
          f"with a dark detection in prism: {dm:,} "
          f"({100 * dm / max(1, cov):.1f}% of covered)")

    # Null model: shift radar times
    null_rates = []
    for d in NULL_SHIFTS_DAYS:
        a, k = match_gaps(g, shift_h=24.0 * d)
        null_rates.append(100 * (k > 0).sum() / max(1, (a > 0).sum()))
    obs_rate = 100 * dm / max(1, cov)
    print(f"Null model (radar times shifted {NULL_SHIFTS_DAYS} days): "
          f"dark-match rate {np.mean(null_rates):.1f}% (range {min(null_rates):.1f}-{max(null_rates):.1f}) "
          f"vs observed {obs_rate:.1f}%")

    # Long gaps make huge prisms - show rates by gap length
    g["dur_band"] = pd.cut(g["gap_duration_hours"].fillna((g["t1"] - g["t0"])),
                           [0, 12, 24, 72, 1e9], labels=["<12h", "12-24h", "24-72h", ">72h"])
    tab = g[g["covered"]].groupby("dur_band", observed=False).agg(
        covered=("covered", "sum"), dark_match=("dark_match", "sum"))
    tab["match_%"] = (100 * tab["dark_match"] / tab["covered"].replace(0, np.nan)).round(1)
    print("\nAmong radar-covered gaps, by gap length:\n", tab.to_string())

    yr = g[g["covered"]].groupby("year").agg(covered=("covered", "sum"),
                                             dark_match=("dark_match", "sum"))
    yr["match_rate"] = yr["dark_match"] / yr["covered"]
    print("\nBy year:\n", yr.round(3).to_string())
    year_rate.update(yr["match_rate"].to_dict())
    pd.concat([tab.assign(split=split)]).to_csv(TABLES / f"04c_match_by_duration_{split}.csv")
    yr.assign(split=split).to_csv(TABLES / f"04c_match_by_year_{split}.csv")
    pd.DataFrame({"shift_days": NULL_SHIFTS_DAYS, "null_rate_%": np.round(null_rates, 2),
                  "observed_rate_%": round(obs_rate, 2)}).to_csv(
        TABLES / f"04c_null_model_{split}.csv", index=False)
    g[g["dark_match"]].drop(columns=["t0", "t1"]).to_csv(
        FEATURES / f"sar_gap_matches_{split}.csv", index=False)
    results[split] = g

# ------------------------------------------------------------------ features
line("3. RADAR FEATURES PER VESSEL")
for split, g in results.items():
    g["expected"] = np.where(g["covered"], g["year"].map(year_rate).fillna(0), 0.0)
    v = g.groupby("vessel_id").agg(sar_gaps_covered=("covered", "sum"),
                                   sar_gaps_dark_match=("dark_match", "sum"),
                                   _expected=("expected", "sum")).reset_index()
    # Year-relative ratio (handles pipeline drift); smoothed so few gaps -> ~1
    v["sar_dark_gap_ratio"] = (v["sar_gaps_dark_match"] + 0.5) / (v["_expected"] + 0.5)
    v = v.drop(columns="_expected")

    fpath = FEATURES / f"vessel_features_{split}_v2.csv"
    fx = pd.read_csv(fpath, low_memory=False)
    fx["vessel_id"] = fx["vessel_id"].astype(str)
    fx = fx.drop(columns=[c for c in fx.columns if c.startswith("sar_")], errors="ignore")
    fx = fx.merge(v, on="vessel_id", how="left")
    fx["sar_gaps_covered"] = fx["sar_gaps_covered"].fillna(0)
    fx["sar_gaps_dark_match"] = fx["sar_gaps_dark_match"].fillna(0)
    fx["sar_dark_gap_ratio"] = fx["sar_dark_gap_ratio"].fillna(1.0)   # no evidence -> neutral

    sc = FEATURES / f"sar_vessel_counts_{split}.csv"
    if sc.exists():
        s = pd.read_csv(sc, dtype={"vessel_id": str}).dropna(subset=["vessel_id"])
        s = s.groupby("vessel_id", as_index=False)["sar_sightings"].sum()
        fx = fx.merge(s, on="vessel_id", how="left")
        fx["sar_sightings"] = fx["sar_sightings"].fillna(0)
        if "ref_exposure_months" in fx.columns:
            fx["sar_sightings_per_month"] = fx["sar_sightings"] / fx["ref_exposure_months"].clip(lower=1)
            fx = fx.drop(columns="sar_sightings")
        else:
            fx = fx.rename(columns={"sar_sightings": "sar_sightings_total"})
    # Counts are exposure-dependent: convert to per-month like the other v2 features
    if "ref_exposure_months" in fx.columns:
        for c in ("sar_gaps_covered", "sar_gaps_dark_match"):
            fx[f"{c}_per_month"] = fx[c] / fx["ref_exposure_months"].clip(lower=1)
            fx = fx.drop(columns=c)

    out = FEATURES / f"vessel_features_{split}_v3.csv"
    fx.to_csv(out, index=False)
    sar_cols = [c for c in fx.columns if c.startswith("sar_")]
    nz = {c: int((fx[c] != (1.0 if c == "sar_dark_gap_ratio" else 0)).sum()) for c in sar_cols}
    print(f"{split.upper()}: saved {out.name} ({fx.shape[0]:,} x {fx.shape[1]})")
    print(f"   radar features and vessels with non-default values: {nz}")

    top = (g[g["dark_match"]].groupby("vessel_id").size().sort_values(ascending=False).head(10))
    if len(top):
        print(f"   Vessels with most dark-matched gaps ({split}):")
        for vid, n in top.items():
            print(f"     {vid}  {n} gap(s)")

print("\nNext: python scripts\\06_unsupervised_risk_model.py --v3")
print("Done.")
