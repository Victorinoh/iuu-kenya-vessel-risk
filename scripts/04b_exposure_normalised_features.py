"""
04b_exposure_normalised_features.py
Fixes two problems found by 06b_diagnostics.py:

 1. EXPOSURE BIAS: count/total features grew with how many months a vessel
    was observed (risk rose from 44 -> 94.5 across exposure bands).
    -> every count/total is converted to a PER-ACTIVE-MONTH rate;
       fishing_active_months becomes a share of active months.
       Averages, percentages, speeds and distances-to-shore are left as is.
 2. BROKEN ENCOUNTER FEATURES: encounter_count / encounter_total_hours were 0
    for all vessels although 61 dev vessels have encounter events.
    -> rebuilt directly from encounters_<split>.csv (count + hours from start/end).

active_months itself is NOT a model feature (it is the exposure we remove).
The six label-rule columns are left in the file but script 06 excludes them.

Inputs : data/features/vessel_features_{dev,test}.csv
         data/features/vessel_activity_{dev,test}.csv   (from 06b_diagnostics.py)
         data/processed/encounters_{dev,test}.csv
Outputs: data/features/vessel_features_{dev,test}_v2.csv

Run from project root:
    python scripts\\04b_exposure_normalised_features.py > outputs\\04b_log.txt
    type outputs\\04b_log.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
PROCESSED = BASE / "data" / "processed"

EXCLUDED = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
            "is_flag_of_convenience", "foreign_port_pct", "loitering_count"]
# Name patterns that mark exposure-dependent totals
TOTAL_PATTERNS = ("_count", "_total", "total_")
# Never rescale these (already per-event, per-month, shares, flags or ids)
KEEP_AS_IS = ("_avg", "avg_", "_pct", "_per_month", "_max", "max_", "_min", "min_",
              "speed", "shore_dist", "is_", "flag_", "vessel_id", "mmsi", "ssvid")


def rebuild_encounters(split):
    p = PROCESSED / f"encounters_{split}.csv"
    if not p.exists():
        print(f"  {p.name} not found - encounter features left as they are")
        return None
    e = pd.read_csv(p, low_memory=False)
    e["start_ts"] = pd.to_datetime(e.get("start"), errors="coerce", utc=True)
    e["end_ts"] = pd.to_datetime(e.get("end"), errors="coerce", utc=True)
    e["hours"] = (e["end_ts"] - e["start_ts"]).dt.total_seconds() / 3600
    agg = e.groupby("vessel_id").agg(encounter_count=("vessel_id", "size"),
                                     encounter_total_hours=("hours", "sum")).reset_index()
    print(f"  {p.name}: {len(e)} events -> {len(agg)} vessels | "
          f"hours available for {e['hours'].notna().mean():.0%} of events")
    return agg


def build(split):
    print("\n" + "=" * 80 + f"\n{split.upper()}\n" + "=" * 80)
    f = pd.read_csv(FEATURES / f"vessel_features_{split}.csv", low_memory=False)
    f["vessel_id"] = f["vessel_id"].astype(str)
    act = pd.read_csv(FEATURES / f"vessel_activity_{split}.csv", dtype={"vessel_id": str})
    f = f.merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")
    miss = f["active_months"].isna().sum()
    f["active_months"] = f["active_months"].fillna(1).clip(lower=1)
    print(f"  {len(f):,} vessels | activity missing for {miss} (set to 1)")

    # 1. Encounter repair
    enc = rebuild_encounters(split)
    if enc is not None:
        f = f.drop(columns=[c for c in ("encounter_count", "encounter_total_hours") if c in f.columns])
        f = f.merge(enc, on="vessel_id", how="left")
        f[["encounter_count", "encounter_total_hours"]] = \
            f[["encounter_count", "encounter_total_hours"]].fillna(0)
        print(f"  encounter_count > 0 for {(f['encounter_count'] > 0).sum()} vessels")

    # 2. Exposure normalisation
    num = f.select_dtypes(include=[np.number]).columns
    converted = []
    for c in num:
        lc = c.lower()
        if c in EXCLUDED or c == "active_months":
            continue
        if any(k in lc for k in KEEP_AS_IS):
            continue
        if any(k in lc for k in TOTAL_PATTERNS):
            f[f"{c}_per_month"] = f[c] / f["active_months"]
            f = f.drop(columns=c)
            converted.append(c)
    if "fishing_active_months" in f.columns:
        f["fishing_month_share"] = (f["fishing_active_months"] / f["active_months"]).clip(upper=1)
        f = f.drop(columns="fishing_active_months")
        converted.append("fishing_active_months -> fishing_month_share")
    print(f"  Converted to per-month rates ({len(converted)}): {converted}")

    # active_months kept only as a reference column (renamed so 06 never trains on it)
    f = f.rename(columns={"active_months": "ref_exposure_months"})
    out = FEATURES / f"vessel_features_{split}_v2.csv"
    f.to_csv(out, index=False)
    print(f"  Saved: {out}  ({f.shape[0]:,} x {f.shape[1]})")
    return f


d = build("dev")
t = build("test")

print("\n" + "=" * 80 + "\nEXPOSURE CHECK ON NEW FEATURES (dev): Spearman with exposure months\n" + "=" * 80)
from scipy.stats import spearmanr  # noqa: E402
rows = []
for c in d.select_dtypes(include=[np.number]).columns:
    if c in EXCLUDED or c == "ref_exposure_months" or d[c].nunique() < 2:
        continue
    rows.append((c, spearmanr(d[c], d["ref_exposure_months"]).correlation))
chk = pd.DataFrame(rows, columns=["feature", "rho_with_exposure"]).sort_values(
    "rho_with_exposure", key=abs, ascending=False)
print(chk.round(3).to_string(index=False))
print("\nFeatures with |rho| > 0.3 still carry exposure; 06 will report them again.")
print("Done.")
