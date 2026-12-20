"""
06b_diagnostics.py
Checks two issues raised by the first run of 06_unsupervised_risk_model.py
before any model choice is made:

  1. EXPOSURE BIAS - dev covers 2021-2024 (4 years) but test covers 2025 only.
     Count/total features (gap_count, port_visit_count, fishing_hours_total ...)
     grow with how long a vessel is observed, so risk scores may partly measure
     "time present" rather than behaviour.
  2. ENCOUNTER FEATURES CONSTANT - encounter_count and encounter_total_hours
     were dropped as constant, although 208 encounter events exist.

Also saves each vessel's observed activity window, needed to build
per-month rate features in the next step.

Run from project root:
    python scripts\\06b_diagnostics.py > outputs\\06b_diagnostics.txt
    type outputs\\06b_diagnostics.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent.parent
PROCESSED = BASE / "data" / "processed"
FEATURES = BASE / "data" / "features"
DATE_COLS = ["start", "date", "entry_timestamp", "timestamp", "end"]


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


# ------------------------------------------------------------
# A. Activity window per vessel, from every processed event file
# ------------------------------------------------------------
line("A. OBSERVED ACTIVITY WINDOW PER VESSEL")
activity = {}
for split in ("dev", "test"):
    frames = []
    for p in sorted(PROCESSED.glob(f"*_{split}.csv")):
        head = pd.read_csv(p, nrows=0).columns
        dcol = next((c for c in DATE_COLS if c in head), None)
        if "vessel_id" not in head or dcol is None:
            print(f"  skip {p.name} (no vessel_id or date column)")
            continue
        df = pd.read_csv(p, usecols=["vessel_id", dcol], dtype=str, low_memory=False)
        df["ts"] = pd.to_datetime(df[dcol], errors="coerce", utc=True)
        df = df.dropna(subset=["vessel_id", "ts"])
        df["source"] = p.stem.replace(f"_{split}", "")
        frames.append(df[["vessel_id", "ts", "source"]])
        print(f"  {p.name:<28} date col '{dcol}': {len(df):,} rows, "
              f"{df['vessel_id'].nunique():,} vessels, "
              f"{df['ts'].min():%Y-%m} to {df['ts'].max():%Y-%m}")
    ev = pd.concat(frames, ignore_index=True)
    ev["ym"] = ev["ts"].dt.to_period("M")
    act = ev.groupby("vessel_id").agg(first_seen=("ts", "min"), last_seen=("ts", "max"),
                                      active_months=("ym", "nunique"),
                                      n_sources=("source", "nunique")).reset_index()
    act["span_days"] = (act["last_seen"] - act["first_seen"]).dt.days + 1
    activity[split] = act
    act.to_csv(FEATURES / f"vessel_activity_{split}.csv", index=False)
    q = act["active_months"].quantile([.25, .5, .75, .95]).round(1).to_dict()
    print(f"\n  {split.upper()}: {len(act):,} vessels | active months "
          f"median {q[.5]}, IQR {q[.25]}-{q[.75]}, 95th {q[.95]}, max {act['active_months'].max()}")
    print(f"  Saved: {FEATURES / f'vessel_activity_{split}.csv'}")

# ------------------------------------------------------------
# B. Does the risk score track exposure?
# ------------------------------------------------------------
line("B. DOES RISK SCORE TRACK OBSERVATION TIME? (exposure bias check)")
for split in ("dev", "test"):
    rs_path = FEATURES / f"risk_scores_{split}.csv"
    if not rs_path.exists():
        print(f"  {rs_path.name} missing - run script 06 first")
        continue
    rs = pd.read_csv(rs_path, dtype={"vessel_id": str})
    m = rs.merge(activity[split], on="vessel_id", how="left")
    cover = m["active_months"].notna().mean()
    m["active_months"] = m["active_months"].fillna(0)
    print(f"\n  {split.upper()} (activity found for {cover:.1%} of scored vessels)")
    for col in [c for c in m.columns if c.startswith("pct_")]:
        rho = spearmanr(m[col], m["active_months"]).correlation
        print(f"    Spearman(risk {col[4:]:<16}, active_months) = {rho:+.3f}")
    bins = [-1, 1, 3, 6, 12, 24, 1000]
    labels = ["<=1", "2-3", "4-6", "7-12", "13-24", ">24"]
    m["exposure"] = pd.cut(m["active_months"], bins=bins, labels=labels)
    tab = m.groupby("exposure", observed=False).agg(
        vessels=("risk_score", "size"),
        mean_risk=("risk_score", "mean"),
        share_high_or_very_high=("risk_band", lambda s: s.isin(["High", "Very High"]).mean() * 100))
    print(tab.round(1).to_string())
    if split == "dev" and "iuu_listed" in m.columns:
        lst = m[m["iuu_listed"].astype(str).str.lower() == "true"]
        if len(lst):
            print("\n  IUU-listed vessels' exposure:")
            print(lst[["iuu_name", "active_months", "span_days", "risk_score"]].to_string(index=False))
print("\n  Reading: a clear positive rho, or mean risk rising steadily with active months,")
print("  means totals are measuring time present. Fix = convert to per-active-month rates.")

# ------------------------------------------------------------
# C. Why are encounter features constant?
# ------------------------------------------------------------
line("C. ENCOUNTER FEATURES")
fd = pd.read_csv(FEATURES / "vessel_features_dev.csv", low_memory=False)
for c in [c for c in fd.columns if "encounter" in c]:
    vc = fd[c].value_counts(dropna=False).head(3).to_dict()
    print(f"  {c:<32} top values: {vc}")
feat_ids = set(fd["vessel_id"].astype(str))
for p in sorted(PROCESSED.glob("*encounter*")):
    e = pd.read_csv(p, low_memory=False)
    idc = [c for c in e.columns if "vessel_id" in c or c.endswith("_id")]
    print(f"\n  {p.name}: {len(e):,} rows | id-like columns: {idc[:8]}")
    for c in idc[:8]:
        ids = set(e[c].dropna().astype(str))
        print(f"    {c:<30} {len(ids):>5} distinct | in dev features: {len(ids & feat_ids)}")
print("\n  Reading: if encounter vessel ids DO appear in dev features but encounter_count")
print("  is constant, the join in script 04 is broken. If they don't appear, the")
print("  encounter partners are outside the modelled fleet.")
print("\nDone.")
