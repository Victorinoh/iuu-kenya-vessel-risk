"""
03_data_preparation.py
======================
IUU Fishing Risk Identification — Kenya EEZ
Phase 3: Data Preparation

CRISP-DM Phase: Data Preparation

Takes raw GFW data and produces clean, analysis-ready datasets:

  Step 1: Unpack nested JSON columns (position, vessel, distances,
          gap/loitering/encounter/port_visit sub-objects)
  Step 2: Temporal filtering — add period flag (dev / test)
  Step 3: EEZ spatial filtering — keep only Kenya EEZ records
  Step 4: Vessel-level splitting — ensure no vessel leaks across split
  Step 5: Deduplication and quality controls
  Step 6: Save to data/processed/ with split suffixes

Outputs (in data/processed/):
  gaps_dev.csv, gaps_test.csv
  loitering_dev.csv, loitering_test.csv
  encounters_dev.csv, encounters_test.csv
  port_visits_dev.csv, port_visits_test.csv
  fishing_dev.csv, fishing_test.csv
  vessels_clean.csv            (no temporal split — identity is static)
  vessel_split_map.csv         (vesselId -> split assignment)

Usage: python scripts/03_data_preparation.py
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
TABLES_DIR    = Path("outputs/tables")
LOGS_DIR      = Path("logs")

for d in [PROCESSED_DIR, TABLES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Kenya EEZ bounding box
EEZ = {"min_lat": -5.5, "max_lat": -0.5, "min_lon": 38.5, "max_lon": 47.5}

# Temporal split
DEV_YEARS  = [2021, 2022, 2023, 2024]
TEST_YEARS = [2025]

# ─────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────

log_path = LOGS_DIR / "03_data_preparation.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# HELPERS — JSON UNPACKING
# ─────────────────────────────────────────────────────────────────

def safe_parse(val):
    """Parse a JSON string or pass-through a dict."""
    if pd.isna(val) or val == "" or val is None:
        return {}
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val.replace("'", '"'))
        except Exception:
            try:
                import ast
                return ast.literal_eval(val)
            except Exception:
                return {}
    return {}


def unpack_column(df: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    """
    Unpack a nested dict/JSON column into flat columns with a prefix.
    Handles both string-serialised JSON and actual dict objects.
    """
    if col not in df.columns:
        return df
    parsed = df[col].apply(safe_parse)
    if parsed.apply(lambda x: bool(x)).sum() == 0:
        log.info(f"    '{col}' — all empty, skipping unpack")
        return df
    expanded = pd.json_normalize(parsed)
    expanded.columns = [f"{prefix}_{c}" for c in expanded.columns]
    expanded.index = df.index
    df = pd.concat([df.drop(columns=[col]), expanded], axis=1)
    log.info(f"    Unpacked '{col}' -> {len(expanded.columns)} columns "
             f"(prefix: {prefix}_)")
    return df


def unpack_position(df: pd.DataFrame) -> pd.DataFrame:
    """Extract lat/lon from the 'position' nested column."""
    if "position" not in df.columns:
        return df
    df = unpack_column(df, "position", "pos")
    # Standardise lat/lon column names
    for lat_src in ["pos_lat", "pos_latitude", "pos_y"]:
        if lat_src in df.columns:
            df.rename(columns={lat_src: "lat"}, inplace=True)
            break
    for lon_src in ["pos_lon", "pos_longitude", "pos_x"]:
        if lon_src in df.columns:
            df.rename(columns={lon_src: "lon"}, inplace=True)
            break
    return df


def unpack_vessel(df: pd.DataFrame) -> pd.DataFrame:
    """Extract vessel ID, flag, gear type from the 'vessel' nested column."""
    if "vessel" not in df.columns:
        return df
    df = unpack_column(df, "vessel", "vessel")
    # Standardise vessel ID
    for vid_src in ["vessel_id", "vessel_vesselId", "vessel_mmsi"]:
        if vid_src in df.columns:
            df.rename(columns={vid_src: "vessel_id"}, inplace=True)
            break
    return df


def unpack_distances(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract distance-to-shore and distance-to-port from 'distances' column.
    These are useful contextual features for IUU risk.
    """
    if "distances" not in df.columns:
        return df
    df = unpack_column(df, "distances", "dist")
    return df


def unpack_event_subtype(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Unpack the event-specific sub-object (gap, loitering, encounter, port_visit).
    These contain duration, confidence, and other event-specific metrics.
    """
    if col not in df.columns:
        return df
    non_null = df[col].apply(lambda x: bool(safe_parse(x))).sum()
    if non_null == 0:
        df = df.drop(columns=[col])
        return df
    df = unpack_column(df, col, col)
    return df


# ─────────────────────────────────────────────────────────────────
# HELPERS — TEMPORAL
# ─────────────────────────────────────────────────────────────────

def add_temporal_cols(df: pd.DataFrame, date_col: str = "start") -> pd.DataFrame:
    """Parse dates and add year, month, period (dev/test) columns."""
    if date_col not in df.columns:
        log.warning(f"  Date column '{date_col}' not found — trying 'end', 'date'")
        for alt in ["end", "date", "entry_timestamp"]:
            if alt in df.columns:
                date_col = alt
                break
        else:
            return df

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["year"]   = df[date_col].dt.year
    df["month"]  = df[date_col].dt.month
    df["period"] = df["year"].apply(
        lambda y: "dev" if y in DEV_YEARS else ("test" if y in TEST_YEARS else "other")
    )
    n_other = (df["period"] == "other").sum()
    if n_other > 0:
        log.warning(f"  {n_other:,} records outside 2021–2025 (period='other') — will be dropped")
    return df


# ─────────────────────────────────────────────────────────────────
# HELPERS — SPATIAL FILTER
# ─────────────────────────────────────────────────────────────────

def eez_filter(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only records within the Kenya EEZ bounding box.
    Operates on 'lat' and 'lon' columns; if absent, returns df unchanged
    with a warning (spatial filter cannot be applied without coordinates).
    """
    if "lat" not in df.columns or "lon" not in df.columns:
        log.warning("  No lat/lon columns found — EEZ spatial filter skipped")
        return df

    lat = pd.to_numeric(df["lat"], errors="coerce")
    lon = pd.to_numeric(df["lon"], errors="coerce")

    before = len(df)
    in_eez = (
        (lat >= EEZ["min_lat"]) & (lat <= EEZ["max_lat"]) &
        (lon >= EEZ["min_lon"]) & (lon <= EEZ["max_lon"])
    )
    df = df[in_eez | (lat.isna() & lon.isna())]  # keep rows with no coords
    after = len(df)
    pct = 100 * (before - after) / max(before, 1)
    log.info(f"  EEZ filter: {before:,} -> {after:,} rows "
             f"({pct:.1f}% removed)")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────
# HELPERS — VESSEL-LEVEL SPLIT
# ─────────────────────────────────────────────────────────────────

def vessel_level_split(
    df: pd.DataFrame,
    vessel_col: str = "vessel_id",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split df into dev and test sets at VESSEL level.

    Strategy:
    - Vessels with ANY 2025 records are assigned to test
      (their 2021-2024 records are EXCLUDED from dev to prevent leakage)
    - All remaining vessels are assigned to dev
    - Returns: (dev_df, test_df, split_map_df)
    """
    if vessel_col not in df.columns:
        # Fallback: use 'period' column for temporal split only
        log.warning(f"  Vessel column '{vessel_col}' not found — using temporal split only")
        dev  = df[df["period"] == "dev"].copy()
        test = df[df["period"] == "test"].copy()
        return dev, test, pd.DataFrame()

    if "period" not in df.columns:
        log.warning("  'period' column not found — run add_temporal_cols first")
        return df, pd.DataFrame(), pd.DataFrame()

    # SENSITIVITY (supervisor comment 24): purely temporal split - every object's 2021-2024 records
    # go to dev and its 2025 records to test; objects active in both periods appear in both.
    dev  = df[df["period"] == "dev"].copy()
    test = df[df["period"] == "test"].copy()
    split_map = pd.concat([pd.DataFrame({"vessel_id": dev[vessel_col].dropna().unique(), "split": "dev"}),
                           pd.DataFrame({"vessel_id": test[vessel_col].dropna().unique(), "split": "test"})])
    log.info(f"  TEMPORAL split: dev {len(dev):,} records, test {len(test):,} records")
    return dev, test, split_map
    # Identify vessels with 2025 activity (test vessels)
    test_vessels = set(df.loc[df["period"] == "test", vessel_col].dropna().unique())
    dev_vessels  = set(df[vessel_col].dropna().unique()) - test_vessels

    log.info(f"  Vessel split: {len(dev_vessels):,} dev vessels, "
             f"{len(test_vessels):,} test vessels")

    dev  = df[df[vessel_col].isin(dev_vessels) & (df["period"] == "dev")].copy()
    test = df[df[vessel_col].isin(test_vessels) & (df["period"] == "test")].copy()

    split_map = pd.DataFrame([
        {"vessel_id": v, "split": "dev"}  for v in dev_vessels
    ] + [
        {"vessel_id": v, "split": "test"} for v in test_vessels
    ])

    log.info(f"  Dev records : {len(dev):,}")
    log.info(f"  Test records: {len(test):,}")
    leaked = set(dev[vessel_col].unique()) & set(test[vessel_col].unique())
    if leaked:
        log.error(f"  LEAKAGE DETECTED: {len(leaked)} vessels appear in both splits!")
    else:
        log.info("  Leakage check: PASSED — no vessel appears in both splits")

    return dev, test, split_map


# ─────────────────────────────────────────────────────────────────
# PROCESS EVENT DATASETS (gaps, loitering, encounters, port_visits)
# ─────────────────────────────────────────────────────────────────

def process_events(
    name: str,
    filename: str,
    event_subcol: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full pipeline for one event dataset:
      1. Load CSV
      2. Unpack nested columns (position, vessel, distances, event subtype)
      3. Add temporal columns
      4. EEZ spatial filter
      5. Vessel-level split
      6. Save dev/test CSVs
    """
    log.info(f"\n{'='*55}")
    log.info(f"Processing: {name}")
    log.info(f"{'='*55}")

    path = RAW_DIR / filename
    if not path.exists():
        log.error(f"  File not found: {filename}")
        return pd.DataFrame(), pd.DataFrame()

    df = pd.read_csv(path, low_memory=False)
    log.info(f"  Loaded: {len(df):,} rows x {df.shape[1]} cols")

    # Step 1: Unpack nested columns
    log.info("  Step 1: Unpacking nested columns...")
    df = unpack_position(df)
    df = unpack_vessel(df)
    df = unpack_distances(df)
    df = unpack_event_subtype(df, event_subcol)

    # Also unpack the other event sub-columns (they'll be mostly empty
    # but may contain cross-event indicator data)
    for other_col in ["encounter", "fishing", "gap", "loitering", "port_visit"]:
        if other_col != event_subcol and other_col in df.columns:
            non_null = df[other_col].apply(lambda x: bool(safe_parse(x))).sum()
            if non_null > 0:
                df = unpack_event_subtype(df, other_col)
            else:
                df = df.drop(columns=[other_col])

    log.info(f"  After unpack: {df.shape[1]} columns")

    # Step 2: Temporal columns
    log.info("  Step 2: Adding temporal columns...")
    df = add_temporal_cols(df, "start")
    df = df[df["period"].isin(["dev", "test"])].reset_index(drop=True)
    log.info(f"  After temporal filter: {len(df):,} rows")

    # Step 3: EEZ spatial filter
    log.info("  Step 3: EEZ spatial filter...")
    df = eez_filter(df)

    # Step 4: Vessel-level split
    log.info("  Step 4: Vessel-level split...")
    dev, test, split_map = vessel_level_split(df)

    # Step 5: Deduplication
    if "id" in df.columns:
        before_d = len(dev)
        dev  = dev.drop_duplicates(subset=["id"])
        test = test.drop_duplicates(subset=["id"])
        log.info(f"  Dedup on 'id': dev {before_d:,} -> {len(dev):,}")

    # Step 6: Save
    dev.to_csv(PROCESSED_DIR / f"{name}_dev.csv",  index=False)
    test.to_csv(PROCESSED_DIR / f"{name}_test.csv", index=False)
    log.info(f"  Saved {name}_dev.csv  ({len(dev):,} rows)")
    log.info(f"  Saved {name}_test.csv ({len(test):,} rows)")

    return dev, test, split_map


# ─────────────────────────────────────────────────────────────────
# PROCESS FISHING EFFORT
# ─────────────────────────────────────────────────────────────────

def process_fishing() -> Tuple[pd.DataFrame, pd.DataFrame]:
    log.info(f"\n{'='*55}")
    log.info("Processing: fishing effort")
    log.info(f"{'='*55}")

    path = RAW_DIR / "fishing_effort.csv"
    if not path.exists():
        log.error("  fishing_effort.csv not found")
        return pd.DataFrame(), pd.DataFrame()

    df = pd.read_csv(path, low_memory=False)
    log.info(f"  Loaded: {len(df):,} rows x {df.shape[1]} cols")

    # Temporal: fishing uses 'date' column
    log.info("  Step 1: Temporal columns (date column)...")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"]   = df["date"].dt.year
    df["month"]  = df["date"].dt.month
    df["period"] = df["year"].apply(
        lambda y: "dev" if y in DEV_YEARS else ("test" if y in TEST_YEARS else "other")
    )
    df = df[df["period"].isin(["dev", "test"])].reset_index(drop=True)

    # Spatial: lat/lon present but mostly null in fishing effort
    log.info("  Step 2: EEZ spatial filter (lat/lon)...")
    df = eez_filter(df)

    # Hours: ensure numeric
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce").fillna(0)

    # Vessel ID: 'vessel_id' column
    log.info("  Step 3: Vessel-level split (vessel_id)...")
    dev, test, split_map = vessel_level_split(df, vessel_col="vessel_id")

    dev.to_csv(PROCESSED_DIR / "fishing_dev.csv",  index=False)
    test.to_csv(PROCESSED_DIR / "fishing_test.csv", index=False)
    log.info(f"  Saved fishing_dev.csv  ({len(dev):,} rows)")
    log.info(f"  Saved fishing_test.csv ({len(test):,} rows)")

    return dev, test, split_map


# ─────────────────────────────────────────────────────────────────
# PROCESS VESSEL IDENTITY
# ─────────────────────────────────────────────────────────────────

def process_vessels() -> pd.DataFrame:
    log.info(f"\n{'='*55}")
    log.info("Processing: vessel identity")
    log.info(f"{'='*55}")

    path = RAW_DIR / "vessel_identity.csv"
    if not path.exists():
        log.error("  vessel_identity.csv not found")
        return pd.DataFrame()

    df = pd.read_csv(path, low_memory=False)
    log.info(f"  Loaded: {len(df):,} rows x {df.shape[1]} cols")

    # Unpack self_reported_info — contains flag, gear type, vessel name
    log.info("  Unpacking self_reported_info...")
    df = unpack_column(df, "self_reported_info", "sr")

    # Unpack combined_sources_info — consolidated identity
    log.info("  Unpacking combined_sources_info...")
    df = unpack_column(df, "combined_sources_info", "cs")

    # Unpack registry_info
    log.info("  Unpacking registry_info...")
    df = unpack_column(df, "registry_info", "reg")

    # Extract vessel_id from registry or combined sources
    # The API returns a 'dataset' column and the ID is nested
    # Try to surface the vessel ID from combined_sources
    for id_col in ["cs_id", "cs_vessel_id", "sr_id", "reg_id"]:
        if id_col in df.columns:
            df.rename(columns={id_col: "vessel_id"}, inplace=True)
            log.info(f"  Vessel ID sourced from '{id_col}'")
            break

    log.info(f"  After unpack: {df.shape[1]} columns")
    log.info(f"  Columns: {list(df.columns)}")

    # Extract key identity fields
    # Flag
    for fc in ["cs_flag", "sr_flag", "reg_flag"]:
        if fc in df.columns:
            df["flag"] = df[fc]
            log.info(f"  Flag sourced from '{fc}'")
            break

    # Gear type
    for gc in ["cs_geartype", "sr_geartype", "cs_gear_type", "sr_gear_type"]:
        if gc in df.columns:
            df["gear_type"] = df[gc]
            log.info(f"  Gear type sourced from '{gc}'")
            break

    # MMSI
    for mc in ["cs_ssvid", "sr_ssvid", "cs_mmsi", "sr_mmsi"]:
        if mc in df.columns:
            df["mmsi"] = df[mc]
            log.info(f"  MMSI sourced from '{mc}'")
            break

    df.to_csv(PROCESSED_DIR / "vessels_clean.csv", index=False)
    log.info(f"  Saved vessels_clean.csv  ({len(df):,} rows x {df.shape[1]} cols)")
    return df


# ─────────────────────────────────────────────────────────────────
# BUILD MASTER VESSEL SPLIT MAP
# ─────────────────────────────────────────────────────────────────

def build_master_split_map(split_maps: list) -> pd.DataFrame:
    """
    Combine vessel split maps from all datasets into one master map.
    A vessel assigned to 'test' in ANY dataset is test globally.
    """
    if not split_maps:
        return pd.DataFrame()

    all_maps = pd.concat([m for m in split_maps if not m.empty], ignore_index=True)
    if all_maps.empty:
        return pd.DataFrame()

    # If a vessel appears in both dev and test across datasets, assign test
    master = (
        all_maps.groupby("vessel_id")["split"]
        .apply(lambda x: "test" if "test" in x.values else "dev")
        .reset_index()
    )
    log.info(f"\nMaster vessel split map:")
    log.info(f"  Dev vessels : {(master['split']=='dev').sum():,}")
    log.info(f"  Test vessels: {(master['split']=='test').sum():,}")

    master.to_csv(PROCESSED_DIR / "vessel_split_map.csv", index=False)
    log.info("  Saved vessel_split_map.csv")
    return master


# ─────────────────────────────────────────────────────────────────
# PREPARATION SUMMARY
# ─────────────────────────────────────────────────────────────────

def save_summary(results: dict):
    summary_lines = [
        "=" * 55,
        "DATA PREPARATION SUMMARY",
        "=" * 55,
        "",
        f"{'Dataset':<25} {'Dev rows':>10} {'Test rows':>10}",
        f"{'-'*45}",
    ]
    for name, (dev, test) in results.items():
        summary_lines.append(
            f"  {name:<23} {len(dev):>10,} {len(test):>10,}"
        )

    summary_lines += [
        "",
        "Output files in data/processed/:",
    ]
    for f in sorted(PROCESSED_DIR.glob("*.csv")):
        summary_lines.append(f"  {f.name:<40} {f.stat().st_size/1024:8.1f} KB")

    summary_lines += [
        "",
        "Next: python scripts/04_feature_engineering.py",
    ]

    txt = "\n".join(summary_lines)
    (LOGS_DIR / "03_preparation_summary.txt").write_text(txt)
    for line in summary_lines:
        log.info(line)


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 55)
    log.info("IUU Kenya EEZ — Phase 3: Data Preparation")
    log.info("=" * 55)

    results    = {}
    split_maps = []

    # Events
    for name, fname, subcol in [
        ("gaps",        "events_gaps.csv",        "gap"),
        ("loitering",   "events_loitering.csv",   "loitering"),
        ("encounters",  "events_encounters.csv",  "encounter"),
        ("port_visits", "events_port_visits.csv", "port_visit"),
    ]:
        dev, test, smap = process_events(name, fname, subcol)
        results[name] = (dev, test)
        if not smap.empty:
            split_maps.append(smap)

    # Fishing effort
    dev_f, test_f, smap_f = process_fishing()
    results["fishing"] = (dev_f, test_f)
    if not smap_f.empty:
        split_maps.append(smap_f)

    # Vessel identity (no split — identity is static)
    vessels_df = process_vessels()

    # Master split map
    build_master_split_map(split_maps)

    # Summary
    save_summary(results)
    log.info("\nData preparation complete.")


if __name__ == "__main__":
    main()
