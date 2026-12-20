"""
04_feature_engineering.py
=========================
IUU Fishing Risk Identification — Kenya EEZ
Phase 4: Feature Engineering

CRISP-DM Phase: Data Preparation (feature construction)

Aggregates event-level data to VESSEL level and engineers
IUU risk indicators as defined in the proposal.

Unit of analysis: the vessel (one row per vessel)

Feature groups:
  A. AIS gap features       (from gaps_dev/test.csv)
  B. Loitering features     (from loitering_dev/test.csv)
  C. Encounter features     (from encounters_dev/test.csv)
  D. Port visit features    (from port_visits_dev/test.csv)
  E. Fishing effort features(from fishing_dev/test.csv)
  F. Identity features      (from vessels_clean.csv)

Outputs (data/features/):
  vessel_features_dev.csv   — development set (2021–2024)
  vessel_features_test.csv  — independent test set (2025)
  feature_definitions.csv   — data dictionary

Usage: python scripts/04_feature_engineering.py
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

PROCESSED_DIR = Path("data/processed")
FEATURES_DIR  = Path("data/features")
FIGURES_DIR   = Path("outputs/figures")
TABLES_DIR    = Path("outputs/tables")
LOGS_DIR      = Path("logs")

for d in [FEATURES_DIR, FIGURES_DIR, TABLES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Kenya flag codes (ISO 3166-1 alpha-3)
KENYA_FLAGS = {"KEN", "KE"}

# Known flags of convenience (ITF / NGO lists)
FLAGS_OF_CONVENIENCE = {
    "ATG", "BHS", "BLZ", "BOL", "KHM", "COM", "CYP", "GNQ",
    "FRO", "GEO", "HND", "JAM", "LBR", "MDV", "MHL", "MNG",
    "MMR", "MUS", "PRK", "PAN", "STP", "SLE", "TON", "VCT",
    "VUT", "TZA",
}

# ─────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────

log_path = LOGS_DIR / "04_feature_engineering.log"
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
# HELPERS
# ─────────────────────────────────────────────────────────────────

def load(filename: str) -> pd.DataFrame:
    path = PROCESSED_DIR / filename
    if not path.exists():
        log.warning(f"  {filename} not found — returning empty DataFrame")
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    log.info(f"  Loaded {filename}: {len(df):,} rows x {df.shape[1]} cols")
    return df


def num(df: pd.DataFrame, col: str) -> pd.Series:
    """Return column as numeric, NaN on failure."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def safe_parse_json(val):
    if pd.isna(val) or val == "" or val is None:
        return {}
    if isinstance(val, dict):
        return val
    try:
        return json.loads(str(val).replace("'", '"'))
    except Exception:
        try:
            import ast
            return ast.literal_eval(str(val))
        except Exception:
            return {}


# ─────────────────────────────────────────────────────────────────
# A. AIS GAP FEATURES
# ─────────────────────────────────────────────────────────────────

def gap_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate gap events to vessel level.
    Columns used:
      vessel_id, gap_duration_hours, gap_intentional_disabling,
      gap_distance_km, gap_off_position.lat, gap_off_position.lon
    """
    log.info("  Building gap features...")
    if df.empty:
        return pd.DataFrame()

    df["gap_duration_hours"]       = num(df, "gap_duration_hours")
    df["gap_distance_km"]          = num(df, "gap_distance_km")
    df["gap_intentional_disabling"] = df.get(
        "gap_intentional_disabling", pd.Series(False, index=df.index)
    ).fillna(False)

    # Gap off-position latitude (for EEZ-boundary proximity)
    lat_col = next((c for c in ["gap_off_position.lat", "gap_off_lat"] if c in df.columns), None)
    if lat_col:
        df["gap_off_lat"] = num(df, lat_col)
        # Near EEZ boundary = within 0.5 deg of outer EEZ limit
        df["gap_near_eez"] = (df["gap_off_lat"].between(-5.5, -5.0) |
                               df["gap_off_lat"].between(-1.0, -0.5)).astype(int)
    else:
        df["gap_near_eez"] = 0

    feats = df.groupby("vessel_id").agg(
        gap_count                = ("gap_duration_hours", "count"),
        gap_total_hours          = ("gap_duration_hours", "sum"),
        gap_max_duration_hours   = ("gap_duration_hours", "max"),
        gap_avg_duration_hours   = ("gap_duration_hours", "mean"),
        gap_intentional_count    = ("gap_intentional_disabling", "sum"),
        gap_total_distance_km    = ("gap_distance_km",          "sum"),
        gap_near_eez_count       = ("gap_near_eez",             "sum"),
    ).reset_index()

    feats["gap_intentional_pct"] = (
        feats["gap_intentional_count"] / feats["gap_count"].clip(lower=1)
    ).round(4)

    # Also capture flag from gap events (as fallback)
    if "vessel_flag" in df.columns:
        flag_map = df.groupby("vessel_id")["vessel_flag"].first()
        feats = feats.merge(flag_map.rename("gap_vessel_flag"), on="vessel_id", how="left")

    if "vessel_type" in df.columns:
        vtype_map = df.groupby("vessel_id")["vessel_type"].first()
        feats = feats.merge(vtype_map.rename("gap_vessel_type"), on="vessel_id", how="left")

    log.info(f"    Gap features: {len(feats):,} vessels x {feats.shape[1]} cols")
    return feats


# ─────────────────────────────────────────────────────────────────
# B. LOITERING FEATURES
# ─────────────────────────────────────────────────────────────────

def loitering_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate loitering events to vessel level.
    Columns used:
      vessel_id, loitering_total_time_hours, loitering_total_distance_km,
      loitering_average_speed_knots, loitering_average_distance_from_shore_km
    """
    log.info("  Building loitering features...")
    if df.empty:
        return pd.DataFrame()

    df["loitering_total_time_hours"]             = num(df, "loitering_total_time_hours")
    df["loitering_total_distance_km"]            = num(df, "loitering_total_distance_km")
    df["loitering_average_speed_knots"]          = num(df, "loitering_average_speed_knots")
    df["loitering_average_distance_from_shore_km"] = num(df, "loitering_average_distance_from_shore_km")

    feats = df.groupby("vessel_id").agg(
        loitering_count               = ("loitering_total_time_hours",             "count"),
        loitering_total_hours         = ("loitering_total_time_hours",             "sum"),
        loitering_max_hours           = ("loitering_total_time_hours",             "max"),
        loitering_avg_speed_knots     = ("loitering_average_speed_knots",          "mean"),
        loitering_total_distance_km   = ("loitering_total_distance_km",            "sum"),
        loitering_avg_shore_dist_km   = ("loitering_average_distance_from_shore_km", "mean"),
        loitering_min_shore_dist_km   = ("loitering_average_distance_from_shore_km", "min"),
    ).reset_index()

    log.info(f"    Loitering features: {len(feats):,} vessels x {feats.shape[1]} cols")
    return feats


# ─────────────────────────────────────────────────────────────────
# C. ENCOUNTER FEATURES
# ─────────────────────────────────────────────────────────────────

def encounter_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate encounter events to vessel level.
    """
    log.info("  Building encounter features...")
    if df.empty:
        return pd.DataFrame(columns=["vessel_id", "encounter_count",
                                     "encounter_total_hours",
                                     "encounter_with_carrier_count"])

    # Duration
    dur_col = next((c for c in ["encounter_duration_hours",
                                 "encounter_totalDurationHours",
                                 "encounter_durationHours"] if c in df.columns), None)
    if dur_col:
        df["enc_hours"] = num(df, dur_col)
    else:
        df["enc_hours"] = np.nan

    # Carrier encounters (fishing vessel meeting a carrier/reefer)
    # GFW encounter type flags fishing-to-carrier meetings
    carrier_col = next((c for c in ["encounter_type",
                                     "encounter_encounterType"] if c in df.columns), None)
    if carrier_col:
        df["with_carrier"] = df[carrier_col].astype(str).str.contains(
            "CARRIER|REEFER|carrier|reefer", na=False
        ).astype(int)
    else:
        df["with_carrier"] = 0

    feats = df.groupby("vessel_id").agg(
        encounter_count              = ("enc_hours", "count"),
        encounter_total_hours        = ("enc_hours", "sum"),
        encounter_with_carrier_count = ("with_carrier", "sum"),
    ).reset_index()

    log.info(f"    Encounter features: {len(feats):,} vessels x {feats.shape[1]} cols")
    return feats


# ─────────────────────────────────────────────────────────────────
# D. PORT VISIT FEATURES
# ─────────────────────────────────────────────────────────────────

def port_visit_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate port visit events to vessel level.
    """
    log.info("  Building port visit features...")
    if df.empty:
        return pd.DataFrame(columns=["vessel_id", "port_visit_count",
                                     "foreign_port_count", "foreign_port_pct"])

    # Port flag (country of port)
    port_flag_col = next((c for c in ["port_visit_visitedPort.flag",
                                       "port_flag",
                                       "port_visit_anchorage.flag"] if c in df.columns), None)
    if port_flag_col:
        df["port_flag"] = df[port_flag_col].fillna("UNKNOWN")
    else:
        df["port_flag"] = "UNKNOWN"

    df["is_foreign_port"] = (~df["port_flag"].isin(KENYA_FLAGS | {"UNKNOWN"})).astype(int)

    feats = df.groupby("vessel_id").agg(
        port_visit_count  = ("is_foreign_port", "count"),
        foreign_port_count= ("is_foreign_port", "sum"),
    ).reset_index()

    feats["foreign_port_pct"] = (
        feats["foreign_port_count"] / feats["port_visit_count"].clip(lower=1)
    ).round(4)

    log.info(f"    Port visit features: {len(feats):,} vessels x {feats.shape[1]} cols")
    return feats


# ─────────────────────────────────────────────────────────────────
# E. FISHING EFFORT FEATURES
# ─────────────────────────────────────────────────────────────────

def fishing_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate fishing effort to vessel level.
    Also carries flag and gear_type as identity features.
    """
    log.info("  Building fishing effort features...")
    if df.empty:
        return pd.DataFrame()

    df["hours"] = num(df, "hours").fillna(0)

    feats = df.groupby("vessel_id").agg(
        fishing_hours_total    = ("hours",  "sum"),
        fishing_active_months  = ("hours",  "count"),
        fishing_hours_max_month= ("hours",  "max"),
    ).reset_index()

    feats["fishing_hours_per_month"] = (
        feats["fishing_hours_total"] / feats["fishing_active_months"].clip(lower=1)
    ).round(2)

    # Carry flag and gear_type (take first value per vessel)
    for col in ["flag", "gear_type", "vessel_type", "mmsi"]:
        if col in df.columns:
            col_map = df.groupby("vessel_id")[col].first()
            feats = feats.merge(col_map.rename(col), on="vessel_id", how="left")

    log.info(f"    Fishing features: {len(feats):,} vessels x {feats.shape[1]} cols")
    return feats


# ─────────────────────────────────────────────────────────────────
# F. IDENTITY / CONTEXTUAL FEATURES
# From vessel_identity + gap/loitering (which carry vessel_flag, vessel_type)
# ─────────────────────────────────────────────────────────────────

def identity_features(
    vessels_df: pd.DataFrame,
    gap_df: pd.DataFrame,
    loitering_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build vessel-identity contextual features.
    Uses the gap/loitering datasets as primary flag/type sources
    (vessel_identity nested unpack produced list-indexed columns).
    """
    log.info("  Building identity features...")

    # Collect flag and vessel type from gap events (most complete)
    records = []

    if not gap_df.empty and "vessel_id" in gap_df.columns:
        for col, feat in [("vessel_flag", "flag"), ("vessel_type", "vessel_type"),
                           ("vessel_ssvid", "ssvid")]:
            if col in gap_df.columns:
                records.append(gap_df.groupby("vessel_id")[col].first().rename(feat))

    if not loitering_df.empty and "vessel_id" in loitering_df.columns:
        for col, feat in [("vessel_flag", "flag"), ("vessel_type", "vessel_type"),
                           ("vessel_ssvid", "ssvid")]:
            if col in loitering_df.columns:
                records.append(loitering_df.groupby("vessel_id")[col].first().rename(feat))

    if not records:
        log.warning("    No identity columns found in event datasets")
        return pd.DataFrame()

    identity = pd.concat(records, axis=1)
    identity = identity.loc[:, ~identity.columns.duplicated()]
    identity = identity.reset_index()

    # Registry membership (vessel_public_authorizations count)
    for auth_col in ["vessel_public_authorizations"]:
        for src_df in [gap_df, loitering_df]:
            if auth_col in src_df.columns and "vessel_id" in src_df.columns:
                auth = src_df.groupby("vessel_id")[auth_col].apply(
                    lambda x: x.dropna().apply(
                        lambda v: len(v) if isinstance(v, list) else 0
                    ).max()
                ).rename("registry_count")
                identity = identity.merge(auth, on="vessel_id", how="left")
                break

    # Binary risk indicators
    if "flag" in identity.columns:
        identity["is_flag_of_convenience"] = identity["flag"].isin(
            FLAGS_OF_CONVENIENCE
        ).astype(int)
        identity["flag_is_known"] = (~identity["flag"].isna() &
                                      identity["flag"].ne("UNKNOWN")).astype(int)

    if "vessel_type" in identity.columns:
        identity["is_fishing_vessel"] = identity["vessel_type"].astype(str).str.contains(
            "FISHING|fishing", na=False
        ).astype(int)
    else:
        identity["is_fishing_vessel"] = 0

    log.info(f"    Identity features: {len(identity):,} vessels x {identity.shape[1]} cols")
    return identity


# ─────────────────────────────────────────────────────────────────
# MERGE ALL FEATURE GROUPS
# ─────────────────────────────────────────────────────────────────

def merge_features(*dfs) -> pd.DataFrame:
    """
    Left-join all feature DataFrames on vessel_id.
    Vessel must appear in at least one dataset.
    """
    valid = [df for df in dfs if not df.empty and "vessel_id" in df.columns]
    if not valid:
        return pd.DataFrame()

    # Collect all unique vessel IDs
    all_vessels = set()
    for df in valid:
        all_vessels.update(df["vessel_id"].dropna().unique())
    base = pd.DataFrame({"vessel_id": sorted(all_vessels)})

    merged = base.copy()
    for df in valid:
        merged = merged.merge(df, on="vessel_id", how="left")

    log.info(f"  Merged feature matrix: {len(merged):,} vessels x {merged.shape[1]} cols")
    return merged


# ─────────────────────────────────────────────────────────────────
# FILL MISSING VALUES
# ─────────────────────────────────────────────────────────────────

def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN values in feature columns.
    Count/sum features: 0 (vessel had no events of that type)
    Ratio/pct features: 0
    Max/mean features: 0
    Categorical (flag, gear_type): 'UNKNOWN'
    """
    log.info("  Filling missing values...")

    # Numeric columns → 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    # Categorical columns → UNKNOWN
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if col != "vessel_id":
            df[col] = df[col].fillna("UNKNOWN")

    null_remaining = df.isnull().sum().sum()
    log.info(f"  Nulls remaining after fill: {null_remaining}")
    return df


# ─────────────────────────────────────────────────────────────────
# FEATURE SUMMARY STATISTICS
# ─────────────────────────────────────────────────────────────────

def feature_stats(df: pd.DataFrame, split: str):
    """Save feature summary statistics and distributions."""
    stats = df.describe().T.round(4)
    stats.to_csv(TABLES_DIR / f"feature_stats_{split}.csv")
    log.info(f"  Feature stats saved: feature_stats_{split}.csv")

    # Correlation heatmap (numeric features only)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) > 2:
        fig, ax = plt.subplots(figsize=(14, 12))
        corr = df[num_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=False, cmap="coolwarm",
                    center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.3)
        ax.set_title(f"Feature correlation matrix — {split} set", fontsize=12)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"feature_correlation_{split}.png", dpi=150)
        plt.close()

    # Distribution plots for key risk features
    key_feats = [
        "gap_count", "gap_total_hours", "gap_intentional_pct",
        "loitering_count", "loitering_total_hours",
        "encounter_count", "fishing_hours_total",
    ]
    plot_feats = [f for f in key_feats if f in df.columns]
    if plot_feats:
        n = len(plot_feats)
        fig, axes = plt.subplots(2, 4, figsize=(20, 8))
        axes = axes.flatten()
        for i, feat in enumerate(plot_feats):
            ax = axes[i]
            vals = df[feat].clip(upper=df[feat].quantile(0.99))
            ax.hist(vals, bins=40, color="#1c7293", alpha=0.7, edgecolor="white")
            ax.set_title(feat, fontsize=9)
            ax.set_ylabel("Vessels")
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle(f"Key feature distributions — {split} set", fontsize=12, y=1.01)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"feature_distributions_{split}.png", dpi=150,
                    bbox_inches="tight")
        plt.close()


# ─────────────────────────────────────────────────────────────────
# FEATURE DEFINITIONS (DATA DICTIONARY)
# ─────────────────────────────────────────────────────────────────

FEATURE_DEFS = [
    # AIS Gap features
    ("gap_count",               "A", "Count of AIS gap events for the vessel"),
    ("gap_total_hours",         "A", "Total hours vessel was AIS-dark"),
    ("gap_max_duration_hours",  "A", "Duration of the longest single AIS gap (hours)"),
    ("gap_avg_duration_hours",  "A", "Mean AIS gap duration (hours)"),
    ("gap_intentional_count",   "A", "Number of gaps flagged as intentional disabling"),
    ("gap_intentional_pct",     "A", "Proportion of gaps flagged as intentional (0–1)"),
    ("gap_total_distance_km",   "A", "Total distance covered during AIS-dark periods"),
    ("gap_near_eez_count",      "A", "Number of gaps occurring near the outer EEZ boundary"),
    # Loitering features
    ("loitering_count",                 "B", "Count of loitering events"),
    ("loitering_total_hours",           "B", "Total hours spent loitering"),
    ("loitering_max_hours",             "B", "Duration of the longest loitering event"),
    ("loitering_avg_speed_knots",       "B", "Mean vessel speed during loitering (knots)"),
    ("loitering_total_distance_km",     "B", "Total distance covered during loitering"),
    ("loitering_avg_shore_dist_km",     "B", "Mean distance from shore during loitering (km)"),
    ("loitering_min_shore_dist_km",     "B", "Minimum distance from shore during any loitering event"),
    # Encounter features
    ("encounter_count",              "C", "Count of vessel-to-vessel encounter events"),
    ("encounter_total_hours",        "C", "Total duration of all encounters (hours)"),
    ("encounter_with_carrier_count", "C", "Encounters involving a carrier or reefer vessel"),
    # Port visit features
    ("port_visit_count",   "D", "Total number of port visits"),
    ("foreign_port_count", "D", "Number of visits to non-Kenyan ports"),
    ("foreign_port_pct",   "D", "Proportion of port visits to foreign ports (0–1)"),
    # Fishing effort features
    ("fishing_hours_total",     "E", "Total apparent fishing hours in the study period"),
    ("fishing_active_months",   "E", "Number of months with recorded fishing activity"),
    ("fishing_hours_per_month", "E", "Mean fishing hours per active month"),
    ("fishing_hours_max_month", "E", "Maximum fishing hours in any single month"),
    # Identity / contextual features
    ("flag",                    "F", "Vessel flag state (ISO 3166-1 alpha-3)"),
    ("gear_type",               "F", "Vessel gear class (from GFW classification)"),
    ("vessel_type",             "F", "Vessel type category (FISHING, CARRIER, etc.)"),
    ("is_fishing_vessel",       "F", "Binary: vessel_type contains FISHING"),
    ("is_flag_of_convenience",  "F", "Binary: flag appears on ITF/NGO FOC lists"),
    ("flag_is_known",           "F", "Binary: flag is not null or UNKNOWN"),
]

def save_feature_defs(df: pd.DataFrame):
    defs = pd.DataFrame(FEATURE_DEFS, columns=["feature", "group", "description"])
    # Mark which features are present in the output
    defs["in_output"] = defs["feature"].isin(df.columns)
    defs.to_csv(TABLES_DIR / "feature_definitions.csv", index=False)
    log.info(f"  Feature definitions saved ({len(defs)} features defined, "
             f"{defs['in_output'].sum()} present in output)")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def build_features(split: str) -> pd.DataFrame:
    """Build the full feature matrix for one split (dev or test)."""
    log.info(f"\n{'='*55}")
    log.info(f"Building features — {split.upper()} split")
    log.info(f"{'='*55}")

    suffix = f"_{split}.csv"

    # Load processed datasets
    gaps_df       = load(f"gaps{suffix}")
    loitering_df  = load(f"loitering{suffix}")
    encounters_df = load(f"encounters{suffix}")
    port_visits_df= load(f"port_visits{suffix}")
    fishing_df    = load(f"fishing{suffix}")
    vessels_df    = load("vessels_clean.csv")

    # Build feature groups
    gap_feats  = gap_features(gaps_df)
    loit_feats = loitering_features(loitering_df)
    enc_feats  = encounter_features(encounters_df)
    port_feats = port_visit_features(port_visits_df)
    fish_feats = fishing_features(fishing_df)
    id_feats   = identity_features(vessels_df, gaps_df, loitering_df)

    # Merge
    merged = merge_features(gap_feats, loit_feats, enc_feats,
                            port_feats, fish_feats, id_feats)

    # Consolidate flag and gear_type
    # (may appear from multiple sources — take first non-UNKNOWN)
    flag_cols = [c for c in merged.columns if c in ["flag", "gap_vessel_flag"]]
    if len(flag_cols) > 1 and "flag" not in merged.columns:
        merged["flag"] = merged[flag_cols[0]].combine_first(merged[flag_cols[1]])
    elif "gap_vessel_flag" in merged.columns and "flag" not in merged.columns:
        merged["flag"] = merged["gap_vessel_flag"]

    type_cols = [c for c in merged.columns if c in ["vessel_type", "gap_vessel_type"]]
    if "vessel_type" not in merged.columns and "gap_vessel_type" in merged.columns:
        merged["vessel_type"] = merged["gap_vessel_type"]

    # Fill missing
    merged = fill_missing(merged)

    # Stats and plots
    feature_stats(merged, split)

    # Save
    out_path = FEATURES_DIR / f"vessel_features_{split}.csv"
    merged.to_csv(out_path, index=False)
    log.info(f"  Saved: vessel_features_{split}.csv  "
             f"({len(merged):,} vessels x {merged.shape[1]} features)")

    return merged


def main():
    log.info("=" * 55)
    log.info("IUU Kenya EEZ — Phase 4: Feature Engineering")
    log.info("=" * 55)

    dev_features  = build_features("dev")
    test_features = build_features("test")

    # Save feature definitions
    save_feature_defs(dev_features)

    # Final summary
    log.info("\n" + "=" * 55)
    log.info("FEATURE ENGINEERING COMPLETE")
    log.info("=" * 55)
    log.info(f"  Dev  : {len(dev_features):,} vessels x {dev_features.shape[1]} features")
    log.info(f"  Test : {len(test_features):,} vessels x {test_features.shape[1]} features")
    log.info(f"  Feature columns: {[c for c in dev_features.columns if c != 'vessel_id']}")
    log.info("")
    log.info("Output files in data/features/:")
    for f in sorted(FEATURES_DIR.glob("*.csv")):
        log.info(f"  {f.name:<40} {f.stat().st_size/1024:8.1f} KB")
    log.info("")
    log.info("Next: python scripts/05_label_construction.py")


if __name__ == "__main__":
    main()
