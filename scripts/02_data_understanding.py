"""
02_data_understanding.py
========================
IUU Fishing Risk Identification — Kenya EEZ
Phase 2: Data Understanding

CRISP-DM Phase: Data Understanding

Produces a comprehensive profile of all raw datasets:
  - Schema (column names, types, non-null counts)
  - Temporal coverage (date ranges, year distribution)
  - Vessel coverage (unique vessels, overlap between datasets)
  - Spatial coverage (coordinate ranges, EEZ boundary check)
  - Event distributions (counts by type, flag, gear class)
  - Missing value assessment
  - Key quality flags

All outputs saved to outputs/tables/ and outputs/figures/
Summary report saved to logs/02_data_understanding_report.txt

Usage: python scripts/02_data_understanding.py
"""

import json
import logging
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

RAW_DIR     = Path("data/raw")
TABLES_DIR  = Path("outputs/tables")
FIGURES_DIR = Path("outputs/figures")
LOGS_DIR    = Path("logs")

for d in [TABLES_DIR, FIGURES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# EEZ bounding box
EEZ = {"min_lat": -5.5, "max_lat": -0.5, "min_lon": 38.5, "max_lon": 47.5}

# ─────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────

log_path = LOGS_DIR / "02_data_understanding.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# Report buffer
_report_lines = []
def rpt(line=""):
    _report_lines.append(line)
    log.info(line) if line else None

def rpt_header(title):
    rpt()
    rpt("=" * 65)
    rpt(f"  {title}")
    rpt("=" * 65)

def save_report():
    path = LOGS_DIR / "02_data_understanding_report.txt"
    path.write_text("\n".join(_report_lines), encoding="utf-8")
    log.info(f"Report saved to {path}")


# ─────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────

def load_all() -> dict:
    """Load all raw CSVs. Returns dict of {name: DataFrame}."""
    files = {
        "gaps":        "events_gaps.csv",
        "loitering":   "events_loitering.csv",
        "encounters":  "events_encounters.csv",
        "port_visits": "events_port_visits.csv",
        "fishing":     "fishing_effort.csv",
        "vessels":     "vessel_identity.csv",
    }
    dfs = {}
    rpt_header("1. DATA LOADING")
    for name, fname in files.items():
        path = RAW_DIR / fname
        if not path.exists():
            log.warning(f"  {fname} not found — skipping")
            continue
        df = pd.read_csv(path, low_memory=False)
        dfs[name] = df
        rpt(f"  {fname:<40} {len(df):>8,} rows  x  {df.shape[1]:>3} cols")
    return dfs


# ─────────────────────────────────────────────────────────────────
# SCHEMA PROFILE
# ─────────────────────────────────────────────────────────────────

def profile_schema(dfs: dict):
    rpt_header("2. SCHEMA PROFILE")
    for name, df in dfs.items():
        rpt(f"\n  [{name}]  {df.shape[0]:,} rows x {df.shape[1]} cols")
        rpt(f"  {'Column':<40} {'Type':<15} {'Non-null':>10} {'Null%':>8}")
        rpt(f"  {'-'*73}")
        for col in df.columns:
            nn   = df[col].notna().sum()
            pct  = 100 * (1 - nn / len(df)) if len(df) > 0 else 0
            rpt(f"  {col:<40} {str(df[col].dtype):<15} {nn:>10,} {pct:>7.1f}%")

        # Save schema to CSV
        schema = pd.DataFrame({
            "column":   df.columns,
            "dtype":    [str(df[c].dtype) for c in df.columns],
            "non_null": [df[c].notna().sum() for c in df.columns],
            "null_pct": [round(100*(1-df[c].notna().sum()/max(len(df),1)),2)
                         for c in df.columns],
            "n_unique": [df[c].nunique() for c in df.columns],
            "sample":   [str(df[c].dropna().iloc[0]) if df[c].notna().any()
                         else "" for c in df.columns],
        })
        schema.to_csv(TABLES_DIR / f"schema_{name}.csv", index=False)


# ─────────────────────────────────────────────────────────────────
# TEMPORAL COVERAGE
# ─────────────────────────────────────────────────────────────────

def parse_dates(df: pd.DataFrame, date_cols: list) -> pd.DataFrame:
    """Try to parse the first available date column."""
    for col in date_cols:
        if col in df.columns:
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
                df["_date_parsed"] = df[col]
                return df, col
            except Exception:
                continue
    return df, None


def temporal_coverage(dfs: dict):
    rpt_header("3. TEMPORAL COVERAGE")

    # Possible date columns across GFW datasets
    date_col_candidates = [
        "start", "end", "startDate", "endDate", "start_date", "end_date",
        "date", "timestamp", "entryTimestamp", "exitTimestamp",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    ax_idx = 0

    for name, df in dfs.items():
        df, dcol = parse_dates(df.copy(), date_col_candidates)
        if dcol is None:
            rpt(f"  [{name}]  No date column found — skipping temporal analysis")
            rpt(f"    Available columns: {list(df.columns)}")
            ax_idx += 1
            continue

        rpt(f"  [{name}]  date column: '{dcol}'")
        valid = df["_date_parsed"].dropna()
        if valid.empty:
            rpt(f"    No valid dates parsed")
            ax_idx += 1
            continue

        rpt(f"    Range: {valid.min().date()} to {valid.max().date()}")
        rpt(f"    Coverage: {valid.notna().sum():,} / {len(df):,} rows parsed")

        # Year distribution
        df["_year"] = df["_date_parsed"].dt.year
        year_counts = df["_year"].value_counts().sort_index()
        rpt(f"    Year distribution:")
        for yr, cnt in year_counts.items():
            rpt(f"      {int(yr)}: {cnt:,} records")

        # Plot
        if ax_idx < len(axes):
            ax = axes[ax_idx]
            df["_month"] = df["_date_parsed"].dt.to_period("M").dt.to_timestamp()
            monthly = df.groupby("_month").size()
            ax.bar(monthly.index, monthly.values, width=20, color="#1c7293", alpha=0.7)
            ax.set_title(f"{name} — monthly counts", fontsize=11)
            ax.set_xlabel("Month")
            ax.set_ylabel("Records")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.xaxis.set_major_locator(mdates.YearLocator())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
            # Shade 2025 (independent test period)
            ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"),
                       alpha=0.15, color="red", label="2025 test period")
            ax.legend(fontsize=8)
        ax_idx += 1

    # Hide unused subplots
    for i in range(ax_idx, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle("Temporal coverage — Kenya EEZ datasets (2021–2025)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "temporal_coverage.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    rpt(f"\n  Figure saved: {fig_path}")


# ─────────────────────────────────────────────────────────────────
# VESSEL COVERAGE
# ─────────────────────────────────────────────────────────────────

def vessel_coverage(dfs: dict):
    rpt_header("4. VESSEL COVERAGE")

    # Try to find vessel ID column in each dataset
    vid_candidates = ["vesselId", "vessel_id", "id", "mmsi", "MMSI"]

    vessel_sets = {}
    for name, df in dfs.items():
        for col in vid_candidates:
            if col in df.columns:
                ids = set(df[col].dropna().astype(str).unique())
                vessel_sets[name] = ids
                rpt(f"  [{name}]  {len(ids):,} unique vessels  (via column '{col}')")
                break

        # Events may nest vessel info
        if name not in vessel_sets and "vessel" in df.columns:
            ids = set()
            for v in df["vessel"].dropna():
                if isinstance(v, dict) and v.get("id"):
                    ids.add(str(v["id"]))
            if ids:
                vessel_sets[name] = ids
                rpt(f"  [{name}]  {len(ids):,} unique vessels (nested)")

    # Overlap analysis
    all_names = list(vessel_sets.keys())
    if len(all_names) >= 2:
        rpt(f"\n  Vessel overlap between datasets:")
        for i in range(len(all_names)):
            for j in range(i+1, len(all_names)):
                a, b = all_names[i], all_names[j]
                overlap = len(vessel_sets[a] & vessel_sets[b])
                rpt(f"    {a} ∩ {b}: {overlap:,} common vessels")

    # All unique vessels across all datasets
    all_vessels = set()
    for s in vessel_sets.values():
        all_vessels |= s
    rpt(f"\n  Total unique vessels across ALL datasets: {len(all_vessels):,}")

    # Save vessel coverage summary
    summary = pd.DataFrame([
        {"dataset": k, "unique_vessels": len(v)}
        for k, v in vessel_sets.items()
    ])
    summary.to_csv(TABLES_DIR / "vessel_coverage.csv", index=False)


# ─────────────────────────────────────────────────────────────────
# SPATIAL COVERAGE
# ─────────────────────────────────────────────────────────────────

def spatial_coverage(dfs: dict):
    rpt_header("5. SPATIAL COVERAGE")

    lat_candidates = ["lat", "latitude", "startLat", "endLat",
                      "position_lat", "averageLatitude"]
    lon_candidates = ["lon", "longitude", "startLon", "endLon",
                      "position_lon", "averageLongitude"]

    for name, df in dfs.items():
        lat_col = next((c for c in lat_candidates if c in df.columns), None)
        lon_col = next((c for c in lon_candidates if c in df.columns), None)

        if lat_col is None or lon_col is None:
            # Try to extract from nested position dicts
            rpt(f"  [{name}]  No lat/lon columns found")
            rpt(f"    Available: {[c for c in df.columns if 'lat' in c.lower() or 'lon' in c.lower() or 'pos' in c.lower()]}")
            continue

        lats = pd.to_numeric(df[lat_col], errors="coerce").dropna()
        lons = pd.to_numeric(df[lon_col], errors="coerce").dropna()

        rpt(f"  [{name}]")
        rpt(f"    Latitude  : {lats.min():.4f} to {lats.max():.4f}  "
            f"(EEZ: {EEZ['min_lat']} to {EEZ['max_lat']})")
        rpt(f"    Longitude : {lons.min():.4f} to {lons.max():.4f}  "
            f"(EEZ: {EEZ['min_lon']} to {EEZ['max_lon']})")

        # Check how many are within EEZ bbox
        in_eez = (
            (lats >= EEZ["min_lat"]) & (lats <= EEZ["max_lat"]) &
            (lons >= EEZ["min_lon"]) & (lons <= EEZ["max_lon"])
        )
        pct = 100 * in_eez.sum() / max(len(lats), 1)
        rpt(f"    Within EEZ bbox: {in_eez.sum():,} / {len(lats):,} ({pct:.1f}%)")


# ─────────────────────────────────────────────────────────────────
# EVENT-SPECIFIC ANALYSIS
# ─────────────────────────────────────────────────────────────────

def analyse_gaps(df: pd.DataFrame):
    rpt_header("6A. AIS GAPS ANALYSIS")
    rpt(f"  Total gap events: {len(df):,}")

    # Duration
    dur_cols = ["durationHours", "duration_hours", "duration", "totalDurationHours"]
    dur_col  = next((c for c in dur_cols if c in df.columns), None)
    if dur_col:
        dur = pd.to_numeric(df[dur_col], errors="coerce").dropna()
        rpt(f"  Gap duration ({dur_col}):")
        rpt(f"    Min   : {dur.min():.1f} h")
        rpt(f"    Median: {dur.median():.1f} h")
        rpt(f"    Mean  : {dur.mean():.1f} h")
        rpt(f"    Max   : {dur.max():.1f} h")
        rpt(f"    >12h  : {(dur > 12).sum():,} events ({100*(dur>12).sum()/len(dur):.1f}%)")
        rpt(f"    >24h  : {(dur > 24).sum():,} events ({100*(dur>24).sum()/len(dur):.1f}%)")
        rpt(f"    >72h  : {(dur > 72).sum():,} events ({100*(dur>72).sum()/len(dur):.1f}%)")

        # Distribution plot
        fig, ax = plt.subplots(figsize=(10, 5))
        clipped = dur.clip(upper=dur.quantile(0.99))
        ax.hist(clipped, bins=50, color="#1c7293", alpha=0.7, edgecolor="white")
        ax.axvline(24, color="orange", linestyle="--", label="24h threshold")
        ax.axvline(72, color="red",    linestyle="--", label="72h threshold")
        ax.set_xlabel("Gap duration (hours)")
        ax.set_ylabel("Count")
        ax.set_title("AIS gap duration distribution (clipped at 99th pct)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "gaps_duration_dist.png", dpi=150)
        plt.close()

    # Gaps per vessel
    for vid_col in ["vesselId", "vessel_id"]:
        if vid_col in df.columns:
            per_vessel = df[vid_col].value_counts()
            rpt(f"  Gaps per vessel (top 10):")
            for vid, cnt in per_vessel.head(10).items():
                rpt(f"    {vid}: {cnt}")
            rpt(f"  Vessels with >5 gaps: {(per_vessel > 5).sum():,}")
            rpt(f"  Vessels with >10 gaps: {(per_vessel > 10).sum():,}")
            break


def analyse_loitering(df: pd.DataFrame):
    rpt_header("6B. LOITERING ANALYSIS")
    rpt(f"  Total loitering events: {len(df):,}")

    dur_cols = ["durationHours", "duration_hours", "duration", "totalDurationHours"]
    dur_col  = next((c for c in dur_cols if c in df.columns), None)
    if dur_col:
        dur = pd.to_numeric(df[dur_col], errors="coerce").dropna()
        rpt(f"  Loitering duration ({dur_col}):")
        rpt(f"    Median: {dur.median():.1f} h  |  Mean: {dur.mean():.1f} h  "
            f"|  Max: {dur.max():.1f} h")
        rpt(f"    >6h : {(dur>6).sum():,}  |  >12h: {(dur>12).sum():,}  "
            f"|  >24h: {(dur>24).sum():,}")


def analyse_encounters(df: pd.DataFrame):
    rpt_header("6C. ENCOUNTERS ANALYSIS")
    rpt(f"  Total encounter events: {len(df):,}")

    # Encounter types
    type_cols = ["encounterType", "encounter_type", "type"]
    for tc in type_cols:
        if tc in df.columns:
            rpt(f"  Encounter types ({tc}):")
            for t, n in df[tc].value_counts().items():
                rpt(f"    {t}: {n:,}")
            break

    dur_cols = ["durationHours", "duration_hours", "duration"]
    dur_col  = next((c for c in dur_cols if c in df.columns), None)
    if dur_col:
        dur = pd.to_numeric(df[dur_col], errors="coerce").dropna()
        rpt(f"  Encounter duration: median={dur.median():.1f}h  max={dur.max():.1f}h")


def analyse_port_visits(df: pd.DataFrame):
    rpt_header("6D. PORT VISITS ANALYSIS")
    rpt(f"  Total port visit events: {len(df):,}")

    conf_cols = ["confidence", "Confidence"]
    for cc in conf_cols:
        if cc in df.columns:
            rpt(f"  Confidence levels:")
            for c, n in df[cc].value_counts().items():
                rpt(f"    {c}: {n:,}")
            break

    port_cols = ["portName", "port_name", "anchorageName"]
    for pc in port_cols:
        if pc in df.columns:
            rpt(f"  Top 10 ports visited:")
            for p, n in df[pc].value_counts().head(10).items():
                rpt(f"    {p}: {n:,}")
            break


def analyse_fishing(df: pd.DataFrame):
    rpt_header("6E. FISHING EFFORT ANALYSIS")
    rpt(f"  Total vessel-month records: {len(df):,}")
    rpt(f"  Unique vessels: {df['vesselId'].nunique() if 'vesselId' in df.columns else 'N/A'}")

    # Year breakdown
    if "data_year" in df.columns:
        rpt(f"  Records by year:")
        for yr, cnt in df["data_year"].value_counts().sort_index().items():
            rpt(f"    {int(yr)}: {cnt:,}")

    # Fishing hours
    hrs_cols = ["hours", "totalFishingHours", "fishing_hours", "apparentFishingHours"]
    hrs_col  = next((c for c in hrs_cols if c in df.columns), None)
    if hrs_col:
        hrs = pd.to_numeric(df[hrs_col], errors="coerce").dropna()
        rpt(f"  Fishing hours ({hrs_col}):")
        rpt(f"    Total: {hrs.sum():,.0f} h  |  Median/vessel-month: {hrs.median():.1f} h")

    # Flag distribution
    flag_cols = ["flag", "vesselFlag"]
    for fc in flag_cols:
        if fc in df.columns:
            rpt(f"  Top 15 flags ({fc}):")
            for f, n in df[fc].value_counts().head(15).items():
                rpt(f"    {f}: {n:,}")

            # Flag chart
            top_flags = df[fc].value_counts().head(15)
            fig, ax = plt.subplots(figsize=(12, 5))
            bars = ax.bar(top_flags.index, top_flags.values,
                          color="#1c7293", alpha=0.8)
            ax.set_xlabel("Flag state")
            ax.set_ylabel("Vessel-month records")
            ax.set_title("Fishing effort by flag state (top 15)")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "fishing_effort_by_flag.png", dpi=150)
            plt.close()
            break

    # Gear type distribution
    gear_cols = ["geartype", "gear_type", "vesselGearType"]
    for gc in gear_cols:
        if gc in df.columns:
            rpt(f"  Gear types ({gc}):")
            for g, n in df[gc].value_counts().items():
                rpt(f"    {g}: {n:,}")
            break


def analyse_vessels(df: pd.DataFrame):
    rpt_header("6F. VESSEL IDENTITY ANALYSIS")
    rpt(f"  Total vessel records: {len(df):,}")
    rpt(f"  Columns: {list(df.columns)}")

    # Flag distribution
    for fc in ["flag", "Flag", "flagState"]:
        if fc in df.columns:
            rpt(f"  Flag distribution (top 20):")
            for f, n in df[fc].value_counts().head(20).items():
                rpt(f"    {f}: {n:,}")
            break

    # Gear type
    for gc in ["geartype", "gear_type", "vesselType"]:
        if gc in df.columns:
            rpt(f"  Gear/vessel types:")
            for g, n in df[gc].value_counts().items():
                rpt(f"    {g}: {n:,}")
            break

    # Self-reporting status
    for sc in ["ssvid", "selfReportedFlag", "aisClass"]:
        if sc in df.columns:
            rpt(f"  {sc} distribution:")
            for s, n in df[sc].value_counts().head(10).items():
                rpt(f"    {s}: {n:,}")
            break


# ─────────────────────────────────────────────────────────────────
# DATA QUALITY FLAGS
# ─────────────────────────────────────────────────────────────────

def quality_assessment(dfs: dict):
    rpt_header("7. DATA QUALITY ASSESSMENT")

    quality = {}
    for name, df in dfs.items():
        issues = []
        null_pcts = (df.isnull().sum() / len(df) * 100).round(1)
        high_null = null_pcts[null_pcts > 50]
        if not high_null.empty:
            issues.append(f"High null columns (>50%): {list(high_null.index)}")

        # Duplicates
        dups = df.duplicated().sum()
        if dups > 0:
            issues.append(f"{dups:,} duplicate rows")

        quality[name] = {
            "rows": len(df),
            "cols": df.shape[1],
            "null_pct_mean": round(null_pcts.mean(), 1),
            "high_null_cols": list(high_null.index),
            "duplicates": int(dups),
            "issues": issues,
        }
        status = "CLEAN" if not issues else f"{len(issues)} issue(s)"
        rpt(f"  [{name}]  {status}")
        for issue in issues:
            rpt(f"    ⚠  {issue}")
        rpt(f"    Mean null%: {null_pcts.mean():.1f}%  |  Duplicates: {dups:,}")

    (TABLES_DIR / "quality_assessment.json").write_text(
        json.dumps(quality, indent=2)
    )


# ─────────────────────────────────────────────────────────────────
# DEVELOPMENT / TEST SPLIT CHECK
# ─────────────────────────────────────────────────────────────────

def split_check(dfs: dict):
    rpt_header("8. DEVELOPMENT / TEST SPLIT PREVIEW")
    rpt("  2021–2024 = development  |  2025 = independent test")

    date_col_candidates = [
        "start", "end", "startDate", "endDate", "start_date",
        "date", "timestamp", "entryTimestamp",
    ]

    for name, df in dfs.items():
        dcol = next((c for c in date_col_candidates if c in df.columns), None)
        if dcol is None:
            continue
        dates = pd.to_datetime(df[dcol], errors="coerce")
        dev  = (dates.dt.year.isin([2021, 2022, 2023, 2024])).sum()
        test = (dates.dt.year == 2025).sum()
        total = dev + test
        if total == 0:
            continue
        rpt(f"  [{name}]")
        rpt(f"    Development (2021–2024): {dev:>8,}  ({100*dev/total:.1f}%)")
        rpt(f"    Test        (2025)     : {test:>8,}  ({100*test/total:.1f}%)")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    rpt("=" * 65)
    rpt("IUU Kenya EEZ — Phase 2: Data Understanding")
    rpt("=" * 65)

    # Load
    dfs = load_all()
    if not dfs:
        log.error("No data found in data/raw/ — run 01_data_acquisition.py first")
        return

    # Schema
    profile_schema(dfs)

    # Temporal
    temporal_coverage(dfs)

    # Vessel coverage
    vessel_coverage(dfs)

    # Spatial
    spatial_coverage(dfs)

    # Per-dataset analysis
    if "gaps"        in dfs: analyse_gaps(dfs["gaps"])
    if "loitering"   in dfs: analyse_loitering(dfs["loitering"])
    if "encounters"  in dfs: analyse_encounters(dfs["encounters"])
    if "port_visits" in dfs: analyse_port_visits(dfs["port_visits"])
    if "fishing"     in dfs: analyse_fishing(dfs["fishing"])
    if "vessels"     in dfs: analyse_vessels(dfs["vessels"])

    # Quality
    quality_assessment(dfs)

    # Split check
    split_check(dfs)

    # Final summary
    rpt_header("SUMMARY")
    rpt(f"  Datasets loaded : {len(dfs)}")
    total_records = sum(len(df) for df in dfs.values())
    rpt(f"  Total records   : {total_records:,}")
    rpt(f"  Figures saved to: {FIGURES_DIR}/")
    rpt(f"  Tables saved to : {TABLES_DIR}/")
    rpt()
    rpt("  Next: python scripts/03_data_preparation.py")

    save_report()
    log.info("Data understanding complete.")


if __name__ == "__main__":
    main()
