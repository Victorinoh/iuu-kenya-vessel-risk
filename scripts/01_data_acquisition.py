"""
01_data_acquisition.py
======================
IUU Fishing Risk Identification — Kenya EEZ
Phase 1: Data Acquisition from Global Fishing Watch API

CRISP-DM Phase: Business Understanding / Data Understanding

Key design decisions:
  - One lightweight warmup call before loitering (loitering needs warm connection)
  - All events sequential with pauses between calls
  - Skip datasets that already have valid files on disk (re-run safe)
  - Fishing effort pulled year by year (API max 366 days)

Usage: python scripts/01_data_acquisition.py
"""

import os
import json
import asyncio
import logging
from pathlib import Path
from datetime import date
from typing import Dict, List, Any, Optional

import pandas as pd
from dotenv import load_dotenv
import gfwapiclient as gfw

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

load_dotenv()
GFW_API_TOKEN = os.environ.get("GFW_API_TOKEN", "")

EEZ_COORDS = [
    [38.5, -5.5], [47.5, -5.5], [47.5, -0.5],
    [38.5, -0.5], [38.5, -5.5],
]
KENYA_EEZ_REGION_ID = "8349"
STUDY_YEARS = [2021, 2022, 2023, 2024, 2025]

DATASET_GAPS        = "public-global-gaps-events:latest"
DATASET_LOITERING   = "public-global-loitering-events:latest"
DATASET_ENCOUNTERS  = "public-global-encounters-events:latest"
DATASET_PORT_VISITS = "public-global-port-visits-events:latest"
DATASET_VESSELS     = "public-global-vessel-identity:latest"

MIN_GAP_MINUTES       = 60
MAX_VESSELS_TO_ENRICH = 5000
VESSEL_BATCH_SIZE     = 25
INSIGHTS_SAMPLE       = 500
PAUSE_BETWEEN_CALLS   = 3   # seconds between event API calls

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────

log_path = Path("logs/01_acquisition.log")
log_path.parent.mkdir(exist_ok=True)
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

def eez_geometry() -> Dict[str, Any]:
    return {"type": "Polygon", "coordinates": [EEZ_COORDS]}


def result_to_df(result) -> pd.DataFrame:
    if result is None:
        return pd.DataFrame()
    if hasattr(result, "df"):
        try:
            df = result.df()
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
    if hasattr(result, "entries") and result.entries:
        rows = []
        for entry in result.entries:
            rows.append(entry.model_dump() if hasattr(entry, "model_dump") else entry)
        if rows:
            return pd.DataFrame(rows)
    return pd.DataFrame()


def save_csv(df: pd.DataFrame, filename: str) -> None:
    if df.empty:
        log.warning(f"  {filename} — empty, not saved")
        return
    path = RAW_DIR / filename
    df.to_csv(path, index=False)
    log.info(f"  Saved {filename}  ({len(df):,} rows x {df.shape[1]} cols)")


def file_ok(filename: str) -> bool:
    """Return True if file exists on disk and is non-empty."""
    p = RAW_DIR / filename
    return p.exists() and p.stat().st_size > 1024


def load_existing(filename: str) -> pd.DataFrame:
    """Load an existing CSV from data/raw/."""
    p = RAW_DIR / filename
    df = pd.read_csv(p)
    log.info(f"  Loaded existing {filename}  ({len(df):,} rows)")
    return df


def extract_vessel_ids(dfs: List[pd.DataFrame]) -> List[str]:
    ids: set = set()
    for df in dfs:
        if df.empty:
            continue
        for col in ["vesselId", "vessel_id", "id"]:
            if col in df.columns:
                ids.update(str(v) for v in df[col].dropna().unique() if str(v).strip())
        if "vessel" in df.columns:
            for v in df["vessel"].dropna():
                if isinstance(v, dict) and v.get("id"):
                    ids.add(str(v["id"]))
    return list(ids)


# ─────────────────────────────────────────────────────────────────
# WARMUP
# ─────────────────────────────────────────────────────────────────

async def warmup(client: gfw.Client) -> None:
    """
    Make one lightweight call to warm up the HTTP connection.
    This is necessary before the loitering endpoint (large payload)
    which consistently returns 0 if called on a cold connection.
    """
    log.info("  Connection warmup...")
    try:
        await client.vessels.search_vessels(
            query="fishing",
            datasets=[DATASET_VESSELS],
            limit=1,
        )
        log.info("  Warmup complete.")
    except Exception:
        log.info("  Warmup call completed (result ignored).")
    await asyncio.sleep(2)


# ─────────────────────────────────────────────────────────────────
# SINGLE EVENT FETCH
# ─────────────────────────────────────────────────────────────────

async def fetch_event_type(
    client: gfw.Client,
    dataset: str,
    event_type: str,
    label: str,
    filename: str,
    extra: Dict = None,
) -> pd.DataFrame:
    """
    Fetch one event type. Skips if valid file already exists on disk.
    """
    if file_ok(filename):
        log.info(f"  {label}: using existing file ({filename})")
        return load_existing(filename)

    log.info(f"  Fetching {label}...")
    kwargs = dict(
        datasets=[dataset],
        types=[event_type],
        start_date="2021-01-01",
        end_date="2025-12-31",
        geometry=eez_geometry(),
    )
    if extra:
        kwargs.update(extra)
    try:
        result = await client.events.get_all_events(**kwargs)
        df = result_to_df(result)
        log.info(f"    {label}: {len(df):,} events")
        save_csv(df, filename)
        return df
    except Exception as e:
        log.error(f"    {label} failed: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────
# 1. EVENTS — sequential with warmup before loitering
# ─────────────────────────────────────────────────────────────────

async def fetch_all_events(client: gfw.Client) -> Dict[str, pd.DataFrame]:
    log.info("=== 1. Events ===")

    # Warmup call — essential for loitering (large payload, cold-connection failure)
    await warmup(client)

    events: Dict[str, pd.DataFrame] = {}

    # AIS gaps first (confirms connection is working after warmup)
    events["gaps"] = await fetch_event_type(
        client, DATASET_GAPS, "GAP", "AIS gaps", "events_gaps.csv",
        {"duration": MIN_GAP_MINUTES}
    )
    await asyncio.sleep(PAUSE_BETWEEN_CALLS)

    # Encounters
    events["encounters"] = await fetch_event_type(
        client, DATASET_ENCOUNTERS, "ENCOUNTER", "encounters", "events_encounters.csv"
    )
    await asyncio.sleep(PAUSE_BETWEEN_CALLS)

    # Port visits
    events["port_visits"] = await fetch_event_type(
        client, DATASET_PORT_VISITS, "PORT_VISIT", "port visits", "events_port_visits.csv",
        {"confidences": ["3", "4"]}
    )
    await asyncio.sleep(PAUSE_BETWEEN_CALLS)

    # Loitering LAST — large payload (57k+ records), needs warm connection
    events["loitering"] = await fetch_event_type(
        client, DATASET_LOITERING, "LOITERING", "loitering", "events_loitering.csv"
    )

    total = sum(len(df) for df in events.values())
    log.info(f"  Events total: {total:,} records")
    return events


# ─────────────────────────────────────────────────────────────────
# 2. FISHING EFFORT — year by year
# ─────────────────────────────────────────────────────────────────

async def fetch_fishing_effort_year(client: gfw.Client, year: int) -> pd.DataFrame:
    common = dict(
        start_date=f"{year}-01-01", end_date=f"{year}-12-31",
        spatial_resolution="LOW", temporal_resolution="MONTHLY",
        group_by="VESSEL_ID", spatial_aggregation=True,
    )
    try:
        result = await client.fourwings.create_fishing_effort_report(
            region={"id": KENYA_EEZ_REGION_ID, "dataset": "public-eez-areas"},
            **common,
        )
        df = result_to_df(result)
        if not df.empty:
            df["data_year"] = year
            return df
    except Exception:
        pass
    try:
        result = await client.fourwings.create_fishing_effort_report(
            geojson=eez_geometry(), **common,
        )
        df = result_to_df(result)
        if not df.empty:
            df["data_year"] = year
        return df
    except Exception as e:
        log.error(f"    {year} failed: {e}")
        return pd.DataFrame()


async def fetch_fishing_effort(client: gfw.Client) -> pd.DataFrame:
    if file_ok("fishing_effort.csv"):
        log.info("=== 2. Fishing effort: using existing file ===")
        return load_existing("fishing_effort.csv")

    log.info("=== 2. Fishing effort (year by year) ===")
    yearly = []
    for year in STUDY_YEARS:
        log.info(f"  Pulling {year}...")
        df = await fetch_fishing_effort_year(client, year)
        if not df.empty:
            log.info(f"    {year}: {len(df):,} vessel-month records")
            yearly.append(df)
        else:
            log.warning(f"    {year}: empty")
        await asyncio.sleep(1)
    if not yearly:
        return pd.DataFrame()
    result = pd.concat(yearly, ignore_index=True)
    log.info(f"  Total: {len(result):,} vessel-month records")
    save_csv(result, "fishing_effort.csv")
    return result


# ─────────────────────────────────────────────────────────────────
# 3. VESSEL IDENTITY
# ─────────────────────────────────────────────────────────────────

async def fetch_vessel_identity(
    client: gfw.Client, vessel_ids: List[str]
) -> pd.DataFrame:
    if file_ok("vessel_identity.csv"):
        log.info("=== 3. Vessel identity: using existing file ===")
        return load_existing("vessel_identity.csv")

    log.info("=== 3. Vessel identity ===")
    if not vessel_ids:
        log.warning("  No vessel IDs — skipping")
        return pd.DataFrame()
    if len(vessel_ids) > MAX_VESSELS_TO_ENRICH:
        log.info(f"  Capping to {MAX_VESSELS_TO_ENRICH:,} (from {len(vessel_ids):,})")
        vessel_ids = vessel_ids[:MAX_VESSELS_TO_ENRICH]

    log.info(f"  Fetching {len(vessel_ids):,} vessels in batches of {VESSEL_BATCH_SIZE}...")
    rows = []
    n = (len(vessel_ids) + VESSEL_BATCH_SIZE - 1) // VESSEL_BATCH_SIZE
    for i in range(0, len(vessel_ids), VESSEL_BATCH_SIZE):
        batch = vessel_ids[i: i + VESSEL_BATCH_SIZE]
        bn = i // VESSEL_BATCH_SIZE + 1
        try:
            result = await client.vessels.get_vessels_by_ids(
                ids=batch, datasets=[DATASET_VESSELS],
                includes=["POTENTIAL_RELATED_SELF_REPORTED_INFO"],
            )
            df_b = result_to_df(result)
            if not df_b.empty:
                rows.append(df_b)
            if bn % 20 == 0 or bn == n:
                log.info(f"  Progress: {bn}/{n} batches")
        except Exception as e:
            log.error(f"  Batch {bn}/{n} failed: {e}")
        await asyncio.sleep(0.3)

    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    id_cols = [c for c in ["id", "vesselId"] if c in df.columns]
    if id_cols:
        df = df.drop_duplicates(subset=[id_cols[0]])
    log.info(f"  Vessel identity: {len(df):,} unique vessels")
    save_csv(df, "vessel_identity.csv")
    return df


# ─────────────────────────────────────────────────────────────────
# 4. VESSEL INSIGHTS
# ─────────────────────────────────────────────────────────────────

async def fetch_vessel_insights(
    client: gfw.Client, vessel_ids: List[str]
) -> pd.DataFrame:
    log.info("=== 4. Vessel insights ===")
    if not vessel_ids:
        log.warning("  No vessel IDs — skipping")
        return pd.DataFrame()
    sample = vessel_ids[:INSIGHTS_SAMPLE]
    vessel_list = [{"vesselId": vid, "datasetId": DATASET_VESSELS} for vid in sample]
    try:
        result = await client.insights.get_vessel_insights(
            vessels=vessel_list,
            includes=["FISHING", "GAP", "VESSEL-IDENTITY-IUU-VESSEL-LIST"],
            start_date="2021-01-01",
            end_date="2025-12-31",
        )
        df = result_to_df(result)
        log.info(f"  Vessel insights: {len(df):,} records")
        if not df.empty:
            save_csv(df, "vessel_insights.csv")
        return df
    except Exception as e:
        log.warning(f"  Vessel insights failed: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

async def main():
    log.info("=" * 60)
    log.info("IUU Kenya EEZ — Phase 1: Data Acquisition")
    log.info(f"Years: {STUDY_YEARS[0]}–{STUDY_YEARS[-1]}  |  "
             f"Bbox: lat -5.5 to -0.5, lon 38.5 to 47.5")
    log.info("=" * 60)

    if not GFW_API_TOKEN:
        log.error("GFW_API_TOKEN missing — check your .env file.")
        return

    client = gfw.Client(access_token=GFW_API_TOKEN)
    counts: Dict[str, int] = {}

    try:
        # Events (warmup → gaps → encounters → port_visits → loitering)
        events = await fetch_all_events(client)
        for name, df in events.items():
            counts[f"events_{name}"] = len(df)

        await asyncio.sleep(3)

        # Fishing effort
        fishing_df = await fetch_fishing_effort(client)
        counts["fishing_effort"] = len(fishing_df)

        # Vessel identity
        event_ids   = extract_vessel_ids(list(events.values()))
        fishing_ids = extract_vessel_ids([fishing_df])
        all_ids     = list(dict.fromkeys(event_ids + fishing_ids))
        log.info(f"Vessel IDs — events: {len(event_ids):,}  "
                 f"fishing: {len(fishing_ids):,}  combined: {len(all_ids):,}")

        vessels_df = await fetch_vessel_identity(client, all_ids)
        counts["vessel_identity"] = len(vessels_df)

        # Vessel insights
        insights_df = await fetch_vessel_insights(client, event_ids)
        counts["vessel_insights"] = len(insights_df)

        # Manifest
        manifest = {
            "acquisition_date": str(date.today()),
            "study_years": STUDY_YEARS,
            "study_period": {
                "full": "2021-01-01 to 2025-12-31",
                "development": "2021-01-01 to 2024-12-31",
                "independent_test": "2025-01-01 to 2025-12-31",
            },
            "eez_bbox": {"min_lat": -5.5, "max_lat": -0.5,
                         "min_lon": 38.5, "max_lon": 47.5},
            "record_counts": counts,
            "vessel_counts": {
                "event_vessels": len(event_ids),
                "fishing_vessels": len(fishing_ids),
                "enriched": len(vessels_df),
            },
            "files": [f.name for f in sorted(RAW_DIR.glob("*.csv"))],
        }
        (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

        # Summary
        log.info("=" * 60)
        log.info("ACQUISITION COMPLETE")
        for k, v in counts.items():
            status = "OK   " if v > 0 else "EMPTY"
            log.info(f"  [{status}]  {k:<35} {v:>8,} records")
        log.info("")
        log.info("Files in data/raw/:")
        for f in sorted(RAW_DIR.glob("*.csv")):
            log.info(f"  {f.name:<45} {f.stat().st_size/1024:8.1f} KB")
        log.info("=" * 60)
        log.info("Next: python scripts/02_data_understanding.py")

    finally:
        await client._http_client.aclose()
        log.info("GFW client closed.")


if __name__ == "__main__":
    asyncio.run(main())
