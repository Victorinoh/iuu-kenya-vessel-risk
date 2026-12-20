"""
01d_acquire_2017_2020.py
Remedy row 5 (part 1): pulls the SAME GFW data as 01_data_acquisition.py for the
earlier years 2017-2020, so the development period can be extended to 2017-2024.

Identical to 01: same datasets, same bounding box, same gap threshold (60 min),
same port-visit confidences (3, 4), same fishing-effort report (monthly, by vessel,
Kenya EEZ region). The only difference is the years, and that each event type is
pulled ONE YEAR AT A TIME (smaller payloads, safer on the rate limit).

Nothing in data/raw/ is touched: results go to data/raw_hist/.
Re-run safe: years already saved are skipped.

Run from project root (token is read from .env as in 01):
    python scripts\\01d_acquire_2017_2020.py
Log: logs/01d_acquisition_hist.log
"""
import asyncio
import json
import logging
import os
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import gfwapiclient as gfw

load_dotenv()
GFW_API_TOKEN = os.environ.get("GFW_API_TOKEN", "")

EEZ_COORDS = [[38.5, -5.5], [47.5, -5.5], [47.5, -0.5], [38.5, -0.5], [38.5, -5.5]]   # as in 01
KENYA_EEZ_REGION_ID = "8349"                                                           # as in 01
HIST_YEARS = [2017, 2018, 2019, 2020]

DATASET_GAPS = "public-global-gaps-events:latest"
DATASET_LOITERING = "public-global-loitering-events:latest"
DATASET_ENCOUNTERS = "public-global-encounters-events:latest"
DATASET_PORT_VISITS = "public-global-port-visits-events:latest"
DATASET_VESSELS = "public-global-vessel-identity:latest"
MIN_GAP_MINUTES = 60
PAUSE = 3

OUT = Path("data/raw_hist")
OUT.mkdir(parents=True, exist_ok=True)
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    handlers=[logging.FileHandler("logs/01d_acquisition_hist.log", encoding="utf-8"),
                              logging.StreamHandler()])
log = logging.getLogger(__name__)


def geom():
    return {"type": "Polygon", "coordinates": [EEZ_COORDS]}


def to_df(result):
    if result is None:
        return pd.DataFrame()
    if hasattr(result, "df"):
        try:
            d = result.df()
            if d is not None and not d.empty:
                return d
        except Exception:
            pass
    if getattr(result, "entries", None):
        return pd.DataFrame([e.model_dump() if hasattr(e, "model_dump") else e for e in result.entries])
    return pd.DataFrame()


def ok(p):
    return p.exists() and p.stat().st_size > 1024


async def warmup(client):
    try:
        await client.vessels.search_vessels(query="fishing", datasets=[DATASET_VESSELS], limit=1)
    except Exception:
        pass
    await asyncio.sleep(2)


async def events_year(client, dataset, etype, label, stem, year, extra=None):
    f = OUT / f"{stem}_{year}.csv"
    if ok(f):
        n = sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) - 1
        log.info(f"  {label} {year}: existing file ({n:,} rows)")
        return n
    kw = dict(datasets=[dataset], types=[etype], start_date=f"{year}-01-01",
              end_date=f"{year}-12-31", geometry=geom())
    if extra:
        kw.update(extra)
    for attempt in range(3):
        try:
            d = to_df(await client.events.get_all_events(**kw))
            if d.empty and etype == "LOITERING" and attempt < 2:     # cold-connection quirk
                log.info(f"  {label} {year}: 0 rows - warming up and retrying")
                await warmup(client)
                continue
            if not d.empty:
                d.to_csv(f, index=False)
            log.info(f"  {label} {year}: {len(d):,} events")
            return len(d)
        except Exception as e:
            log.warning(f"  {label} {year} attempt {attempt + 1} failed: {e}")
            await asyncio.sleep(10 * (attempt + 1))
    return 0


async def effort_year(client, year):
    f = OUT / f"fishing_effort_{year}.csv"
    if ok(f):
        log.info(f"  fishing effort {year}: existing file")
        return
    common = dict(start_date=f"{year}-01-01", end_date=f"{year}-12-31", spatial_resolution="LOW",
                  temporal_resolution="MONTHLY", group_by="VESSEL_ID", spatial_aggregation=True)
    d = pd.DataFrame()
    try:
        d = to_df(await client.fourwings.create_fishing_effort_report(
            region={"id": KENYA_EEZ_REGION_ID, "dataset": "public-eez-areas"}, **common))
    except Exception:
        pass
    if d.empty:
        try:
            d = to_df(await client.fourwings.create_fishing_effort_report(geojson=geom(), **common))
        except Exception as e:
            log.error(f"  fishing effort {year} failed: {e}")
    if not d.empty:
        d["data_year"] = year
        d.to_csv(f, index=False)
    log.info(f"  fishing effort {year}: {len(d):,} vessel-month records")


async def main():
    if not GFW_API_TOKEN:
        log.error("GFW_API_TOKEN missing - check .env")
        return
    client = gfw.Client(access_token=GFW_API_TOKEN)
    counts = {}
    try:
        await warmup(client)
        for year in HIST_YEARS:
            log.info(f"=== {year} ===")
            counts[f"gaps_{year}"] = await events_year(client, DATASET_GAPS, "GAP", "gaps", "events_gaps",
                                                       year, {"duration": MIN_GAP_MINUTES})
            await asyncio.sleep(PAUSE)
            counts[f"encounters_{year}"] = await events_year(client, DATASET_ENCOUNTERS, "ENCOUNTER",
                                                             "encounters", "events_encounters", year)
            await asyncio.sleep(PAUSE)
            counts[f"port_visits_{year}"] = await events_year(client, DATASET_PORT_VISITS, "PORT_VISIT",
                                                              "port visits", "events_port_visits", year,
                                                              {"confidences": ["3", "4"]})
            await asyncio.sleep(PAUSE)
            await warmup(client)
            counts[f"loitering_{year}"] = await events_year(client, DATASET_LOITERING, "LOITERING",
                                                            "loitering", "events_loitering", year)
            await asyncio.sleep(PAUSE)
            await effort_year(client, year)
            await asyncio.sleep(PAUSE)
    finally:
        await client._http_client.aclose()

    (OUT / "manifest_hist.json").write_text(json.dumps(
        {"acquisition_date": str(date.today()), "years": HIST_YEARS,
         "bbox": {"min_lat": -5.5, "max_lat": -0.5, "min_lon": 38.5, "max_lon": 47.5},
         "record_counts": counts}, indent=2))
    log.info("=" * 60)
    log.info("EVENTS PER YEAR (compare with 2021-2025 in data/raw/manifest.json)")
    for k, v in counts.items():
        log.info(f"  {k:<22} {v:>8,}")
    log.info("Next: python scripts\\03d_build_extended_workspace.py")


if __name__ == "__main__":
    asyncio.run(main())
