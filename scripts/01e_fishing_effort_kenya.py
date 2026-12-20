"""
01e_fishing_effort_kenya.py
Re-acquires GFW fishing effort for KENYA'S EEZ (Marine Regions MRGID 8349) for 2019-2025,
checks that it really is Kenyan data, and (only with --install) puts it in place of the
earlier fishing-effort files.

Why: 01_data_acquisition.py and 01d used region id "8471", which is Guinea-Bissau's EEZ.
Kenya's EEZ is 8349 (the id GFW puts on events at Mombasa). This script never falls back
to a bounding box: if the Kenya region request fails, it stops.

What it saves
  data/raw_fix/fishing_effort_cells_YEAR.csv   vessel x month x 0.1-degree cell (positions; used by the map)
  data/raw_fix/fishing_effort_YEAR.csv         vessel x month totals (same format the pipeline expects)

STEP 1 - pull and check (changes nothing in data/raw):
    python scripts\\01e_fishing_effort_kenya.py > outputs\\01e_log.txt
    type outputs\\01e_log.txt
STEP 2 - only if the log ends with "ALL CHECKS PASSED":
    python scripts\\01e_fishing_effort_kenya.py --install > outputs\\01e_install_log.txt
    type outputs\\01e_install_log.txt
--install: replaces data/raw/fishing_effort.csv (2021-2025) and data/raw_hist/fishing_effort_2019/2020.csv,
           keeps the old files in data/raw_fix/old_files/, and sets the region id to 8349 in 01 and 01d.
"""
import asyncio
import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
if BASE.name.lower() == "ext":
    raise SystemExit("Run this from the project root, not from ext.")
RAW, HIST, FIX = BASE / "data" / "raw", BASE / "data" / "raw_hist", BASE / "data" / "raw_fix"
FIX.mkdir(parents=True, exist_ok=True)
KENYA = "8349"
YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
STUDY_BOX = dict(lat=(-5.5, -0.5), lon=(38.5, 47.5))   # the study area of the event pulls


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def token():
    for k in ("GFW_API_TOKEN", "GFW_TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    env = BASE / ".env"
    if env.exists():
        for ln in env.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*(GFW_API_TOKEN|GFW_TOKEN)\s*=\s*['\"]?([^'\"\s]+)", ln)
            if m:
                return m.group(2)
    raise SystemExit("No GFW token found (GFW_API_TOKEN in .env).")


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


def col(df, *names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


async def pull_year(client, year):
    cells_f, tot_f = FIX / f"fishing_effort_cells_{year}.csv", FIX / f"fishing_effort_{year}.csv"
    if tot_f.exists() and tot_f.stat().st_size > 20:
        print(f"  {year}: already pulled - using {tot_f.name}")
        return pd.read_csv(cells_f, low_memory=False) if cells_f.exists() else None, pd.read_csv(tot_f, low_memory=False)
    common = dict(start_date=f"{year}-01-01", end_date=f"{year}-12-31", spatial_resolution="LOW",
                  temporal_resolution="MONTHLY", group_by="VESSEL_ID",
                  region={"id": KENYA, "dataset": "public-eez-areas"})
    cells = None
    try:
        cells = to_df(await client.fourwings.create_fishing_effort_report(spatial_aggregation=False, **common))
    except Exception as e:
        print(f"  {year}: cell-level request failed ({type(e).__name__}: {str(e)[:120]}) - trying totals only")
    if cells is not None and not cells.empty and col(cells, "lat") and col(cells, "lon"):
        cells["data_year"] = year
        cells.to_csv(cells_f, index=False)
        keys = [c for c in cells.columns if c not in (col(cells, "lat"), col(cells, "lon"), col(cells, "hours"),
                                                      col(cells, "detections"))]
        hcol = col(cells, "hours")
        tot = cells.groupby([col(cells, "vessel_id"), col(cells, "date")], dropna=False)[hcol].sum().reset_index()
        first = cells.drop_duplicates([col(cells, "vessel_id"), col(cells, "date")])[keys]
        tot = tot.merge(first, on=[col(cells, "vessel_id"), col(cells, "date")], how="left")
        tot["lat"], tot["lon"] = pd.NA, pd.NA
    else:
        cells = None
        try:
            tot = to_df(await client.fourwings.create_fishing_effort_report(spatial_aggregation=True, **common))
        except Exception as e:
            raise SystemExit(f"{year}: Kenya region request failed: {type(e).__name__}: {e}\n"
                             "Nothing installed. Paste this log.")
        tot["data_year"] = year
    tot.to_csv(tot_f, index=False)
    print(f"  {year}: {len(tot):,} vessel-months, {tot[col(tot, 'vessel_id')].nunique():,} vessels"
          + (f", {len(cells):,} vessel-month-cells" if cells is not None else " (no cell positions)"))
    return cells, tot


async def pull_all():
    client = None
    if not all((FIX / f"fishing_effort_{y}.csv").exists() for y in YEARS):
        import gfwapiclient as gfw
        client = gfw.Client(access_token=token())
    out = {}
    for y in YEARS:
        out[y] = await pull_year(client, y)
        await asyncio.sleep(2)
    return out


def event_mmsis():
    """MMSIs of vessels with gap/loitering/encounter/port-visit events in the study area."""
    s = set()
    pat = re.compile(r"""['"]ssvid['"]\s*:\s*['"]?(\d{6,9})""")
    files = [p for d in (BASE / "data" / "processed", BASE / "ext" / "data" / "processed")
             for p in d.glob("*_*.csv") if not p.name.startswith("fishing")]
    files += list(RAW.glob("events_*.csv")) + list(HIST.glob("events_*_20*.csv"))
    for f in files:
        try:
            head = pd.read_csv(f, nrows=0).columns
            cols = [c for c in head if c.lower().replace(".", "_") in ("vessel_ssvid", "ssvid")]
            if cols:
                d = pd.read_csv(f, usecols=cols, dtype=str)
                for c in cols:
                    s |= set(d[c].dropna().str.replace(r"\.0$", "", regex=True))
            elif "vessel" in head:
                d = pd.read_csv(f, usecols=["vessel"], dtype=str)
                for v in d["vessel"].dropna():
                    s |= set(pat.findall(v))
        except Exception as e:
            print(f"   (could not read {f.name}: {type(e).__name__})")
    return s


# ---------------------------------------------------------------- STEP 1: pull + checks
line(f"1. PULLING FISHING EFFORT FOR KENYA'S EEZ (region {KENYA}), {YEARS[0]}-{YEARS[-1]}")
data = asyncio.run(pull_all())
allt = pd.concat([t for _, t in data.values()], ignore_index=True)
cells = [c for c, _ in data.values() if c is not None]
cells = pd.concat(cells, ignore_index=True) if cells else None
vcol, mcol, fcol = col(allt, "vessel_id"), col(allt, "mmsi"), col(allt, "flag")
print(f"\nTotal: {len(allt):,} vessel-months, {allt[vcol].nunique():,} vessels")
print("By year (vessel-months):", allt.groupby("data_year").size().to_dict())

line("2. CHECKS")
ok = True
mm = set(pd.to_numeric(allt[mcol], errors="coerce").dropna().astype("int64").astype(str)) if mcol else set()
ev = event_mmsis()
share = len(mm & ev) / max(1, len(mm))
print(f"   event MMSIs read for this check: {len(ev):,}")
if not ev:
    print("   !! no event MMSIs could be read - check (a) cannot be judged")
print(f"a) Fishing vessels whose MMSI also appears in the study-area events: {len(mm & ev)} of {len(mm)} ({share:.0%})")
print("   (the wrong-region file had 0%; Kenyan fishing vessels should also have port visits, loitering or gaps)")
ok &= share >= 0.30 if ev else False
if fcol:
    print("b) Flags (vessel count):", allt.drop_duplicates(vcol)[fcol].value_counts().head(12).to_dict())
if cells is not None:
    la, lo = col(cells, "lat"), col(cells, "lon")
    inside = cells[la].between(*STUDY_BOX["lat"]) & cells[lo].between(*STUDY_BOX["lon"])
    print(f"c) Cells inside the study area: {inside.mean():.1%} "
          f"(lat {cells[la].min():.2f} to {cells[la].max():.2f}, lon {cells[lo].min():.2f} to {cells[lo].max():.2f})")
    ok &= inside.mean() >= 0.99
else:
    print("c) No cell positions returned - position check skipped (the map will not show fishing-only vessels)")
old = RAW / "fishing_effort.csv"
if old.exists():
    o = pd.read_csv(old, usecols=lambda c: c in ("vessel_id",), dtype=str)
    print(f"d) Vessels shared with the old fishing_effort.csv: {len(set(o['vessel_id']) & set(allt[vcol].astype(str)))} "
          f"of {o['vessel_id'].nunique()} old vessels (expected: close to 0)")
print("\nALL CHECKS PASSED" if ok else "\nCHECKS FAILED - do not install. Paste this log.")

# ---------------------------------------------------------------- STEP 2: install
if "--install" in sys.argv:
    if not ok:
        raise SystemExit("Not installed because the checks failed.")
    line("3. INSTALLING")
    keep = FIX / "old_files"
    keep.mkdir(exist_ok=True)
    if old.exists():
        shutil.copy2(old, keep / "fishing_effort.csv")
    for y in (2019, 2020):
        h = HIST / f"fishing_effort_{y}.csv"
        if h.exists():
            shutil.copy2(h, keep / h.name)
    main = allt[allt["data_year"].between(2021, 2025)]
    main.to_csv(RAW / "fishing_effort.csv", index=False)
    print(f"  data/raw/fishing_effort.csv <- 2021-2025 ({len(main):,} vessel-months)")
    HIST.mkdir(exist_ok=True)
    for y in (2019, 2020):
        allt[allt["data_year"] == y].to_csv(HIST / f"fishing_effort_{y}.csv", index=False)
        print(f"  data/raw_hist/fishing_effort_{y}.csv <- {y}")
    if cells is not None:
        cells.to_csv(RAW / "fishing_effort_cells.csv", index=False)
        print("  data/raw/fishing_effort_cells.csv <- cell positions (for the map)")
    for s in ("01_data_acquisition.py", "01d_acquire_2017_2020.py"):
        p = BASE / "scripts" / s
        if p.exists():
            t = p.read_text(encoding="utf-8")
            t2 = re.sub(r'KENYA_EEZ_REGION_ID\s*=\s*"8471"', 'KENYA_EEZ_REGION_ID = "8349"', t)
            if t2 != t:
                p.write_text(t2, encoding="utf-8")
                print(f"  scripts/{s}: region id set to 8349")
    print(f"  Old files kept in {keep.relative_to(BASE)}")
print("Done.")
