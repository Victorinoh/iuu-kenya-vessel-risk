"""
09_score_new_period.py
Scores a NEW period with the FROZEN primary model and builds a risk map for it.

    GFW API (events + fishing effort for the period)
      -> the SAME preparation code as the study (03, 04, 06b, 04b, run unchanged in a separate folder)
      -> the saved model (outputs/models/06_frozen_primary_model.joblib)
      -> exposure-stratified percentile, bands, data-sufficiency flag (as 06c and 06f)
      -> IOTC register check (05c) and identity (03c) for the period
      -> map (08), with the period as its label

Nothing in data/ or the frozen model is changed. Each period gets its own folder: live/<start>_<end>/.

STEP 1 - prove the chain is exact (no API calls): rebuild 2025 from the study's raw data and check
         the scores equal the frozen 2025 scores.
    python scripts\\09_score_new_period.py --validate > outputs\\09_validate_log.txt
    type outputs\\09_validate_log.txt

STEP 2 - score everything since the study period (1 Jan 2026 to the end of last month - no dates needed):
    python scripts\\09_score_new_period.py > outputs\\09_log.txt
    type outputs\\09_log.txt
Map: outputs\\map\\kenya_vessel_risk_map_since_study.html (plus a dated copy). The main map
outputs\\map\\kenya_vessel_risk_map.html is also rebuilt with the recent months as a third period tab.
Recent fishing-related vessels active in the EEZ, ranked: outputs\\tables\\09_primary_population_<period>.csv

Include the current month so far (GFW events lag by a few days, so the last days are incomplete):
    python scripts\\09_score_new_period.py --end 2026-10-08 > outputs\\09_log.txt

Optional: a specific window (after 2025), e.g. --start 2026-06-01 --end 2026-06-30, or only --end.

Options: --skip-identity (no 03c identity pull)   --keep (re-use an existing period folder and its pulls)

FISHING DATA (changed 3 Dec 2026)
The fishing-effort report (the source used in the study) is tried first, cell level and then totals.
If GFW returns no effort, the run still finishes but
the four fishing indicators are zero; this is printed as a WARNING and shown in a red banner on the map
(live\\<period>\\data_status.json). Use --require-fishing to stop the run instead.
--events-fallback uses apparent-fishing EVENTS inside the EEZ instead (hours per vessel-month). Not used by
default: the 2025 check matched the effort data poorly (rho 0.255, about half the hours, 8 of 23 vessels in both).

Check how closely the events fallback matches the study's effort data (2025, no scoring, nothing changed):
    python scripts\\09_score_new_period.py --check-fishing-fallback > outputs\\09_fishing_fallback_check.txt
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
if BASE.name.lower() in ("ext", "live"):
    raise SystemExit("Run this from the project root.")
RAW, FEAT, EXT_DATA = BASE / "data" / "raw", BASE / "data" / "features", BASE / "data" / "external"
MODEL = BASE / "outputs" / "models" / "06_frozen_primary_model.joblib"
DEV_YEARS = [2021, 2022, 2023, 2024]
KENYA = "8349"
EVENT_SPECS = [  # same datasets and settings as 01_data_acquisition.py
    ("events_gaps.csv", "public-global-gaps-events:latest", "GAP", {"duration": 60}),
    ("events_encounters.csv", "public-global-encounters-events:latest", "ENCOUNTER", None),
    ("events_port_visits.csv", "public-global-port-visits-events:latest", "PORT_VISIT", {"confidences": ["3", "4"]}),
    ("events_loitering.csv", "public-global-loitering-events:latest", "LOITERING", None),
]
BBOX = {"type": "Polygon", "coordinates": [[[38.5, -5.5], [47.5, -5.5], [47.5, -0.5], [38.5, -0.5], [38.5, -5.5]]]}
PIPELINE = ["03_data_preparation.py", "04_feature_engineering.py", "06b_diagnostics.py",
            "04b_exposure_normalised_features.py"]


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80, flush=True)


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


VALIDATE = "--validate" in sys.argv
STUDY_END = pd.Timestamp("2025-12-31")          # last day of the study's test period
if VALIDATE:
    START, END = pd.Timestamp("2025-01-01"), STUDY_END
else:
    # default: continue from the day after the study period up to the most recent available data
    START = pd.Timestamp(arg("--start")) if arg("--start") else STUDY_END + pd.Timedelta(days=1)
    # default end: last day of the previous complete month
    END = (pd.Timestamp(arg("--end")) if arg("--end") else
           pd.Timestamp.today().to_period("M").start_time - pd.Timedelta(days=1))
    if START <= STUDY_END:
        raise SystemExit("The period must start after the study period (after 31 Dec 2025).")
    if END < START:
        raise SystemExit("--end is before --start.")
    if (END - START).days < 27:
        print("WARNING: windows shorter than about a month leave most vessels with 'Insufficient data'.")
SINCE_STUDY = not VALIDATE and not arg("--start")
TEST_YEARS = list(range(START.year, END.year + 1))
TAG = "validate_2025" if VALIDATE else f"{START:%Y-%m-%d}_{END:%Y-%m-%d}"
LIVE = BASE / "live" / TAG
LABEL = ("2025 (validation rebuild)" if VALIDATE else
         (f"Since study: {START:%d %b %Y} - {END:%d %b %Y}" if SINCE_STUDY else f"{START:%d %b %Y} - {END:%d %b %Y}"))
if not MODEL.exists():
    raise SystemExit("outputs\\models\\06_frozen_primary_model.joblib not found - run 06h first.")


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
    return next((low[n.lower()] for n in names if n.lower() in low), None)


async def call(fn, label, tries=4, **kw):
    for k in range(1, tries + 1):
        try:
            return await fn(**kw)
        except Exception as e:
            if k == tries:
                raise
            wait = 15 * k
            print(f"  {label}: {type(e).__name__} - retrying in {wait} s ({k}/{tries - 1})", flush=True)
            await asyncio.sleep(wait)


# ---------------------------------------------------------------- fishing-events fallback
FISHING_EVENTS_DS = "public-global-fishing-events:latest"
EEZ_LIST_RE = re.compile(r"'eez':\s*\[([^\]]*)\]")


def _field(v, key):
    """Read one field of GFW's nested 'vessel' value (a dict in memory, its text form in a CSV)."""
    if isinstance(v, dict):
        return v.get(key)
    m = re.search(r"'" + key + r"':\s*'([^']*)'", str(v))
    return m.group(1) if m else None


def fishing_events_to_effort(d, start, end):
    """Apparent-fishing events -> fishing-effort rows (vessel_id, date 'YYYY-MM', hours, ...).
    Kept: events whose regions include Kenya's EEZ (8349), as the effort report is pulled for that region.
    Hours: event end minus start, clipped to the period, counted in the month in which the event starts."""
    if d is None or d.empty or "vessel" not in d.columns or "start" not in d.columns:
        return pd.DataFrame()
    rg = d.get("regions", pd.Series("", index=d.index)).astype(str)
    keep = rg.map(lambda s: KENYA in ((EEZ_LIST_RE.search(s) or [None, ""])[1]))
    d = d[keep]
    if d.empty:
        return pd.DataFrame()
    st = pd.to_datetime(d["start"], utc=True, errors="coerce").dt.tz_localize(None)
    en = pd.to_datetime(d["end"], utc=True, errors="coerce").dt.tz_localize(None)
    st, en = st.clip(lower=start), en.clip(upper=end + pd.Timedelta(days=1))
    e = pd.DataFrame({"vessel_id": d["vessel"].map(lambda v: _field(v, "id")),
                      "date": st.dt.strftime("%Y-%m"),
                      "hours": ((en - st).dt.total_seconds() / 3600).clip(lower=0),
                      "flag": d["vessel"].map(lambda v: _field(v, "flag")),
                      "vessel_type": d["vessel"].map(lambda v: _field(v, "type")),
                      "mmsi": d["vessel"].map(lambda v: _field(v, "ssvid")),
                      "ship_name": d["vessel"].map(lambda v: _field(v, "name"))}).dropna(subset=["vessel_id", "date"])
    if e.empty:
        return pd.DataFrame()
    info = e.drop_duplicates("vessel_id").set_index("vessel_id")[["flag", "vessel_type", "mmsi", "ship_name"]]
    tot = e.groupby(["vessel_id", "date"], as_index=False)["hours"].sum().join(info, on="vessel_id")
    tot["vessel_type"] = tot["vessel_type"].fillna("").astype(str).str.upper()
    tot["report_dataset"] = FISHING_EVENTS_DS + " (fallback: converted to hours per vessel-month)"
    tot["lat"], tot["lon"], tot["data_year"] = pd.NA, pd.NA, start.year
    return tot


async def pull_fishing_events(client, start, end):
    d = to_df(await call(client.events.get_all_events, "fishing events (fallback)", datasets=[FISHING_EVENTS_DS],
                         types=["FISHING"], start_date=f"{start:%Y-%m-%d}", end_date=f"{end:%Y-%m-%d}",
                         geometry=BBOX))
    return fishing_events_to_effort(d, start, end)


# ---------------------------------------------------------------- optional check of the fallback (no scoring)
if "--check-fishing-fallback" in sys.argv:
    print("Fishing-events fallback vs the study's fishing-effort data, 2025 (Kenya's EEZ)")
    s25, e25 = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")

    async def _check():
        import gfwapiclient as gfw
        client = gfw.Client(access_token=token())
        try:
            return await pull_fishing_events(client, s25, e25)
        finally:
            try:
                await client._http_client.aclose()
            except Exception:
                pass
    ev25 = asyncio.run(_check())
    eff = pd.read_csv(RAW / "fishing_effort.csv", low_memory=False)
    eff = eff[pd.to_datetime(eff["date"], errors="coerce").dt.year == 2025]
    a = pd.to_numeric(eff["hours"], errors="coerce").fillna(0).groupby(eff["vessel_id"].astype(str)).sum()
    b = (ev25.groupby(ev25["vessel_id"].astype(str))["hours"].sum() if len(ev25) else pd.Series(dtype=float))
    both = pd.concat([a.rename("effort_hours"), b.rename("event_hours")], axis=1).fillna(0)
    print(f"  Vessels with fishing: effort {len(a)} | events {len(b)} | in both {int(((both > 0).all(axis=1)).sum())}")
    print(f"  Total hours: effort {a.sum():,.0f} | events {b.sum():,.0f}")
    if len(both) > 2:
        print(f"  Spearman rho, hours per vessel (all {len(both)} vessels): "
              f"{both['effort_hours'].corr(both['event_hours'], method='spearman'):.3f}")
    print("  " + both.sort_values("effort_hours", ascending=False).round(1).head(20).to_string().replace("\n", "\n  "))
    sys.exit(0)


# ================================================================ 1. workspace
line(f"1. WORKSPACE  live\\{TAG}   (period {START:%Y-%m-%d} to {END:%Y-%m-%d})")
if LIVE.exists() and "--keep" not in sys.argv:
    shutil.rmtree(LIVE)
for d in ("data/raw/identity", "data/processed", "data/features", "data/external", "scripts", "logs",
          "outputs/tables", "outputs/figures", "outputs/map"):
    (LIVE / d).mkdir(parents=True, exist_ok=True)
for f in EXT_DATA.glob("*"):
    if f.is_file():
        shutil.copy2(f, LIVE / "data" / "external" / f.name)
for f in ("open_source_labels.csv", "iuu_positive_labels.csv"):
    if (FEAT / f).exists() and not VALIDATE:
        shutil.copy2(FEAT / f, LIVE / "data" / "features" / f)
if (RAW / "vessel_identity.csv").exists():
    shutil.copy2(RAW / "vessel_identity.csv", LIVE / "data" / "raw" / "vessel_identity.csv")
cache = RAW / "identity" / "identity_cache.jsonl"
if cache.exists():
    shutil.copy2(cache, LIVE / "data" / "raw" / "identity" / cache.name)
if (BASE / ".env").exists():
    shutil.copy2(BASE / ".env", LIVE / ".env")

# scripts: copied unchanged, except the period years
for s in PIPELINE + ["03c_gfw_identity_pull.py", "05c_iotc_authorisation_check.py", "08_build_risk_map.py"]:
    src = BASE / "scripts" / s
    if not src.exists():
        if s in PIPELINE or s == "08_build_risk_map.py":
            raise SystemExit(f"scripts\\{s} not found.")
        continue
    t = src.read_text(encoding="utf-8")
    if s == "03_data_preparation.py":
        t, n1 = re.subn(r"DEV_YEARS\s*=\s*\[[^\]]*\]", f"DEV_YEARS  = {DEV_YEARS}", t, count=1)
        t, n2 = re.subn(r"TEST_YEARS\s*=\s*\[[^\]]*\]", f"TEST_YEARS = {TEST_YEARS}", t, count=1)
        if n1 != 1 or n2 != 1:
            raise SystemExit("Could not set DEV_YEARS/TEST_YEARS in the copy of 03.")
    if s == "06b_diagnostics.py":   # print-only guard: an empty event file (e.g. no encounters) has no dates to print
        t = t.replace('print(f"  {p.name:<28} date col', 'if len(df): print(f"  {p.name:<28} date col', 1)
    if s == "05c_iotc_authorisation_check.py":
        t = t.replace('"test" if y == "2025" else "dev"', f'"test" if int(y) in {set(TEST_YEARS)} else "dev"')
    (LIVE / "scripts" / s).write_text(t, encoding="utf-8")
print(f"Scripts copied; in the copy of 03: DEV_YEARS = {DEV_YEARS}, TEST_YEARS = {TEST_YEARS}")

# ================================================================ 2. raw data
line("2. RAW DATA")


def year_of(df, c):
    return pd.to_datetime(df[c], utc=True, errors="coerce").dt.year


FISH_SOURCE = {"source": "none"}   # 'effort' (as in the study), 'events' (fallback) or 'none'


async def pull():
    import gfwapiclient as gfw
    client = gfw.Client(access_token=token())
    out = {}
    try:
        try:
            await client.vessels.search_vessels(query="fishing", datasets=["public-global-vessel-identity:latest"], limit=1)
        except Exception:
            pass
        await asyncio.sleep(2)
        for fname, ds, etype, extra in EVENT_SPECS:
            kw = dict(datasets=[ds], types=[etype], start_date=f"{START:%Y-%m-%d}", end_date=f"{END:%Y-%m-%d}",
                      geometry=BBOX)
            if extra:
                kw.update(extra)
            try:
                d = to_df(await call(client.events.get_all_events, fname, **kw))
            except Exception as e:
                raise SystemExit(f"{fname}: API request failed ({type(e).__name__}: {e}). Nothing scored.")
            print(f"  {fname}: {len(d):,} events in the period")
            out[fname] = d
            await asyncio.sleep(3)
        common = dict(start_date=f"{START:%Y-%m-%d}", end_date=f"{END:%Y-%m-%d}", spatial_resolution="LOW",
                      temporal_resolution="MONTHLY", group_by="VESSEL_ID",
                      region={"id": KENYA, "dataset": "public-eez-areas"})
        try:
            cells = to_df(await call(client.fourwings.create_fishing_effort_report, "fishing effort",
                                     spatial_aggregation=False, **common))
        except Exception as e:
            print(f"  fishing effort (cells): request failed ({type(e).__name__}: {str(e)[:150]})")
            cells = pd.DataFrame()
        if not cells.empty:
            v, dcol, h = col(cells, "vessel_id"), col(cells, "date"), col(cells, "hours")
            keys = [c for c in cells.columns if c not in (col(cells, "lat"), col(cells, "lon"), h, col(cells, "detections"))]
            tot = cells.groupby([v, dcol], dropna=False)[h].sum().reset_index()
            tot = tot.merge(cells.drop_duplicates([v, dcol])[keys], on=[v, dcol], how="left")
            tot["lat"], tot["lon"], tot["data_year"] = pd.NA, pd.NA, START.year
            cells.to_csv(LIVE / "data" / "raw" / "fishing_effort_cells_period.csv", index=False)
            out["fishing_effort.csv"] = tot
            FISH_SOURCE["source"] = "effort"
            print(f"  fishing effort: {len(tot):,} vessel-months, {tot[v].nunique()} vessels")
        else:
            # 2nd try: the same report without cell positions (as 01e does)
            try:
                tot = to_df(await call(client.fourwings.create_fishing_effort_report, "fishing effort (totals)",
                                       spatial_aggregation=True, **common))
            except Exception as e:
                print(f"  fishing effort (totals): request failed ({type(e).__name__}: {str(e)[:150]})")
                tot = pd.DataFrame()
            if not tot.empty and col(tot, "vessel_id") and col(tot, "hours"):
                tot["lat"], tot["lon"], tot["data_year"] = pd.NA, pd.NA, START.year
                out["fishing_effort.csv"] = tot
                FISH_SOURCE["source"] = "effort"
                print(f"  fishing effort (totals): {len(tot):,} vessel-months, {tot[col(tot, 'vessel_id')].nunique()} vessels")
            elif "--events-fallback" not in sys.argv:
                out["fishing_effort.csv"] = pd.DataFrame()
                print("  WARNING: no fishing-effort data for the period - fishing indicators will be zero "
                      "(--events-fallback would use apparent-fishing events instead; see the note at the top)")
            else:
                # 3rd try (only with --events-fallback): apparent-fishing events inside Kenya's EEZ, converted to hours per vessel-month
                print("  fishing effort: not available - trying apparent-fishing EVENTS instead (fallback)")
                try:
                    tot = await pull_fishing_events(client, START, END)
                except Exception as e:
                    print(f"  fishing events (fallback): request failed ({type(e).__name__}: {str(e)[:150]})")
                    tot = pd.DataFrame()
                out["fishing_effort.csv"] = tot
                if len(tot):
                    FISH_SOURCE["source"] = "events"
                    print(f"  fishing events (fallback): {len(tot):,} vessel-months, {tot['vessel_id'].nunique()} vessels "
                          f"inside Kenya's EEZ, {tot['hours'].sum():,.0f} h")
                else:
                    print("  WARNING: no fishing data of any kind for the period - fishing indicators will be zero")
    finally:
        try:
            await client._http_client.aclose()
        except Exception:
            pass
    return out


if VALIDATE:
    for f in [p.name for p in RAW.glob("events_*.csv")] + ["fishing_effort.csv"]:
        shutil.copy2(RAW / f, LIVE / "data" / "raw" / f)
    FISH_SOURCE["source"] = "effort"
    print("Validation: the study's raw files copied unchanged (2025 = the period).")
else:
    have = all((LIVE / "data" / "raw" / f"period_{f}").exists() for f, *_ in EVENT_SPECS)
    if "--keep" in sys.argv and have:
        def read_saved(p):
            try:
                return pd.read_csv(p, low_memory=False)
            except pd.errors.EmptyDataError:      # a period with no events of this type
                return pd.DataFrame()
        new = {f: read_saved(LIVE / "data" / "raw" / f"period_{f}")
               for f in [e[0] for e in EVENT_SPECS] + ["fishing_effort.csv"]
               if (LIVE / "data" / "raw" / f"period_{f}").exists()}
        src_f = LIVE / "data" / "raw" / "period_fishing_source.txt"
        FISH_SOURCE["source"] = src_f.read_text(encoding="utf-8").strip() if src_f.exists() else (
            "effort" if len(new.get("fishing_effort.csv", [])) else "none")
        print("Re-using the period pulls already in this folder (--keep).")
    else:
        new = asyncio.run(pull())
        for f, d in new.items():
            d.to_csv(LIVE / "data" / "raw" / f"period_{f}", index=False)
        (LIVE / "data" / "raw" / "period_fishing_source.txt").write_text(FISH_SOURCE["source"], encoding="utf-8")
    print(f"  Fishing data source for the period: {FISH_SOURCE['source']}")
    if FISH_SOURCE["source"] == "none" and "--require-fishing" in sys.argv:
        raise SystemExit("No fishing data for the period and --require-fishing was given - nothing scored.")
    # Activity in Kenya's waters is strongly seasonal (gaps and loitering collapse in June-September every
    # year), so each month is compared with the SAME calendar month in every study year, 2021-2025.
    print("\n  Completeness check: events per month vs the same calendar month in 2021-2025 (min-max)")
    months = pd.period_range(START, END, freq="M")
    rows, low = [], []
    for f, *_ in EVENT_SPECS:
        if not (RAW / f).exists():
            continue
        o = pd.read_csv(RAW / f, usecols=["start"], low_memory=False)
        ots = pd.to_datetime(o["start"], utc=True, errors="coerce").dt.tz_localize(None)
        ots = ots[ots.dt.year.between(2021, 2025)]
        hist = ots.dt.to_period("M").value_counts()
        d = new.get(f, pd.DataFrame())
        got = (pd.to_datetime(d["start"], utc=True, errors="coerce").dt.tz_localize(None).dt.to_period("M").value_counts()
               if len(d) and "start" in d.columns else pd.Series(dtype=int))
        ev = f.replace("events_", "").replace(".csv", "")
        for m in months:
            frac = (min(m.end_time.normalize(), END) - max(m.start_time, START)).days + 1
            frac = max(0, frac) / m.days_in_month
            past = [hist.get(pd.Period(f"{y}-{m.month:02d}", "M"), 0) * frac for y in range(2021, 2026)]
            g = int(got.get(m, 0))
            rows.append({"month": str(m), "event": ev, "cell": f"{g} ({min(past):.0f}-{max(past):.0f})"})
            if ev in ("gaps", "loitering") and min(past) >= 20 and g < 0.5 * min(past):
                low.append(f"{m} {ev}")
    if rows:
        t = pd.DataFrame(rows).pivot(index="month", columns="event", values="cell")
        print("  " + t.to_string().replace("\n", "\n  "))
    if low:
        print(f"  WARNING: below half of the lowest study-year level: {', '.join(low)}.")
        print("  GFW may not have finished processing these; vessels active then may look quieter than they were.")
    else:
        print("  All months are within or near the range seen in the study years.")
    if sum(len(new.get(f, [])) for f, *_ in EVENT_SPECS) == 0:
        raise SystemExit("No events returned for the period - try an earlier window (GFW data arrive with a delay).")
    # reference rows 2021-2024 are included only so the unchanged scripts have their usual inputs;
    # the period's vessels are scored from the period's records alone (vessel-level split in 03).
    for f in [e[0] for e in EVENT_SPECS] + ["fishing_effort.csv"]:
        parts = []
        if (RAW / f).exists():
            old = pd.read_csv(RAW / f, low_memory=False)
            ycol = "date" if f == "fishing_effort.csv" else "start"
            parts.append(old[year_of(old, ycol).isin(DEV_YEARS)])
        if len(new.get(f, [])):
            parts.append(new[f])
        m = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if "id" in m.columns and f != "fishing_effort.csv":
            m = m.drop_duplicates(subset=["id"])
        m.to_csv(LIVE / "data" / "raw" / f, index=False)
    print("Raw files written (2021-2024 reference rows + the period).")

# ================================================================ 3. same preparation code
line("3. PREPARATION (03 -> 04 -> 06b -> 04b, unchanged study code)")
env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")


def run(script, required=True):
    logf = LIVE / "logs" / f"{Path(script).stem}.txt"
    r = subprocess.run([sys.executable, str(LIVE / "scripts" / script)], cwd=LIVE, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    logf.write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
    ok = r.returncode == 0
    print(f"  {script:<42} {'ok' if ok else 'FAILED'}   (log: live\\{TAG}\\logs\\{logf.name})")
    if not ok and required:
        tail = "\n".join((r.stderr or r.stdout or "").strip().splitlines()[-12:])
        raise SystemExit(f"{script} failed:\n{tail}")
    return ok


for s in PIPELINE:
    run(s, required=(s != "06b_diagnostics.py"))
fpath = LIVE / "data" / "features" / "vessel_features_test_v2.csv"
if not fpath.exists():
    raise SystemExit("vessel_features_test_v2.csv was not produced - see the logs above.")

# ================================================================ 4. score with the frozen model
line("4. SCORING WITH THE FROZEN MODEL")
B = joblib.load(MODEL)
feat, medians = B["features"], B["medians"]
df = pd.read_csv(fpath, low_memory=False, dtype={"vessel_id": str})
missing = [c for c in feat if c not in df.columns]
for c in missing:
    df[c] = 0.0
if missing:
    print(f"  Features absent in this period, set to 0 (as 04 does for vessels without that event type): {missing}")


def transform(d):           # identical to 06 / 06h
    X = d[feat].astype(float).fillna(medians)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


def to_pct(ref, x):
    ref = np.sort(ref)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


X = np.clip(B["scaler"].transform(transform(df)), -50, 50)
raw = {"IsolationForest": -B["isolation_forest"].score_samples(X), "LOF": -B["lof"].score_samples(X),
       "DBSCAN": B["dbscan_core_nn"].kneighbors(B["pca"].transform(X))[0][:, 0]}
pct = {m: to_pct(B["dev_scores"][m], raw[m]) for m in raw}
ens_ref = B["ensemble_dev_ref"]
ens = np.round(to_pct(ens_ref, np.mean([pct[m] for m in raw], axis=0)), 2)
ref_g = {g: np.sort(np.round(to_pct(ens_ref, v), 2)) for g, v in B["ensemble_dev_ref_by_exposure"].items()}
df["ref_exposure_months"] = pd.to_numeric(df.get("ref_exposure_months"), errors="coerce").fillna(1)
grp = pd.cut(df["ref_exposure_months"], B["exposure_bins"], labels=B["exposure_labels"]).astype(str)
strat = np.array([100.0 * np.searchsorted(ref_g[g], s, side="right") / len(ref_g[g]) for g, s in zip(grp, ens)])

out = pd.DataFrame({"vessel_id": df["vessel_id"]})
for c in ("mmsi", "ssvid"):
    out[c] = df[c] if c in df.columns else np.nan
out["iuu_listed"] = False
for m in raw:
    out[f"pct_{m}"] = np.round(pct[m], 2)
out["pct_Ensemble"] = ens
out["risk_score"], out["risk_band"] = ens, band(ens)
out["ref_exposure_months"], out["exposure_group"] = df["ref_exposure_months"], grp
out["risk_score_stratified"] = np.round(strat, 2)
out["risk_band_stratified"] = band(out["risk_score_stratified"])

# data-sufficiency flag (as 06f)
act = pd.read_csv(LIVE / "data" / "features" / "vessel_activity_test.csv", dtype={"vessel_id": str})
out = out.merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")
out["active_months"] = pd.to_numeric(out["active_months"], errors="coerce").fillna(1)
n_ev = pd.Series(0, index=out["vessel_id"].unique(), dtype=float)
for ev in ("gaps", "loitering", "encounters", "port_visits", "fishing"):
    p = LIVE / "data" / "processed" / f"{ev}_test.csv"
    if p.exists():
        n_ev = n_ev.add(pd.read_csv(p, usecols=["vessel_id"], dtype=str)["vessel_id"].value_counts(), fill_value=0)
out["n_events"] = out["vessel_id"].map(n_ev).fillna(0).astype(int)
flag = (out["active_months"] <= 1) & (out["n_events"] <= 2)
out["data_sufficiency"] = np.where(flag, "Insufficient data", "Sufficient")
out["band_reported"] = np.where(flag, "Insufficient data", out["risk_band_stratified"])
print(f"  Vessels scored: {len(out):,} | insufficient data: {int(flag.sum()):,}")
print("  Reported bands:", out["band_reported"].value_counts().to_dict())

# data status for this period: printed here and shown as a red banner on the map (read by 08)
WARN = {"effort": "",
        "events": ("Fishing data for this period come from GFW apparent-fishing events (fallback), because the "
                   "fishing-effort report was unavailable. Fishing hours are approximate, so scores may differ "
                   "slightly from runs that used the effort report."),
        "none": ("Fishing data for this period could not be downloaded. The four fishing indicators were set to "
                 "zero, so vessels that fished score lower than they would with complete data. Do not compare "
                 "these bands with the thesis or with other periods.")}[FISH_SOURCE["source"]]
status = {"period": TAG, "fishing_source": FISH_SOURCE["source"], "warning": WARN,
          "built": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
(LIVE / "data_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
if WARN:
    print(f"\n  WARNING ({FISH_SOURCE['source']}): {WARN}\n")

# ================================================================ 5. validation or identity + register
if VALIDATE:
    line("5. VALIDATION AGAINST THE FROZEN 2025 SCORES")
    fz = pd.read_csv(FEAT / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
    m = fz[["vessel_id", "risk_score_stratified", "band_reported"]].merge(
        out[["vessel_id", "risk_score_stratified", "band_reported"]], on="vessel_id", suffixes=("_frozen", "_new"))
    d = (m["risk_score_stratified_frozen"].astype(float) - m["risk_score_stratified_new"]).abs()
    same_band = (m["band_reported_frozen"] == m["band_reported_new"]).mean()
    print(f"  Vessels: frozen {len(fz):,} | rebuilt {len(out):,} | matched {len(m):,}")
    print(f"  Score difference: max {d.max():.3f} | mean {d.mean():.4f} percentile points")
    print(f"  Same reported band: {same_band:.2%}")
    big = m[d > 0.05]
    v2 = pd.read_csv(FEAT / "risk_scores_test_v2.csv", dtype={"vessel_id": str}, usecols=["vessel_id", "pct_Ensemble"])
    e = v2.merge(out[["vessel_id", "pct_Ensemble"]], on="vessel_id", suffixes=("_frozen", "_new"))
    de = (e["pct_Ensemble_frozen"].astype(float) - e["pct_Ensemble_new"]).abs()
    print(f"  Vessels differing by more than 0.05: {len(big)} of {len(m):,}")
    print(f"  Unstratified ensemble percentile: max difference {de.max():.3f} (rounding step is 0.01)")
    if len(big):
        show = big.merge(e, on="vessel_id").head(10)
        print("  Largest differences (frozen vs rebuilt):")
        print(show.to_string(index=False))
        print("  A 0.01 rounding difference in the ensemble percentile can move a stratified score by several points")
        print("  when many reference vessels share exactly the same value (identical buoy records), without any band change.")
    ok = (len(m) == len(fz) == len(out) and same_band >= 0.999 and de.max() <= 0.011
          and len(big) <= 0.005 * len(m))
    print("\nVALIDATION PASSED - the scoring chain reproduces the frozen model (differences are floating-point ties only)."
          if ok else "\nVALIDATION FAILED - do not use for new periods. Paste this log.")
    print("Done.")
    sys.exit(0)

line("5. IDENTITY AND IOTC REGISTER CHECK FOR THE PERIOD")
if "--skip-identity" not in sys.argv:
    run("03c_gfw_identity_pull.py", required=False)
idp = LIVE / "data" / "features" / "vessel_identity_test.csv"
if idp.exists():
    idt = pd.read_csv(idp, dtype=str, usecols=lambda c: c in {"vessel_id", "gfw_shiptype"})
    out = out.merge(idt, on="vessel_id", how="left")
out["gfw_shiptype"] = out.get("gfw_shiptype", pd.Series(index=out.index, dtype=str)).fillna("UNKNOWN")
if (LIVE / "scripts" / "05c_iotc_authorisation_check.py").exists():
    run("05c_iotc_authorisation_check.py", required=False)
out.sort_values("risk_score_stratified", ascending=False).to_csv(
    LIVE / "data" / "features" / "risk_scores_test_final_flagged.csv", index=False)

# ---- primary population for the period (same rule as 06k): fishing-related vessels active in Kenya's EEZ
line("5b. PRIMARY POPULATION FOR THE PERIOD (fishing-related vessels active in Kenya's EEZ, as 06k)")
EEZ_RE = re.compile(r"'eez':\s*\[([^\]]*)\]")
FISHING_RELATED = {"fishing", "carrier", "bunker"}
ev = []
for stem in ("gaps", "loitering", "encounters", "port_visits"):
    p = LIVE / "data" / "processed" / f"{stem}_test.csv"
    if p.exists():
        d = pd.read_csv(p, dtype=str, low_memory=False, usecols=lambda c: c in {
            "vessel_id", "vessel_type", "regions", "vessel_name", "vessel_flag", "vessel_ssvid"})
        if len(d):
            d["in_eez"] = d.get("regions", pd.Series("", index=d.index)).astype(str).map(
                lambda r: KENYA in ((EEZ_RE.search(r) or [None, ""])[1]))
            ev.append(d)
ev = pd.concat(ev, ignore_index=True) if ev else pd.DataFrame(
    columns=["vessel_id", "vessel_type", "in_eez", "vessel_name", "vessel_flag", "vessel_ssvid"])
g = ev.groupby("vessel_id")
per = pd.DataFrame({"ev_type": g["vessel_type"].agg(lambda x: x.dropna().astype(str).str.lower().mode().iat[0]
                                                    if x.notna().any() else ""),
                    "events": g.size(), "events_in_eez": g["in_eez"].sum(),
                    "name": g["vessel_name"].first(), "flag": g["vessel_flag"].first(), "MMSI": g["vessel_ssvid"].first()})
fp = LIVE / "data" / "processed" / "fishing_test.csv"
fe = pd.read_csv(fp, dtype={"vessel_id": str}, low_memory=False) if fp.exists() else pd.DataFrame(columns=["vessel_id", "hours"])
fish_h = pd.to_numeric(fe["hours"], errors="coerce").fillna(0).groupby(fe["vessel_id"]).sum()
pp = out.merge(per, left_on="vessel_id", right_index=True, how="left")
pp["fishing_hours_eez"] = pp["vessel_id"].map(fish_h).fillna(0)
pp["fishing_related"] = (pp["ev_type"].fillna("").isin(FISHING_RELATED)
                         | pp["gfw_shiptype"].astype(str).str.lower().isin(FISHING_RELATED) | (pp["fishing_hours_eez"] > 0))
pp["active_in_eez"] = (pp["events_in_eez"].fillna(0) > 0) | (pp["fishing_hours_eez"] > 0)
pp = pp[pp["fishing_related"] & pp["active_in_eez"]].sort_values("risk_score_stratified", ascending=False)
# Government and naval vessels are not eligible for fishing-vessel screening (supervisor review, Dec 2026).
# Same rule as the risk map (08): name pattern, or a listed state MMSI only when no name is recorded
# (MMSIs are reused: 634145000 was LUQINGYUANYU159 before KNS SHUPAVU).
STATE_MMSI = {"634145000", "369999999"}
STATE_NAME_RE = re.compile(r"^(KNS|KCGS|USNS|HMS|INS)\s|\bNAVY\b|\bCOAST\s*GUARD\b|\bGOV(ERNMENT)?\s+VESSEL\b", re.I)
_nm = pp["name"].fillna("").astype(str).str.strip()
_mm = pp["MMSI"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
_state = _nm.map(lambda n: bool(STATE_NAME_RE.search(n))) | ((_nm == "") & _mm.isin(STATE_MMSI))
if _state.any():
    print("  Not eligible (state/naval vessels, excluded from the population): "
          + "; ".join(f"{n or '(no name)'} ({m})" for n, m in zip(_nm[_state], _mm[_state])))
pp = pp[~_state]
pp["rank_in_population"] = range(1, len(pp) + 1)
cols = ["rank_in_population", "vessel_id", "name", "flag", "MMSI", "gfw_shiptype", "risk_score_stratified",
        "band_reported", "active_months", "n_events", "events_in_eez", "fishing_hours_eez"]
pp[cols].to_csv(LIVE / "data" / "features" / "eez_primary_population_test.csv", index=False)
pp[cols].to_csv(BASE / "outputs" / "tables" / f"09_primary_population_{TAG}.csv", index=False)
print(f"  Fishing-related vessels active in Kenya's EEZ in this period: {len(pp)}")
print("  Reported bands:", pp["band_reported"].value_counts().to_dict())
if len(pp):
    show = pp[cols].drop(columns=["vessel_id"]).head(25).copy()
    show["name"] = show["name"].astype(str).str[:24]
    print("  Ranked by risk score (top 25) - candidates for closer review:")
    print(show.to_string(index=False))
print(f"  Saved outputs\\tables\\09_primary_population_{TAG}.csv")
out.to_csv(BASE / "outputs" / "tables" / f"09_scores_{TAG}.csv", index=False)
print(f"  Scores saved: outputs\\tables\\09_scores_{TAG}.csv")

# ================================================================ 6. map
line("6. MAP")
r = subprocess.run([sys.executable, str(LIVE / "scripts" / "08_build_risk_map.py"), "--split", "test", "--label", LABEL],
                   cwd=LIVE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
(LIVE / "logs" / "08_build_risk_map.txt").write_text((r.stdout or "") + (r.stderr or ""), encoding="utf-8")
src = LIVE / "outputs" / "map" / "kenya_vessel_risk_map.html"
if r.returncode != 0 or not src.exists():
    raise SystemExit("Map step failed - see live\\" + TAG + "\\logs\\08_build_risk_map.txt")
(BASE / "outputs" / "map").mkdir(parents=True, exist_ok=True)
dst = BASE / "outputs" / "map" / f"kenya_vessel_risk_map_{TAG}.html"
shutil.copy2(src, dst)
print(f"  Map: outputs\\map\\{dst.name}")
if SINCE_STUDY:
    shutil.copy2(src, BASE / "outputs" / "map" / "kenya_vessel_risk_map_since_study.html")
    print("  Also saved as: outputs\\map\\kenya_vessel_risk_map_since_study.html (always the latest run)")
    # record this run as the recent period and rebuild the main map with three period tabs
    (BASE / "live" / "LATEST.txt").write_text(f"{TAG}|{LABEL}", encoding="utf-8")
    r = subprocess.run([sys.executable, str(BASE / "scripts" / "08_build_risk_map.py")], cwd=BASE, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    (LIVE / "logs" / "08_main_map.txt").write_text((r.stdout or "") + (r.stderr or ""), encoding="utf-8")
    print("  Main map rebuilt with the recent period as a third tab: outputs\\map\\kenya_vessel_risk_map.html"
          if r.returncode == 0 else f"  Main map NOT rebuilt - see live\\{TAG}\\logs\\08_main_map.txt")
print("\nScores rank behaviour against the 2021-2024 reference fleet; they are not evidence of IUU fishing.")
if WARN:
    print(f"WARNING - fishing data source for this period: {FISH_SOURCE['source']}. The map shows this in a red banner.")
print("Done.")
