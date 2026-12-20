"""
13_dev_blind_review.py
Blind, pre-declared test of the FISHING-VESSEL SCORE (12) on vessels it was not designed around:
the fishing-related vessels active in Kenya's EEZ in 2021-2024 (development-period primary population,
06k), which the analyst has not reviewed before.

STEP 1 - make the workbook and the pre-registration (no scores are computed or shown):
    python scripts\\13_dev_blind_review.py --make-book
  -> outputs\\review\\dev_blind_review.xlsx      (rate this)
  -> outputs\\review\\13_preregistration.txt     (hypothesis, design, date and file fingerprints;
                                                 e-mail it to your supervisor BEFORE you start rating)
  While rating: do not open the map's 2021-2024 tab, the regional\\ folders or any 11/12/13 output
  for these vessels. Judge only what the GFW map shows for 1 Jan 2021 - 31 Dec 2024.

STEP 2 - only when EVERY vessel is rated (1-5 or NA) and the workbook is final:
    python scripts\\13_dev_blind_review.py --score > outputs\\13_log.txt
    type outputs\\13_log.txt
  Pulls the review vessels' 2021-2024 GFW records by vessel ID (any vessel type), rebuilds their
  indicators with the study's own code (03, 06b, 04, 04b, regional box), adds the location indicators
  exactly as 12, scores them with the SAVED fishing-vessel model (outputs\\models\\12_location_benchmark.joblib,
  checked unchanged since step 1) and runs the pre-declared tests.

PRE-DECLARED DESIGN (fixed in step 1, before any rating)
  H0: no positive association between the fishing-vessel score and the analyst's suspicion rating among
      vessels with sufficient data (06f rule, as in the 2025 review); H1: positive association.
      One-sided Spearman rank correlation, alpha = 0.05. NA ratings are excluded.
  Secondary (reported, not used for the decision):
      - the same test on all rated vessels;
      - the same test excluding vessels the analyst marked as recognised from the 2025/2026 work;
      - the frozen model's score against the same ratings, and the paired bootstrap difference in rho
        (fishing-vessel minus frozen), 5,000 resamples, 95% interval;
      - mean rating of fishing-vessel High/Very High vessels against the rest.
  One row per physical vessel: identities sharing an MMSI are merged under the identity with the most
  events (the 2025 census rule); scores are those of that identity.
"""
import asyncio
import hashlib
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2024
BASE = Path(__file__).resolve().parent.parent
if BASE.name.lower() in ("ext", "live", "regional"):
    raise SystemExit("Run this from the project root.")
FEAT, TABLES, MODELS = BASE / "data" / "features", BASE / "outputs" / "tables", BASE / "outputs" / "models"
REVIEW = BASE / "outputs" / "review"
REG, PARTS = BASE / "regional", BASE / "regional" / "pulls"
BOOK, KEY, PREREG = REVIEW / "dev_blind_review.xlsx", REVIEW / "13_dev_review_key.csv", REVIEW / "13_preregistration.txt"
B12 = MODELS / "12_location_benchmark.joblib"
POP = FEAT / "eez_primary_population_dev.csv"
RATING = "Suspicion rating (1-5)"
SEEN = "Recognised from 2025/2026 work (Y)"
INDICATORS = ["AIS gaps in/near EEZ", "Loitering or meeting at sea", "Fishing pattern inside EEZ",
              "Identity inconsistency (name/flag/MMSI)", "Unusual port behaviour", "Other"]
RUBRIC = [
    ("1", "No concern", "Observable activity with no concerning behaviour."),
    ("2", "Minor", "A weak or isolated indicator, or limited evidence, with a plausible innocent explanation."),
    ("3", "Some concern", "One clear behavioural or contextual indicator."),
    ("4", "Suspicious", "Repeated strong behaviour, or two or more meaningful indicators together."),
    ("5", "Highly suspicious", "A strong combination of repeated, independent indicators warranting the highest priority."),
    ("NA", "Cannot assess", "Too little observable activity to judge. Not the same as 1 (no concern)."),
]
DEV_YEARS = [2021, 2022, 2023, 2024]
EVENT_SPECS = [
    ("events_gaps.csv", "public-global-gaps-events:latest", "GAP", {"duration": 60}),
    ("events_encounters.csv", "public-global-encounters-events:latest", "ENCOUNTER", None),
    ("events_port_visits.csv", "public-global-port-visits-events:latest", "PORT_VISIT", {"confidences": ["3", "4"]}),
    ("events_loitering.csv", "public-global-loitering-events:latest", "LOITERING", None),
]
PIPELINE = ["03_data_preparation.py", "06b_diagnostics.py", "04_feature_engineering.py",
            "04b_exposure_normalised_features.py"]
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)


def line(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90, flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] if Path(p).exists() else "missing"


def read_csv(p, **kw):
    try:
        return pd.read_csv(p, low_memory=False, **kw)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def mm(v):
    try:
        f = float(v)
        return str(int(f)) if f > 0 else ""
    except (TypeError, ValueError):
        return ""


# ====================================================================== STEP 1: workbook
if "--make-book" in sys.argv:
    if BOOK.exists():
        sys.exit(f"{BOOK.relative_to(BASE)} already exists - not overwritten (rating may have started).")
    if not POP.exists():
        sys.exit("data\\features\\eez_primary_population_dev.csv not found - run 06k first.")
    if not B12.exists():
        sys.exit("outputs\\models\\12_location_benchmark.joblib not found - run 12 first (the model must be fixed "
                 "before rating).")
    REVIEW.mkdir(parents=True, exist_ok=True)
    t0 = pd.read_csv(POP, dtype=str)
    t0["MMSI"] = t0["MMSI"].map(mm)
    t0["events_n"] = pd.to_numeric(t0["events"], errors="coerce").fillna(0)
    t0["grp"] = np.where(t0["MMSI"] != "", t0["MMSI"], t0["vessel_id"])
    t0 = t0.sort_values(["grp", "events_n"], ascending=[True, False])
    other = t0.groupby("grp")["vessel_id"].apply(lambda s: ";".join(s.iloc[1:]))
    t = t0.drop_duplicates("grp").copy()
    t["other_identities"] = t["grp"].map(other).fillna("")
    t = t.sample(frac=1, random_state=SEED).reset_index(drop=True)
    t["Review ID"] = [f"D{i + 1:02d}" for i in range(len(t))]
    t[["Review ID", "vessel_id", "MMSI", "name", "flag", "data_sufficiency", "other_identities"]].to_csv(KEY, index=False)
    n_suf = int((t["data_sufficiency"] == "Sufficient").sum())

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    HEAD, INPUT = PatternFill("solid", fgColor="1F3A5F"), PatternFill("solid", fgColor="FFF7E0")
    thin = Side(style="thin", color="C9C9C9")
    BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
    WB, BODY = Font(bold=True, color="FFFFFF", name="Arial", size=10), Font(name="Arial", size=10)
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    text = [("Blind vessel review - fishing-related vessels active in Kenya's EEZ, 2021-2024", True), ("", False),
            (f"Purpose: a pre-declared check of a risk score on vessels not reviewed before. The list contains every "
             f"fishing, carrier or bunker vessel with AIS activity associated with Kenya's EEZ in 2021-2024 "
             f"({len(t)} vessels), in random order. No scores are shown.", False), ("", False),
            ("How to review each vessel", True),
            ("1. Open the GFW vessel link (or search the MMSI on globalfishingwatch.org/map).", False),
            ("2. Set the time range to 1 Jan 2021 - 31 Dec 2024. Turn ON all event layers (fishing, encounters, "
             "loitering, port visits, AIS gaps).", False),
            ("3. Look at where and how it fished, AIS gaps, loitering, encounters, port visits and identity history, "
             "in or near Kenya's EEZ.", False),
            ("4. On 'Review', give a suspicion rating (1-5, or NA if there is too little activity - see 'Rating guide'), "
             "mark indicators seen (Y), note WHERE any fishing took place, and the minutes spent.", False),
            ("5. Mark 'Recognised' = Y if you remember this vessel from the 2025/2026 review or map. Still rate it on "
             "its 2021-2024 activity only.", False),
            ("6. Do not open the risk map's 2021-2024 tab, the regional results or any score for these vessels, and do "
             "not look up IUU lists or authorisation registers. Judge the behaviour only.", False), ("", False),
            ("Do not change a rating after moving on, except to correct a data-retrieval error (note it).", False)]
    for r, (s, b) in enumerate(text, 1):
        c = ws.cell(row=r, column=1, value=s)
        c.font = Font(name="Arial", size=12 if r == 1 else 10, bold=b)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 110
    g = wb.create_sheet("Rating guide")
    for j, h in enumerate(["Rating", "Label", "What it means"], 1):
        c = g.cell(row=1, column=j, value=h)
        c.font, c.fill, c.border = WB, HEAD, BOX
    for i, row in enumerate(RUBRIC, 2):
        for j, v in enumerate(row, 1):
            c = g.cell(row=i, column=j, value=v)
            c.font, c.border, c.alignment = BODY, BOX, Alignment(wrap_text=True, vertical="top")
    for col, w in zip("ABC", (8, 20, 90)):
        g.column_dimensions[col].width = w
    rv = wb.create_sheet("Review")
    rv["A1"], rv["C1"] = "Reviewer name / role:", "Review dates:"
    rv["A1"].font = rv["C1"].font = Font(name="Arial", size=10, bold=True)
    rv["B1"].fill = rv["D1"].fill = INPUT
    rv["A2"] = "Rating: 1-5, or NA if there is too little activity to judge. Indicators and Recognised: Y if applicable."
    rv["A2"].font = Font(name="Arial", size=9, italic=True)
    heads = (["Review ID", "MMSI", "GFW vessel ID", "GFW link", RATING] + INDICATORS
             + ["Where fishing took place", SEEN, "Notes", "Minutes spent"])
    for j, h in enumerate(heads, 1):
        c = rv.cell(row=3, column=j, value=h)
        c.font, c.fill, c.border = WB, HEAD, BOX
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    rv.row_dimensions[3].height = 45
    dv_r = DataValidation(type="list", formula1='"1,2,3,4,5,NA"', allow_blank=True, showErrorMessage=True,
                          error="Enter 1, 2, 3, 4, 5 or NA.")
    dv_y = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    rv.add_data_validation(dv_r)
    rv.add_data_validation(dv_y)
    for i, r in t.iterrows():
        link = f"https://globalfishingwatch.org/map/vessel/{r['vessel_id']}"
        vals = [r["Review ID"], r["MMSI"], r["vessel_id"], link] + [None] * (len(heads) - 4)
        for j, v in enumerate(vals, 1):
            c = rv.cell(row=4 + i, column=j, value=v)
            c.font, c.border = BODY, BOX
            if j >= 5:
                c.fill = INPUT
        rv.cell(row=4 + i, column=2).number_format = "@"
        rv.cell(row=4 + i, column=4).hyperlink = link
        dv_r.add(rv.cell(row=4 + i, column=5))
        for j in list(range(6, 6 + len(INDICATORS))) + [heads.index(SEEN) + 1]:
            dv_y.add(rv.cell(row=4 + i, column=j))
    for col, w in zip("ABCDEFGHIJKLMNOP", (9, 12, 22, 16, 11, 10, 10, 10, 11, 10, 9, 26, 12, 50, 9)):
        rv.column_dimensions[col].width = w
    rv.freeze_panes = "E4"
    wb.active = wb.sheetnames.index("Review")
    wb.save(BOOK)

    stamp = datetime.now().strftime("%d %B %Y %H:%M")
    PREREG.write_text(
        f"PRE-REGISTRATION - blind review of the fishing-vessel score on 2021-2024 vessels\n"
        f"Created: {stamp} (before any rating)\n\n"
        f"Vessels: {len(t)} distinct fishing-related vessels with activity associated with Kenya's EEZ in 2021-2024\n"
        f"         (06k development primary population, {len(t0)} GFW identities merged by MMSI); {n_suf} with sufficient data.\n"
        f"Reviewer: the researcher, alone; scores concealed; period 1 Jan 2021 - 31 Dec 2024.\n\n"
        "Primary hypothesis\n"
        "  H0: no positive association between the fishing-vessel score (model of script 12: regional fishing-vessel\n"
        "      benchmark without port visits, with location indicators) and the analyst's suspicion rating among\n"
        "      vessels with sufficient data (06f rule).\n"
        "  H1: positive association. One-sided Spearman rank correlation, alpha = 0.05. NA ratings excluded.\n\n"
        "Secondary (descriptive): all rated vessels; excluding vessels marked 'Recognised'; the frozen model's\n"
        "score on the same ratings; paired bootstrap difference in rho (fishing-vessel minus frozen), 5,000\n"
        "resamples, 95% interval; mean rating of fishing-vessel High/Very High vessels against the rest.\n\n"
        "Known limitation: the reviewer developed both models and knows that the location of fishing matters;\n"
        "the 2021-2024 vessels were part of the fishing-vessel model's regional reference fleet (unsupervised, no labels).\n\n"
        "File fingerprints (SHA-256, first 16 characters) - re-checked when scoring:\n"
        f"  model    outputs\\models\\12_location_benchmark.joblib   {sha(B12)}\n"
        f"  key      outputs\\review\\13_dev_review_key.csv          {sha(KEY)}\n"
        f"  workbook outputs\\review\\dev_blind_review.xlsx (blank)  {sha(BOOK)}\n", encoding="utf-8")
    print(f"Created {BOOK.relative_to(BASE)}  ({len(t)} vessels, {n_suf} with sufficient data; no scores included)")
    print(f"Created {PREREG.relative_to(BASE)}  - send it to your supervisor before you start rating.")
    print(f"Key (Review ID -> vessel; no scores): {KEY.relative_to(BASE)}")
    sys.exit()


# ====================================================================== STEP 2: score
if "--score" not in sys.argv:
    sys.exit("Use --make-book (before rating) or --score (after all ratings are entered).")
import joblib  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

for p, msg in ((BOOK, "run --make-book first"), (KEY, "run --make-book first"), (B12, "run 12 first"),
               (REG / "merged", "run 11 first"), (PREREG, "run --make-book first")):
    if not p.exists():
        sys.exit(f"{p.relative_to(BASE)} not found - {msg}.")

line("1. RATINGS AND PRE-REGISTRATION CHECK")
key = pd.read_csv(KEY, dtype=str, keep_default_na=False)
rv = pd.read_excel(BOOK, sheet_name="Review", header=2, dtype=str, keep_default_na=False)
rv = rv[rv["Review ID"].astype(str).str.match(r"^D\d+$")].set_index("Review ID")
raw = rv[RATING].astype(str).str.strip().str.upper()
na = raw.eq("NA")
rating = pd.to_numeric(raw.where(~na), errors="coerce")
missing = rv.index[rating.isna() & ~na].tolist()
if missing:
    sys.exit(f"Not every vessel is rated yet - missing: {', '.join(missing)}. Nothing scored (the scores stay hidden).")
rr = rating.dropna()
bad = rr[(rr < 1) | (rr > 5) | (rr % 1 != 0)]
if len(bad):
    sys.exit(f"Ratings must be whole numbers 1-5 or NA: {bad.to_dict()}")
pre = PREREG.read_text(encoding="utf-8")
m_hash = re.search(r"12_location_benchmark\.joblib\s+(\w+)", pre)
k_hash = re.search(r"13_dev_review_key\.csv\s+(\w+)", pre)
ok_m, ok_k = m_hash and m_hash.group(1) == sha(B12), k_hash and k_hash.group(1) == sha(KEY)
print(f"  Ratings: {int(rating.notna().sum())} rated, {int(na.sum())} NA, of {len(rv)} vessels")
print(f"  Model file unchanged since the pre-registration: {'YES' if ok_m else 'NO - report this'}")
print(f"  Review key unchanged since the pre-registration:  {'YES' if ok_k else 'NO - report this'}")
R = key.set_index("Review ID").join(pd.DataFrame({"rating": rating, "is_na": na,
                                                  "seen": rv.get(SEEN, pd.Series("", index=rv.index)).astype(str).str.strip().str.upper().eq("Y"),
                                                  "where": rv.get("Where fishing took place", pd.Series("", index=rv.index))}))
ids_all = set(key["vessel_id"]) | {x for s in key["other_identities"] for x in str(s).split(";") if x}

# ---------------------------------------------------------------------- pulls by vessel ID
line("2. GFW RECORDS OF THE REVIEW VESSELS, 2021-2024 (by vessel ID, any vessel type)")
B = joblib.load(B12)["main_no_port"]
W, S, E, N = B["box"]
BOXG = {"type": "Polygon", "coordinates": [[[W, S], [E, S], [E, N], [W, N], [W, S]]]}


def token():
    for k in ("GFW_API_TOKEN", "GFW_TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    env = BASE / ".env"
    if env.exists():
        for ln in env.read_text(encoding="utf-8").splitlines():
            mt = re.match(r"\s*(GFW_API_TOKEN|GFW_TOKEN)\s*=\s*['\"]?([^'\"\s]+)", ln)
            if mt:
                return mt.group(2)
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


async def call(fn, label, tries=4, **kw):
    for k in range(1, tries + 1):
        try:
            return await fn(**kw)
        except Exception as e:
            if k == tries:
                raise
            print(f"    {label}: {type(e).__name__} - retrying in {20 * k} s ({k}/{tries - 1})", flush=True)
            await asyncio.sleep(20 * k)


SPECS = EVENT_SPECS + [("events_fishing.csv", "public-global-fishing-events:latest", "FISHING", None)]


async def pull():
    import gfwapiclient as gfw
    client = gfw.Client(access_token=token())
    ids = sorted(ids_all)
    try:
        for fname, ds, etype, extra in SPECS:
            p = PARTS / f"devreview_{fname}"
            if p.exists():
                print(f"  {p.name:<34} already pulled")
                continue
            got = []
            for i in range(0, len(ids), 20):
                kw = dict(datasets=[ds], types=[etype], start_date="2021-01-01", end_date="2024-12-31",
                          geometry=BOXG, vessels=ids[i:i + 20])
                if extra:
                    kw.update(extra)
                got.append(to_df(await call(client.events.get_all_events, p.name, **kw)))
                await asyncio.sleep(2)
            d = pd.concat(got, ignore_index=True) if got else pd.DataFrame()
            d.to_csv(p, index=False)
            print(f"  {p.name:<34} {len(d):>9,} events", flush=True)
    finally:
        try:
            await client._http_client.aclose()
        except Exception:
            pass


try:
    asyncio.run(pull())
except SystemExit:
    raise
except Exception as ex:
    raise SystemExit(f"GFW pull stopped ({type(ex).__name__}: {ex}). Run the same command again.")

ID_RE = re.compile(r"^\{'id': '([^']+)'")


def first_id(v):
    if isinstance(v, dict):
        return str(v.get("id"))
    mt = ID_RE.match(str(v))
    return mt.group(1) if mt else None


def year(d, c):
    return pd.to_datetime(d[c], utc=True, errors="coerce").dt.year


# ---------------------------------------------------------------------- preparation (study code)
line("3. INDICATORS FROM THE STUDY'S OWN CODE (regional box; review vessels' 2021-2024 records)")
ws = REG / "run_devreview"
if ws.exists():
    shutil.rmtree(ws)
for d in ("data/raw", "data/processed", "data/features", "scripts", "logs", "outputs/tables", "outputs/figures"):
    (ws / d).mkdir(parents=True, exist_ok=True)
# all regional records; the review vessels keep ONLY their 2021-2024 records, so the vessel-level split puts
# them in 'dev' and their indicators come from 2021-2024 (other vessels' 2025 records keep the test split non-empty)
for fname, *_ in EVENT_SPECS:
    d = pd.concat([read_csv(REG / "merged" / fname), read_csv(PARTS / f"devreview_{fname}")], ignore_index=True)
    if "id" in d.columns:
        d = d.drop_duplicates(subset=["id"])
    vid, yr = d["vessel"].map(first_id), year(d, "start")
    d = d[~(vid.isin(ids_all) & ~yr.isin(DEV_YEARS))]
    d.to_csv(ws / "data" / "raw" / fname, index=False)
    print(f"  {fname:<26} {int(vid.isin(ids_all).sum()):>6,} records of review vessels (all years before filtering)")
ef = read_csv(REG / "merged" / "fishing_effort.csv")
if len(ef):
    yr = pd.to_datetime(ef["date"], errors="coerce").dt.year
    ef = ef[~(ef["vessel_id"].astype(str).isin(ids_all) & ~yr.isin(DEV_YEARS))]
ef.to_csv(ws / "data" / "raw" / "fishing_effort.csv", index=False)
if (BASE / "data" / "raw" / "vessel_identity.csv").exists():
    shutil.copy2(BASE / "data" / "raw" / "vessel_identity.csv", ws / "data" / "raw" / "vessel_identity.csv")
env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
for s in PIPELINE:
    t = (BASE / "scripts" / s).read_text(encoding="utf-8")
    if s == "03_data_preparation.py":
        t, n0 = re.subn(r'EEZ\s*=\s*\{"min_lat":[^}]*\}',
                        f'EEZ = {{"min_lat": {S}, "max_lat": {N}, "min_lon": {W}, "max_lon": {E}}}', t, count=1)
        t, n1 = re.subn(r"DEV_YEARS\s*=\s*\[[^\]]*\]", f"DEV_YEARS  = {DEV_YEARS}", t, count=1)
        t, n2 = re.subn(r"TEST_YEARS\s*=\s*\[[^\]]*\]", "TEST_YEARS = [2025]", t, count=1)
        if (n0, n1, n2) != (1, 1, 1):
            raise SystemExit("Could not set the box / years in the copy of 03.")
    if s == "04_feature_engineering.py":   # same patch as 11: 'gap near EEZ' keeps Kenya's definition
        old = 'df["gap_near_eez"] = (df["gap_off_lat"].between(-5.5, -5.0) |\n                               df["gap_off_lat"].between(-1.0, -0.5)).astype(int)'
        new = ('lon_col = next((c for c in ["gap_off_position.lon", "gap_off_lon"] if c in df.columns), None)\n'
               '        in_kenya_lon = num(df, lon_col).between(38.5, 47.5) if lon_col else True\n'
               '        df["gap_near_eez"] = ((df["gap_off_lat"].between(-5.5, -5.0) |\n'
               '                               df["gap_off_lat"].between(-1.0, -0.5)) & in_kenya_lon).astype(int)')
        if old not in t:
            raise SystemExit("Could not find the gap-near-EEZ rule in the copy of 04.")
        t = t.replace(old, new, 1)
    if s == "06b_diagnostics.py":
        t = t.replace('print(f"  {p.name:<28} date col', 'if len(df): print(f"  {p.name:<28} date col', 1)
    (ws / "scripts" / s).write_text(t, encoding="utf-8")
for s in PIPELINE:
    r = subprocess.run([sys.executable, str(ws / "scripts" / s)], cwd=ws, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    (ws / "logs" / f"{Path(s).stem}.txt").write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
    ok = r.returncode == 0 or (s == "06b_diagnostics.py" and (ws / "data/features/vessel_activity_dev.csv").exists())
    print(f"  {s:<40} {'ok' if ok else 'FAILED'}   (log: regional\\run_devreview\\logs\\{Path(s).stem}.txt)", flush=True)
    if not ok:
        tail = "\n".join((r.stderr or r.stdout or "").strip().splitlines()[-12:])
        raise SystemExit(f"{s} failed:\n{tail}")

f = read_csv(ws / "data" / "features" / "vessel_features_dev_v2.csv", dtype={"vessel_id": str})
act = read_csv(ws / "data" / "features" / "vessel_activity_dev.csv", dtype={"vessel_id": str})
f = f[f["vessel_id"].isin(ids_all)].merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")
f["active_months"] = pd.to_numeric(f["active_months"], errors="coerce").fillna(1)
n_ev = pd.Series(0, index=f["vessel_id"].unique(), dtype=float)
for ev in ("gaps", "loitering", "encounters", "port_visits", "fishing"):
    d = read_csv(ws / "data" / "processed" / f"{ev}_dev.csv", usecols=["vessel_id"], dtype=str)
    if len(d):
        n_ev = n_ev.add(d["vessel_id"].value_counts(), fill_value=0)
f["n_events"] = f["vessel_id"].map(n_ev).fillna(0).astype(int)
f["sufficient_regional"] = ~((f["active_months"] <= 1) & (f["n_events"] <= 2))


# ---------------------------------------------------------------------- location indicators (as 12)
def has_list(s, k):
    mt = re.search(r"'" + k + r"':\s*\[([^\]]*)\]", s)
    return bool(mt and mt.group(1).strip())


def parse(d, sub):
    out = pd.DataFrame({"vessel_id": d["vessel"].map(first_id)})
    st, en = pd.to_datetime(d["start"], utc=True, errors="coerce"), pd.to_datetime(d["end"], utc=True, errors="coerce")
    out["year"] = st.dt.year
    out["hours"] = ((en - st).dt.total_seconds() / 3600).clip(lower=0).fillna(0)
    rg = d.get("regions", pd.Series("", index=d.index)).astype(str)
    out["mpa"] = rg.map(lambda s: has_list(s, "mpa"))
    out["notake"] = rg.map(lambda s: has_list(s, "mpa_no_take") or has_list(s, "mpa_no_take_partial"))
    out["in12"] = rg.map(lambda s: has_list(s, "eez_12_nm"))
    out["kenya_eez"] = rg.map(lambda s: bool(re.search(r"'eez':\s*\[[^\]]*'?8349\b", s)))
    out["risk"] = d.get(sub, pd.Series("", index=d.index)).astype(str).str.contains(r"'potential_risk':\s*True", regex=True)
    return out.dropna(subset=["vessel_id", "year"])


fe = [read_csv(p) for p in sorted(PARTS.glob("events_fishing_20*_q*.csv"))] + [read_csv(PARTS / "devreview_events_fishing.csv")]
fe = pd.concat([x for x in fe if len(x)], ignore_index=True) if any(len(x) for x in fe) else pd.DataFrame(
    columns=["vessel", "start", "end", "regions", "fishing", "id"])
if "id" in fe.columns:
    fe = fe.drop_duplicates(subset=["id"])
fev = parse(fe, "fishing") if len(fe) else pd.DataFrame(columns=["vessel_id", "year", "hours", "mpa", "notake", "in12", "kenya_eez", "risk"])
fev = fev[fev["vessel_id"].isin(ids_all) & fev["year"].isin(DEV_YEARS)]
enc = read_csv(ws / "data" / "raw" / "events_encounters.csv")
eev = parse(enc, "encounter") if len(enc) else pd.DataFrame(columns=["vessel_id", "year", "risk"])
eev = eev[eev["vessel_id"].isin(ids_all) & eev["year"].isin(DEV_YEARS)]
hh = fev["hours"]
L = pd.DataFrame({"vessel_id": fev["vessel_id"], "fish_mpa_hours": hh * fev["mpa"], "fish_notake_hours": hh * fev["notake"],
                  "fish_12nm_hours": hh * fev["in12"], "fish_event_hours": hh, "fish_risk_hours": hh * fev["risk"],
                  "fish_kenya_eez_hours": hh * fev["kenya_eez"],
                  "fish_mpa_kenya_hours": hh * (fev["mpa"] & fev["kenya_eez"])}).groupby("vessel_id").sum()
L = L.join(eev[eev["risk"]].groupby("vessel_id").size().rename("encounter_risk_count"), how="outer").fillna(0)
f = f.merge(L.rename_axis("vessel_id").reset_index(), on="vessel_id", how="left").fillna(
    {c: 0 for c in L.columns})
am = f["active_months"].clip(lower=1)
for c in ("fish_mpa", "fish_notake", "fish_12nm"):
    f[f"{c}_hours_per_month"] = f[f"{c}_hours"] / am
f["fish_risk_share"] = (f["fish_risk_hours"] / f["fish_event_hours"].where(f["fish_event_hours"] > 0)).fillna(0)
f["encounter_risk_per_month"] = f["encounter_risk_count"] / am


# ---------------------------------------------------------------------- score with the saved model (as 12)
def to_pct(r, x):
    r = np.sort(r)
    return 100.0 * np.searchsorted(r, x, side="right") / len(r)


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


feat, med = B["features"], B["medians"]
for c in feat:
    if c not in f.columns:
        f[c] = 0.0
X = f[feat].astype(float).fillna(med)
for c in feat:
    if (X[c] >= 0).all() or (X[c].min() > -1):
        X[c] = np.log1p(X[c].clip(lower=0))
X = np.clip(B["scaler"].transform(X), -50, 50)
sd = B["dev_scores"]
rawsc = {"IF": -B["isolation_forest"].score_samples(X), "LOF": -B["lof"].score_samples(X),
         "DB": B["dbscan_core_nn"].kneighbors(B["pca"].transform(X))[0][:, 0]}
ens = np.round(to_pct(B["ensemble_dev_ref"], np.mean([to_pct(sd[k], rawsc[k]) for k in sd], axis=0)), 2)
grp = pd.cut(f["active_months"], B["exposure_bins"], labels=B["exposure_labels"]).astype(str).values
dev_all = np.sort(np.round(to_pct(B["ensemble_dev_ref"], B["ensemble_dev_ref"]), 2))
out = []
for g_, s_ in zip(grp, ens):
    r_ = B["ensemble_dev_ref_by_exposure"].get(g_, np.array([]))
    r_ = r_ if len(r_) else dev_all                    # empty exposure group: all reference vessels (as 12)
    out.append(100.0 * np.searchsorted(r_, s_, side="right") / len(r_))
f["fv_score"] = np.round(out, 2)

# ---------------------------------------------------------------------- merge with ratings and frozen scores
line("4. RESULTS")
pop = pd.read_csv(POP, dtype={"vessel_id": str})
R = R.reset_index().merge(pop[["vessel_id", "score", "band_reported"]].rename(columns={"score": "frozen", "band_reported": "frozen_band"}),
                          on="vessel_id", how="left")
R = R.merge(f[["vessel_id", "fv_score", "fish_event_hours", "fish_kenya_eez_hours", "fish_mpa_hours", "fish_mpa_kenya_hours",
               "fish_12nm_hours", "fish_risk_share", "encounter_risk_count", "active_months"]], on="vessel_id", how="left")
R["fv_band"] = np.where(R["data_sufficiency"] == "Sufficient", band(R["fv_score"].fillna(0)), "Insufficient data")
R.loc[R["fv_score"].isna(), "fv_band"] = "not scored"
nos = R[R["fv_score"].isna()]
print(f"  Scored with the fishing-vessel model: {int(R['fv_score'].notna().sum())} of {len(R)}"
      + (f" (no 2021-2024 records found in the box: {', '.join(nos['Review ID'])})" if len(nos) else ""))
print("  Bands (fishing-vessel score):", R["fv_band"].value_counts().to_dict())
print("  Bands (frozen, reported):    ", R["frozen_band"].value_counts().to_dict())


def rho1(x, y):
    r, p2 = spearmanr(x, y)
    return r, (p2 / 2 if r > 0 else 1 - p2 / 2)


def boot_diff(d, n=5000):
    rng = np.random.default_rng(SEED)
    out = []
    a, b, y = d["fv_score"].values, d["frozen"].values, d["rating"].values
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        if len(set(y[i])) < 2:
            continue
        out.append(spearmanr(a[i], y[i]).correlation - spearmanr(b[i], y[i]).correlation)
    out = np.array([x for x in out if np.isfinite(x)])
    return np.percentile(out, [2.5, 97.5]) if len(out) else (np.nan, np.nan)


rated = R.dropna(subset=["rating", "fv_score", "frozen"])
groups = [("PRIMARY: sufficient data", rated[rated["data_sufficiency"] == "Sufficient"]),
          ("all rated vessels", rated),
          ("sufficient data, not recognised", rated[(rated["data_sufficiency"] == "Sufficient") & ~rated["seen"]]),
          ("all, not recognised", rated[~rated["seen"]])]
res = []
for gname, d in groups:
    if len(d) < 4 or d["rating"].nunique() < 2:
        res.append({"vessels": gname, "n": len(d), "note": "too few vessels or no variation in ratings"})
        continue
    rf, pf = rho1(d["fv_score"], d["rating"])
    rz, pz = rho1(d["frozen"], d["rating"])
    lo, hi = boot_diff(d)
    res.append({"vessels": gname, "n": len(d), "rho_fishing_vessel": round(rf, 3), "p_one_sided": round(pf, 4),
                "rho_frozen": round(rz, 3), "p_frozen": round(pz, 4), "diff_rho": round(rf - rz, 3),
                "diff_95CI": f"{lo:.2f} to {hi:.2f}"})
res = pd.DataFrame(res)
print("\n  " + res.to_string(index=False).replace("\n", "\n  "))
prim = res.iloc[0]
if "p_one_sided" in prim and pd.notna(prim.get("p_one_sided")):
    verdict = "REJECTED - positive association supported" if prim["p_one_sided"] < 0.05 else "NOT rejected"
    print(f"\n  PRE-DECLARED TEST (H0, sufficient-data vessels, n = {int(prim['n'])}): rho = {prim['rho_fishing_vessel']:.3f}, "
          f"one-sided p = {prim['p_one_sided']:.4f} -> H0 {verdict}")
hi_ = rated["fv_band"].isin(["High", "Very High"])
if hi_.any() and (~hi_).any():
    print(f"  Mean rating: fishing-vessel High/Very High {rated.loc[hi_, 'rating'].mean():.2f} (n {int(hi_.sum())}) "
          f"vs others {rated.loc[~hi_, 'rating'].mean():.2f} (n {int((~hi_).sum())})")
mp = rated["fish_mpa_hours"] > 0
if mp.any() and (~mp).any():
    print(f"  Mean rating: with protected-area fishing {rated.loc[mp, 'rating'].mean():.2f} (n {int(mp.sum())}) "
          f"vs without {rated.loc[~mp, 'rating'].mean():.2f} (n {int((~mp).sum())})")
show = R.sort_values("fv_score", ascending=False)[["Review ID", "name", "flag", "data_sufficiency", "rating", "is_na", "seen",
                                                   "frozen", "fv_score", "fv_band", "fish_event_hours", "fish_kenya_eez_hours",
                                                   "fish_mpa_hours", "fish_12nm_hours", "fish_risk_share"]].copy()
show["name"] = show["name"].astype(str).str[:20]
print("\n  Vessels ranked by the fishing-vessel score:")
print("  " + show.round(1).to_string(index=False).replace("\n", "\n  "))
TABLES.mkdir(parents=True, exist_ok=True)
res.to_csv(TABLES / "13_dev_review_results.csv", index=False)
R.to_csv(TABLES / "13_dev_review_with_scores.csv", index=False)
print("\nSaved outputs\\tables\\13_dev_review_results.csv and 13_dev_review_with_scores.csv")
print("Done.")
