"""
11_regional_fishing_benchmark.py
A FISHING-VESSEL benchmark for the risk model, built from the wider Western Indian Ocean.

Why: the frozen model learnt "normal" from ALL traffic in the Kenya box (mostly gear buoys and cargo
ships), so almost every fishing vessel looks unusual (ceiling effect: 18 of 25 recent fishing-related
vessels Very High). A fishing-only model was not feasible with the 38 development fishing vessels in
the Kenya box (07 tried this). This script widens the AREA, not the method:

    GFW events + fishing effort for FISHING vessels in a Western Indian Ocean box, 2021 onwards
      -> the SAME preparation code as the study (03, 06b, 04, 04b; copies with the box changed)
      -> the SAME ensemble and settings as the frozen model (06/06h: Isolation Forest 500 trees,
         LOF 20 neighbours, DBSCAN distance after PCA 95%; same 21 indicators, exposure-stratified
         percentile, bands, data-sufficiency rule)
      -> fitted on 2021-2024 FISHING vessels of the region only (the reference fleet)
      -> scores 2025 (assessment) and 2026 (recent period) vessels from their regional records
      -> compared with the frozen model for Kenya's primary population (fishing-related vessels
         active in the EEZ) and with the analyst ratings (06n).
A second variant is fitted without the port-visit indicator (drift found by 06o).

Nothing in data\\, the frozen model or the map is changed. Everything is written under regional\\
plus outputs\\tables\\11_*.csv, outputs\\figures\\11_*.png and outputs\\models\\11_*.joblib.

STATUS: secondary, exploratory analysis, designed AFTER the analyst ratings were seen (prompted by the
ceiling effect). Its analyst comparison is therefore descriptive, not a confirmatory test.
Criteria fixed before running:
  C1 spread  - fewer than half of Kenya's 2025 primary-population vessels with sufficient data are
               Very High under the benchmark (frozen model: most of them).
  C2 order   - Spearman rho with the analyst ratings is at least the frozen model's (0.265 on the
               sufficient-data vessels; 0.416 on all 30; 0.152 on those that fished in the EEZ).
  C3 stable  - the benchmark ranking of Kenya's vessels changes little without port visits (rho >= 0.8).

Run from project root, one line at a time. The GFW pulls take a while (resumable: if it stops,
run the same line again and finished pulls are re-used):
    python scripts\\11_regional_fishing_benchmark.py > outputs\\11_log.txt
    type outputs\\11_log.txt

Check first (no API calls, about 10 minutes): rebuild the frozen model through this script, using the
study's own Kenya-box data and all vessels as the reference. It must reproduce the frozen scores (rho 1.00,
same bands, the analyst correlations of Chapter 4):
    python scripts\11_regional_fishing_benchmark.py --validate > outputs\11_validate_log.txt
    type outputs\11_validate_log.txt

Options:
    --box 35,-21,60,5   west,south,east,north in degrees (default: Kenya to Seychelles and Mauritius)
    --end 2026-10-31    last day of the recent period (default: the end date of the latest 09 run)
    --skip-2026         assess 2025 only
    --fresh             delete earlier pulls and start again
"""
import asyncio
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler

SEED = 42
BASE = Path(__file__).resolve().parent.parent
if BASE.name.lower() in ("ext", "live", "regional"):
    raise SystemExit("Run this from the project root.")
RAW, FEAT, TABLES = BASE / "data" / "raw", BASE / "data" / "features", BASE / "outputs" / "tables"
FIGS, MODELS = BASE / "outputs" / "figures", BASE / "outputs" / "models"
REG = BASE / ("regional_validate" if "--validate" in sys.argv else "regional")
PARTS = REG / "pulls"
FROZEN = MODELS / "06_frozen_primary_model.joblib"
DEV_YEARS = [2021, 2022, 2023, 2024]
EVENT_SPECS = [  # same datasets and settings as 01 / 09
    ("events_gaps.csv", "public-global-gaps-events:latest", "GAP", {"duration": 60}),
    ("events_encounters.csv", "public-global-encounters-events:latest", "ENCOUNTER", None),
    ("events_port_visits.csv", "public-global-port-visits-events:latest", "PORT_VISIT", {"confidences": ["3", "4"]}),
    ("events_loitering.csv", "public-global-loitering-events:latest", "LOITERING", None),
]
PIPELINE = ["03_data_preparation.py", "06b_diagnostics.py", "04_feature_engineering.py",
            "04b_exposure_normalised_features.py"]
PORT = "port_visit_count_per_month"
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)


def line(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90, flush=True)


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


VALIDATE = "--validate" in sys.argv
W, S, E, N = [float(x) for x in ("38.5,-5.5,47.5,-0.5" if VALIDATE else arg("--box", "35,-21,60,5")).split(",")]
BOX = {"type": "Polygon", "coordinates": [[[W, S], [E, S], [E, N], [W, N], [W, S]]]}
latest = BASE / "live" / "LATEST.txt"
m = re.search(r"_(\d{4}-\d{2}-\d{2})\|", latest.read_text(encoding="utf-8")) if latest.exists() else None
END = pd.Timestamp(arg("--end") or (m.group(1) if m else
                   pd.Timestamp.today().to_period("M").start_time - pd.Timedelta(days=1)))
LIVE_TAG = f"2026-01-01_{END:%Y-%m-%d}"
DO_2026 = "--skip-2026" not in sys.argv and END.year >= 2026 and not VALIDATE
if not FROZEN.exists():
    raise SystemExit("outputs\\models\\06_frozen_primary_model.joblib not found - run 06h first.")
for s in PIPELINE:
    if not (BASE / "scripts" / s).exists():
        raise SystemExit(f"scripts\\{s} not found.")
if "--fresh" in sys.argv and REG.exists():
    shutil.rmtree(REG)
for d in (PARTS, TABLES, FIGS, MODELS):
    d.mkdir(parents=True, exist_ok=True)


# ===================================================================== helpers (as 09)
def token():
    for k in ("GFW_API_TOKEN", "GFW_TOKEN"):
        if os.environ.get(k):
            return os.environ[k]
    env = BASE / ".env"
    if env.exists():
        for ln in env.read_text(encoding="utf-8").splitlines():
            mm = re.match(r"\s*(GFW_API_TOKEN|GFW_TOKEN)\s*=\s*['\"]?([^'\"\s]+)", ln)
            if mm:
                return mm.group(2)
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
            wait = 20 * k
            print(f"    {label}: {type(e).__name__} - retrying in {wait} s ({k}/{tries - 1})", flush=True)
            await asyncio.sleep(wait)


def read_csv(p, **kw):
    try:
        return pd.read_csv(p, low_memory=False, **kw)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


ID_RE = re.compile(r"^\{'id': '([^']+)'")


def vessel_ids(d):
    if d.empty or "vessel" not in d.columns:
        return set()
    out = set()
    for v in d["vessel"].dropna():
        if isinstance(v, dict):
            out.add(str(v.get("id")))
        else:
            mm = ID_RE.match(str(v))
            if mm:
                out.add(mm.group(1))
    return out


# ===================================================================== 1. Kenya populations to score
line("1. KENYA VESSELS TO COMPARE")
pp25 = read_csv(FEAT / "eez_primary_population_test.csv", dtype={"vessel_id": str})
if pp25.empty:
    raise SystemExit("data\\features\\eez_primary_population_test.csv not found - run 06k first.")
pp26_f = BASE / "live" / LIVE_TAG / "data" / "features" / "eez_primary_population_test.csv"
pp26 = read_csv(pp26_f, dtype={"vessel_id": str}) if DO_2026 else pd.DataFrame()
if DO_2026 and pp26.empty:
    print(f"  live\\{LIVE_TAG}\\...\\eez_primary_population_test.csv not found - 2026 comparison skipped "
          "(run 09 for that period, or use --end with the end date of an existing 09 run).")
    DO_2026 = False
targets = sorted(set(pp25["vessel_id"]) | (set(pp26["vessel_id"]) if DO_2026 else set()))
LAST = END if DO_2026 else pd.Timestamp("2025-12-31")
YEARS = list(range(2021, LAST.year + 1))
print(f"  Box: {W}E to {E}E, {S}N to {N}N   |   period 2021-01-01 to {LAST:%Y-%m-%d}")
print(f"  2025 primary population: {len(pp25)} vessel identities" +
      (f"   |   2026 (to {END:%d %b %Y}): {len(pp26)} vessels" if DO_2026 else ""))


# ===================================================================== 2. GFW pulls
line("2. GFW PULLS (fishing vessels in the box, by year; plus Kenya's vessels by id)")


async def pull():
    import gfwapiclient as gfw
    client = gfw.Client(access_token=token())
    try:
        try:
            await client.vessels.search_vessels(query="fishing", datasets=["public-global-vessel-identity:latest"], limit=1)
        except Exception:
            pass
        await asyncio.sleep(2)
        for y in YEARS:
            s, e = f"{y}-01-01", (f"{y}-12-31" if y < LAST.year else f"{LAST:%Y-%m-%d}")
            for fname, ds, etype, extra in EVENT_SPECS:
                p = PARTS / f"{fname[:-4]}_{y}.csv"
                if p.exists():
                    print(f"  {p.name:<32} already pulled")
                    continue
                kw = dict(datasets=[ds], types=[etype], start_date=s, end_date=e, geometry=BOX,
                          vessel_types=["FISHING"])
                if extra:
                    kw.update(extra)
                d = to_df(await call(client.events.get_all_events, p.name, **kw))
                d.to_csv(p, index=False)
                print(f"  {p.name:<32} {len(d):>9,} events", flush=True)
                await asyncio.sleep(3)
            p = PARTS / f"fishing_effort_{y}.csv"
            if p.exists():
                print(f"  {p.name:<32} already pulled")
            else:
                common = dict(start_date=s, end_date=e, spatial_resolution="LOW", temporal_resolution="MONTHLY",
                              group_by="VESSEL_ID", geojson=BOX)
                try:
                    d = to_df(await call(client.fourwings.create_fishing_effort_report, p.name,
                                         spatial_aggregation=True, **common))
                except Exception as ex:
                    print(f"    aggregated report failed ({type(ex).__name__}) - trying cell report")
                    d = pd.DataFrame()
                if d.empty:
                    d = to_df(await call(client.fourwings.create_fishing_effort_report, p.name,
                                         spatial_aggregation=False, **common))
                if not d.empty and col(d, "lat") and d[col(d, "lat")].notna().any():   # cells -> vessel-months
                    v, dc, h = col(d, "vessel_id"), col(d, "date"), col(d, "hours")
                    keys = [c for c in d.columns if c not in (col(d, "lat"), col(d, "lon"), h, col(d, "detections"))]
                    t = d.groupby([v, dc], dropna=False)[h].sum().reset_index()
                    d = t.merge(d.drop_duplicates([v, dc])[keys], on=[v, dc], how="left")
                    d["lat"], d["lon"] = pd.NA, pd.NA
                d["data_year"] = y
                d.to_csv(p, index=False)
                print(f"  {p.name:<32} {len(d):>9,} vessel-months", flush=True)
                await asyncio.sleep(3)
        # Kenya's vessels by id (any vessel type), 2025 onwards, so none is missed by the FISHING filter
        chunks = [targets[i:i + 20] for i in range(0, len(targets), 20)]
        for fname, ds, etype, extra in EVENT_SPECS:
            p = PARTS / f"{fname[:-4]}_kenya_targets.csv"
            if p.exists():
                print(f"  {p.name:<32} already pulled")
                continue
            got = []
            for ch in chunks:
                kw = dict(datasets=[ds], types=[etype], start_date="2025-01-01", end_date=f"{LAST:%Y-%m-%d}",
                          geometry=BOX, vessels=ch)
                if extra:
                    kw.update(extra)
                got.append(to_df(await call(client.events.get_all_events, p.name, **kw)))
                await asyncio.sleep(2)
            d = pd.concat(got, ignore_index=True) if got else pd.DataFrame()
            d.to_csv(p, index=False)
            print(f"  {p.name:<32} {len(d):>9,} events", flush=True)
    finally:
        try:
            await client._http_client.aclose()
        except Exception:
            pass


if VALIDATE:      # the study's raw Kenya-box files, split by year, stand in for the pulls (all vessel types)
    print("  VALIDATION: using the study's data\\raw files (Kenya box, all vessels) - no API calls")
    for fname, *_ in EVENT_SPECS:
        d = read_csv(RAW / fname)
        yr = pd.to_datetime(d["start"], utc=True, errors="coerce").dt.year
        for y in YEARS:
            d[yr == y].to_csv(PARTS / f"{fname[:-4]}_{y}.csv", index=False)
        d.iloc[:0].to_csv(PARTS / f"{fname[:-4]}_kenya_targets.csv", index=False)
    d = read_csv(RAW / "fishing_effort.csv")
    yr = pd.to_datetime(d["date"], errors="coerce").dt.year
    for y in YEARS:
        d[yr == y].to_csv(PARTS / f"fishing_effort_{y}.csv", index=False)
else:
  try:
    asyncio.run(pull())
  except SystemExit:
    raise
  except Exception as ex:
    raise SystemExit(f"GFW pull stopped ({type(ex).__name__}: {ex}). Run the same command again - "
                     "finished pulls are kept and re-used.")

# merge the parts; record which vessels are FISHING vessels (the reference fleet)
MERGED = REG / "merged"
MERGED.mkdir(exist_ok=True)
fishing_ids = set()
for fname, *_ in EVENT_SPECS:
    parts = []
    for y in YEARS:
        d = read_csv(PARTS / f"{fname[:-4]}_{y}.csv")
        fishing_ids |= vessel_ids(d)
        parts.append(d)
    parts.append(read_csv(PARTS / f"{fname[:-4]}_kenya_targets.csv"))
    d = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) else pd.DataFrame()
    if "id" in d.columns:
        d = d.drop_duplicates(subset=["id"])
    d.to_csv(MERGED / fname, index=False)
    print(f"  merged {fname:<26} {len(d):>9,} events")
eff = [read_csv(PARTS / f"fishing_effort_{y}.csv") for y in YEARS]
eff = pd.concat([x for x in eff if len(x)], ignore_index=True) if any(len(x) for x in eff) else pd.DataFrame()
if len(eff):
    fishing_ids |= set(eff[col(eff, "vessel_id")].dropna().astype(str))
eff.to_csv(MERGED / "fishing_effort.csv", index=False)
print(f"  merged fishing_effort.csv      {len(eff):>9,} vessel-months")
print(f"  Distinct {'' if VALIDATE else 'FISHING '}vessels in the box: {len(fishing_ids):,}")
if not fishing_ids:
    raise SystemExit("No fishing vessels returned - check the box and the token.")


# ===================================================================== 3. same preparation code
line("3. PREPARATION (03 -> 06b -> 04 -> 04b, study code with the box changed)")
env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")


def workspace(tag, test_years):
    ws = REG / tag
    if ws.exists():
        shutil.rmtree(ws)
    for d in ("data/raw", "data/processed", "data/features", "scripts", "logs", "outputs/tables", "outputs/figures"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    for f in MERGED.glob("*.csv"):
        shutil.copy2(f, ws / "data" / "raw" / f.name)
    if (RAW / "vessel_identity.csv").exists():
        shutil.copy2(RAW / "vessel_identity.csv", ws / "data" / "raw" / "vessel_identity.csv")
    for s in PIPELINE:
        t = (BASE / "scripts" / s).read_text(encoding="utf-8")
        if s == "03_data_preparation.py":
            t, n0 = re.subn(r'EEZ\s*=\s*\{"min_lat":[^}]*\}',
                            f'EEZ = {{"min_lat": {S}, "max_lat": {N}, "min_lon": {W}, "max_lon": {E}}}', t, count=1)
            t, n1 = re.subn(r"DEV_YEARS\s*=\s*\[[^\]]*\]", f"DEV_YEARS  = {DEV_YEARS}", t, count=1)
            t, n2 = re.subn(r"TEST_YEARS\s*=\s*\[[^\]]*\]", f"TEST_YEARS = {test_years}", t, count=1)
            if (n0, n1, n2) != (1, 1, 1):
                raise SystemExit("Could not set the box / years in the copy of 03.")
        if s == "04_feature_engineering.py":
            # 'gap near the EEZ boundary' is defined by Kenya's box: keep that meaning for regional records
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
        ok = r.returncode == 0 or (s == "06b_diagnostics.py" and (ws / "data/features/vessel_activity_test.csv").exists())
        print(f"  [{tag}] {s:<40} {'ok' if ok else 'FAILED'}   (log: regional\\{tag}\\logs\\{Path(s).stem}.txt)", flush=True)
        if not ok:
            tail = "\n".join((r.stderr or r.stdout or "").strip().splitlines()[-12:])
            raise SystemExit(f"{s} failed:\n{tail}")
    return ws


def load_split(ws, split):
    f = read_csv(ws / "data" / "features" / f"vessel_features_{split}_v2.csv", dtype={"vessel_id": str})
    act = read_csv(ws / "data" / "features" / f"vessel_activity_{split}.csv", dtype={"vessel_id": str})
    f = f.merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")
    f["active_months"] = pd.to_numeric(f["active_months"], errors="coerce").fillna(1)
    n_ev = pd.Series(0, index=f["vessel_id"].unique(), dtype=float)
    for ev in ("gaps", "loitering", "encounters", "port_visits", "fishing"):
        p = ws / "data" / "processed" / f"{ev}_{split}.csv"
        d = read_csv(p, usecols=["vessel_id"], dtype=str)
        if len(d):
            n_ev = n_ev.add(d["vessel_id"].value_counts(), fill_value=0)
    f["n_events"] = f["vessel_id"].map(n_ev).fillna(0).astype(int)
    f["sufficient"] = ~((f["active_months"] <= 1) & (f["n_events"] <= 2))        # 06f rule
    f["is_fishing_ref"] = f["vessel_id"].isin(fishing_ids)
    return f


ws25 = workspace("run_2025", [2025])
dev = load_split(ws25, "dev")
t25 = load_split(ws25, "test")
t26 = None
if DO_2026:
    ws26 = workspace("run_2026", [2026])
    t26 = load_split(ws26, "test")


# ===================================================================== 4. fit the benchmark
line("4. FISHING-VESSEL BENCHMARK (same ensemble and settings as the frozen model)")
FZ = joblib.load(FROZEN)
EB, EL = FZ["exposure_bins"], FZ["exposure_labels"]
ref = dev[dev["is_fishing_ref"]].reset_index(drop=True)
print(f"  Development vessels in the box: {len(dev):,}   |   reference fleet (FISHING, 2021-2024): {len(ref):,}")
print(f"  Reference fleet with sufficient data: {int(ref['sufficient'].sum()):,}")
gear = ref.get("gear_type", pd.Series("UNKNOWN", index=ref.index)).fillna("UNKNOWN").astype(str)
print("  Gear (GFW, where known):", gear[gear != "UNKNOWN"].value_counts().head(8).to_dict())
fl = ref.get("flag", pd.Series("UNKNOWN", index=ref.index)).fillna("UNKNOWN").astype(str)
print("  Top flags:", fl.value_counts().head(10).to_dict())
if len(ref) < 200:
    print("  WARNING: fewer than 200 reference vessels - widen the box (--box) for a stable benchmark.")


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


def to_pct(r, x):
    r = np.sort(r)
    return 100.0 * np.searchsorted(r, x, side="right") / len(r)


def fit(feat):
    medians = ref[feat].astype(float).median()

    def tf(d):                                           # identical to 06 / 06h
        X = d.reindex(columns=feat).astype(float).fillna(medians)
        for c in feat:
            if (X[c] >= 0).all() or (X[c].min() > -1):
                X[c] = np.log1p(X[c].clip(lower=0))
        return X

    scaler = RobustScaler().fit(tf(ref))
    Xd = np.clip(scaler.transform(tf(ref)), -50, 50)
    iso = IsolationForest(n_estimators=500, contamination="auto", random_state=SEED, n_jobs=1).fit(Xd)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=1).fit(Xd)
    pca = PCA(n_components=0.95, random_state=SEED).fit(Xd)
    Pd = pca.transform(Xd)
    kd = NearestNeighbors(n_neighbors=10).fit(Pd).kneighbors(Pd)[0][:, -1]
    eps = float(np.percentile(kd, 95))
    db = DBSCAN(eps=eps, min_samples=10).fit(Pd)
    nn = NearestNeighbors(n_neighbors=1).fit(Pd[db.core_sample_indices_])
    d2 = nn.kneighbors(Pd, n_neighbors=2)[0]
    core = np.zeros(len(Pd), bool)
    core[db.core_sample_indices_] = True
    sd = {"IF": -iso.score_samples(Xd), "LOF": -lof.negative_outlier_factor_, "DB": np.where(core, d2[:, 1], d2[:, 0])}
    ens_ref = np.mean([to_pct(sd[k], sd[k]) for k in sd], axis=0)
    grp = pd.cut(ref["active_months"], EB, labels=EL).astype(str).values
    dev_pct = np.round(to_pct(ens_ref, ens_ref), 2)
    by_g = {g: np.sort(dev_pct[grp == g]) for g in EL}
    ncl = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    print(f"    {len(feat)} indicators | PCA {pca.n_components_} components | DBSCAN eps {eps:.3f}, "
          f"{ncl} clusters, {100 * (db.labels_ == -1).mean():.1f}% noise")

    def score(d):
        X = np.clip(scaler.transform(tf(d)), -50, 50)
        raw = {"IF": -iso.score_samples(X), "LOF": -lof.score_samples(X), "DB": nn.kneighbors(pca.transform(X))[0][:, 0]}
        ens = np.round(to_pct(ens_ref, np.mean([to_pct(sd[k], raw[k]) for k in sd], axis=0)), 2)
        g = pd.cut(d["active_months"], EB, labels=EL).astype(str).values
        out = []
        for x, s in zip(g, ens):
            r = by_g.get(x, np.array([]))
            r = r if len(r) else np.sort(dev_pct)        # empty exposure group: fall back to all reference vessels
            out.append(100.0 * np.searchsorted(r, s, side="right") / len(r))
        return np.round(out, 2)

    bundle = {"design": "Regional fishing-vessel benchmark: frozen 06 ensemble settings refitted on FISHING vessels "
                        f"2021-2024 in box W{W} S{S} E{E} N{N}; exposure-stratified percentile; same bands",
              "features": feat, "medians": medians, "scaler": scaler, "isolation_forest": iso, "lof": lof, "pca": pca,
              "dbscan_core_nn": nn, "dbscan_eps": eps, "dev_scores": sd, "ensemble_dev_ref": ens_ref,
              "ensemble_dev_ref_by_exposure": by_g, "exposure_bins": EB, "exposure_labels": EL,
              "box": [W, S, E, N], "reference_vessels": len(ref)}
    return score, bundle


feat = [c for c in FZ["features"] if c in ref.columns and ref[c].astype(float).nunique(dropna=True) > 1]
dropped = [c for c in FZ["features"] if c not in feat]
print(f"  Indicators: {len(feat)} of the frozen model's {len(FZ['features'])}"
      + (f" (constant among fishing vessels, so not usable: {dropped})" if dropped else ""))
print("  A. Benchmark (all indicators):")
score_a, bundle_a = fit(feat)
print("  B. Benchmark without the port-visit indicator:")
score_b, bundle_b = fit([c for c in feat if c != PORT])
if not VALIDATE:
    joblib.dump({"with_port": bundle_a, "without_port": bundle_b}, MODELS / "11_regional_fishing_benchmark.joblib")
    print("  Saved outputs\\models\\11_regional_fishing_benchmark.joblib (the frozen model is unchanged)")


def scored(t):
    for c in feat:
        if c not in t.columns:
            t[c] = 0.0
    t["bench"], t["bench_np"] = score_a(t), score_b(t)
    t["bench_band"] = np.where(t["sufficient"], band(t["bench"]), "Insufficient data")
    t["bench_np_band"] = np.where(t["sufficient"], band(t["bench_np"]), "Insufficient data")
    return t


t25 = scored(t25)
cols = ["vessel_id", "bench", "bench_band", "bench_np", "bench_np_band", "active_months", "n_events", "sufficient"]
t25[cols].to_csv(ws25 / "data" / "features" / "risk_scores_test_regional.csv", index=False)
if t26 is not None:
    t26 = scored(t26)
    t26[cols].to_csv(ws26 / "data" / "features" / "risk_scores_test_regional.csv", index=False)

ORDER = ["Very High", "High", "Medium", "Low", "Insufficient data"]


def bands(s):
    v = pd.Series(s).value_counts()
    return {b: int(v.get(b, 0)) for b in ORDER}


# ===================================================================== 5. Kenya 2025: frozen vs benchmark
line("5. KENYA 2025 PRIMARY POPULATION: FROZEN MODEL vs FISHING BENCHMARK")
k = pp25[["vessel_id", "name", "flag", "score", "band_reported", "data_sufficiency", "fishing_hours_eez"]].merge(
    t25[cols], on="vessel_id", how="left")
miss = k["bench"].isna().sum()
print(f"  Found in the regional 2025 data: {len(k) - miss} of {len(k)}" +
      (f" (missing: {', '.join(k.loc[k['bench'].isna(), 'name'].astype(str))})" if miss else ""))
rv_f = TABLES / "06n_review_with_key_R1.csv"
rv = read_csv(rv_f, dtype={"vessel_id": str})
if len(rv):
    k = k.merge(rv[["vessel_id", "Review ID", "R1", "fished_in_eez"]], on="vessel_id", how="left")
summ = pd.DataFrame({"frozen (reported)": bands(k["band_reported"]),
                     "benchmark": bands(k["bench_band"].fillna("missing")),
                     "benchmark, no port visits": bands(k["bench_np_band"].fillna("missing"))}).T
print("\n  Reported bands (Kenya's 2025 fishing-related vessels):")
print("  " + summ.to_string().replace("\n", "\n  "))
kk = k.dropna(subset=["bench"])
suf = kk["data_sufficiency"] == "Sufficient"
vh_f = int((kk.loc[suf, "band_reported"] == "Very High").sum())
vh_b = int((kk.loc[suf, "bench_band"] == "Very High").sum())
print(f"\n  Very High among vessels with sufficient data (frozen rule): frozen {vh_f} of {int(suf.sum())}, "
      f"benchmark {vh_b} of {int(suf.sum())}")
rho_fb = spearmanr(kk["score"], kk["bench"]).correlation
rho_np = spearmanr(kk["bench"], kk["bench_np"]).correlation
print(f"  Rank agreement frozen vs benchmark: rho {rho_fb:.2f}   |   benchmark with vs without port visits: rho {rho_np:.2f}")
show = kk.sort_values("bench", ascending=False)[[c for c in ["Review ID", "name", "flag", "score", "band_reported", "bench",
                                                            "bench_band", "bench_np", "R1", "fishing_hours_eez"]
                                                  if c in kk.columns]].copy()
show["name"] = show["name"].astype(str).str[:22]
show = show.rename(columns={"score": "frozen", "band_reported": "frozen_band", "bench": "benchmark",
                            "bench_band": "bench_band", "bench_np": "no_port", "R1": "analyst",
                            "fishing_hours_eez": "fish_h_eez"})
print("\n  Ranked by the benchmark:")
print("  " + show.round(1).to_string(index=False).replace("\n", "\n  "))
if not VALIDATE:
    k.to_csv(TABLES / "11_kenya_2025_comparison.csv", index=False)


def rho1(x, y):
    r, p2 = spearmanr(x, y)
    return r, (p2 / 2 if r > 0 else 1 - p2 / 2)


ana = []
if len(rv):
    line("6. ANALYST RATINGS vs EACH SCORE (descriptive - the benchmark was designed after the ratings were seen)")
    a = kk.dropna(subset=["R1"]).copy()
    a["R1"] = pd.to_numeric(a["R1"], errors="coerce")
    a = a.dropna(subset=["R1"])
    groups = [("sufficient data", a[a["data_sufficiency"] == "Sufficient"]), ("all vessels", a),
              ("fished in the EEZ", a[a["fished_in_eez"].astype(str).str.lower() == "true"])]
    for gname, d in groups:
        if len(d) < 4:
            continue
        for c, lab in (("score", "frozen"), ("bench", "benchmark"), ("bench_np", "benchmark, no port")):
            r, p = rho1(d[c], d["R1"])
            ana.append({"vessels": gname, "score": lab, "n": len(d), "spearman_rho": round(r, 3), "p_one_sided": round(p, 4)})
    ana = pd.DataFrame(ana)
    print("  " + ana.to_string(index=False).replace("\n", "\n  "))
    hi = a["bench_band"].isin(["High", "Very High"])
    if hi.any() and (~hi).any():
        print(f"\n  Mean analyst rating: benchmark High/Very High {a.loc[hi, 'R1'].mean():.2f} (n {int(hi.sum())}) "
              f"vs other {a.loc[~hi, 'R1'].mean():.2f} (n {int((~hi).sum())})")
    if not VALIDATE:
        ana.to_csv(TABLES / "11_analyst_comparison.csv", index=False)
else:
    print("\n(outputs\\tables\\06n_review_with_key_R1.csv not found - analyst comparison skipped.)")

if VALIDATE:
    fz = read_csv(FEAT / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str})
    mm = fz[["vessel_id", "risk_score_stratified"]].merge(t25[["vessel_id", "bench"]], on="vessel_id")
    dd = (mm["risk_score_stratified"].astype(float) - mm["bench"]).abs()
    r_all = spearmanr(mm["risk_score_stratified"], mm["bench"]).correlation
    print(f"\n  VALIDATION over all {len(mm):,} vessels of 2025: rho {r_all:.4f}, "
          f"median difference {dd.median():.2f}, within 1 point {100 * (dd <= 1).mean():.1f}%")
    print("  VALIDATION PASSED - the script rebuilds the frozen model; the regional run changes only the reference fleet."
          if r_all >= 0.99 else "  VALIDATION: agreement lower than expected - paste this log.")
    print("Done.")
    sys.exit(0)
# ===================================================================== 7. 2026
if t26 is not None:
    line(f"7. KENYA 2026 PRIMARY POPULATION (1 Jan - {END:%d %b %Y})")
    k6 = pp26.merge(t26[cols], on="vessel_id", how="left")
    print(f"  Found in the regional 2026 data: {int(k6['bench'].notna().sum())} of {len(k6)}")
    s6 = pd.DataFrame({"frozen (reported)": bands(k6["band_reported"]),
                       "benchmark": bands(k6["bench_band"].fillna("missing")),
                       "benchmark, no port visits": bands(k6["bench_np_band"].fillna("missing"))}).T
    print("  " + s6.to_string().replace("\n", "\n  "))
    sh = k6.sort_values("bench", ascending=False)[["name", "flag", "risk_score_stratified", "band_reported",
                                                   "bench", "bench_band", "bench_np"]].copy()
    sh["name"] = sh["name"].astype(str).str[:22]
    sh.columns = ["name", "flag", "frozen", "frozen_band", "benchmark", "bench_band", "no_port"]
    print("\n  Ranked by the benchmark:")
    print("  " + sh.round(1).to_string(index=False).replace("\n", "\n  "))
    k6.to_csv(TABLES / f"11_kenya_2026_comparison.csv", index=False)

# ===================================================================== 8. criteria + figure
line("8. PRE-STATED CRITERIA")
res = []
c1 = suf.sum() > 0 and vh_b < 0.5 * suf.sum()
res.append(("C1 spread: < half of sufficient-data vessels Very High", f"{vh_b} of {int(suf.sum())}", c1))
if len(ana):
    def get(g, s):
        x = ana[(ana["vessels"] == g) & (ana["score"] == s)]
        return float(x["spearman_rho"].iat[0]) if len(x) else np.nan
    for g in ("sufficient data", "all vessels", "fished in the EEZ"):
        b_, f_ = get(g, "benchmark"), get(g, "frozen")
        res.append((f"C2 order ({g}): benchmark rho >= frozen rho", f"{b_:.3f} vs {f_:.3f}", b_ >= f_))
res.append(("C3 stable without port visits: rho >= 0.8", f"{rho_np:.2f}", rho_np >= 0.8))
for r in res:
    print(f"  {'MET    ' if r[2] else 'NOT MET'}  {r[0]:<58} {r[1]}")
pd.DataFrame(res, columns=["criterion", "value", "met"]).to_csv(TABLES / "11_criteria.csv", index=False)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(ORDER))
    for i, (lab, row) in enumerate(summ.iterrows()):
        ax.bar(x + (i - 1) * 0.27, [row[b] for b in ORDER], 0.27, label=lab,
               color=["#7f1d1d", "#2563eb", "#93c5fd"][i])
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("Vessels")
    ax.set_title("Kenya's 2025 fishing-related vessels: frozen model vs fishing-vessel benchmark", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "11_benchmark_bands_2025.png", dpi=200)
    print("\n  Figure: outputs\\figures\\11_benchmark_bands_2025.png")
except Exception as ex:
    print(f"\n  (figure not drawn: {ex})")

print("\nTables: outputs\\tables\\11_kenya_2025_comparison.csv, 11_analyst_comparison.csv, 11_criteria.csv"
      + (", 11_kenya_2026_comparison.csv" if t26 is not None else ""))
print("Reading: the benchmark score says how unusual a vessel is compared with FISHING vessels of the Western Indian")
print("Ocean (2021-2024), using its records across the whole box. It is a secondary analysis; the frozen model and")
print("its results are unchanged.")
print("Done.")
