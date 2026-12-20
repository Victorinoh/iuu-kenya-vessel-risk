"""
12_location_indicators.py
Adds WHERE-a-vessel-fished indicators to the regional fishing-vessel benchmark (11).

Why: 11 removed the ceiling effect (Very High 14 -> 1 of 20 in 2025) but did not match the analyst any
better. The analyst judged vessels mainly on WHERE they fished (e.g. Mombasa Marine National Reserve,
inshore, inside the EEZ) and on encounters; neither model could see location. This script builds
location indicators from GFW apparent-fishing EVENTS (each event carries its position's regions) and
encounters, adds them to the benchmark, refits and compares again.

New indicators (per active month, as all rates in 04b; one row per vessel):
    fish_mpa_hours_per_month        apparent-fishing hours inside any marine protected area (WDPA, via GFW)
    fish_notake_hours_per_month     ... inside a no-take or partly no-take MPA
    fish_12nm_hours_per_month       ... inside a country's 12-nautical-mile territorial sea
    fish_risk_share                 share of fishing hours GFW marks 'potential risk' (e.g. no matching
                                    public authorisation for the area)
    encounter_risk_per_month        encounters GFW marks 'potential risk'
Model: the 11 benchmark WITHOUT the port-visit indicator (best and most drift-robust variant in 11) plus
these five. Same ensemble, settings, exposure-stratified percentile, bands and sufficiency rule.
A 'with port visits' variant is also reported.

STATUS - read before using the analyst comparison: the indicators were chosen BECAUSE the analyst used
location. Higher agreement with the analyst is therefore partly built in; it shows the model now sees what
the analyst considered, not independent proof that it detects IUU fishing. Stated before running:
  C1 spread kept   - fewer than half of Kenya's 2025 sufficient-data vessels are Very High.
  C2 face validity - vessels the analyst saw fishing in Mombasa Marine National Reserve (E02 FLOYEN,
                     E28 ALPHA CHALLENGER) have MPA fishing hours > 0 (the indicator measures what it should).
  C3 agreement     - rho with the analyst ratings >= the frozen model's in all three groups
                     (0.265 sufficient data, 0.416 all, 0.152 fished in the EEZ) - descriptive only.

Needs 11 to have run (regional\\ folders and outputs\\models\\11_regional_fishing_benchmark.joblib).
Nothing else is changed.

Run from project root, one line at a time (the fishing-event pull is resumable - re-run if it stops):
    python scripts\\12_location_indicators.py > outputs\\12_log.txt
    type outputs\\12_log.txt
"""
import asyncio
import os
import re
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
FEAT, TABLES, FIGS, MODELS = (BASE / "data" / "features", BASE / "outputs" / "tables",
                              BASE / "outputs" / "figures", BASE / "outputs" / "models")
REG, PARTS = BASE / "regional", BASE / "regional" / "pulls"
B11 = MODELS / "11_regional_fishing_benchmark.joblib"
FROZEN = MODELS / "06_frozen_primary_model.joblib"
DEV_YEARS = [2021, 2022, 2023, 2024]
PORT = "port_visit_count_per_month"
LOC = ["fish_mpa_hours_per_month", "fish_notake_hours_per_month", "fish_12nm_hours_per_month",
       "fish_risk_share", "encounter_risk_per_month"]
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 30)


def line(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90, flush=True)


for p, msg in ((B11, "run 11_regional_fishing_benchmark.py first"), (REG / "run_2025", "run 11 first"),
               (FROZEN, "run 06h first")):
    if not p.exists():
        raise SystemExit(f"{p.relative_to(BASE)} not found - {msg}.")
W, S, E, N = joblib.load(B11)["with_port"]["box"]
BOX = {"type": "Polygon", "coordinates": [[[W, S], [E, S], [E, N], [W, N], [W, S]]]}
latest = BASE / "live" / "LATEST.txt"
m = re.search(r"_(\d{4}-\d{2}-\d{2})\|", latest.read_text(encoding="utf-8")) if latest.exists() else None
END = pd.Timestamp(m.group(1)) if m else pd.Timestamp("2025-12-31")
LIVE_TAG = f"2026-01-01_{END:%Y-%m-%d}"
pp26_f = BASE / "live" / LIVE_TAG / "data" / "features" / "eez_primary_population_test.csv"
DO_2026 = (REG / "run_2026").exists() and pp26_f.exists() and END.year >= 2026
LAST = END if DO_2026 else pd.Timestamp("2025-12-31")
YEARS = list(range(2021, LAST.year + 1))


def read_csv(p, **kw):
    try:
        return pd.read_csv(p, low_memory=False, **kw)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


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


async def call(fn, label, tries=4, **kw):
    for k in range(1, tries + 1):
        try:
            return await fn(**kw)
        except Exception as e:
            if k == tries:
                raise
            print(f"    {label}: {type(e).__name__} - retrying in {20 * k} s ({k}/{tries - 1})", flush=True)
            await asyncio.sleep(20 * k)


ID_RE = re.compile(r"^\{'id': '([^']+)'")


def first_id(v):
    if isinstance(v, dict):
        return str(v.get("id"))
    mm = ID_RE.match(str(v))
    return mm.group(1) if mm else None


# ===================================================================== 1. targets + pull
line("1. GFW APPARENT-FISHING EVENTS (same box as 11; by quarter, resumable)")
pp25 = read_csv(FEAT / "eez_primary_population_test.csv", dtype={"vessel_id": str})
pp26 = read_csv(pp26_f, dtype={"vessel_id": str}) if DO_2026 else pd.DataFrame()
targets = sorted(set(pp25["vessel_id"]) | (set(pp26["vessel_id"]) if DO_2026 else set()))
print(f"  Box: {W}E to {E}E, {S}N to {N}N   |   2021-01-01 to {LAST:%Y-%m-%d}")
QUARTERS = [("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")]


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
            for q, (a, b) in enumerate(QUARTERS, 1):
                s, e = pd.Timestamp(f"{y}-{a}"), pd.Timestamp(f"{y}-{b}")
                if s > LAST:
                    continue
                e = min(e, LAST)
                p = PARTS / f"events_fishing_{y}_q{q}.csv"
                if p.exists():
                    print(f"  {p.name:<34} already pulled")
                    continue
                d = to_df(await call(client.events.get_all_events, p.name, datasets=["public-global-fishing-events:latest"],
                                     types=["FISHING"], start_date=f"{s:%Y-%m-%d}", end_date=f"{e:%Y-%m-%d}",
                                     geometry=BOX, vessel_types=["FISHING"]))
                d.to_csv(p, index=False)
                print(f"  {p.name:<34} {len(d):>9,} events", flush=True)
                await asyncio.sleep(3)
        p = PARTS / "events_fishing_kenya_targets.csv"
        if p.exists():
            print(f"  {p.name:<34} already pulled")
        else:
            got = []
            for i in range(0, len(targets), 20):
                got.append(to_df(await call(client.events.get_all_events, p.name,
                                            datasets=["public-global-fishing-events:latest"], types=["FISHING"],
                                            start_date="2025-01-01", end_date=f"{LAST:%Y-%m-%d}", geometry=BOX,
                                            vessels=targets[i:i + 20])))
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
    raise SystemExit(f"GFW pull stopped ({type(ex).__name__}: {ex}). Run the same command again - "
                     "finished pulls are kept and re-used.")

fe = [read_csv(p) for p in sorted(PARTS.glob("events_fishing_*.csv"))]
fe = pd.concat([x for x in fe if len(x)], ignore_index=True) if any(len(x) for x in fe) else pd.DataFrame()
if fe.empty:
    raise SystemExit("No apparent-fishing events returned.")
if "id" in fe.columns:
    fe = fe.drop_duplicates(subset=["id"])
print(f"  Apparent-fishing events: {len(fe):,}")


# ===================================================================== 2. parse
line("2. LOCATION OF EACH FISHING EVENT")


def has_list(s, key):
    mm = re.search(r"'" + key + r"':\s*\[([^\]]*)\]", s)
    return bool(mm and mm.group(1).strip())


def parse_events(d, sub):
    out = pd.DataFrame({"vessel_id": d["vessel"].map(first_id)})
    st = pd.to_datetime(d["start"], utc=True, errors="coerce")
    en = pd.to_datetime(d["end"], utc=True, errors="coerce")
    out["year"] = st.dt.year
    out["hours"] = ((en - st).dt.total_seconds() / 3600).clip(lower=0).fillna(0)
    rg = d.get("regions", pd.Series("", index=d.index)).astype(str)
    out["mpa"] = rg.map(lambda s: has_list(s, "mpa"))
    out["notake"] = rg.map(lambda s: has_list(s, "mpa_no_take") or has_list(s, "mpa_no_take_partial"))
    out["in12"] = rg.map(lambda s: has_list(s, "eez_12_nm"))
    out["kenya_eez"] = rg.map(lambda s: bool(re.search(r"'eez':\s*\[[^\]]*'?8349\b", s)))
    sb = d.get(sub, pd.Series("", index=d.index)).astype(str)
    out["risk"] = sb.str.contains(r"'potential_risk':\s*True", regex=True)
    return out.dropna(subset=["vessel_id", "year"])


fev = parse_events(fe, "fishing")
enc = read_csv(REG / "merged" / "events_encounters.csv")
eev = parse_events(enc, "encounter") if len(enc) else pd.DataFrame(columns=["vessel_id", "year", "risk"])
h = fev["hours"].sum()
print(f"  Fishing hours: {h:,.0f} | in an MPA {100 * fev.loc[fev['mpa'], 'hours'].sum() / h:.1f}% | "
      f"no-take/partly no-take {100 * fev.loc[fev['notake'], 'hours'].sum() / h:.1f}% | "
      f"within 12 nm {100 * fev.loc[fev['in12'], 'hours'].sum() / h:.1f}% | "
      f"'potential risk' {100 * fev.loc[fev['risk'], 'hours'].sum() / h:.1f}%")
print(f"  Encounters marked 'potential risk': {int(eev['risk'].sum()):,} of {len(eev):,}")


def loc_features(ids, years, active):
    f = fev[fev["vessel_id"].isin(ids) & fev["year"].isin(years)]
    hh = f["hours"]
    w = pd.DataFrame({"vessel_id": f["vessel_id"], "fish_mpa_hours": hh * f["mpa"], "fish_notake_hours": hh * f["notake"],
                      "fish_12nm_hours": hh * f["in12"], "fish_event_hours": hh, "fish_risk_hours": hh * f["risk"],
                      "fish_kenya_eez_hours": hh * f["kenya_eez"], "fish_mpa_kenya_hours": hh * (f["mpa"] & f["kenya_eez"])})
    t = w.groupby("vessel_id").sum()
    e = eev[eev["vessel_id"].isin(ids) & eev["year"].isin(years)]
    t = t.join(e[e["risk"]].groupby("vessel_id").size().rename("encounter_risk_count"), how="outer")
    t = t.reindex(sorted(ids)).fillna(0)
    am = active.reindex(t.index).fillna(1).clip(lower=1)
    for c in ("fish_mpa", "fish_notake", "fish_12nm"):
        t[f"{c}_hours_per_month"] = t[f"{c}_hours"] / am
    t["fish_risk_share"] = (t["fish_risk_hours"] / t["fish_event_hours"].where(t["fish_event_hours"] > 0)).fillna(0)
    t["encounter_risk_per_month"] = t["encounter_risk_count"] / am
    return t.rename_axis("vessel_id").reset_index()


# ===================================================================== 3. features per split
FZ = joblib.load(FROZEN)
EB, EL = FZ["exposure_bins"], FZ["exposure_labels"]
fishing_ids = set()
for p in PARTS.glob("events_*_20*.csv"):
    if p.name.startswith("events_fishing_"):
        continue
    d = read_csv(p, usecols=lambda c: c == "vessel")
    if len(d):
        fishing_ids |= {x for x in d["vessel"].map(first_id) if x}
for p in PARTS.glob("fishing_effort_*.csv"):
    d = read_csv(p, usecols=lambda c: c == "vessel_id", dtype=str)
    if len(d):
        fishing_ids |= set(d["vessel_id"].dropna())


def load_split(ws, split, years):
    f = read_csv(ws / "data" / "features" / f"vessel_features_{split}_v2.csv", dtype={"vessel_id": str})
    act = read_csv(ws / "data" / "features" / f"vessel_activity_{split}.csv", dtype={"vessel_id": str})
    f = f.merge(act[["vessel_id", "active_months"]], on="vessel_id", how="left")
    f["active_months"] = pd.to_numeric(f["active_months"], errors="coerce").fillna(1)
    n_ev = pd.Series(0, index=f["vessel_id"].unique(), dtype=float)
    for ev in ("gaps", "loitering", "encounters", "port_visits", "fishing"):
        d = read_csv(ws / "data" / "processed" / f"{ev}_{split}.csv", usecols=["vessel_id"], dtype=str)
        if len(d):
            n_ev = n_ev.add(d["vessel_id"].value_counts(), fill_value=0)
    f["n_events"] = f["vessel_id"].map(n_ev).fillna(0).astype(int)
    f["sufficient"] = ~((f["active_months"] <= 1) & (f["n_events"] <= 2))
    f["is_fishing_ref"] = f["vessel_id"].isin(fishing_ids)
    lf = loc_features(set(f["vessel_id"]), years, f.set_index("vessel_id")["active_months"])
    return f.merge(lf, on="vessel_id", how="left").fillna({c: 0 for c in lf.columns if c != "vessel_id"})


line("3. INDICATORS PER VESSEL (same vessel-level split as 11)")
dev = load_split(REG / "run_2025", "dev", DEV_YEARS)
t25 = load_split(REG / "run_2025", "test", [2025])
t26 = load_split(REG / "run_2026", "test", [2026]) if DO_2026 else None
ref = dev[dev["is_fishing_ref"]].reset_index(drop=True)
print(f"  Reference fleet (FISHING, 2021-2024): {len(ref):,} vessels")
for c in LOC:
    print(f"    {c:<30} > 0 for {int((ref[c] > 0).sum()):>5,} vessels ({100 * (ref[c] > 0).mean():.1f}%)")


# ===================================================================== 4. fit
line("4. BENCHMARK + LOCATION INDICATORS (same ensemble and settings as the frozen model)")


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
            r = r if len(r) else np.sort(dev_pct)
            out.append(100.0 * np.searchsorted(r, s, side="right") / len(r))
        return np.round(out, 2)

    bundle = {"design": "11 regional fishing benchmark + location indicators (12)", "features": feat, "medians": medians,
              "scaler": scaler, "isolation_forest": iso, "lof": lof, "pca": pca, "dbscan_core_nn": nn,
              "dbscan_eps": eps, "dev_scores": sd, "ensemble_dev_ref": ens_ref, "ensemble_dev_ref_by_exposure": by_g,
              "exposure_bins": EB, "exposure_labels": EL, "box": [W, S, E, N], "reference_vessels": len(ref)}
    return score, bundle


base = [c for c in FZ["features"] if c in ref.columns and ref[c].astype(float).nunique(dropna=True) > 1]
loc = [c for c in LOC if ref[c].astype(float).nunique() > 1]
if len(loc) < len(LOC):
    print(f"  Constant among reference vessels, so not usable: {[c for c in LOC if c not in loc]}")
print("  L. Benchmark without port visits + location indicators (main):")
score_l, bundle_l = fit([c for c in base if c != PORT] + loc)
print("  Lp. Benchmark with port visits + location indicators:")
score_lp, bundle_lp = fit(base + loc)
joblib.dump({"main_no_port": bundle_l, "with_port": bundle_lp}, MODELS / "12_location_benchmark.joblib")
print("  Saved outputs\\models\\12_location_benchmark.joblib (frozen model and 11 unchanged)")


def scored(t):
    for c in base + loc:
        if c not in t.columns:
            t[c] = 0.0
    t["loc"], t["loc_p"] = score_l(t), score_lp(t)
    t["loc_band"] = np.where(t["sufficient"], band(t["loc"]), "Insufficient data")
    t["loc_p_band"] = np.where(t["sufficient"], band(t["loc_p"]), "Insufficient data")
    return t


KEEP = ["vessel_id", "loc", "loc_band", "loc_p", "loc_p_band", "fish_event_hours", "fish_mpa_hours", "fish_notake_hours",
        "fish_12nm_hours", "fish_risk_share", "fish_kenya_eez_hours", "fish_mpa_kenya_hours", "encounter_risk_count"]
t25 = scored(t25)
t25[KEEP].to_csv(REG / "run_2025" / "data" / "features" / "risk_scores_test_location.csv", index=False)
if t26 is not None:
    t26 = scored(t26)
    t26[KEEP].to_csv(REG / "run_2026" / "data" / "features" / "risk_scores_test_location.csv", index=False)
ORDER = ["Very High", "High", "Medium", "Low", "Insufficient data"]


def bands(s):
    v = pd.Series(s).value_counts()
    return {b: int(v.get(b, 0)) for b in ORDER}


# ===================================================================== 5. Kenya 2025
line("5. KENYA 2025 PRIMARY POPULATION")
c11 = read_csv(TABLES / "11_kenya_2025_comparison.csv", dtype={"vessel_id": str})
k = pp25[["vessel_id", "name", "flag", "score", "band_reported", "data_sufficiency"]].merge(t25[KEEP], on="vessel_id", how="left")
if len(c11):
    k = k.merge(c11[["vessel_id", "bench", "bench_band", "bench_np", "bench_np_band"]], on="vessel_id", how="left")
rv = read_csv(TABLES / "06n_review_with_key_R1.csv", dtype={"vessel_id": str})
if len(rv):
    k = k.merge(rv[["vessel_id", "Review ID", "R1", "fished_in_eez", "new_notes"]], on="vessel_id", how="left")
summ = pd.DataFrame({"frozen (reported)": bands(k["band_reported"]),
                     **({"11 benchmark, no port": bands(k["bench_np_band"].fillna("missing"))} if "bench_np_band" in k else {}),
                     "12 + location (main)": bands(k["loc_band"].fillna("missing")),
                     "12 + location, with port": bands(k["loc_p_band"].fillna("missing"))}).T
print("  Reported bands:")
print("  " + summ.to_string().replace("\n", "\n  "))
suf = k["data_sufficiency"] == "Sufficient"
vh = int((k.loc[suf, "loc_band"] == "Very High").sum())
print(f"\n  Very High among sufficient-data vessels: {vh} of {int(suf.sum())}")
show = k.sort_values("loc", ascending=False)[[c for c in ["Review ID", "name", "score", "bench_np", "loc", "loc_band", "R1",
                                                          "fish_event_hours", "fish_kenya_eez_hours", "fish_mpa_hours",
                                                          "fish_mpa_kenya_hours", "fish_12nm_hours", "fish_risk_share",
                                                          "encounter_risk_count"] if c in k.columns]].copy()
show["name"] = show["name"].astype(str).str[:20]
show = show.rename(columns={"score": "frozen", "bench_np": "bench_np", "loc": "location", "loc_band": "loc_band",
                            "R1": "analyst", "fish_event_hours": "fish_h", "fish_kenya_eez_hours": "fish_h_KE",
                            "fish_mpa_hours": "mpa_h", "fish_mpa_kenya_hours": "mpa_h_KE", "fish_12nm_hours": "12nm_h",
                            "fish_risk_share": "risk_shr", "encounter_risk_count": "enc_risk"})
print("\n  Ranked by the location model (hours are 2025 apparent-fishing hours in the box; _KE = inside Kenya's EEZ):")
print("  " + show.round(1).to_string(index=False).replace("\n", "\n  "))
k.drop(columns=[c for c in ["new_notes"] if c in k.columns]).to_csv(TABLES / "12_kenya_2025_comparison.csv", index=False)


def rho1(x, y):
    r, p2 = spearmanr(x, y)
    return r, (p2 / 2 if r > 0 else 1 - p2 / 2)


line("6. ANALYST RATINGS vs EACH SCORE (descriptive; agreement with location is partly built in)")
ana = []
a = k.dropna(subset=["R1", "loc"]).copy()
a["R1"] = pd.to_numeric(a["R1"], errors="coerce")
a = a.dropna(subset=["R1"])
groups = [("sufficient data", a[a["data_sufficiency"] == "Sufficient"]), ("all vessels", a),
          ("fished in the EEZ", a[a["fished_in_eez"].astype(str).str.lower() == "true"])]
labels = [("score", "frozen"), ("bench_np", "11 benchmark, no port"), ("loc", "12 + location (main)"),
          ("loc_p", "12 + location, with port")]
for gname, d in groups:
    for c, lab in labels:
        if c in d.columns and d[c].notna().sum() >= 4:
            r, p = rho1(d[c], d["R1"])
            ana.append({"vessels": gname, "score": lab, "n": len(d), "spearman_rho": round(r, 3), "p_one_sided": round(p, 4)})
ana = pd.DataFrame(ana)
print("  " + ana.to_string(index=False).replace("\n", "\n  "))
ana.to_csv(TABLES / "12_analyst_comparison.csv", index=False)
mp = a["fish_mpa_hours"] > 0
if mp.any() and (~mp).any():
    print(f"\n  Mean analyst rating: vessels with MPA fishing {a.loc[mp, 'R1'].mean():.2f} (n {int(mp.sum())}) "
          f"vs without {a.loc[~mp, 'R1'].mean():.2f} (n {int((~mp).sum())})")

# ===================================================================== 7. 2026
if t26 is not None:
    line(f"7. KENYA 2026 PRIMARY POPULATION (1 Jan - {END:%d %b %Y})")
    k6 = pp26.merge(t26[KEEP], on="vessel_id", how="left")
    s6 = pd.DataFrame({"frozen (reported)": bands(k6["band_reported"]),
                       "12 + location (main)": bands(k6["loc_band"].fillna("missing"))}).T
    print("  " + s6.to_string().replace("\n", "\n  "))
    sh = k6.sort_values("loc", ascending=False)[["name", "flag", "risk_score_stratified", "loc", "loc_band", "fish_event_hours",
                                                 "fish_kenya_eez_hours", "fish_mpa_hours", "fish_mpa_kenya_hours",
                                                 "fish_12nm_hours", "fish_risk_share", "encounter_risk_count"]].copy()
    sh["name"] = sh["name"].astype(str).str[:20]
    sh.columns = ["name", "flag", "frozen", "location", "loc_band", "fish_h", "fish_h_KE", "mpa_h", "mpa_h_KE", "12nm_h",
                  "risk_shr", "enc_risk"]
    print("\n  Ranked by the location model:")
    print("  " + sh.round(1).to_string(index=False).replace("\n", "\n  "))
    k6.to_csv(TABLES / "12_kenya_2026_comparison.csv", index=False)

# ===================================================================== 8. criteria
line("8. PRE-STATED CRITERIA")
res = [("C1 spread kept: < half of sufficient-data vessels Very High", f"{vh} of {int(suf.sum())}", vh < 0.5 * suf.sum())]
for rid in ("E02", "E28"):
    r = k[k.get("Review ID", pd.Series(dtype=str)) == rid]
    if len(r):
        hv = float(r["fish_mpa_hours"].fillna(0).iat[0])
        res.append((f"C2 face validity: {rid} {str(r['name'].iat[0])[:18]} has MPA fishing hours > 0", f"{hv:.1f} h", hv > 0))


def get(g, s):
    x = ana[(ana["vessels"] == g) & (ana["score"] == s)]
    return float(x["spearman_rho"].iat[0]) if len(x) else np.nan


for g in ("sufficient data", "all vessels", "fished in the EEZ"):
    b_, f_ = get(g, "12 + location (main)"), get(g, "frozen")
    res.append((f"C3 agreement ({g}): location rho >= frozen rho", f"{b_:.3f} vs {f_:.3f}", b_ >= f_))
for r in res:
    print(f"  {'MET    ' if r[2] else 'NOT MET'}  {r[0]:<64} {r[1]}")
pd.DataFrame(res, columns=["criterion", "value", "met"]).to_csv(TABLES / "12_criteria.csv", index=False)
print("\nTables: outputs\\tables\\12_kenya_2025_comparison.csv, 12_analyst_comparison.csv, 12_criteria.csv"
      + (", 12_kenya_2026_comparison.csv" if t26 is not None else ""))
print("Reminder: location indicators were added because the analyst used location, so agreement is partly built in.")
print("Done.")
