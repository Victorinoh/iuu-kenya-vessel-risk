"""
01c_viirs_detections.py
Remedy row 4: VIIRS night-light boat detections (EOG VBD) for Kenya's EEZ, 2021-2025.

What it does
  1. Reads nightly VBD files from data/raw/viirs/ (.csv or .csv.gz), keeps boat
     detections (QF 1 = boat; QF 2/3/10 = weak/blurry kept as low-confidence), drops
     flares, glow, recurring lights and platforms, clips to the EEZ and removes port areas.
  2. Describes lit activity: by year and month, radiance, a map, and monthly VIIRS
     counts against AIS fishing hours.
  3. If fishing_effort.csv is daily with positions: shares of VIIRS detections with /
     without AIS fishing nearby the same night ("lit but not AIS-visible"), and per vessel
     the nights its AIS fishing coincided with a bright light (light-luring, e.g. squid
     jigging) - used to look at the 85 generic-gear vessels from the RAV check.
  4. Tests whether AIS gaps coincide with lights (space-time prism, as for radar), with a
     LUNAR-SAFE null model: detection times shifted by ~1 and ~2 lunar months, because
     light fishing follows the moon (a 14-day shift would compare new moon with full moon).

Nothing here changes the frozen model; the per-vessel VIIRS columns are descriptive.

Inputs : data/raw/viirs/VBD_*.csv[.gz]          (00c_get_viirs_vbd.py or manual download)
         data/external/*eez*.geojson            (as used by 01b)
         data/raw/fishing_effort.csv            (optional, for section 3)
         data/processed/gaps_{dev,test}.csv     (for section 4)
Outputs: data/processed/viirs_kenya_detections.csv
         data/features/viirs_vessel_{dev,test}.csv
         outputs/tables/01c_*.csv, outputs/figures/01c_*.png

Run from project root:
    python scripts\\01c_viirs_detections.py > outputs\\01c_log.txt
    type outputs\\01c_log.txt
"""
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

warnings.simplefilter("ignore", FutureWarning)
BASE = Path(__file__).resolve().parent.parent
RAW, EXTERNAL = BASE / "data" / "raw", BASE / "data" / "external"
VIIRS_DIR = RAW / "viirs"
PROCESSED, FEATURES = BASE / "data" / "processed", BASE / "data" / "features"
TABLES, FIGS = BASE / "outputs" / "tables", BASE / "outputs" / "figures"
for d in (PROCESSED, FEATURES, TABLES, FIGS):
    d.mkdir(parents=True, exist_ok=True)

BBOX = {"lat_min": -5.0, "lat_max": -1.5, "lon_min": 39.0, "lon_max": 44.8}
QF_BOAT, QF_WEAK = {1}, {2, 3, 10}
PORTS = {"Mombasa": (-4.06, 39.67), "Lamu": (-2.27, 40.90), "Malindi": (-3.22, 40.12),
         "Kilifi": (-3.63, 39.85), "Shimoni": (-4.65, 39.38), "Vanga": (-4.66, 39.22)}
PORT_RADIUS_KM = 10.0
V_MAX_KMH = 15 * 1.852
TIME_PAD_H = 1.0
NULL_SHIFTS_DAYS = [-59, -30, 30, 59]          # ~ +/-1 and 2 lunar months (29.53 d)
NEAR_KM = 20.0                                 # VIIRS-to-AIS-effort proximity, same night
C1, C2, CM, CG = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"
pd.set_option("display.width", 220)


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def hav(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    for c in cands:
        for k, v in low.items():
            if c.lower() in k:
                return v
    return None


# ---- EEZ polygon (same as 01b) ----------------------------------------------
poly_paths, hole_paths = [], []
gj = next(iter(sorted(p for p in (BASE / "data").rglob("*") if "eez" in p.name.lower()
                       and p.suffix.lower() in (".geojson", ".json"))), None)
if gj:
    geo = json.loads(gj.read_text())
    for f in (geo["features"] if geo.get("type") == "FeatureCollection" else [geo]):
        g = f.get("geometry", f)
        for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            poly_paths.append(MplPath(np.asarray(p[0])[:, :2]))
            hole_paths.extend(MplPath(np.asarray(h)[:, :2]) for h in p[1:])


def in_area(df):
    box = df["lat"].between(BBOX["lat_min"], BBOX["lat_max"]) & df["lon"].between(BBOX["lon_min"], BBOX["lon_max"])
    if not poly_paths:
        return box
    pts = df.loc[box, ["lon", "lat"]].to_numpy()
    inside = np.zeros(len(pts), dtype=bool)
    for p in poly_paths:
        inside |= p.contains_points(pts)
    for h in hole_paths:
        inside &= ~h.contains_points(pts)
    out = pd.Series(False, index=df.index)
    out.loc[box[box].index] = inside
    return out


# ---- 1. read ---------------------------------------------------------------
line("1. READING VIIRS BOAT DETECTION FILES")
files = sorted([*VIIRS_DIR.glob("*.csv"), *VIIRS_DIR.glob("*.csv.gz")])
if not files:
    raise SystemExit(f"No VBD files in {VIIRS_DIR}. Run 00c_get_viirs_vbd.py first.")
print(f"Files: {len(files):,} | EEZ polygon file: {gj if gj else 'none found under data/'}")
parts, qf_all, cols_seen, bad = [], {}, None, 0
for f in files:
    try:
        d = pd.read_csv(f, low_memory=False)
    except Exception:
        bad += 1
        continue
    if d.empty:
        continue
    if cols_seen is None:
        cols_seen = list(d.columns)
        print("Columns:", cols_seen[:30])
    la, lo = pick(d.columns, "Lat_DNB", "lat"), pick(d.columns, "Lon_DNB", "lon")
    tc = pick(d.columns, "Date_Mscan", "date_mscan", "Date")
    qc = pick(d.columns, "QF_Detect", "qf")
    rc = pick(d.columns, "Rad_DNB", "rad")
    if not (la and lo and tc):
        bad += 1
        continue
    x = pd.DataFrame({"lat": pd.to_numeric(d[la], errors="coerce"), "lon": pd.to_numeric(d[lo], errors="coerce"),
                      "time": d[tc].astype(str),
                      "qf": pd.to_numeric(d[qc], errors="coerce") if qc else 1,
                      "rad": pd.to_numeric(d[rc], errors="coerce") if rc else np.nan,
                      "eez": d["EEZ"].astype(str) if "EEZ" in d.columns else ""})
    m = re.search(r"VBD_([a-z0-9]+)_d(\d{8})", f.name)
    x["sat"] = m.group(1) if m else "?"
    for q, n in x["qf"].value_counts().items():
        qf_all[q] = qf_all.get(q, 0) + int(n)
    parts.append(x)
if not parts:
    raise SystemExit("Could not read any file (check columns in one file and paste them).")
v = pd.concat(parts, ignore_index=True)
print(f"Unreadable files: {bad} | rows read: {len(v):,}")
print("Quality flags (all rows):", {int(k): v_ for k, v_ in sorted(qf_all.items()) if pd.notna(k)},
      "\n  1 boat | 2 weak | 3 blurry | 4 gas flare | 7 glow | 8 recurring light | 10 weak+blurry | 11 platform")

v["time"] = pd.to_datetime(v["time"].str.replace("/", "-", regex=False), utc=True, errors="coerce", format="mixed")
v = v.dropna(subset=["lat", "lon", "time"])
v = v[v["qf"].isin(QF_BOAT | QF_WEAK)].copy()
v["confidence"] = np.where(v["qf"].isin(QF_BOAT), "boat", "weak")
has_eez = v["eez"].str.len().gt(0).any() and v["eez"].str.contains("Kenya", case=False).any()
if has_eez:        # EOG tags every detection with its EEZ - the most exact filter available
    print("Area filter used: EOG 'EEZ' column = Kenyan Exclusive Economic Zone")
    v = v[v["eez"].str.contains("Kenya", case=False)].copy()
else:
    print(f"Area filter used: {'EEZ polygon' if poly_paths else 'bounding box (no EEZ polygon found)'}")
    v = v[in_area(v)].copy()
near = np.zeros(len(v), dtype=bool)
for name, (plat, plon) in PORTS.items():
    near |= hav(v["lat"].values, v["lon"].values, plat, plon) <= PORT_RADIUS_KM
print(f"Boat/weak detections inside EEZ: {len(v):,}; removed near ports: {int(near.sum()):,}")
v = v[~near].drop_duplicates(["sat", "time", "lat", "lon"]).reset_index(drop=True)
# night label: Kenya is UTC+3; the night of 5 March runs into the morning of 6 March
v["night"] = (v["time"] + pd.Timedelta(hours=3) - pd.Timedelta(hours=12)).dt.date
v["year"] = pd.to_datetime(v["night"]).dt.year
v["month"] = pd.to_datetime(v["night"]).dt.to_period("M")
v.to_csv(PROCESSED / "viirs_kenya_detections.csv", index=False)
print(f"Saved data/processed/viirs_kenya_detections.csv ({len(v):,} detections)")

# ---- 2. describe ---------------------------------------------------------
line("2. LIT ACTIVITY IN THE EEZ")
print("Satellites:", v["sat"].value_counts().to_dict())
ref = v["sat"].value_counts().idxmax()              # one satellite for counts (avoid double counting)
r = v[(v["sat"] == ref) & (v["confidence"] == "boat")]
nights = r.groupby("night").size()
all_nights = pd.Series(0, index=pd.date_range(min(v["night"]), max(v["night"])).date)
nights = nights.reindex(all_nights.index, fill_value=0)
yr = pd.DataFrame({"detections": r.groupby("year").size(),
                   "nights_with_light": (nights > 0).groupby(pd.to_datetime(nights.index).year).sum(),
                   "mean_per_night": nights.groupby(pd.to_datetime(nights.index).year).mean().round(2),
                   "max_per_night": nights.groupby(pd.to_datetime(nights.index).year).max(),
                   "median_radiance": r.groupby("year")["rad"].median().round(1)})
print(f"Counts use satellite '{ref}', QF=1 only:")
print(yr.to_string())
yr.to_csv(TABLES / "01c_viirs_by_year.csv")
bright_thr = float(r["rad"].quantile(0.90)) if r["rad"].notna().any() else np.nan
print(f"Radiance (nW/cm2/sr): median {r['rad'].median():.1f}, 90th percentile {bright_thr:.1f} "
      f"(used below as the 'bright light' threshold)")

mon = r.groupby("month").size().rename("viirs_detections")
fe_path = RAW / "fishing_effort.csv"
fe = None
if fe_path.exists():
    fe = pd.read_csv(fe_path, low_memory=False)
    fe["_date"] = pd.to_datetime(fe.get("date"), errors="coerce", utc=True)
    fe["hours"] = pd.to_numeric(fe.get("hours"), errors="coerce").fillna(0)
    ais_mon = fe.groupby(fe["_date"].dt.tz_localize(None).dt.to_period("M"))["hours"].sum().rename("ais_fishing_hours")
    mm = pd.concat([mon, ais_mon], axis=1).fillna(0)
    mm = mm[(mm.index >= mon.index.min()) & (mm.index <= mon.index.max())]
    rho = mm.corr(method="spearman").iloc[0, 1]
    print(f"\nMonthly VIIRS detections vs AIS fishing hours: Spearman rho = {rho:.2f} ({len(mm)} months)")
    mm.to_csv(TABLES / "01c_viirs_vs_ais_monthly.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    x = mm.index.to_timestamp()
    ax.plot(x, mm["viirs_detections"], color=C1, lw=1.8, label="VIIRS boat detections")
    ax2 = ax.twinx()
    ax2.plot(x, mm["ais_fishing_hours"], color=C2, lw=1.8, label="AIS fishing hours")
    ax.set_ylabel("VIIRS detections per month", color=C1)
    ax2.set_ylabel("AIS fishing hours per month", color=C2)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    ax.grid(axis="y", color=CG)
    ax.set_title(f"Lit vessels (VIIRS) and AIS fishing in Kenya's EEZ (Spearman ρ = {rho:.2f})", loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "01c_viirs_vs_ais_monthly.png", dpi=200)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6.5))
for p in poly_paths:
    ax.plot(p.vertices[:, 0], p.vertices[:, 1], color=CM, lw=0.8)
hb = ax.hexbin(r["lon"], r["lat"], gridsize=45, mincnt=1, cmap="Blues", bins="log")
fig.colorbar(hb, ax=ax, label="Detections (log scale)")
for name, (plat, plon) in PORTS.items():
    ax.plot(plon, plat, "o", color=C2, ms=3)
    ax.annotate(name, (plon, plat), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("VIIRS boat detections, Kenya EEZ, 2021-2025", loc="left")
fig.tight_layout()
fig.savefig(FIGS / "01c_viirs_map.png", dpi=200)
plt.close(fig)
print("Figures: outputs/figures/01c_viirs_map.png, 01c_viirs_vs_ais_monthly.png")

# ---- 3. lights vs AIS fishing positions (needs daily, positioned effort) ------
line("3. ARE THE LIGHTS AIS-VISIBLE FISHING VESSELS?")
vessel_lit = None
if fe is not None:
    la, lo = pick(fe.columns, "lat", "cell_ll_lat", "latitude"), pick(fe.columns, "lon", "cell_ll_lon", "longitude")
    daily = fe["_date"].dt.day.nunique() > 1
    if not (la and lo and daily):
        print(f"fishing_effort.csv lacks daily positions (lat col: {la}, lon col: {lo}, daily: {daily}) - skipped.")
    else:
        e = fe.dropna(subset=["_date"]).copy()
        e["lat"], e["lon"] = pd.to_numeric(e[la], errors="coerce"), pd.to_numeric(e[lo], errors="coerce")
        e["night"] = e["_date"].dt.tz_localize(None).dt.date
        e = e.dropna(subset=["lat", "lon"])
        ed = {k: g for k, g in e.groupby("night")}
        hit = np.zeros(len(r), dtype=bool)
        lit_rows = []
        for night, g in r.groupby("night"):
            for nd in (night, night + pd.Timedelta(days=1)):      # effort dated by evening or morning
                eg = ed.get(nd)
                if eg is None:
                    continue
                dmat = hav(g["lat"].values[:, None], g["lon"].values[:, None],
                           eg["lat"].values[None, :], eg["lon"].values[None, :]) <= NEAR_KM
                hit[r.index.get_indexer(g.index)] |= dmat.any(axis=1)
                bright = (g["rad"].values >= bright_thr)[:, None] & dmat
                for j in np.nonzero(dmat.any(axis=0))[0]:
                    lit_rows.append({"vessel_id": eg["vessel_id"].iloc[j], "night": night,
                                     "bright": bool(bright[:, j].any())})
        share = hit.mean() if len(hit) else np.nan
        print(f"VIIRS detections with AIS fishing within {NEAR_KM:.0f} km the same night: {hit.sum():,} of "
              f"{len(r):,} ({share:.1%}).")
        print(f"=> {1 - share:.1%} of lit vessels had NO AIS-visible fishing nearby (dark or non-fishing lights).")
        unl = r[~hit].groupby("year").size().rename("lit_without_AIS_fishing")
        print(pd.concat([r.groupby("year").size().rename("all"), unl], axis=1).fillna(0).astype(int).to_string())
        if lit_rows:
            lr = pd.DataFrame(lit_rows).drop_duplicates(["vessel_id", "night"])
            nights_fished = e.groupby("vessel_id")["night"].nunique().rename("ais_fishing_nights")
            vessel_lit = (lr.groupby("vessel_id").agg(viirs_lit_nights=("night", "nunique"),
                                                      viirs_bright_nights=("bright", "sum"))
                          .join(nights_fished, how="right").fillna(0))
            vessel_lit["viirs_bright_share"] = (vessel_lit["viirs_bright_nights"] /
                                                vessel_lit["ais_fishing_nights"].clip(lower=1)).round(3)
            gear = pick(fe.columns, "gear_type", "geartype")
            if gear:
                gmap = fe.groupby("vessel_id")[gear].first()
                vessel_lit["gear"] = gmap.reindex(vessel_lit.index)
                print("\nShare of AIS fishing nights coinciding with a BRIGHT light, by gear (vessels with >=5 nights):")
                t = vessel_lit[vessel_lit["ais_fishing_nights"] >= 5].groupby("gear").agg(
                    vessels=("viirs_bright_share", "size"), median_bright_share=("viirs_bright_share", "median"))
                print(t.sort_values("vessels", ascending=False).to_string())
            rp = FEATURES / "rav_labels.csv"
            if rp.exists():
                rl = pd.read_csv(rp, dtype=str).fillna("")
                gen = rl[rl["confidence"].str.contains("lower")]
                x = vessel_lit.reindex(gen["vessel_id"].unique()).dropna(how="all")
                if len(x):
                    print(f"\nGeneric-gear vessels from the RAV check ({len(x)} found): median bright share "
                          f"{x['viirs_bright_share'].median():.2f}; with share >= 0.5: "
                          f"{int((x['viirs_bright_share'] >= 0.5).sum())} -> likely light-luring (e.g. squid jigging)")
            vessel_lit.to_csv(TABLES / "01c_vessel_lit_nights.csv")

# ---- 4. AIS gaps vs lights -----------------------------------------------------
line("4. DO AIS GAPS COINCIDE WITH LIGHTS? (space-time prism, lunar-safe null)")
T = (v["time"].values.astype("datetime64[s]").astype(np.int64) / 3600.0)
o = np.argsort(T)
T, LAT, LON = T[o], v["lat"].values[o], v["lon"].values[o]
OFF_LAT, OFF_LON = "gap_off_position.lat", "gap_off_position.lon"
ON_LAT, ON_LON = "gap_on_position.lat", "gap_on_position.lon"


T_MIN = np.floor(T.min() / 24) * 24
SPAN = (np.ceil((T.max() - T_MIN) / 24) + 1) * 24          # whole days, so time of night is kept


def match(g, shift_h=0.0):
    # shifted copies wrap round inside the data period, so no gap loses its lights at the edges
    LAT_, LON_ = LAT, LON
    t = T
    if shift_h:
        t = T_MIN + np.mod(T - T_MIN + shift_h, SPAN)
        o2 = np.argsort(t)
        t, LAT_, LON_ = t[o2], LAT[o2], LON[o2]
    t0, t1 = g["t0"].values, g["t1"].values
    alat, alon, blat, blon = g[OFF_LAT].values, g[OFF_LON].values, g[ON_LAT].values, g[ON_LON].values
    n = np.zeros(len(g), dtype=np.int32)
    lo = np.searchsorted(t, t0 - TIME_PAD_H, "left")
    hi = np.searchsorted(t, t1 + TIME_PAD_H, "right")
    for i in np.nonzero(hi > lo)[0]:
        s = slice(lo[i], hi[i])
        dt0 = np.clip(t[s] - t0[i], 0, None) + TIME_PAD_H
        dt1 = np.clip(t1[i] - t[s], 0, None) + TIME_PAD_H
        ok = ((hav(alat[i], alon[i], LAT_[s], LON_[s]) <= V_MAX_KMH * dt0)
              & (hav(LAT_[s], LON_[s], blat[i], blon[i]) <= V_MAX_KMH * dt1))
        n[i] = ok.sum()
    return n


ships = {}
for split in ("dev", "test"):
    p = FEATURES / f"vessel_identity_{split}.csv"
    if p.exists():
        d = pd.read_csv(p, dtype=str, usecols=lambda c: c in {"vessel_id", "gfw_shiptype"})
        ships.update(dict(zip(d["vessel_id"], d["gfw_shiptype"].fillna(""))))

for split in ("dev", "test"):
    gp = PROCESSED / f"gaps_{split}.csv"
    if not gp.exists():
        print(f"{gp.name} not found - skipped")
        continue
    g = pd.read_csv(gp, low_memory=False, usecols=lambda c: c in {
        "start", "end", "vessel_id", "gap_duration_hours", OFF_LAT, OFF_LON, ON_LAT, ON_LON})
    g = g.dropna(subset=["start", "end", "vessel_id", OFF_LAT, OFF_LON, ON_LAT, ON_LON]).copy()
    g["vessel_id"] = g["vessel_id"].astype(str)
    ts, te = pd.to_datetime(g["start"], utc=True, format="mixed"), pd.to_datetime(g["end"], utc=True, format="mixed")
    g["t0"] = ts.values.astype("datetime64[s]").astype(np.int64) / 3600.0
    g["t1"] = te.values.astype("datetime64[s]").astype(np.int64) / 3600.0
    g = g[(g["t1"] >= g["t0"]) & (ts >= v["time"].min()) & (te <= v["time"].max())].reset_index(drop=True)
    g["shiptype"] = g["vessel_id"].map(ships).fillna("")
    g["dur"] = g["gap_duration_hours"].fillna(g["t1"] - g["t0"])
    g["dur_band"] = pd.cut(g["dur"], [0, 12, 24, 72, 1e9], labels=["<12h", "12-24h", "24-72h", ">72h"])
    g["viirs_n"] = match(g)
    nulls = [match(g, 24.0 * d) for d in NULL_SHIFTS_DAYS]
    print(f"\n{split.upper()}: {len(g):,} gaps within the VIIRS period")
    rows = []
    for subset, mask in (("all vessels", np.ones(len(g), bool)),
                         ("fishing/carrier only", g["shiptype"].isin(["FISHING", "CARRIER", "BUNKER"]).values),
                         ("gear buoys", (g["shiptype"] == "GEAR").values)):
        for band in ["<12h", "12-24h", "24-72h", ">72h", "all"]:
            m = mask & ((g["dur_band"] == band).values if band != "all" else True)
            if m.sum() == 0:
                continue
            obs = (g["viirs_n"].values[m] > 0).mean() * 100
            nr = [(n[m] > 0).mean() * 100 for n in nulls]
            rows.append({"split": split, "vessels": subset, "gap_length": band, "gaps": int(m.sum()),
                         "match_%": round(obs, 1), "null_%": round(np.mean(nr), 1),
                         "null_range": f"{min(nr):.1f}-{max(nr):.1f}",
                         "excess_pts": round(obs - np.mean(nr), 1),
                         "ratio": round(obs / np.mean(nr), 2) if np.mean(nr) > 0 else np.nan})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(TABLES / f"01c_gap_viirs_match_{split}.csv", index=False)

    # descriptive per-vessel columns (NOT added to the frozen model)
    g["matched"] = g["viirs_n"] > 0
    g["expected"] = np.mean([(n > 0) for n in nulls], axis=0)
    pv = g.groupby("vessel_id").agg(viirs_gaps=("matched", "size"), viirs_gaps_matched=("matched", "sum"),
                                    _exp=("expected", "sum")).reset_index()
    pv["viirs_gap_excess_ratio"] = ((pv["viirs_gaps_matched"] + 0.5) / (pv["_exp"] + 0.5)).round(2)
    pv = pv.drop(columns="_exp")
    if vessel_lit is not None:
        pv = pv.merge(vessel_lit.reset_index().rename(columns={"index": "vessel_id"}),
                      on="vessel_id", how="outer")
    pv.to_csv(FEATURES / f"viirs_vessel_{split}.csv", index=False)
    print(f"Saved data/features/viirs_vessel_{split}.csv")

print("\nRead section 4 by the 'ratio' column: ~1 = chance; clearly >1 for fishing vessels on short")
print("gaps would mean gaps coincide with lit activity more than chance. Long gaps match almost anything.")
print("Done.")
