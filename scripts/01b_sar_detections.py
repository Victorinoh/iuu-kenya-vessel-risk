"""
01b_sar_detections.py
Extracts Kenya-EEZ vessel detections from Global Fishing Watch Sentinel-1 SAR
monthly files and separates DARK detections (no AIS match) from AIS-matched ones.

Input : data/raw/sar/sar_vessel_detections_pipev*_YYYYMM.csv   (global monthly files)
        optional data/external/kenya_eez.geojson  (EEZ polygon; bounding box used if absent)
Output: data/processed/sar_kenya_detections.csv        (every detection in the area)
        outputs/tables/01b_sar_monthly_summary.csv
        data/features/sar_vessel_counts_{dev,test}.csv  (AIS-matched radar sightings per MMSI)
        outputs/figures/01b_sar_monthly.png, 01b_sar_map.png

Schema (GFW): scene_id, timestamp, lat, lon, presence_score, length_m, mmsi,
              matching_score, fishing_score, matched_category
  matched_category == 'unmatched'  -> DARK (no AIS match; any mmsi shown is only a
                                       rejected weak candidate and is ignored)

Run from project root:
    python scripts\\01b_sar_detections.py > outputs\\01b_log.txt
    type outputs\\01b_log.txt
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

BASE = Path(__file__).resolve().parent.parent
SAR_DIR = BASE / "data" / "raw" / "sar"
EXTERNAL = BASE / "data" / "external"
PROCESSED = BASE / "data" / "processed"
FEATURES = BASE / "data" / "features"
TABLES = BASE / "outputs" / "tables"
FIGS = BASE / "outputs" / "figures"
for d in (PROCESSED, FEATURES, TABLES, FIGS):
    d.mkdir(parents=True, exist_ok=True)

# Fallback bounding box around Kenya's EEZ. It also clips small parts of
# neighbouring waters - supply data/external/kenya_eez.geojson for exact results.
BBOX = {"lat_min": -5.0, "lat_max": -1.5, "lon_min": 39.0, "lon_max": 44.8}
DEV_YEARS, TEST_YEARS = range(2021, 2025), [2025]
LIKELY_FISHING = 0.5          # fishing_score threshold for "likely fishing vessel"
C_MATCHED, C_DARK, C_MUTED, C_GRID = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


# ------------------------------------------------------------------ area filter
poly_paths, hole_paths = [], []
gj = next(iter(sorted(EXTERNAL.glob("*eez*.geojson"))), None)
if gj:
    geo = json.loads(gj.read_text())
    feats = geo["features"] if geo.get("type") == "FeatureCollection" else [geo]
    for f in feats:
        g = f.get("geometry", f)
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for p in polys:
            poly_paths.append(MplPath(np.asarray(p[0])[:, :2]))     # outer ring (lon, lat)
            hole_paths.extend(MplPath(np.asarray(h)[:, :2]) for h in p[1:])   # islands
    print(f"Area filter: EEZ polygon from {gj.name} ({len(poly_paths)} part(s), "
          f"{len(hole_paths)} island cut-outs)")
else:
    print(f"Area filter: bounding box {BBOX} (no EEZ polygon found in data/external)")


def in_area(df):
    box = (df["lat"].between(BBOX["lat_min"], BBOX["lat_max"])
           & df["lon"].between(BBOX["lon_min"], BBOX["lon_max"]))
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


# ------------------------------------------------------------------ read files
line("1. READING MONTHLY SAR FILES")
files = sorted(SAR_DIR.glob("sar_vessel_detections_*.csv"))
if not files:
    raise SystemExit(f"No SAR files in {SAR_DIR}")
pat = re.compile(r"pipev(\d+)_(\d{6})\.csv$")       # monthly files only (YYYYMM)
versions, parts, seen_months = set(), [], {}
for f in files:
    m = pat.search(f.name)
    if not m:
        print(f"  SKIPPED {f.name} (not a monthly YYYYMM file - e.g. a single-day reissue)")
        continue
    ver, ym = f"v{m.group(1)}", m.group(2)
    if ym in seen_months:
        print(f"  SKIPPED {f.name} (month {ym} already loaded from {seen_months[ym]})")
        continue
    seen_months[ym] = f.name
    versions.add(ver)
    n_all, keep = 0, []
    for chunk in pd.read_csv(f, chunksize=200_000, low_memory=False):
        n_all += len(chunk)
        sub = chunk[in_area(chunk)]
        if len(sub):
            keep.append(sub)
    k = pd.concat(keep) if keep else pd.DataFrame()
    if len(k):
        k = k.assign(file_month=ym, pipeline=ver)
        parts.append(k)
    print(f"  {f.name:<48} global {n_all:>8,} | Kenya area {len(k):>5,}")
if len(versions) > 1:
    print(f"\n  WARNING: mixed pipeline versions {sorted(versions)}. Prefer one version for the "
          f"whole period so detections are comparable across years.")

sar = pd.concat(parts, ignore_index=True)
before = len(sar)
sar = sar.drop_duplicates(subset=["scene_id", "lat", "lon"])
if len(sar) < before:
    print(f"\n  Removed {before - len(sar):,} duplicate detections")
expected = pd.period_range("2021-01", "2025-12", freq="M").strftime("%Y%m")
missing = [m for m in expected if m not in seen_months]
print(f"\n  Months loaded: {len(seen_months)} of {len(expected)} (2021-01 to 2025-12)")
if missing:
    print(f"  MISSING months: {', '.join(missing)}")
by_ver = {}
for ym, fn in seen_months.items():
    by_ver.setdefault(pat.search(fn).group(1), []).append(ym)
for v, ms in sorted(by_ver.items()):
    print(f"  pipeline v{v}: {min(ms)} to {max(ms)} ({len(ms)} months)")
sar["timestamp"] = pd.to_datetime(sar["timestamp"].str.replace(" UTC", "", regex=False), utc=True)
sar["year"] = sar["timestamp"].dt.year
sar["month"] = sar["timestamp"].dt.strftime("%Y-%m")
sar["dark"] = sar["matched_category"].eq("unmatched")
sar.loc[sar["dark"], "mmsi"] = np.nan                     # weak candidates are not matches
sar["likely_fishing"] = sar["fishing_score"] >= LIKELY_FISHING
sar["split"] = np.where(sar["year"].isin(TEST_YEARS), "test",
                        np.where(sar["year"].isin(DEV_YEARS), "dev", "outside"))
sar.to_csv(PROCESSED / "sar_kenya_detections.csv", index=False)
print(f"\nSaved {len(sar):,} detections -> {PROCESSED / 'sar_kenya_detections.csv'}")

# ------------------------------------------------------------------ summaries
line("2. OVERVIEW")
print(f"Period covered: {sar['month'].min()} to {sar['month'].max()} "
      f"({sar['month'].nunique()} months)")
print(f"Satellite passes (distinct scenes): {sar['scene_id'].nunique():,}")
print(f"Longitude range imaged: {sar['lon'].min():.2f} to {sar['lon'].max():.2f} E "
      f"(EEZ reaches about 44.6 E - offshore coverage check)")
print("\nDetections by category:")
print(sar["matched_category"].value_counts().to_string())

cat = sar.groupby("dark").agg(n=("dark", "size"), median_length_m=("length_m", "median"),
                              likely_fishing_pct=("likely_fishing", "mean"))
cat["likely_fishing_pct"] = (100 * cat["likely_fishing_pct"]).round(1)
cat.index = cat.index.map({True: "Dark (no AIS)", False: "AIS-matched"})
print("\n", cat.round(1).to_string())

monthly = sar.groupby("month").agg(
    scenes=("scene_id", "nunique"), detections=("dark", "size"), dark=("dark", "sum"),
    dark_likely_fishing=("likely_fishing", lambda s: int((s & sar.loc[s.index, "dark"]).sum())))
monthly["dark_pct"] = (100 * monthly["dark"] / monthly["detections"]).round(1)
monthly["dark_per_scene"] = (monthly["dark"] / monthly["scenes"]).round(2)
monthly.to_csv(TABLES / "01b_sar_monthly_summary.csv")
print("\nMonthly summary (first 24 rows):")
print(monthly.head(24).to_string())

by_split = sar[sar["split"] != "outside"].groupby("split").agg(
    detections=("dark", "size"), dark=("dark", "sum"), scenes=("scene_id", "nunique"))
by_split["dark_per_scene"] = (by_split["dark"] / by_split["scenes"]).round(2)
print("\nBy split:\n", by_split.to_string())
yearly = sar.groupby("year").agg(scenes=("scene_id", "nunique"), detections=("dark", "size"),
                                 dark=("dark", "sum"), pipeline=("pipeline", lambda x: ",".join(sorted(set(x)))))
yearly["dark_pct"] = (100 * yearly["dark"] / yearly["detections"]).round(1)
yearly["dark_per_scene"] = (yearly["dark"] / yearly["scenes"]).round(2)
print("\nBy year (watch for a jump where the pipeline version changes):\n", yearly.to_string())
yearly.to_csv(TABLES / "01b_sar_yearly_summary.csv")

# ------------------------------------------------------------------ vessel-level
line("3. AIS-MATCHED RADAR SIGHTINGS PER VESSEL")
mt = sar[~sar["dark"] & sar["mmsi"].notna()].copy()
mt["mmsi"] = mt["mmsi"].astype("int64").astype(str)


def to_mmsi(series):
    v = pd.to_numeric(series, errors="coerce")
    return v.where(v > 0).astype("Int64").astype(str).replace("<NA>", np.nan)


def mmsi_to_vessel_id(split):
    """MMSI -> GFW vessel_id pairs from the processed event files and feature table."""
    pairs = []
    srcs = sorted(PROCESSED.glob(f"*_{split}.csv")) + [FEATURES / f"vessel_features_{split}.csv"]
    for p in srcs:
        if not p.exists() or p.name.startswith("sar_"):
            continue
        head = pd.read_csv(p, nrows=0).columns
        mcols = [c for c in ("vessel_ssvid", "ssvid", "mmsi") if c in head]
        if "vessel_id" not in head or not mcols:
            continue
        df = pd.read_csv(p, usecols=["vessel_id"] + mcols, low_memory=False)
        for c in mcols:
            pairs.append(pd.DataFrame({"mmsi": to_mmsi(df[c]),
                                       "vessel_id": df["vessel_id"].astype(str)}))
    if not pairs:
        return pd.DataFrame(columns=["mmsi", "vessel_id"])
    return pd.concat(pairs).dropna().drop_duplicates()


for split in ("dev", "test"):
    s = mt[mt["split"] == split]
    vc = s.groupby("mmsi").agg(sar_sightings=("scene_id", "nunique"),
                               sar_months=("month", "nunique"),
                               sar_median_length_m=("length_m", "median")).reset_index()
    if not len(vc):
        print(f"  {split}: 0 vessels seen by radar")
        continue
    lut = mmsi_to_vessel_id(split)
    vc = vc.merge(lut, on="mmsi", how="left")
    vc.to_csv(FEATURES / f"sar_vessel_counts_{split}.csv", index=False)
    msg = f"  {split}: {vc['mmsi'].nunique()} vessels seen by radar"
    fpath = FEATURES / f"vessel_features_{split}.csv"
    if fpath.exists():
        fids = set(pd.read_csv(fpath, usecols=["vessel_id"])["vessel_id"].astype(str))
        hit = vc[vc["vessel_id"].isin(fids)]
        msg += (f" | linked to a GFW vessel_id: {vc.dropna(subset=['vessel_id'])['mmsi'].nunique()}"
                f" | in {fpath.name}: {hit['mmsi'].nunique()}"
                f" (MMSI lookup built from {lut['mmsi'].nunique():,} MMSIs in {split} files)")
    print(msg)
    unl = vc[vc["vessel_id"].isna()]
    if len(unl):
        print(f"    Not in any {split} event file: {unl['mmsi'].nunique()} MMSIs "
              f"(seen by radar but no gap/loitering/port/encounter/fishing event in the EEZ)")

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": C_MUTED, "xtick.color": C_MUTED, "ytick.color": C_MUTED})
fig, ax = plt.subplots(figsize=(9, 3.8), dpi=200)
x = np.arange(len(monthly))
ax.bar(x, monthly["detections"] - monthly["dark"], color=C_MATCHED, label="AIS-matched",
       edgecolor="white", linewidth=0.5)
ax.bar(x, monthly["dark"], bottom=monthly["detections"] - monthly["dark"], color=C_DARK,
       label="Dark (no AIS match)", edgecolor="white", linewidth=0.5)
step = max(1, len(x) // 12)
ax.set_xticks(x[::step], monthly.index[::step], rotation=45, ha="right")
ax.set_ylabel("Vessel detections")
ax.set_title("Sentinel-1 vessel detections in the Kenya study area, by month", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", color=C_GRID, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIGS / "01b_sar_monthly.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 6), dpi=200)
mm = sar[~sar["dark"]]
dd = sar[sar["dark"]]
ax.scatter(mm["lon"], mm["lat"], s=6, color=C_MATCHED, alpha=0.5, label=f"AIS-matched ({len(mm):,})",
           linewidths=0)
ax.scatter(dd["lon"], dd["lat"], s=14, color=C_DARK, edgecolor="white", linewidth=0.4,
           label=f"Dark ({len(dd):,})")
for p in poly_paths:
    v = p.vertices
    ax.plot(v[:, 0], v[:, 1], color=C_MUTED, lw=0.8)
ax.set_xlim(BBOX["lon_min"], BBOX["lon_max"])
ax.set_ylim(BBOX["lat_min"], BBOX["lat_max"])
ax.set_aspect("equal")
ax.set_xlabel("Longitude (E)")
ax.set_ylabel("Latitude")
ax.set_title("SAR vessel detections, Kenya study area", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(color=C_GRID, lw=0.5)
fig.tight_layout()
fig.savefig(FIGS / "01b_sar_map.png")
plt.close(fig)
print(f"\nFigures saved to {FIGS}")
print("Done.")
