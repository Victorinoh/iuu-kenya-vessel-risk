"""
00d_clip_viirs_zips.py
Cuts EOG's GLOBAL monthly VBD zip files (about 1.4 GB each) down to Kenya's waters,
without unzipping them to disk. The small Kenya files go to data/raw/viirs/, where
01c_viirs_detections.py reads them. After a zip is processed you can delete it.

Usage (from project root):
    python scripts\\00d_clip_viirs_zips.py "C:\\Users\\Mine\\Downloads"
    (the folder that holds VBD_*_global-saa_*.zip or daily VBD_*.csv.gz files; default = Downloads)

Re-running skips zips that were already processed.
"""
import gzip
import re
import io
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "raw" / "viirs"
OUT.mkdir(parents=True, exist_ok=True)
DONE_LOG = OUT / "_processed_zips.txt"
# Kenya EEZ box with a small margin (01c applies the exact EEZ polygon later)
BOX = {"lat_min": -5.5, "lat_max": -1.0, "lon_min": 38.5, "lon_max": 45.5}

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads"
zips = sorted(src.glob("VBD_*.zip"))
dailies = [f for f in sorted(src.glob("VBD_*_d*.csv.gz")) + sorted(src.glob("VBD_*_d*.csv"))
           if not re.search(r"\(\d+\)", f.name)]          # skip browser duplicates like "... (1).csv.gz"
done = set(DONE_LOG.read_text().split()) if DONE_LOG.exists() else set()
if "--redo" in sys.argv:
    done = set()
print(f"Folder: {src} | monthly zips: {len(zips)} | daily files: {len(dailies)} | already processed: "
      f"{len(done & {z.name for z in zips + dailies})}")
if not zips and not dailies:
    raise SystemExit("No VBD_*.zip or VBD_*.csv.gz files found - give the folder path as in the usage line.")


def find(cols, key):
    for c in cols:
        if c.lower() == key.lower():
            return c
    return next((c for c in cols if key.split("_")[0].lower() in c.lower()), None)


import bz2
import lzma
import tarfile

DATA_EXT = (".csv", ".txt")
WRAP = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}


def base_ext(name):
    """Name without a compression suffix (original case kept), plus the suffix; tests use .lower()."""
    for w in WRAP:
        if name.lower().endswith(w):
            return name[: -len(w)], w
    return name, ""


def clip_stream(fileobj, name):
    """Filter one nightly CSV stream to the Kenya box and write it to OUT."""
    parts, cols = [], []
    for chunk in pd.read_csv(io.TextIOWrapper(fileobj, encoding="utf-8", errors="ignore"),
                             chunksize=200_000, low_memory=False):
        cols = list(chunk.columns)
        la, lo = find(chunk.columns, "Lat_DNB"), find(chunk.columns, "Lon_DNB")
        if la is None or lo is None:
            print(f"     {name}: no latitude/longitude columns - columns are {cols[:12]}")
            return 0
        lat = pd.to_numeric(chunk[la], errors="coerce")
        lon = pd.to_numeric(chunk[lo], errors="coerce")
        sel = lat.between(BOX["lat_min"], BOX["lat_max"]) & lon.between(BOX["lon_min"], BOX["lon_max"])
        if sel.any():
            parts.append(chunk[sel])
    stem = Path(base_ext(name)[0]).name
    stem = re.sub(r"\.(csv|txt)(\.zip)?$", "", stem, flags=re.I)
    out = OUT / (stem + ".csv")
    d = pd.concat(parts) if parts else pd.DataFrame(columns=cols)
    d.to_csv(out, index=False)
    return len(d)


def walk_zip(zf, stats, depth=0):
    for m in zf.namelist():
        if m.endswith("/"):
            continue
        b, w = base_ext(m)
        if b.lower().endswith(".zip") and not w:                         # nested zip
            with zf.open(m) as raw, zipfile.ZipFile(io.BytesIO(raw.read())) as inner:
                walk_zip(inner, stats, depth + 1)
        elif b.lower().endswith((".tar", ".tgz")) or m.lower().endswith((".tar.gz", ".tgz")):
            with zf.open(m) as raw, tarfile.open(fileobj=io.BytesIO(raw.read())) as tf:
                for ti in tf.getmembers():
                    if ti.isfile() and base_ext(ti.name)[0].lower().endswith(DATA_EXT):
                        f = tf.extractfile(ti)
                        bw = base_ext(ti.name)[1]
                        stats["kept"] += clip_stream(WRAP[bw](f) if bw else f, ti.name)
                        stats["files"] += 1
        elif b.lower().endswith(DATA_EXT):
            raw = zf.open(m)
            stats["kept"] += clip_stream(WRAP[w](raw) if w else raw, m)
            stats["files"] += 1
        else:
            stats["other"].append(m)


for z in zips:
    if z.name in done:
        continue
    t0 = time.time()
    stats = {"files": 0, "kept": 0, "other": []}
    try:
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            print(f"  {z.name}: {len(names)} item(s) inside, e.g. {names[:3]}")
            walk_zip(zf, stats)
    except zipfile.BadZipFile:
        print(f"  {z.name}: damaged or incomplete download - download it again")
        continue
    if stats["files"] == 0:
        print(f"     No readable nightly files. Unrecognised items: {stats['other'][:5]}"
              "\n     -> paste this line so the script can be adjusted (zip NOT marked as done)")
        continue
    with open(DONE_LOG, "a") as f:
        f.write(z.name + "\n")
    print(f"     {stats['files']} nightly files, {stats['kept']:,} detections kept near Kenya "
          f"({time.time() - t0:.0f}s) -> you can now delete this zip")
# ---- loose daily files (final/daily/VBD_*_global-saa_noaa_ops_v23.csv.gz) ----
if dailies:
    t0, kept, n = time.time(), 0, 0
    for f in dailies:
        if f.name in done:
            continue
        try:
            opener = gzip.open if f.name.lower().endswith(".gz") else open
            with opener(f, "rb") as g:
                kept += clip_stream(g, f.name)
        except (OSError, EOFError) as e:
            print(f"  {f.name}: unreadable ({e}) - download it again")
            continue
        with open(DONE_LOG, "a") as lg:
            lg.write(f.name + "\n")
        n += 1
    print(f"  Daily files: {n:,} processed, {kept:,} detections kept near Kenya ({time.time() - t0:.0f}s)"
          " -> the global daily files can now be deleted")
print(f"\nKenya files are in {OUT}")
print("Next: python scripts\\01c_viirs_detections.py > outputs\\01c_log.txt")
