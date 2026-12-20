"""
03f_check_fishing_link.py
Run after 03_data_preparation.py (with the corrected Kenya fishing effort installed).
Checks that the fishing-effort vessels are now the SAME vessels as those in the event data,
so fishing features attach to vessels that also have gaps, loitering, encounters or port visits.

Run from project root:
    python scripts\\03f_check_fishing_link.py > outputs\\03f_log.txt
    type outputs\\03f_log.txt
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
for split in ("dev", "test"):
    f = pd.read_csv(PROC / f"fishing_{split}.csv", dtype={"vessel_id": str}, low_memory=False)
    fid = set(f["vessel_id"].dropna())
    fmm = set(pd.to_numeric(f.get("mmsi"), errors="coerce").dropna().astype("int64").astype(str))
    ids, mms = set(), set()
    for stem in ("gaps", "loitering", "encounters", "port_visits"):
        d = pd.read_csv(PROC / f"{stem}_{split}.csv", usecols=["vessel_id", "vessel_ssvid"], dtype=str)
        ids |= set(d["vessel_id"].dropna())
        mms |= set(d["vessel_ssvid"].dropna().str.replace(r"\.0$", "", regex=True))
    print(f"{split.upper()}: fishing rows {len(f):,} | fishing vessels {len(fid)}")
    print(f"   same vessel_id found in events: {len(fid & ids)} of {len(fid)}")
    print(f"   same MMSI found in events:      {len(fmm & mms)} of {len(fmm)}")
    print(f"   hours: {f['hours'].sum():,.0f} | years: {sorted(f['year'].dropna().astype(int).unique().tolist())}")
if (PROC / "vessel_split_map.csv").exists():
    smap = pd.read_csv(PROC / "vessel_split_map.csv", dtype={"vessel_id": str})
    print(f"\nSplit map: dev {(smap['split'] == 'dev').sum():,} | test {(smap['split'] == 'test').sum():,}")
print("If 'same vessel_id' is much lower than 'same MMSI', paste this log before running 04.")
print("Done.")
