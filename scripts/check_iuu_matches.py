"""
check_iuu_matches.py
Checks how many vessels carry genuine RFMO IUU-list matches, to decide
whether the P-vs-U matched design is viable.

Place in: C:\\Users\\Mine\\Documents\\iuu_kenya\\scripts\\
Run from project root:
    python scripts\\check_iuu_matches.py > outputs\\iuu_match_check.txt
    type outputs\\iuu_match_check.txt
"""
import ast
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
PROCESSED = BASE / "data" / "processed"
RAW = BASE / "data" / "raw"

IUU_KEYWORDS = ["iuu", "blacklist", "black list", "illegal"]


def parse(v):
    """Parse a nested JSON / Python-literal string; return the raw value if it can't be parsed."""
    if pd.isna(v):
        return None
    s = str(v)
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(s)
        except Exception:
            pass
    return s


def has_iuu(v):
    return any(k in str(v).lower() for k in IUU_KEYWORDS)


# ---------- 1. Event files with vessel_public_authorizations ----------
files = sorted(PROCESSED.glob("*_dev.csv")) + sorted(PROCESSED.glob("*_test.csv"))
for f in files:
    df = pd.read_csv(f, low_memory=False)
    if "vessel_public_authorizations" not in df.columns:
        continue
    col = df["vessel_public_authorizations"]
    id_col = "vessel_ssvid" if "vessel_ssvid" in df.columns else "vessel_id"

    print("=" * 70)
    print(f"FILE: {f.name}  ({len(df):,} rows)")
    print(f"  non-null authorisations : {col.notna().sum():,}")
    print(f"  distinct values         : {col.dropna().astype(str).nunique():,}")

    print("  Sample values (first 10 distinct):")
    for v in col.dropna().astype(str).unique()[:10]:
        print("   ", repr(v[:200]))

    iuu_rows = df[col.apply(has_iuu)]
    print(f"  rows mentioning IUU     : {len(iuu_rows):,}")
    print(f"  UNIQUE VESSELS with IUU : {iuu_rows[id_col].nunique():,}  (by {id_col})")

    # Which RFMOs appear, and whether any entry flags an IUU listing
    rfmos = {}
    for v in col.dropna():
        p = parse(v)
        if isinstance(p, list):
            for item in p:
                if isinstance(item, dict):
                    key = item.get("rfmo") or item.get("source") or str(item)[:40]
                    rfmos[key] = rfmos.get(key, 0) + 1
    if rfmos:
        print("  RFMO / source counts:")
        for k, n in sorted(rfmos.items(), key=lambda x: -x[1]):
            print(f"    {str(k):<30} {n:,}")

# ---------- 2. Vessel identity file ----------
vid = RAW / "vessel_identity.csv"
if vid.exists():
    dfv = pd.read_csv(vid, low_memory=False)
    print("=" * 70)
    print(f"FILE: vessel_identity.csv  ({len(dfv):,} rows)")
    for c in dfv.columns:
        hits = dfv[c].apply(has_iuu).sum()
        if hits:
            print(f"  column '{c}': {hits:,} rows mention IUU")
    if "registry_public_authorizations" in dfv.columns:
        print("  Sample registry_public_authorizations:")
        for v in dfv["registry_public_authorizations"].dropna().astype(str).unique()[:5]:
            print("   ", repr(v[:200]))

print("=" * 70)
print("Done.")
