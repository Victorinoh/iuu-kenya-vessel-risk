"""
05c_diagnose_rav.py
Diagnoses why vessels were flagged by 05c: incomplete RAV export, flag/ID
mismatch, or missing authorisation dates. Changes nothing.

Run from project root:
    python scripts\\05c_diagnose_rav.py > outputs\\05c_diagnose.txt
    type outputs\\05c_diagnose.txt
"""
import re
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
EXTERNAL = BASE / "data" / "external"
FEATURES = BASE / "data" / "features"
RAW = BASE / "data" / "raw"

CHECK_NAMES = ["SANT YAGO", "MONTERAIOLA", "ALBACORA CARIBE", "INCROYABLE", "HE FENG YU"]
# add every standard-confidence vessel flagged by 05c automatically
_lab = FEATURES / "rav_labels.csv"
if _lab.exists():
    _l = pd.read_csv(_lab, dtype=str).fillna("")
    _l = _l[_l["confidence"].str.contains("standard")]
    for _n in _l["vessel_name"]:
        _n = re.sub(r"\s+\d+$", "", str(_n)).strip()      # drop trailing hull numbers for a wider search
        if _n and _n.upper() not in ("NONE", "NAN") and _n.upper() not in CHECK_NAMES:
            CHECK_NAMES.append(_n.upper())


def key(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


# ---- RAV export --------------------------------------------------------
frames = []
for f in sorted(p for p in EXTERNAL.glob("*.xls*") if "rav" in p.name.lower()):
    for sn, df in pd.read_excel(f, dtype=str, sheet_name=None).items():
        if any("imo" in str(c).lower() for c in df.columns):
            frames.append(df)
rav = pd.concat(frames, ignore_index=True).drop_duplicates()
print("=" * 80 + "\n1. IS THE RAV EXPORT COMPLETE?\n" + "=" * 80)
print(f"Rows: {len(rav):,}")
fc = rav["Flag State"].astype(str).value_counts()
print("All flags in export:")
print(fc.to_string())
for f in ("TWN", "CHN", "SYC", "SEN", "ESP", "FRA", "KEN", "MUS", "TZA", "OMN"):
    print(f"   {f}: {int(fc.get(f, 0)):,}")
if "RAV/external" in rav.columns:
    print("\nRAV/external:", rav["RAV/external"].value_counts().to_dict())
for c in ("From", "To"):
    if c in rav.columns:
        print(f"'{c}' filled: {rav[c].notna().sum():,} | sample values: "
              f"{rav[c].dropna().astype(str).head(5).tolist()}")

# ---- look up flagged vessels ---------------------------------------------
print("\n" + "=" * 80 + "\n2. WHERE ARE THE FLAGGED VESSELS IN THE RAV EXPORT?\n" + "=" * 80)
rav["_k"] = rav["Name"].map(key)
show = [c for c in ("Name", "Flag State", "IMO", "IRCS", "RAV/external", "Gears", "From", "To",
                    "Last Updated") if c in rav.columns]
fe = pd.read_csv(RAW / "fishing_effort.csv", dtype=str, low_memory=False)
fe["_k"] = fe["ship_name"].map(key)
for nm in CHECK_NAMES:
    k = key(nm)
    hits = rav[rav["_k"].str.contains(k, na=False)]
    g = fe[fe["_k"].str.contains(k, na=False)][["ship_name", "flag", "mmsi", "imo", "call_sign"]]
    print(f"\n--- {nm} ---")
    print("  GFW fishing data:", g.drop_duplicates().head(3).to_dict("records") if len(g) else "not found")
    if len(hits):
        print(f"  RAV: {len(hits)} record(s) under ANY flag (look for reflagging / other names):")
        print(hits[show].head(6).to_string(index=False))
    else:
        print("  RAV: NOT FOUND in export")
print("\nDone.")
