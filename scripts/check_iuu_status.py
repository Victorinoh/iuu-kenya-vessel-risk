"""
check_iuu_status.py
Reads the actual VALUE of iuu_status and has_compliance_info in
vessel_identity.csv (the previous keyword search matched the field
NAME 'iuu_status', whose value may be None).

Place in: C:\\Users\\Mine\\Documents\\iuu_kenya\\scripts\\
Run from project root:
    python scripts\\check_iuu_status.py > outputs\\iuu_status_check.txt
    type outputs\\iuu_status_check.txt

Output: data/features/iuu_confirmed_positives.csv (only vessels with a non-null IUU status)
"""
import re
from collections import Counter
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
FEATURES = BASE / "data" / "features"

RE_IUU_BLOCK = re.compile(r"'iuu_status':\s*\{([^}]*)\}")
RE_VALUE = re.compile(r"'value':\s*('[^']*'|None|True|False)")
RE_DFROM = re.compile(r"'dateFrom':\s*(datetime\.datetime\([^)]*\)|'[^']*'|None)")
RE_DTO = re.compile(r"'dateTo':\s*(datetime\.datetime\([^)]*\)|'[^']*'|None)")
RE_COMPL = re.compile(r"'has_compliance_info':\s*('[^']*'|None|True|False)")
RE_SRC = re.compile(r"'registry_source':\s*'([^']*)'")
RE_SSVID = re.compile(r"'ssvid':\s*'(\d+)'")
RE_VID = re.compile(r"'(?:id|vessel_id|vesselId)':\s*'([0-9a-f]{6,}[0-9a-f\-]*)'")
RE_IMO = re.compile(r"'imo':\s*'(\d{7})'")
RE_FLAG = re.compile(r"'flag':\s*'([A-Z]{3})'")
RE_NAME = re.compile(r"'shipname':\s*'([^']*)'")

dfv = pd.read_csv(RAW / "vessel_identity.csv", low_memory=False)
text_cols = [c for c in dfv.columns if dfv[c].dtype == object]
dfv["_all"] = dfv[text_cols].astype(str).agg(" | ".join, axis=1)

iuu_values, compl_values, sources = Counter(), Counter(), Counter()
confirmed, compliance_rows = [], []

for idx, txt in dfv["_all"].items():
    blocks = RE_IUU_BLOCK.findall(txt)
    vals = [RE_VALUE.search(b).group(1) if RE_VALUE.search(b) else "MISSING" for b in blocks]
    for v in vals:
        iuu_values[v] += 1
    comp = RE_COMPL.findall(txt)
    for c in comp:
        compl_values[c] += 1
    for s in set(RE_SRC.findall(txt)):
        sources[s] += 1

    ident = {
        "row": idx,
        "ssvid": ";".join(sorted(set(RE_SSVID.findall(txt)))),
        "vessel_ids": ";".join(sorted(set(RE_VID.findall(txt)))),
        "imo": ";".join(sorted(set(RE_IMO.findall(txt)))),
        "flag": ";".join(sorted(set(RE_FLAG.findall(txt)))),
        "shipname": ";".join(sorted(set(RE_NAME.findall(txt))))[:80],
    }
    non_null = [(b, v) for b, v in zip(blocks, vals) if v not in ("None", "MISSING")]
    if non_null:
        b, v = non_null[0]
        ident.update({
            "iuu_value": v,
            "iuu_date_from": (RE_DFROM.search(b).group(1) if RE_DFROM.search(b) else ""),
            "iuu_date_to": (RE_DTO.search(b).group(1) if RE_DTO.search(b) else ""),
        })
        confirmed.append(ident)
    if any(c not in ("None", "False") for c in comp):
        ident2 = dict(ident)
        ident2["has_compliance_info"] = ";".join(sorted(set(comp)))
        compliance_rows.append(ident2)

print("=" * 80)
print(f"vessel_identity.csv: {len(dfv):,} vessels")
print("=" * 80)
print("\nRegistry sources (vessels citing each):")
for k, n in sources.most_common():
    print(f"   {k:<30} {n:,}")
print("\niuu_status 'value' across all registry records:")
for k, n in iuu_values.most_common():
    print(f"   {k:<30} {n:,}")
print("\nhas_compliance_info values across all registry records:")
for k, n in compl_values.most_common():
    print(f"   {k:<30} {n:,}")

print("\n" + "=" * 80)
print(f"VESSELS WITH A NON-NULL IUU STATUS: {len(confirmed)}")
print("=" * 80)
for r in confirmed:
    print(f"  MMSI {r['ssvid'] or '?'} | {r['shipname'] or '?'} | flag {r['flag'] or '?'} | "
          f"IMO {r['imo'] or '-'} | status {r['iuu_value']} | from {r['iuu_date_from'][:40]}")

print(f"\nVESSELS WITH has_compliance_info TRUE / NON-NULL: {len(compliance_rows)}")
for r in compliance_rows[:40]:
    print(f"  MMSI {r['ssvid'] or '?'} | {r['shipname'] or '?'} | flag {r['flag'] or '?'} | "
          f"compliance {r['has_compliance_info']}")


# ---------- Match to modelling populations ----------
def id_pool(path):
    if not path.exists():
        return set()
    cols = [c for c in pd.read_csv(path, nrows=0).columns
            if any(k in c.lower() for k in ("ssvid", "mmsi", "vessel_id"))]
    if not cols:
        return set()
    df = pd.read_csv(path, usecols=cols, dtype=str, low_memory=False)
    pool = set()
    for c in cols:
        pool |= set(df[c].dropna().str.replace(r"\.0$", "", regex=True))
    return pool


def matched(r, pool):
    ids = (r["ssvid"] + ";" + r["vessel_ids"]).split(";")
    return any(i and i in pool for i in ids)


if confirmed or compliance_rows:
    dev = id_pool(FEATURES / "vessel_features_dev.csv")
    test = id_pool(FEATURES / "vessel_features_test.csv")
    for label, rows in (("IUU-status", confirmed), ("compliance", compliance_rows)):
        if rows:
            d = sum(matched(r, dev) for r in rows)
            t = sum(matched(r, test) for r in rows)
            print(f"\n{label} vessels in dev: {d}  |  in test: {t}")
            for r in rows:
                r["in_dev"], r["in_test"] = matched(r, dev), matched(r, test)

if confirmed:
    out = FEATURES / "iuu_confirmed_positives.csv"
    pd.DataFrame(confirmed).to_csv(out, index=False)
    print(f"\nSaved: {out}")
if compliance_rows:
    out = FEATURES / "compliance_flag_vessels.csv"
    pd.DataFrame(compliance_rows).to_csv(out, index=False)
    print(f"Saved: {out}")
print("Done.")
