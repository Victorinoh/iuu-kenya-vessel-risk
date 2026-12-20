"""
inspect_iuu_registry.py
Follow-up to check_iuu_matches.py.

Looks at the 29 vessel_identity rows whose registry_info mentions IUU,
shows exactly what the IUU reference is, pulls out MMSI / vessel IDs,
and checks how many of those vessels exist in the dev and test feature sets.

Place in: C:\\Users\\Mine\\Documents\\iuu_kenya\\scripts\\
Run from project root:
    python scripts\\inspect_iuu_registry.py > outputs\\iuu_registry_inspect.txt
    type outputs\\iuu_registry_inspect.txt

Output file: data/features/iuu_positive_candidates.csv
"""
import re
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
FEATURES = BASE / "data" / "features"

KEYWORDS = re.compile(r"iuu|blacklist|black list|illegal", re.IGNORECASE)
TEXT_COLS = ["registry_info", "registry_public_authorizations", "self_reported_info",
             "combined_sources_info", "registry_owners"]

RE_SSVID = re.compile(r"'ssvid':\s*'(\d+)'")
RE_VID = re.compile(r"'(?:id|vessel_id|vesselId)':\s*'([0-9a-f]{6,}[0-9a-f\-]*)'")
RE_IMO = re.compile(r"'imo':\s*'(\d{7})'")
RE_NAME = re.compile(r"'shipname':\s*'([^']*)'")
RE_FLAG = re.compile(r"'flag':\s*'([A-Z]{3})'")
RE_SOURCE = re.compile(r"'source_code':\s*\[([^\]]*)\]")


def uniq(pattern, text):
    return sorted(set(pattern.findall(text)))


def contexts(text, width=120, max_n=3):
    out = []
    for m in KEYWORDS.finditer(text):
        s, e = max(0, m.start() - width), min(len(text), m.end() + width)
        out.append("..." + text[s:e].replace("\n", " ") + "...")
        if len(out) >= max_n:
            break
    return out


# ---------------- 1. Find IUU-flagged rows ----------------
dfv = pd.read_csv(RAW / "vessel_identity.csv", low_memory=False)
cols = [c for c in TEXT_COLS if c in dfv.columns]
dfv["_all"] = dfv[cols].astype(str).agg(" | ".join, axis=1)
hits = dfv[dfv["_all"].str.contains(KEYWORDS)].copy()

print("=" * 80)
print(f"vessel_identity.csv rows mentioning IUU: {len(hits)} of {len(dfv):,}")
print("=" * 80)

# Which source codes carry the IUU reference?
iuu_sources = {}
for txt in hits["_all"]:
    for grp in RE_SOURCE.findall(txt):
        if KEYWORDS.search(grp):
            iuu_sources[grp.strip()] = iuu_sources.get(grp.strip(), 0) + 1
print("\nSource codes containing IUU:")
for k, n in sorted(iuu_sources.items(), key=lambda x: -x[1]):
    print(f"   {k:<50} {n}")

records = []
for i, (_, row) in enumerate(hits.iterrows(), 1):
    txt = row["_all"]
    rec = {
        "ssvid": ";".join(uniq(RE_SSVID, txt)),
        "vessel_ids": ";".join(uniq(RE_VID, txt)),
        "imo": ";".join(uniq(RE_IMO, txt)),
        "shipname": ";".join(uniq(RE_NAME, txt))[:80],
        "flag": ";".join(uniq(RE_FLAG, txt)),
        "iuu_in_cols": ";".join(c for c in cols if KEYWORDS.search(str(row[c]))),
    }
    records.append(rec)
    print(f"\n--- [{i}] MMSI {rec['ssvid'] or '?'} | {rec['shipname'] or '?'} | "
          f"flag {rec['flag'] or '?'} | IMO {rec['imo'] or '-'}")
    print(f"    IUU found in: {rec['iuu_in_cols']}")
    for c in contexts(txt, max_n=2):
        print(f"    {c[:260]}")

cand = pd.DataFrame(records)

# ---------------- 2. Match to dev / test populations ----------------
def id_values(path):
    """Collect every value from id-like columns (ssvid / mmsi / vessel_id)."""
    if not path.exists():
        return set(), []
    head = pd.read_csv(path, nrows=0).columns
    id_cols = [c for c in head if any(k in c.lower() for k in ("ssvid", "mmsi", "vessel_id"))]
    if not id_cols:
        return set(), []
    df = pd.read_csv(path, usecols=id_cols, dtype=str, low_memory=False)
    vals = set()
    for c in id_cols:
        vals |= set(df[c].dropna().str.replace(r"\.0$", "", regex=True))
    return vals, id_cols


def any_match(cell, pool):
    return any(v in pool for v in str(cell).split(";") if v)


targets = {
    "dev_features": FEATURES / "vessel_features_dev.csv",
    "test_features": FEATURES / "vessel_features_test.csv",
    "split_map": PROCESSED / "vessel_split_map.csv",
}
print("\n" + "=" * 80)
print("MATCHING IUU CANDIDATES TO MODELLING POPULATIONS")
print("=" * 80)
for name, path in targets.items():
    pool, id_cols = id_values(path)
    if not pool:
        print(f"{name:<14}: file missing or no id columns")
        continue
    cand[f"in_{name}"] = cand.apply(
        lambda r: any_match(r["ssvid"], pool) or any_match(r["vessel_ids"], pool), axis=1)
    print(f"{name:<14}: {int(cand[f'in_{name}'].sum())} of {len(cand)} matched "
          f"(id cols used: {id_cols})")

out = FEATURES / "iuu_positive_candidates.csv"
cand.to_csv(out, index=False)
print(f"\nSaved: {out}")
print("Done.")
