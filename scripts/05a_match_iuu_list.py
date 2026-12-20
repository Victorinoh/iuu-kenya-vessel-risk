"""
05a_match_iuu_list.py
Builds INDEPENDENT positive labels by matching the published Combined IUU
Vessel List (TMT, iuu-vessels.org) against every vessel in the project.

Why: GFW returned iuu_status = None for all 1,056 identity records, so
positives must come from an external, feature-independent source.

Input : data/external/<the downloaded IUU list .xlsx>   (any file name with 'iuu')
Output: data/features/iuu_list_matches.csv            (every match, with tier)
        data/features/iuu_positive_labels.csv         (Tier A/B vessels -> label P)

Match tiers
  A  IMO or MMSI match                       -> strong, use as positive
  B  Call sign + normalised name match       -> strong, use as positive
  C  Normalised name only                    -> weak, MANUAL REVIEW, not used

Place in: C:\\Users\\Mine\\Documents\\iuu_kenya\\scripts\\
Needs   : pip install openpyxl
Run     : python scripts\\05a_match_iuu_list.py > outputs\\iuu_list_match.txt
          type outputs\\iuu_list_match.txt
"""
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
FEATURES = BASE / "data" / "features"
EXTERNAL = BASE / "data" / "external"

SPLIT = re.compile(r"[;,/|\n]+")


def norm_name(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    s = re.sub(r"\b(FV|F V|MV|M V|NO)\b", " ", s)
    return re.sub(r"\s+", "", s)


def norm_digits(s, length=None):
    d = re.sub(r"\D", "", str(s).replace(".0", ""))
    if length and len(d) != length:
        return ""
    return d


def norm_call(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def multi(v):
    if pd.isna(v):
        return []
    return [p.strip() for p in SPLIT.split(str(v)) if p.strip() and p.strip().lower() != "nan"]


# ============================================================
# 1. Load the IUU list (auto-detect header row and columns)
# ============================================================
files = sorted([p for p in EXTERNAL.glob("*.xls*") if "iuu" in p.name.lower()])
if not files:
    sys.exit(f"No IUU list found. Save the downloaded Excel into {EXTERNAL} "
             f"with 'iuu' in the file name.")
src = files[-1]
print("=" * 80)
print(f"IUU list file: {src.name}")

sheets = pd.read_excel(src, header=None, dtype=str, sheet_name=None)
print("Sheets in workbook:")
for sn, df in sheets.items():
    print(f"   '{sn}': {df.shape[0]:,} rows x {df.shape[1]} cols")

# Pick the sheet + row that holds the header (a row containing 'IMO');
# if several sheets qualify, take the largest.
best = None
for sn, df in sheets.items():
    for i in range(min(30, len(df))):
        if df.iloc[i].astype(str).str.contains(r"\bIMO\b", case=False, regex=True).any():
            if best is None or len(df) > len(sheets[best[0]]):
                best = (sn, i)
            break

if best is None:
    print("\n!!! No sheet has an 'IMO' header. First 8 rows of each sheet for diagnosis:")
    for sn, df in sheets.items():
        print(f"\n--- Sheet '{sn}' ---")
        print(df.head(8).to_string(max_colwidth=25))
    sys.exit("Share this output so the reader can be adapted.")

sheet_name, hdr_row = best
df = sheets[sheet_name]
iuu = df.iloc[hdr_row + 1:].copy()
iuu.columns = [str(c).strip() if pd.notna(c) else f"col_{j}"
               for j, c in enumerate(df.iloc[hdr_row])]
iuu = iuu.dropna(how="all").reset_index(drop=True)
print(f"\nUsing sheet '{sheet_name}' | header row: {hdr_row} | entries: {len(iuu):,}")
print(f"Columns: {list(iuu.columns)}")


def cols_like(*keys, exclude=()):
    return [c for c in iuu.columns
            if any(k in c.lower() for k in keys) and not any(x in c.lower() for x in exclude)]


c_imo = cols_like("imo")
c_mmsi = cols_like("mmsi")
c_call = cols_like("call", "ircs", "radio")
c_name = cols_like("name", exclude=("owner", "operator", "company", "rfmo", "master"))
c_flag = cols_like("flag")
c_list = cols_like("rfmo", "listed by", "list", "organisation", "organization")
print(f"Detected -> IMO {c_imo} | MMSI {c_mmsi} | call {c_call} | name {c_name} | "
      f"flag {c_flag} | listing body {c_list}")

entries = []
for i, r in iuu.iterrows():
    e = {
        "iuu_row": i,
        "iuu_name": "; ".join(multi(r[c_name[0]])) if c_name else "",
        "iuu_flag": "; ".join(sum((multi(r[c]) for c in c_flag), [])),
        "iuu_listed_by": "; ".join(sum((multi(r[c]) for c in c_list), []))[:120],
        "imos": {norm_digits(v, 7) for c in c_imo for v in multi(r[c])} - {""},
        "mmsis": {norm_digits(v, 9) for c in c_mmsi for v in multi(r[c])} - {""},
        "calls": {norm_call(v) for c in c_call for v in multi(r[c])} - {""},
        "names": {norm_name(v) for c in c_name for v in multi(r[c])} - {""},
    }
    entries.append(e)
print(f"IUU entries with IMO: {sum(bool(e['imos']) for e in entries)} | "
      f"MMSI: {sum(bool(e['mmsis']) for e in entries)} | "
      f"call sign: {sum(bool(e['calls']) for e in entries)}")

# ============================================================
# 2. Build a vessel lookup from every project source
# ============================================================
lookup = []  # dicts: vessel_ids, mmsis, imos, calls, names, source

# 2a vessel_identity.csv (nested text)
RE = {k: re.compile(p) for k, p in {
    "ssvid": r"'ssvid':\s*'(\d+)'",
    "vid": r"'(?:id|vessel_id|vesselId)':\s*'([0-9a-f]{6,}[0-9a-f\-]*)'",
    "imo": r"'imo':\s*'(\d{7})'",
    "call": r"'callsign':\s*'([^']+)'",
    "name": r"'(?:shipname|n_shipname)':\s*'([^']+)'",
}.items()}
vid_path = RAW / "vessel_identity.csv"
if vid_path.exists():
    dv = pd.read_csv(vid_path, dtype=str, low_memory=False)
    for txt in dv.astype(str).agg(" | ".join, axis=1):
        lookup.append({
            "source": "vessel_identity",
            "vessel_ids": set(RE["vid"].findall(txt)),
            "mmsis": {norm_digits(x, 9) for x in RE["ssvid"].findall(txt)} - {""},
            "imos": set(RE["imo"].findall(txt)),
            "calls": {norm_call(x) for x in RE["call"].findall(txt)} - {""},
            "names": {norm_name(x) for x in RE["name"].findall(txt)} - {""},
        })

# 2b fishing_effort.csv (flat columns)
fe_path = RAW / "fishing_effort.csv"
if fe_path.exists():
    fe = pd.read_csv(fe_path, dtype=str, low_memory=False)
    keep = [c for c in ("vessel_id", "mmsi", "imo", "call_sign", "ship_name") if c in fe.columns]
    for _, r in fe[keep].drop_duplicates().iterrows():
        lookup.append({
            "source": "fishing_effort",
            "vessel_ids": {r.get("vessel_id")} - {None, "nan"},
            "mmsis": {norm_digits(r.get("mmsi", ""), 9)} - {""},
            "imos": {norm_digits(r.get("imo", ""), 7)} - {""},
            "calls": {norm_call(r.get("call_sign", ""))} - {"", "NAN"},
            "names": {norm_name(r.get("ship_name", ""))} - {"", "NAN"},
        })

# 2c processed event files (vessel names, if present)
for p in sorted(PROCESSED.glob("*_dev.csv")) + sorted(PROCESSED.glob("*_test.csv")):
    head = pd.read_csv(p, nrows=0).columns
    keep = [c for c in ("vessel_id", "vessel_ssvid", "vessel_name") if c in head]
    if "vessel_name" not in keep:
        continue
    ev = pd.read_csv(p, usecols=keep, dtype=str, low_memory=False).drop_duplicates()
    for _, r in ev.iterrows():
        lookup.append({
            "source": p.stem,
            "vessel_ids": {r.get("vessel_id")} - {None, "nan"},
            "mmsis": {norm_digits(r.get("vessel_ssvid", ""), 9)} - {""},
            "imos": set(), "calls": set(),
            "names": {norm_name(r.get("vessel_name", ""))} - {"", "NAN"},
        })
print(f"\nVessel lookup records built: {len(lookup):,}")


# ============================================================
# 3. Modelling populations
# ============================================================
def pool(path):
    if not path.exists():
        return set()
    cols = [c for c in pd.read_csv(path, nrows=0).columns
            if any(k in c.lower() for k in ("ssvid", "mmsi", "vessel_id"))]
    df = pd.read_csv(path, usecols=cols, dtype=str, low_memory=False)
    s = set()
    for c in cols:
        s |= set(df[c].dropna().str.replace(r"\.0$", "", regex=True))
    return s


DEV = pool(FEATURES / "vessel_features_dev.csv")
TEST = pool(FEATURES / "vessel_features_test.csv")

# ============================================================
# 4. Match
# ============================================================
matches = []
for e in entries:
    for v in lookup:
        tier = None
        if (e["imos"] & v["imos"]) or (e["mmsis"] & v["mmsis"]):
            tier = "A"
        elif (e["calls"] & v["calls"]) and (e["names"] & v["names"]):
            tier = "B"
        elif e["names"] & v["names"]:
            tier = "C"
        if not tier:
            continue
        ids = v["vessel_ids"] | v["mmsis"]
        matches.append({
            "tier": tier,
            "iuu_row": e["iuu_row"], "iuu_name": e["iuu_name"], "iuu_flag": e["iuu_flag"],
            "iuu_listed_by": e["iuu_listed_by"],
            "matched_on": ",".join(k for k in ("imos", "mmsis", "calls", "names")
                                   if e[k] & v[k]),
            "project_source": v["source"],
            "vessel_ids": ";".join(sorted(v["vessel_ids"])),
            "mmsi": ";".join(sorted(v["mmsis"])),
            "imo": ";".join(sorted(v["imos"])),
            "in_dev": bool(ids & DEV), "in_test": bool(ids & TEST),
        })

m = pd.DataFrame(matches)
print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)
if m.empty:
    print("No matches at any tier.")
else:
    m = m.drop_duplicates(subset=["tier", "iuu_row", "vessel_ids", "mmsi"])
    # keep the strongest tier per IUU entry
    m["tier_rank"] = m["tier"].map({"A": 0, "B": 1, "C": 2})
    best = m.sort_values("tier_rank").drop_duplicates("iuu_row")
    for t in "ABC":
        sub = best[best["tier"] == t]
        print(f"Tier {t}: {len(sub):>3} IUU-listed vessels matched | "
              f"in dev {int(sub['in_dev'].sum())} | in test {int(sub['in_test'].sum())}")
    print("\nMatched vessels:")
    for _, r in best.sort_values("tier_rank").iterrows():
        print(f"  [{r['tier']}] {r['iuu_name'][:35]:<35} | flag {r['iuu_flag'][:15]:<15} | "
              f"on {r['matched_on']:<18} | MMSI {r['mmsi'][:22]:<22} | "
              f"dev {r['in_dev']!s:<5} test {r['in_test']!s:<5} | {r['iuu_listed_by'][:30]}")

    m.drop(columns="tier_rank").to_csv(FEATURES / "iuu_list_matches.csv", index=False)
    pos = best[best["tier"].isin(["A", "B"])].drop(columns="tier_rank")
    pos.to_csv(FEATURES / "iuu_positive_labels.csv", index=False)
    print(f"\nSaved: {FEATURES / 'iuu_list_matches.csv'}")
    print(f"Saved: {FEATURES / 'iuu_positive_labels.csv'}  ({len(pos)} Tier A/B positives)")
print("Done.")
