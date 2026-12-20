"""
05b_match_open_source_cases.py
Matches the open-source case list (court records, news, IOTC reports) to the
project's vessels and produces candidate labels for MANUAL confirmation.

Input : data/external/open_source_cases.csv   (one row per vessel/case; add rows as you find them)
        project vessel names/IDs from data/raw/vessel_identity.csv, data/raw/fishing_effort.csv
        and data/processed/*_{dev,test}.csv
Output: data/features/open_source_case_matches.csv  (every candidate, with match strength)
        data/features/open_source_labels.csv        (strong matches only, with evidence tier)

Match strength
  STRONG  IMO or MMSI match, OR normalised name + flag match
  MEDIUM  normalised name match, flag unknown on one side
  WEAK    name match but flag DISAGREES  -> almost certainly a different vessel
Only STRONG matches are written as labels; check MEDIUM ones by hand (e.g. in GFW Map).

Evidence tiers (from the case list)
  confirmed_enforcement  arrest, fine, conviction or official IUU listing
  alleged_media          credible media/NGO allegation, not adjudicated
Use confirmed_enforcement as labels; use alleged_media only as a secondary check.

Run from project root:
    python scripts\\05b_match_open_source_cases.py > outputs\\05b_log.txt
    type outputs\\05b_log.txt
"""
import re
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
FEATURES = BASE / "data" / "features"
EXTERNAL = BASE / "data" / "external"

# ISO3 <-> common names in GFW fields
FLAG_ALIASES = {"TAIWAN": "TWN", "CHINESE TAIPEI": "TWN", "CHINA": "CHN", "KENYA": "KEN",
                "SEYCHELLES": "SYC", "ITALY": "ITA", "SPAIN": "ESP", "KOREA": "KOR"}


def norm_name(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    s = re.sub(r"\b(FV|F V|MV|M V|NO|NUMBER)\b", " ", s)
    s = re.sub(r"\bII\b", "2", s)
    s = re.sub(r"\bIII\b", "3", s)
    s = re.sub(r"\bI\b", "1", s)
    return re.sub(r"\s+", "", s)


def norm_flag(s):
    s = str(s).strip().upper()
    return FLAG_ALIASES.get(s, s[:3]) if s and s != "NAN" else ""


def digits(s, n):
    d = re.sub(r"\D", "", str(s).replace(".0", ""))
    return d if len(d) == n else ""


# ------------------------------------------------------------------ case list
cases = pd.read_csv(EXTERNAL / "open_source_cases.csv", dtype=str).fillna("")
print("=" * 80)
print(f"Case list: {len(cases)} vessels | tiers: {cases['evidence_tier'].value_counts().to_dict()}")
case_keys = []
for _, c in cases.iterrows():
    names = {norm_name(c["vessel_name"])} | {norm_name(a) for a in c["alt_names"].split(";") if a}
    case_keys.append({"case_id": c["case_id"], "names": names - {""},
                      "flag": norm_flag(c["flag_iso3"]),
                      "imo": digits(c["imo"], 7), "mmsi": digits(c["mmsi"], 9)})

# ------------------------------------------------------------------ project vessels
recs = []
for p in sorted(PROCESSED.glob("*_dev.csv")) + sorted(PROCESSED.glob("*_test.csv")):
    head = pd.read_csv(p, nrows=0).columns
    keep = [c for c in ("vessel_id", "vessel_name", "vessel_ssvid", "vessel_flag", "start") if c in head]
    if "vessel_name" not in keep:
        continue
    df = pd.read_csv(p, usecols=keep, dtype=str, low_memory=False)
    df["year"] = df["start"].str[:4] if "start" in df else ""
    df["split"] = "test" if p.stem.endswith("_test") else "dev"
    g = df.groupby(["vessel_id", "vessel_name", "vessel_ssvid", "vessel_flag", "split"],
                   dropna=False)["year"].agg(lambda x: ",".join(sorted(set(x.dropna())))).reset_index()
    g["source"] = p.stem
    recs.append(g.rename(columns={"vessel_ssvid": "mmsi", "vessel_flag": "flag", "year": "years"}))

fe = RAW / "fishing_effort.csv"
if fe.exists():
    f = pd.read_csv(fe, dtype=str, low_memory=False)
    cols = {"vessel_id": "vessel_id", "ship_name": "vessel_name", "mmsi": "mmsi", "flag": "flag",
            "imo": "imo"}
    f = f[[c for c in cols if c in f.columns]].rename(columns=cols).drop_duplicates()
    f["source"], f["split"], f["years"] = "fishing_effort", "", ""
    recs.append(f)

vid = RAW / "vessel_identity.csv"
if vid.exists():
    RE_NAME = re.compile(r"'(?:shipname|n_shipname)':\s*'([^']+)'")
    RE_FLAG = re.compile(r"'flag':\s*'([A-Z]{3})'")
    RE_SSVID = re.compile(r"'ssvid':\s*'(\d+)'")
    RE_IMO = re.compile(r"'imo':\s*'(\d{7})'")
    RE_VID = re.compile(r"'(?:id|vessel_id|vesselId)':\s*'([0-9a-f]{6,}[0-9a-f\-]*)'")
    rows = []
    for txt in pd.read_csv(vid, dtype=str).astype(str).agg(" | ".join, axis=1):
        for nm in set(RE_NAME.findall(txt)):
            rows.append({"vessel_id": ";".join(sorted(set(RE_VID.findall(txt)))),
                         "vessel_name": nm, "mmsi": ";".join(sorted(set(RE_SSVID.findall(txt)))),
                         "flag": ";".join(sorted(set(RE_FLAG.findall(txt)))),
                         "imo": ";".join(sorted(set(RE_IMO.findall(txt)))),
                         "source": "vessel_identity", "split": "", "years": ""})
    recs.append(pd.DataFrame(rows))

pv = pd.concat(recs, ignore_index=True).fillna("")
pv["name_key"] = pv["vessel_name"].map(norm_name)
pv["flag_key"] = pv["flag"].map(lambda s: {norm_flag(x) for x in str(s).split(";") if x})
print(f"Project vessel-name records: {len(pv):,} ({pv['name_key'].nunique():,} distinct names)")

# ------------------------------------------------------------------ match
out = []
all_names = set().union(*(ck["names"] for ck in case_keys))
all_ids = {x for ck in case_keys for x in (ck["imo"], ck["mmsi"]) if x}
cand = pv[pv["name_key"].isin(all_names)
          | pv["mmsi"].astype(str).apply(lambda v: any(i in v for i in all_ids))
          | pv.get("imo", pd.Series("", index=pv.index)).astype(str).apply(
              lambda v: any(i in v for i in all_ids))]
for ck in case_keys:
    for _, r in cand.iterrows():
        id_hit = ((ck["imo"] and ck["imo"] in str(r.get("imo", "")))
                  or (ck["mmsi"] and ck["mmsi"] in str(r["mmsi"])))
        name_hit = r["name_key"] in ck["names"] if r["name_key"] else False
        if not (id_hit or name_hit):
            continue
        if id_hit:
            strength = "STRONG"
        elif ck["flag"] and r["flag_key"]:
            strength = "STRONG" if ck["flag"] in r["flag_key"] else "WEAK (flag differs)"
        else:
            strength = "MEDIUM"
        out.append({"case_id": ck["case_id"], "strength": strength,
                    "matched_on": "id" if id_hit else "name",
                    "project_name": r["vessel_name"], "project_flag": r["flag"],
                    "mmsi": r["mmsi"], "vessel_id": r["vessel_id"], "split": r["split"],
                    "years_seen": r["years"], "source": r["source"]})

m = pd.DataFrame(out)
print("\n" + "=" * 80 + "\nRESULTS\n" + "=" * 80)
if m.empty:
    print("No matches at any strength.")
else:
    m = m.drop_duplicates()
    m = m.merge(cases[["case_id", "vessel_name", "flag_iso3", "evidence_tier", "event_start"]],
                on="case_id", how="left")
    order = {"STRONG": 0, "MEDIUM": 1}
    m["_o"] = m["strength"].map(order).fillna(2)
    m = m.sort_values(["_o", "case_id"]).drop(columns="_o")
    summ = (m.groupby(["case_id", "vessel_name", "evidence_tier"])["strength"]
              .agg(lambda s: sorted(set(s))[0]).reset_index())
    print(summ.to_string(index=False))
    print("\nDetail (first 40):")
    print(m.head(40)[["case_id", "strength", "project_name", "project_flag", "mmsi",
                      "split", "years_seen", "source"]].to_string(index=False))
    m.to_csv(FEATURES / "open_source_case_matches.csv", index=False)
    lab = (m[m["strength"] == "STRONG"]
           .assign(vessel_id=lambda d: d["vessel_id"].str.split(";")).explode("vessel_id"))
    lab = lab[lab["vessel_id"].astype(str).str.len() > 0]
    lab = lab[["vessel_id", "mmsi", "case_id", "vessel_name", "evidence_tier", "event_start", "split"]
              ].drop_duplicates()
    lab.to_csv(FEATURES / "open_source_labels.csv", index=False)
    print(f"\nSaved: {FEATURES / 'open_source_case_matches.csv'}")
    print(f"Saved: {FEATURES / 'open_source_labels.csv'} "
          f"({lab['case_id'].nunique()} cases, {lab['vessel_id'].nunique()} vessel IDs; STRONG only)")

unmatched = sorted(set(cases["case_id"]) - set(m["case_id"]) if not m.empty else set(cases["case_id"]))
print(f"\nCases with no match in project data: {', '.join(unmatched) if unmatched else 'none'}")
print("Done.")
