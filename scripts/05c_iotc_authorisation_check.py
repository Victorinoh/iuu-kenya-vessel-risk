"""
05c_iotc_authorisation_check.py
Independent "unauthorised fishing" indicator from the IOTC Record of Authorised
Vessels (RAV). Uses NO behavioural model features, so it is a clean label source.

Logic
-----
For every vessel-month of GFW fishing effort inside Kenya's EEZ:
  * Domestic (KEN-flagged)            -> NOT ASSESSED (Kenyan licence, not RAV, governs)
  * Gear not targeting IOTC species
    (trawlers, pots/traps, squid etc.) -> NOT ASSESSED (RAV not required)
  * Foreign-flagged, IOTC-relevant gear:
        on RAV and month inside authorisation period -> AUTHORISED
        on RAV but month OUTSIDE authorisation period -> OUTSIDE_PERIOD   (flag)
        not on RAV at all                             -> NOT_ON_RAV       (flag)
A vessel is labelled "rav_unauthorised" if it has >= 1 flagged month.
"Generic fishing" gear (GFW could not tell) is assessed but marked lower confidence.

Matching to RAV (strongest first): IMO -> call sign (IRCS) + flag -> name + flag.

Inputs : data/external/<file with 'rav' in name>.xlsx   (export from rav.iotc.org)
         data/raw/fishing_effort.csv
Outputs: data/features/rav_vessel_months.csv   (every assessed vessel-month)
         data/features/rav_labels.csv          (vessels with >=1 flagged month)
         outputs/tables/05c_rav_summary.csv

Run from project root:
    python scripts\\05c_iotc_authorisation_check.py > outputs\\05c_log.txt
    type outputs\\05c_log.txt
"""
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
FEATURES = BASE / "data" / "features"
EXTERNAL = BASE / "data" / "external"
TABLES = BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

IOTC_GEARS = {"drifting_longlines", "set_longlines", "tuna_purse_seines", "purse_seines",
              "other_purse_seines", "pole_and_line", "set_gillnets", "trollers"}
UNCERTAIN_GEARS = {"fishing", "other_fishing", "inconclusive", "other", "", "nan", "none"}
DOMESTIC = {"KEN"}
# The public RAV export's From/To columns are record snapshot dates (From == To for most
# vessels), not authorisation periods, so by default ANY record on the RAV counts as
# authorised. Use --use-dates only with an export whose From/To are genuine periods.
USE_DATES = "--use-dates" in sys.argv
# Flags whose vessels cannot be checked against the PUBLIC RAV search (data-access gap,
# not evidence of absence). Taiwanese vessels are not offered in the public flag search.
UNCOVERED_FLAGS = {"TWN"}


def norm_name(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    s = re.sub(r"\b(FV|F V|MV|M V|NO|NUMBER)\b", " ", s)
    s = re.sub(r"\bII\b", "2", s)
    s = re.sub(r"\bIII\b", "3", s)
    s = re.sub(r"\s+", "", s)
    return re.sub(r"(?<=\D)0+(?=\d)", "", s)          # "YU057" -> "YU57"


COUNTRY_ISO3 = {
    "CHINA": "CHN", "PEOPLE'S REPUBLIC OF CHINA": "CHN", "TAIWAN": "TWN", "CHINESE TAIPEI": "TWN",
    "TAIWAN, PROVINCE OF CHINA": "TWN", "SEYCHELLES": "SYC", "SPAIN": "ESP", "FRANCE": "FRA",
    "ITALY": "ITA", "PORTUGAL": "PRT", "KOREA": "KOR", "REPUBLIC OF KOREA": "KOR",
    "KOREA, REPUBLIC OF": "KOR", "JAPAN": "JPN", "SRI LANKA": "LKA", "INDIA": "IND",
    "INDONESIA": "IDN", "MALAYSIA": "MYS", "THAILAND": "THA", "PHILIPPINES": "PHL",
    "OMAN": "OMN", "IRAN": "IRN", "IRAN (ISLAMIC REPUBLIC OF)": "IRN", "PAKISTAN": "PAK",
    "MAURITIUS": "MUS", "MADAGASCAR": "MDG", "MOZAMBIQUE": "MOZ", "TANZANIA": "TZA",
    "UNITED REPUBLIC OF TANZANIA": "TZA", "TANZANIA, UNITED REPUBLIC OF": "TZA", "KENYA": "KEN",
    "SOMALIA": "SOM", "COMOROS": "COM", "SOUTH AFRICA": "ZAF", "AUSTRALIA": "AUS",
    "UNITED KINGDOM": "GBR", "BELIZE": "BLZ", "PANAMA": "PAN", "LIBERIA": "LBR", "VANUATU": "VUT",
    "MALDIVES": "MDV", "YEMEN": "YEM", "SAUDI ARABIA": "SAU", "UNITED ARAB EMIRATES": "ARE",
    "EUROPEAN UNION": "EU", "EU": "EU", "NETHERLANDS": "NLD", "GERMANY": "DEU",
    "BANGLADESH": "BGD", "SENEGAL": "SEN", "GUINEA": "GIN", "SIERRA LEONE": "SLE",
    "CAMBODIA": "KHM", "TOGO": "TGO", "COOK ISLANDS": "COK", "ERITREA": "ERI", "SUDAN": "SDN",
    "BELGIUM": "BEL", "MONGOLIA": "MNG", "GEORGIA": "GEO", "MALTA": "MLT"}


def norm_flag(s):
    """Return an ISO3 code from codes, full names or mixed values like 'CHN - China'."""
    t = str(s).upper().strip()
    if t in ("", "NAN", "NONE", "NULL"):
        return ""
    if re.fullmatch(r"[A-Z]{3}", t):
        return t
    m = re.match(r"^([A-Z]{3})\b", t)                 # 'CHN - China', 'CHN (China)'
    if m and m.group(1) in set(COUNTRY_ISO3.values()):
        return m.group(1)
    t2 = re.sub(r"\s*\(.*?\)\s*", " ", t).strip()   # drop bracketed text
    return COUNTRY_ISO3.get(t, COUNTRY_ISO3.get(t2, t[:3]))


def norm_call(s):
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def digits(s, n):
    d = re.sub(r"\D", "", str(s).replace(".0", ""))
    return d if len(d) == n else ""


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


# ------------------------------------------------------------------ RAV
line("1. IOTC RECORD OF AUTHORISED VESSELS")
files = sorted(p for p in EXTERNAL.glob("*.xls*") if "rav" in p.name.lower())
if not files:
    sys.exit(f"No RAV export found. Save the rav.iotc.org Excel export into {EXTERNAL} "
             f"with 'rav' in the file name (e.g. iotc_rav.xlsx).")
frames = []
for f in files:
    sheets = pd.read_excel(f, header=None, dtype=str, sheet_name=None)
    for sn, df in sheets.items():
        hdr = next((i for i in range(min(30, len(df)))
                    if df.iloc[i].astype(str).str.contains("IMO", case=False).any()), None)
        if hdr is None:
            continue
        d = df.iloc[hdr + 1:].copy()
        d.columns = [str(c).strip() for c in df.iloc[hdr]]
        frames.append(d.dropna(how="all"))
        print(f"  {f.name} / '{sn}': {len(d):,} rows (header row {hdr})")
if not frames:
    sys.exit("Could not find a header row containing 'IMO' in the RAV file(s).")
rav = pd.concat(frames, ignore_index=True)
before = len(rav)
rav = rav.drop_duplicates()
print(f"  Combined {len(files)} file(s): {before:,} rows -> {len(rav):,} after removing "
      f"{before - len(rav):,} exact duplicates (overlapping page ranges)")
print(f"  Columns: {list(rav.columns)}")


def col(*keys, exclude=()):
    for c in rav.columns:
        lc = c.lower()
        if any(k in lc for k in keys) and not any(x in lc for x in exclude):
            return c
    return None


c_imo, c_ircs = col("imo"), col("ircs", "call sign", "callsign", "radio")
c_name = col("vessel name", "name", exclude=("owner", "operator", "company", "flag", "port"))
c_flag = col("flag")
c_from = next((c for c in rav.columns if c.lower().strip().endswith("from")), None)
c_to = next((c for c in rav.columns if re.search(r"(^|\s)to$|until|end date", c.lower().strip())), None)
c_type = col("type", "kind")
print(f"  Detected -> IMO: {c_imo} | IRCS: {c_ircs} | name: {c_name} | flag: {c_flag} | "
      f"from: {c_from} | to: {c_to} | type: {c_type}")

rav["k_imo"] = rav[c_imo].map(lambda s: digits(s, 7)) if c_imo else ""
rav["k_call"] = rav[c_ircs].map(norm_call) if c_ircs else ""
rav["k_name"] = rav[c_name].map(norm_name) if c_name else ""
rav["k_flag"] = rav[c_flag].map(norm_flag) if c_flag else ""
if c_flag:
    print("  Flag values (raw -> normalised), top 8:")
    for raw_v, n in rav[c_flag].astype(str).value_counts().head(8).items():
        print(f"     {raw_v!r:<40} -> {norm_flag(raw_v)!r}  ({n:,})")
rav["auth_from"] = pd.to_datetime(rav[c_from], errors="coerce", dayfirst=True) if c_from else pd.NaT
rav["auth_to"] = pd.to_datetime(rav[c_to], errors="coerce", dayfirst=True) if c_to else pd.NaT
print(f"  RAV records: {len(rav):,} | with IMO {int((rav['k_imo'] != '').sum()):,} | "
      f"with IRCS {int((rav['k_call'] != '').sum()):,} | with dates "
      f"{int(rav['auth_from'].notna().sum()):,}")
print("  NOTE: flag values must be ISO3 codes (e.g. CHN, TWN). If the export used full names, "
      "re-export with 'Include codes'.")

idx_imo = rav[rav["k_imo"] != ""].groupby("k_imo")
idx_call = rav[rav["k_call"] != ""].groupby(["k_call", "k_flag"])
idx_name = rav[rav["k_name"] != ""].groupby(["k_name", "k_flag"])
idx_name_only = rav[rav["k_name"] != ""].groupby("k_name")


def find(imo, call, name, flag):
    for key, grp, how in ((imo, idx_imo, "IMO"), ((call, flag), idx_call, "IRCS+flag"),
                          ((name, flag), idx_name, "name+flag")):
        if (key if isinstance(key, str) else all(key)):
            try:
                return grp.get_group(key), how
            except KeyError:
                pass
    if name:                                   # last resort: name only (flag may be recorded differently)
        try:
            return idx_name_only.get_group(name), "name only"
        except KeyError:
            pass
    return None, "none"


# ------------------------------------------------------------------ fishing effort
line("2. FISHING EFFORT IN KENYA'S EEZ")
fe = pd.read_csv(RAW / "fishing_effort.csv", dtype=str, low_memory=False)
fe["month"] = pd.to_datetime(fe["date"], errors="coerce").dt.to_period("M")
fe["hours"] = pd.to_numeric(fe.get("hours"), errors="coerce").fillna(0)
fe["gear"] = fe.get("gear_type", "").astype(str).str.lower().str.strip()
fe["flag3"] = fe.get("flag", "").astype(str).map(norm_flag)
grp = (fe.dropna(subset=["month"])
         .groupby(["vessel_id", "month"], dropna=False)
         .agg(hours=("hours", "sum"), gear=("gear", "first"), flag=("flag3", "first"),
              mmsi=("mmsi", "first"), imo=("imo", "first"), call_sign=("call_sign", "first"),
              ship_name=("ship_name", "first")).reset_index())
print(f"  Vessel-months with fishing effort: {len(grp):,} ({grp['vessel_id'].nunique():,} vessels)")
print("  Gear types:", grp["gear"].value_counts().head(12).to_dict())

# ------------------------------------------------------------------ assess
rows = []
for _, r in grp.iterrows():
    out = r.to_dict()
    if not r["flag"]:
        out.update(status="NOT_ASSESSED_UNKNOWN_FLAG", match="", confidence="")
    elif r["flag"] in UNCOVERED_FLAGS and find(digits(r["imo"], 7), norm_call(r["call_sign"]),
                                                norm_name(r["ship_name"]), r["flag"])[0] is None:
        out.update(status="NOT_ASSESSED_FLAG_NOT_SEARCHABLE", match="", confidence="")
    elif r["flag"] in DOMESTIC:
        out.update(status="NOT_ASSESSED_DOMESTIC", match="", confidence="")
    elif r["gear"] not in IOTC_GEARS and r["gear"] not in UNCERTAIN_GEARS:
        out.update(status="NOT_ASSESSED_GEAR", match="", confidence="")
    else:
        hit, how = find(digits(r["imo"], 7), norm_call(r["call_sign"]),
                        norm_name(r["ship_name"]), r["flag"])
        conf = "lower (generic gear)" if r["gear"] in UNCERTAIN_GEARS else "standard"
        if hit is None:
            status = "NOT_ON_RAV"
        else:
            if not USE_DATES:      # RAV From/To are snapshot dates (often From == To): ignore
                out.update(status="ON_RAV", match=how, confidence=conf)
                rows.append(out)
                continue
            m0, m1 = r["month"].start_time, r["month"].end_time
            ok = ((hit["auth_from"].isna() | (hit["auth_from"] <= m1))
                  & (hit["auth_to"].isna() | (hit["auth_to"] >= m0))).any()
            status = "AUTHORISED" if ok else "OUTSIDE_PERIOD"
        out.update(status=status, match=how, confidence=conf)
    rows.append(out)
vm = pd.DataFrame(rows)
vm["month"] = vm["month"].astype(str)
vm["split"] = vm["month"].str[:4].map(lambda y: "test" if y == "2025" else "dev")
vm.to_csv(FEATURES / "rav_vessel_months.csv", index=False)

line("3. RESULTS")
summ = vm.groupby(["split", "status"]).agg(vessel_months=("vessel_id", "size"),
                                           vessels=("vessel_id", "nunique"),
                                           fishing_hours=("hours", "sum")).round(0)
print(summ.to_string())
summ.to_csv(TABLES / "05c_rav_summary.csv")
print("\nMatch method for assessed vessel-months:")
print(vm[vm["match"] != ""]["match"].value_counts().to_string())

flag = vm[vm["status"].isin(["NOT_ON_RAV", "OUTSIDE_PERIOD"])]
print("\nFlags of NOT_ON_RAV vessels (check these flags are fully covered by your RAV export):")
nf = vm[vm["status"] == "NOT_ON_RAV"].drop_duplicates("vessel_id")
print(nf["flag"].value_counts().to_string())
rav_flags = set(rav["k_flag"])
missing_flags = sorted(set(nf["flag"]) - rav_flags - {""})
if missing_flags:
    print(f"  Flags with NO records at all in the RAV export: {missing_flags} -> "
          f"export may be incomplete for these, or they are genuinely absent from the RAV")
lab = (flag.groupby(["vessel_id", "split"])
           .agg(mmsi=("mmsi", "first"), vessel_name=("ship_name", "first"), flag=("flag", "first"),
                gear=("gear", "first"), flagged_months=("month", "nunique"),
                flagged_hours=("hours", "sum"), statuses=("status", lambda s: ",".join(sorted(set(s)))),
                confidence=("confidence", lambda s: ",".join(sorted(set(s)))))
           .reset_index())
lab["case_id"] = "RAV-" + lab.index.astype(str)
lab["evidence_tier"] = "rav_unauthorised"
lab.to_csv(FEATURES / "rav_labels.csv", index=False)
print(f"\nVessels with >=1 unauthorised-looking fishing month: {lab['vessel_id'].nunique()} "
      f"(dev {int((lab['split'] == 'dev').sum())}, test {int((lab['split'] == 'test').sum())})")
print("By confidence:", lab.groupby(["split", "confidence"]).size().to_dict())
std = lab[lab["confidence"].str.contains("standard")]
print(f"\nSTANDARD-confidence flagged vessels (IOTC gear known): {len(std)}")
if len(std):
    print(std.sort_values("flagged_hours", ascending=False)[
        ["vessel_name", "flag", "gear", "split", "flagged_months", "flagged_hours", "statuses"]
    ].to_string(index=False))
print("\nTop lower-confidence (generic gear) vessels:")
print(lab.sort_values("flagged_hours", ascending=False).head(15)[
    ["vessel_name", "flag", "gear", "split", "flagged_months", "flagged_hours", "statuses", "confidence"]
].to_string(index=False))
print(f"\nSaved: {FEATURES / 'rav_vessel_months.csv'}")
print(f"Saved: {FEATURES / 'rav_labels.csv'}")
print("\nCAUTION: 'not on RAV' can also mean a matching failure (missing IMO/IRCS, name spelling).")
print("Check the top flagged vessels manually on rav.iotc.org before treating them as labels.")
print("Done.")
