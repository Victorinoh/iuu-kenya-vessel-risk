"""
03c_gfw_identity_pull.py
Remedy row 3: pull the full GFW vessel-identity record for every vessel in the
dev and test sets and derive identity-risk indicators.

For each vessel it collects
  - AIS self-reported identities (names, flags, MMSIs, call signs, IMO) and their dates
  - registry records (flag, IMO, gear, length), owners (with dates) and
    public authorisations (IOTC, ICCAT, IATTC, WCPFC ...) with dates
and derives
  - id_n_flags / id_n_names / id_n_mmsi      : identity changes over time
  - id_flag_change_in_period                 : flag change during 2021-2025
  - id_ais_registry_flag_mismatch            : AIS flag differs from registry flag
  - id_overlapping_identities                : two AIS identities transmitting at once
  - id_owner_changes_in_period               : owner changes 2021-2025
  - id_registry_found                        : any registry record at all
  - id_iotc_auth_any / id_iotc_auth_in_period: IOTC authorisation per GFW (cross-checks 05c)
  - id_other_rfmo                            : other RFMO authorisations (e.g. ICCAT only)

These are DESCRIPTIVE / external-check columns. They are NOT added to the frozen
model (pre-specification). They feed Chapter 4 and the Equasis / IMO GISIS list.

Resumable: raw API replies are cached in data/raw/identity/identity_cache.jsonl,
so if the run stops (token, network), just run it again.

Order of pulling: priority vessels first (RAV-flagged, case vessels, High/Very High),
then everyone else. Use --priority-only for a quick first pass.

Token: set GFW_TOKEN in the environment, or put a line GFW_TOKEN=... in a .env
file in the project root (the same token you used for the event downloads).

Run from project root:
    python scripts\\03c_gfw_identity_pull.py --priority-only > outputs\\03c_log.txt
    python scripts\\03c_gfw_identity_pull.py > outputs\\03c_log.txt
    type outputs\\03c_log.txt
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import warnings
import pandas as pd
warnings.simplefilter("ignore", FutureWarning)
import requests

BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
CACHE_DIR = BASE / "data" / "raw" / "identity"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE = CACHE_DIR / "identity_cache.jsonl"
TABLES = BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

API = "https://gateway.api.globalfishingwatch.org/v3/vessels"
DATASET = "public-global-vessel-identity:latest"
BATCH = 20
PERIOD = (pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2025-12-31 23:59", tz="UTC"))
PRIORITY_ONLY = "--priority-only" in sys.argv


# ---- token ------------------------------------------------------------------
def get_token():
    for k in ("GFW_TOKEN", "GFW_API_TOKEN", "GFW_API_KEY"):
        if os.environ.get(k):
            return os.environ[k].strip()
    for env in (BASE / ".env", BASE / "scripts" / ".env"):
        if env.exists():
            for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"\s*(GFW_TOKEN|GFW_API_TOKEN|GFW_API_KEY|TOKEN)\s*=\s*['\"]?([^'\"\s]+)", line)
                if m:
                    return m.group(2)
    raise SystemExit("No GFW token found. Run:  set GFW_TOKEN=your_token   (then re-run)\n"
                     "or add a line GFW_TOKEN=your_token to a .env file in the project root.")


# ---- vessel list ------------------------------------------------------------
def load_ids(split):
    for name in (f"vessel_features_{split}_v2.csv", f"vessel_features_{split}.csv",
                 f"risk_scores_{split}_final.csv"):
        p = FEATURES / name
        if p.exists():
            d = pd.read_csv(p, dtype=str, low_memory=False)
            if "vessel_id" in d.columns:
                return set(d["vessel_id"].dropna().str.strip()) - {""}
    raise SystemExit(f"No feature file with vessel_id found for {split}.")


ids = {s: load_ids(s) for s in ("dev", "test")}
all_ids = ids["dev"] | ids["test"]

priority = set()
for fname, col in (("rav_labels.csv", "vessel_id"), ("open_source_labels.csv", "vessel_id"),
                   ("iuu_positive_labels.csv", "vessel_ids")):
    p = FEATURES / fname
    if p.exists():
        d = pd.read_csv(p, dtype=str).fillna("")
        if col in d.columns:
            for v in d[col]:
                priority |= {x.strip() for x in str(v).split(";") if x.strip()}
for split in ("dev", "test"):
    p = FEATURES / f"risk_scores_{split}_final.csv"
    if p.exists():
        d = pd.read_csv(p, dtype=str, low_memory=False)
        if "risk_band_stratified" in d.columns:
            priority |= set(d.loc[d["risk_band_stratified"].isin(["High", "Very High"]), "vessel_id"])
priority &= all_ids
print("=" * 80 + "\n1. VESSELS\n" + "=" * 80)
print(f"dev {len(ids['dev']):,} | test {len(ids['test']):,} | unique {len(all_ids):,} | priority {len(priority):,}")

# ---- cache ------------------------------------------------------------------
done = {}
if CACHE.exists():
    with open(CACHE, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                done[r["vessel_id"]] = r["entry"]
            except Exception:
                pass
print(f"Already cached: {len(done):,}")

todo = [v for v in sorted(priority) if v not in done]
if not PRIORITY_ONLY:
    todo += [v for v in sorted(all_ids - priority) if v not in done]
print(f"To pull now: {len(todo):,}  (about {len(todo) / BATCH * 1.0 / 60:.0f}+ min)")


# ---- API --------------------------------------------------------------------
def fetch(batch, token, use_includes=True):
    params = {f"ids[{i}]": v for i, v in enumerate(batch)}
    params["datasets[0]"] = DATASET
    if use_includes:
        params["includes[0]"] = "POTENTIAL_RELATED_SELF_REPORTED_INFO"
    for attempt in range(6):
        r = requests.get(API, params=params, headers={"Authorization": f"Bearer {token}"}, timeout=90)
        if r.status_code == 200:
            return r.json().get("entries", [])
        if r.status_code == 401:
            raise SystemExit("401 Unauthorised: token invalid or expired.")
        if r.status_code == 422 and use_includes:
            return fetch(batch, token, use_includes=False)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        print(f"   HTTP {r.status_code}: {r.text[:200]}")
        return None
    return None


def owner_of_entry(entry):
    return {s.get("id") for s in entry.get("selfReportedInfo", []) or []}


if todo:
    token = get_token()
    t0 = time.time()
    with open(CACHE, "a", encoding="utf-8") as out:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            entries = fetch(batch, token)
            if entries is None and len(batch) > 1:          # isolate a bad id
                entries = []
                for v in batch:
                    e = fetch([v], token) or []
                    entries += e
            entries = entries or []
            got = set()
            for e in entries:
                hit = owner_of_entry(e) & set(batch)
                for v in hit:
                    out.write(json.dumps({"vessel_id": v, "entry": e}) + "\n")
                    done[v] = e
                    got.add(v)
            if entries and not got and i == 0:
                print("   WARNING: API returned entries but none matched the requested ids. Returned ids:",
                      [list(owner_of_entry(e))[:2] for e in entries[:3]])
            for v in set(batch) - got:                       # not in the identity dataset
                out.write(json.dumps({"vessel_id": v, "entry": None}) + "\n")
                done[v] = None
            out.flush()
            n = i + len(batch)
            if n % 500 < BATCH or n == len(todo):
                print(f"   {n:,}/{len(todo):,} pulled ({time.time() - t0:.0f}s)")
            time.sleep(0.3)


# ---- derive indicators ------------------------------------------------------
def ts(x):
    return pd.to_datetime(x, utc=True, errors="coerce")


def overlaps(a0, a1, b0=PERIOD[0], b1=PERIOD[1]):
    return pd.notna(a0) and (pd.isna(a1) or a1 >= b0) and a0 <= b1


def derive(vid, e):
    row = {"vessel_id": vid, "id_found": e is not None}
    if e is None:
        return row
    sr = e.get("selfReportedInfo") or []
    reg = e.get("registryInfo") or []
    own = e.get("registryOwners") or []
    auth = e.get("registryPublicAuthorizations") or []
    me = next((s for s in sr if s.get("id") == vid), sr[0] if sr else {})

    row.update({"ais_name": me.get("shipname"), "ais_flag": me.get("flag"), "mmsi": me.get("ssvid"),
                "ais_callsign": me.get("callsign"), "ais_imo": me.get("imo")})
    row["id_n_identities"] = len(sr)
    row["id_n_flags"] = len({s.get("flag") for s in sr if s.get("flag")} | {r.get("flag") for r in reg if r.get("flag")})
    row["id_n_names"] = len({re.sub(r"\W", "", str(s.get("shipname") or "")).upper() for s in sr if s.get("shipname")})
    row["id_n_mmsi"] = len({s.get("ssvid") for s in sr if s.get("ssvid")})
    row["id_flags"] = ";".join(sorted({s.get("flag") for s in sr if s.get("flag")} | {r.get("flag") for r in reg if r.get("flag")}))
    row["id_names"] = ";".join(sorted({str(s.get("shipname")) for s in sr if s.get("shipname")}))[:200]

    # flag change during the study period (identities active in period with different flags)
    in_p = [s for s in sr if overlaps(ts(s.get("transmissionDateFrom")), ts(s.get("transmissionDateTo")))]
    row["id_flag_change_in_period"] = len({s.get("flag") for s in in_p if s.get("flag")}) > 1

    # two AIS identities transmitting at the same time (shared / spoofed MMSI or IMO)
    iv = sorted((ts(s.get("transmissionDateFrom")), ts(s.get("transmissionDateTo"))) for s in sr)
    ov = False
    for (a0, a1), (b0, b1) in zip(iv, iv[1:]):
        if pd.notna(a1) and pd.notna(b0) and b0 < a1 - pd.Timedelta(days=7):
            ov = True
    row["id_overlapping_identities"] = ov

    # registry
    row["id_registry_found"] = len(reg) > 0
    row["reg_flag"] = ";".join(sorted({r.get("flag") for r in reg if r.get("flag")}))
    row["reg_imo"] = ";".join(sorted({str(r.get("imo")) for r in reg if r.get("imo")}))
    row["reg_name"] = ";".join(sorted({str(r.get("shipname")) for r in reg if r.get("shipname")}))[:120]
    row["reg_gear"] = ";".join(sorted({str(g) for r in reg for g in (r.get("geartypes") or [])}))
    row["id_ais_registry_flag_mismatch"] = bool(reg) and bool(me.get("flag")) and \
        me.get("flag") not in {r.get("flag") for r in reg}

    # owners
    own_p = [o for o in own if overlaps(ts(o.get("dateFrom")), ts(o.get("dateTo")))]
    row["id_n_owners"] = len({o.get("name") for o in own if o.get("name")})
    row["id_owner_changes_in_period"] = max(0, len({o.get("name") for o in own_p if o.get("name")}) - 1)
    row["owners_in_period"] = ";".join(sorted({f"{o.get('name')} ({o.get('flag')})" for o in own_p}))[:250]

    # authorisations
    def src(a):
        s = a.get("sourceCode")
        return [str(x).upper() for x in (s if isinstance(s, list) else [s]) if x]
    rfmos = set()
    iotc_any = iotc_p = False
    for a in auth:
        for s in src(a):
            rfmos.add(s)
            if "IOTC" in s:
                iotc_any = True
                if overlaps(ts(a.get("dateFrom")), ts(a.get("dateTo"))):
                    iotc_p = True
    row["id_iotc_auth_any"] = iotc_any
    row["id_iotc_auth_in_period"] = iotc_p
    row["id_rfmo_auths"] = ";".join(sorted(rfmos))
    row["id_other_rfmo_only"] = bool(rfmos) and not iotc_any
    # GFW vessel class (combined sources): latest ship type and gear type
    def latest(key):
        best = None
        for c in e.get("combinedSourcesInfo") or []:
            if vid != c.get("vesselId") and len(e.get("combinedSourcesInfo") or []) > 1:
                continue
            for t in c.get(key) or []:
                if best is None or (t.get("yearTo") or 0) >= (best.get("yearTo") or 0):
                    best = t
        return str(best.get("name")) if best else ""
    row["gfw_shiptype"] = latest("shiptypes")
    row["gfw_geartype"] = latest("geartypes")
    row["id_risk_count"] = int(sum(bool(row.get(k)) for k in (
        "id_flag_change_in_period", "id_overlapping_identities", "id_ais_registry_flag_mismatch")) +
        (row["id_owner_changes_in_period"] > 0) + (not row["id_registry_found"]))
    return row


print("\n" + "=" * 80 + "\n2. IDENTITY INDICATORS\n" + "=" * 80)
flags = ["id_found", "id_registry_found", "id_flag_change_in_period", "id_overlapping_identities",
         "id_ais_registry_flag_mismatch", "id_iotc_auth_any", "id_iotc_auth_in_period", "id_other_rfmo_only"]
frames = {}
for split in ("dev", "test"):
    rows = [derive(v, done[v]) for v in sorted(ids[split]) if v in done]
    d = pd.DataFrame(rows)
    if d.empty:
        continue
    d.to_csv(FEATURES / f"vessel_identity_{split}.csv", index=False)
    frames[split] = d
    print(f"\n{split}: {len(d):,} of {len(ids[split]):,} vessels pulled")
    for c in flags:
        if c in d.columns:
            print(f"   {c:32s} {int(d[c].astype('boolean').fillna(False).astype(bool).sum()):6,}")
    if "id_owner_changes_in_period" in d.columns:
        print(f"   {'owner change in period':32s} {int((d['id_owner_changes_in_period'].fillna(0) > 0).sum()):6,}")
    print(f"   Saved data/features/vessel_identity_{split}.csv")

# ---- cross-check with the RAV result (05c) ---------------------------------
print("\n" + "=" * 80 + "\n3. RAV-FLAGGED VESSELS: WHAT DOES GFW IDENTITY SAY?\n" + "=" * 80)
rp = FEATURES / "rav_labels.csv"
if rp.exists() and frames:
    rv = pd.read_csv(rp, dtype=str).fillna("")
    rv = rv[rv["confidence"].str.contains("standard")]
    ident = pd.concat(frames.values()).drop_duplicates("vessel_id")
    m = rv.merge(ident, on="vessel_id", how="left", suffixes=("", "_id"))
    cols = [c for c in ("vessel_name", "flag", "split", "reg_flag", "reg_imo", "id_flags", "id_n_mmsi",
                        "id_overlapping_identities", "id_ais_registry_flag_mismatch",
                        "id_iotc_auth_in_period", "id_rfmo_auths", "owners_in_period") if c in m.columns]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 45)
    print(m[cols].to_string(index=False))
    m[cols].to_csv(TABLES / "03c_rav_flagged_identity.csv", index=False)
    if "id_iotc_auth_in_period" in m.columns:
        n = int(m["id_iotc_auth_in_period"].astype('boolean').fillna(False).astype(bool).sum())
        print(f"\n{n} RAV-flagged vessel-split rows DO have an IOTC authorisation in GFW -> likely 05c matching misses.")

# ---- Equasis / IMO GISIS manual-check list ---------------------------------
print("\n" + "=" * 80 + "\n4. MANUAL CHECK LIST (Equasis / IMO GISIS)\n" + "=" * 80)
rows = []
for split in ("dev", "test"):
    p = FEATURES / f"risk_scores_{split}_final.csv"
    if p.exists() and split in frames:
        rs = pd.read_csv(p, dtype=str, low_memory=False)
        top = rs[rs["risk_band_stratified"] == "Very High"][["vessel_id", "risk_score_stratified"]]
        top = top.merge(frames[split], on="vessel_id", how="left")
        top["split"] = split
        rows.append(top)
if rows:
    chk = pd.concat(rows)
    chk["imo_for_lookup"] = chk["reg_imo"].fillna("").where(chk["reg_imo"].fillna("") != "", chk.get("ais_imo"))
    chk = chk.sort_values(["id_risk_count", "risk_score_stratified"], ascending=False)
    keep = [c for c in ("split", "vessel_id", "ais_name", "ais_flag", "mmsi", "imo_for_lookup",
                        "risk_score_stratified", "id_risk_count", "id_flags", "reg_flag",
                        "id_rfmo_auths") if c in chk.columns]
    chk[keep].to_csv(TABLES / "03c_equasis_gisis_checklist.csv", index=False)
    print(f"Very High vessels: {len(chk):,} | with an IMO to look up: "
          f"{int(chk['imo_for_lookup'].fillna('').astype(str).str.strip().ne('').sum()):,}")
    print(chk[keep].head(25).to_string(index=False))
    print("Saved outputs/tables/03c_equasis_gisis_checklist.csv")
# ---- what kinds of vessels are in the Very High band? ----------------------
print("\n" + "=" * 80 + "\n5. VESSEL CLASS OF HIGH-RISK VESSELS (GFW shiptype)\n" + "=" * 80)
for split in ("dev", "test"):
    p = FEATURES / f"risk_scores_{split}_final.csv"
    if p.exists() and split in frames and "gfw_shiptype" in frames[split].columns:
        rs = pd.read_csv(p, dtype=str, low_memory=False)[["vessel_id", "risk_band_stratified"]]
        x = rs.merge(frames[split][["vessel_id", "gfw_shiptype"]], on="vessel_id", how="inner")
        x["gfw_shiptype"] = x["gfw_shiptype"].replace("", "UNKNOWN")
        tab = pd.crosstab(x["gfw_shiptype"], x["risk_band_stratified"], margins=True)
        print(f"\n{split} (pulled vessels only):")
        print(tab.sort_values("All", ascending=False).to_string())
        tab.to_csv(TABLES / f"03c_shiptype_by_band_{split}.csv")
print("\nDone.")
