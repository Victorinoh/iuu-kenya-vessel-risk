"""
06f_insufficient_data_flag.py
Remedy row 5 (part 3): an "Insufficient data" flag.

Some vessels are seen so briefly (one month, one or two events) that any risk score
is mostly noise. Operationally they should be reported as "Insufficient data - observe
further", not as Low or Very High. This script adds that flag to the FROZEN final scores.
The model and the scores are not changed; only the reported band is.

Pre-declared rule (fixed before looking at results):
    INSUFFICIENT  if  active months <= 1  AND  AIS events <= 2
    (events = gaps + loitering + encounters + port visits; fishing months count as events)
A sensitivity table shows how the count changes under stricter/looser thresholds.

Inputs : data/features/risk_scores_{split}_final.csv, vessel_activity_{split}.csv (06b),
         data/processed/{gaps,loitering,encounters,port_visits,fishing}_{split}.csv,
         optional vessel_identity_{split}.csv (03c), case label files (05a/05b/05c)
Outputs: data/features/risk_scores_{split}_final_flagged.csv
         outputs/tables/06f_*.csv

Run from project root (also works inside ext\\):
    python scripts\\06f_insufficient_data_flag.py > outputs\\06f_log.txt
    type outputs\\06f_log.txt
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", FutureWarning)
BASE = Path(__file__).resolve().parent.parent
FEATURES, PROCESSED = BASE / "data" / "features", BASE / "data" / "processed"
TABLES = BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
MAX_MONTHS, MAX_EVENTS = 1, 2                       # the pre-declared rule
EVENT_FILES = ("gaps", "loitering", "encounters", "port_visits")
BANDS = ["Low", "Medium", "High", "Very High"]
pd.set_option("display.width", 220)


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def clean(s):
    return str(s).replace(".0", "").strip()


# case vessels (for the "who gets flagged" check)
case_ids = {}
for fname, grp, cols in (("rav_labels.csv", "rav_unauthorised", ("vessel_id", "mmsi")),
                         ("open_source_labels.csv", "open_source", ("vessel_id", "mmsi")),
                         ("iuu_positive_labels.csv", "iuu_listed", ("vessel_ids", "mmsi"))):
    p = FEATURES / fname
    if p.exists():
        d = pd.read_csv(p, dtype=str).fillna("")
        if "confidence" in d.columns:
            d = d[d["confidence"].str.contains("standard")]
        for c in cols:
            if c in d.columns:
                for v in d[c]:
                    for x in str(v).split(";"):
                        if clean(x):
                            case_ids[clean(x)] = grp

summary, sens_rows = [], []
for split in ("dev", "test"):
    line(f"{split.upper()}")
    rs = pd.read_csv(FEATURES / f"risk_scores_{split}_final.csv", dtype={"vessel_id": str}, low_memory=False)
    act_p = FEATURES / f"vessel_activity_{split}.csv"
    if act_p.exists():
        act = pd.read_csv(act_p, dtype={"vessel_id": str})[["vessel_id", "active_months"]]
        rs = rs.merge(act, on="vessel_id", how="left")
    elif "ref_exposure_months" in rs.columns:
        rs["active_months"] = pd.to_numeric(rs["ref_exposure_months"], errors="coerce")
    else:
        raise SystemExit("No activity months found - run 06b_diagnostics.py first.")
    rs["active_months"] = pd.to_numeric(rs["active_months"], errors="coerce").fillna(1)

    n_ev = pd.Series(0, index=rs["vessel_id"].unique(), dtype=float)
    for ev in EVENT_FILES + ("fishing",):
        p = PROCESSED / f"{ev}_{split}.csv"
        if p.exists():
            vc = pd.read_csv(p, usecols=["vessel_id"], dtype=str)["vessel_id"].value_counts()
            n_ev = n_ev.add(vc, fill_value=0)
    rs["n_events"] = rs["vessel_id"].map(n_ev).fillna(0).astype(int)

    flag = (rs["active_months"] <= MAX_MONTHS) & (rs["n_events"] <= MAX_EVENTS)
    rs["data_sufficiency"] = np.where(flag, "Insufficient data", "Sufficient")
    rs["band_reported"] = np.where(flag, "Insufficient data", rs["risk_band_stratified"])

    ip = FEATURES / f"vessel_identity_{split}.csv"
    if ip.exists():
        idt = pd.read_csv(ip, dtype=str, usecols=lambda c: c in {"vessel_id", "gfw_shiptype"})
        rs = rs.merge(idt, on="vessel_id", how="left")
        rs["gfw_shiptype"] = rs["gfw_shiptype"].fillna("UNKNOWN")

    n, k = len(rs), int(flag.sum())
    print(f"Vessels: {n:,} | flagged 'Insufficient data': {k:,} ({k / n:.1%})")
    print(f"Rule: active months <= {MAX_MONTHS} AND events <= {MAX_EVENTS}")
    print("\nOriginal band of the flagged vessels (where the noise was going):")
    t = pd.crosstab(rs["risk_band_stratified"], rs["data_sufficiency"]).reindex(BANDS).fillna(0).astype(int)
    t["% flagged"] = (100 * t.get("Insufficient data", 0) / t.sum(axis=1)).round(1)
    print(t.to_string())
    if "gfw_shiptype" in rs.columns:
        print("\nFlagged share by vessel class:")
        s = rs.groupby("gfw_shiptype").agg(vessels=("vessel_id", "size"),
                                           flagged_share=("data_sufficiency", lambda x: (x == "Insufficient data").mean()))
        print(s.sort_values("vessels", ascending=False).head(8).round(2).to_string())
    print("\nReported bands after flagging:")
    print(rs["band_reported"].value_counts().reindex(BANDS + ["Insufficient data"]).fillna(0).astype(int).to_string())

    hit = rs[rs["vessel_id"].map(clean).isin(case_ids)]
    if len(hit):
        hit = hit.assign(group=hit["vessel_id"].map(clean).map(case_ids))
        fl = hit[hit["data_sufficiency"] == "Insufficient data"]
        print(f"\nCase vessels in this split: {len(hit)} | flagged insufficient: {len(fl)}")
        if len(fl):
            print(fl[["group", "vessel_id", "active_months", "n_events", "risk_band_stratified"]].to_string(index=False))

    for m in (1, 2):
        for e in (1, 2, 3, 5):
            f2 = (rs["active_months"] <= m) & (rs["n_events"] <= e)
            sens_rows.append({"split": split, "max_months": m, "max_events": e,
                              "flagged": int(f2.sum()), "share": round(f2.mean(), 3),
                              "flagged_in_VeryHigh": int((f2 & (rs["risk_band_stratified"] == "Very High")).sum())})
    summary.append({"split": split, "vessels": n, "flagged": k, "share": round(k / n, 3)})
    out = FEATURES / f"risk_scores_{split}_final_flagged.csv"
    rs.to_csv(out, index=False)
    print(f"\nSaved {out.relative_to(BASE)}")

line("SENSITIVITY OF THE RULE")
sens = pd.DataFrame(sens_rows)
print(sens.to_string(index=False))
sens.to_csv(TABLES / "06f_sensitivity.csv", index=False)
pd.DataFrame(summary).to_csv(TABLES / "06f_summary.csv", index=False)
print("\nThe pre-declared rule is max_months=1, max_events=2. Report the others only as sensitivity.")
print("Done.")
