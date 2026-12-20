"""
06d_check_case_vessels.py
Secondary, run-once check: where do vessels named in open sources fall in the
FROZEN final risk scores (06c)? No model is changed or tuned here.

Groups
  iuu_listed     : Combined IUU Vessel List matches (05a)        - already reported in 06c
  alleged_media  : vessels publicly alleged in the media (05b)  - NEW secondary check
  confirmed_enf  : confirmed enforcement cases (05b), if any matched

Inputs : data/features/risk_scores_{dev,test}_final.csv   (06c)
         data/features/open_source_labels.csv              (05b)
         data/features/iuu_positive_labels.csv             (05a, optional)
Output : outputs/tables/06d_case_vessel_ranks.csv, 06d_case_group_tests.csv

Run from project root:
    python scripts\\06d_check_case_vessels.py > outputs\\06d_log.txt
    type outputs\\06d_log.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
TABLES = BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
SEED = 7
ID_COLS = ["vessel_id", "mmsi", "ssvid", "vessel_ssvid"]


def clean(s):
    return str(s).replace(".0", "").strip()


# ---- case vessels -------------------------------------------------------
cases = []
os_path = FEATURES / "open_source_labels.csv"
if os_path.exists():
    o = pd.read_csv(os_path, dtype=str).fillna("")
    for _, r in o.iterrows():
        grp = "confirmed_enf" if r["evidence_tier"] == "confirmed_enforcement" else "alleged_media"
        cases.append({"group": grp, "name": r["vessel_name"],
                      "ids": {clean(r["vessel_id"]), clean(r["mmsi"])} - {""}})
rav_path = FEATURES / "rav_labels.csv"          # from 05c (IOTC authorisation check)
if rav_path.exists():
    rv = pd.read_csv(rav_path, dtype=str).fillna("")
    if "--rav-standard-only" in __import__("sys").argv:
        rv = rv[rv["confidence"].str.contains("standard")]
    for _, r in rv.iterrows():
        cases.append({"group": "rav_unauthorised", "name": r["vessel_name"], "split": r["split"],
                      "ids": {clean(r["vessel_id"]), clean(r["mmsi"])} - {""}})
iuu_path = FEATURES / "iuu_positive_labels.csv"
if iuu_path.exists():
    p = pd.read_csv(iuu_path, dtype=str).fillna("")
    for _, r in p.iterrows():
        ids = set()
        for c in ("vessel_ids", "mmsi"):
            if c in p.columns:
                ids |= {clean(x) for x in str(r[c]).split(";") if x}
        cases.append({"group": "iuu_listed", "name": r.get("iuu_name", "?"), "ids": ids - {""}})

# ---- look up in frozen final scores --------------------------------------
rows, pools = [], {}
for split in ("dev", "test"):
    rs = pd.read_csv(FEATURES / f"risk_scores_{split}_final.csv", dtype=str, low_memory=False)
    pools[split] = pd.to_numeric(rs["risk_score_stratified"], errors="coerce").dropna().values
    idcols = [c for c in ID_COLS if c in rs.columns]
    for c in cases:
        if c.get("split") and c["split"] != split:      # RAV flags apply to their own period
            continue
        hit = np.zeros(len(rs), dtype=bool)
        for col in idcols:
            hit |= rs[col].map(clean).isin(c["ids"]).values
        for _, r in rs[hit].iterrows():
            rows.append({"group": c["group"], "vessel": c["name"], "split": split,
                         "vessel_id": r.get("vessel_id", ""),
                         "months_observed": r.get("ref_exposure_months", ""),
                         "final_score": float(r["risk_score_stratified"]),
                         "final_band": r["risk_band_stratified"],
                         "pct_IsolationForest": r.get("pct_IsolationForest", ""),
                         "pct_Ensemble_unstratified": r.get("pct_Ensemble", "")})

res = pd.DataFrame(rows).drop_duplicates(subset=["group", "vessel_id", "split"])
print("=" * 80 + "\nCASE VESSELS IN THE FROZEN FINAL SCORES\n" + "=" * 80)
if res.empty:
    raise SystemExit("No case vessels found in the final score files.")
print(res.sort_values(["group", "split", "final_score"], ascending=[True, True, False])
      .to_string(index=False))
res.to_csv(TABLES / "06d_case_vessel_ranks.csv", index=False)

# ---- group tests (one-sided permutation vs random vessels of same split) ----
rng = np.random.default_rng(SEED)
tests = []
for (grp, split), d in res.groupby(["group", "split"]):
    obs = d["final_score"].mean()
    pool = pools[split]
    null = np.array([pool[rng.choice(len(pool), len(d), replace=False)].mean()
                     for _ in range(10000)])
    tests.append({"group": grp, "split": split, "n": len(d), "mean_final_pct": round(obs, 1),
                  "high_or_very_high": int(d["final_band"].isin(["High", "Very High"]).sum()),
                  "chance_mean": 50.0,
                  "permutation_p": round((np.sum(null >= obs) + 1) / (len(null) + 1), 4)})
t = pd.DataFrame(tests)
print("\n" + "=" * 80 + "\nGROUP TESTS (are case vessels ranked above chance?)\n" + "=" * 80)
print(t.to_string(index=False))
print("\nNotes: n is tiny - read as descriptive. 'Expected' share in High/Very High by chance = 20%.")
t.to_csv(TABLES / "06d_case_group_tests.csv", index=False)
print("Done.")
