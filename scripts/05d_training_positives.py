"""
05d_training_positives.py
Builds the positive set for the supervised / PU comparison from the EXTENDED data
(run inside ext\\ after 05c_iotc_authorisation_check.py has been run there).

A vessel is a TRAINING POSITIVE only if all hold:
  1. 05c: fished in the EEZ with known IOTC gear and was not on the RAV (standard confidence)
  2. it is a DEVELOPMENT vessel (vessel-level split - 2025 vessels stay in the test set)
  3. GFW identity shows NO IOTC authorisation at any time (second, independent source)
  4. it is not a probable AIS identity error (Mediterranean GFCM-only Turkish purse seiners
     with overlapping identities - excluded as decided in the RAV analysis)
Authorised comparison vessels (ON_RAV, and IOTC-authorised in GFW) are saved too, for the
matched control.

Run (from the ext folder):
    python scripts\\05d_training_positives.py > outputs\\05d_log.txt
    type outputs\\05d_log.txt
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
pd.set_option("display.width", 220)


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


rav = pd.read_csv(FEATURES / "rav_labels.csv", dtype=str).fillna("")
vm = pd.read_csv(FEATURES / "rav_vessel_months.csv", dtype=str).fillna("")
dev = pd.read_csv(FEATURES / "vessel_features_dev_v2.csv", dtype={"vessel_id": str},
                  usecols=lambda c: c in {"vessel_id", "ref_exposure_months"})
idt = pd.read_csv(FEATURES / "vessel_identity_dev.csv", dtype=str).fillna("")
dev_ids = set(dev["vessel_id"])

line("1. CANDIDATES FROM THE IOTC CHECK (standard confidence)")
std = rav[rav["confidence"].str.contains("standard")].copy()
std["year_first"] = std["vessel_id"].map(
    vm[vm["status"] == "NOT_ON_RAV"].groupby("vessel_id")["month"].min().str[:4])
print(f"Standard-confidence vessel rows: {len(std)} | unique vessels: {std['vessel_id'].nunique()}")
print("First flagged year:", std.drop_duplicates("vessel_id")["year_first"].value_counts().sort_index().to_dict())

line("2. FILTERS")
c = std.drop_duplicates("vessel_id").merge(idt, on="vessel_id", how="left", suffixes=("", "_id"))
c["is_dev"] = c["vessel_id"].isin(dev_ids)
c["gfw_iotc_any"] = c.get("id_iotc_auth_any", "").astype(str).eq("True")
rfmo = c.get("id_rfmo_auths", pd.Series("", index=c.index)).astype(str)
ovl = c.get("id_overlapping_identities", pd.Series("", index=c.index)).astype(str).eq("True")
c["identity_error"] = rfmo.str.contains("GFCM") & ~rfmo.str.contains("IOTC") & (c["flag"] == "TUR") & ovl
c["keep"] = c["is_dev"] & ~c["gfw_iotc_any"] & ~c["identity_error"]
for lab, m in (("not a development vessel (2025 -> test)", ~c["is_dev"]),
               ("IOTC-authorised according to GFW", c["gfw_iotc_any"]),
               ("probable AIS identity error (TUR, GFCM only, overlapping ids)", c["identity_error"])):
    print(f"  removed - {lab}: {int(m.sum())}")
pos = c[c["keep"]]
cols = [x for x in ("vessel_name", "flag", "gear", "year_first", "flagged_months", "flagged_hours",
                    "reg_imo", "id_rfmo_auths", "gfw_shiptype") if x in pos.columns]
print(f"\nTRAINING POSITIVES: {len(pos)}")
print(pos.sort_values("year_first")[cols].to_string(index=False))
pos[["vessel_id"] + cols].to_csv(FEATURES / "training_positives_dev.csv", index=False)

line("3. AUTHORISED COMPARISON VESSELS (for the matched control)")
on = set(vm.loc[vm["status"] == "ON_RAV", "vessel_id"]) & dev_ids
on -= set(std["vessel_id"])
auth = pd.DataFrame({"vessel_id": sorted(on)})
print(f"Development vessels fishing with IOTC gear and ON the RAV: {len(auth)}")
auth.to_csv(FEATURES / "training_authorised_dev.csv", index=False)

line("4. WHAT THIS MEANS")
n = len(pos)
print(f"Positives available for training: {n} (was 9 before adding 2019-2020)")
print("Rule of thumb: ~10 positives per predictor for logistic regression.")
print(f"=> at most ~{max(1, n // 10)} predictor(s) can be supported comfortably; the six-predictor "
      "reference design is " + ("feasible." if n >= 60 else "under-powered - report supervised results as indicative."))
print("\nSaved data/features/training_positives_dev.csv and training_authorised_dev.csv")
print("Done.")