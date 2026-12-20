"""
03e_compare_extended.py
Remedy row 5 (part 4): checks the extended dataset (ext\\, development 2017-2024)
against the current one (development 2021-2024) BEFORE any model is trained on it.

  1. Events per year, 2017-2025 (is 2017-2020 coverage comparable, or much thinner?)
  2. Development vessels: how many are new, how many gained history
  3. Test set: must be identical (same vessels, same features) - otherwise stop
  4. Exposure: distribution of active months, and how many vessels the
     "insufficient data" rule would still flag
Run from project root:
    python scripts\\03e_compare_extended.py > outputs\\03e_log.txt
    type outputs\\03e_log.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OLD, NEW = BASE / "data", BASE / "ext" / "data"
EVENTS = ("gaps", "loitering", "encounters", "port_visits", "fishing")
pd.set_option("display.width", 220)


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


if not (NEW / "features" / "vessel_features_dev_v2.csv").exists():
    raise SystemExit("ext\\data\\features\\vessel_features_dev_v2.csv missing - finish the run order in ext\\README_ext.txt")

line("1. EVENTS PER YEAR (extended processed files)")
rows = {}
for ev in EVENTS:
    for split in ("dev", "test"):
        p = NEW / "processed" / f"{ev}_{split}.csv"
        if not p.exists():
            continue
        head = pd.read_csv(p, nrows=0).columns
        ycol = "year" if "year" in head else None
        if ycol is None:
            continue
        y = pd.read_csv(p, usecols=[ycol])[ycol].value_counts()
        for yr, n in y.items():
            rows.setdefault(int(yr), {})[ev] = rows.get(int(yr), {}).get(ev, 0) + int(n)
yt = pd.DataFrame(rows).T.sort_index().fillna(0).astype(int)
print(yt.to_string())
yt.to_csv(BASE / "outputs" / "tables" / "03e_events_per_year.csv")
print("\nIf 2017-2020 counts are far below 2021-2024, AIS coverage was thinner then: "
      "older vessels will look 'quieter' for data reasons, not behaviour.")

line("2. DEVELOPMENT VESSELS")
od = pd.read_csv(OLD / "features" / "vessel_features_dev_v2.csv", dtype={"vessel_id": str}, low_memory=False)
nd = pd.read_csv(NEW / "features" / "vessel_features_dev_v2.csv", dtype={"vessel_id": str}, low_memory=False)
o, n = set(od["vessel_id"]), set(nd["vessel_id"])
print(f"Current dev vessels : {len(o):,}")
print(f"Extended dev vessels: {len(n):,}  (new: {len(n - o):,}, kept: {len(n & o):,}, dropped: {len(o - n):,})")
m = od[["vessel_id", "ref_exposure_months"]].merge(nd[["vessel_id", "ref_exposure_months"]],
                                                   on="vessel_id", suffixes=("_old", "_new"))
gain = (m["ref_exposure_months_new"] > m["ref_exposure_months_old"]).sum()
print(f"Existing dev vessels with more observed months after extension: {gain:,}")
print("\nActive months (exposure) - share of vessels:")
bins = [0, 1, 3, 6, 12, 1e9]
lab = ["1", "2-3", "4-6", "7-12", "13+"]
ex = pd.DataFrame({
    "current": pd.cut(od["ref_exposure_months"], bins, labels=lab).value_counts(normalize=True).reindex(lab),
    "extended": pd.cut(nd["ref_exposure_months"], bins, labels=lab).value_counts(normalize=True).reindex(lab)})
print((ex * 100).round(1).astype(str).add("%").to_string())

idp = NEW / "features" / "vessel_identity_dev.csv"
if idp.exists():
    idt = pd.read_csv(idp, dtype=str, usecols=lambda c: c in {"vessel_id", "gfw_shiptype"})
    cls = nd[["vessel_id"]].merge(idt, on="vessel_id", how="left")["gfw_shiptype"].fillna("not pulled")
    print("\nVessel class of extended dev set:")
    print(cls.value_counts().head(8).to_string())
else:
    print("\n(Vessel class for new vessels: run ext\\scripts\\03c_gfw_identity_pull.py from ext\\ later)")

line("3. TEST SET MUST BE UNCHANGED")
ot = pd.read_csv(OLD / "features" / "vessel_features_test_v2.csv", dtype={"vessel_id": str}, low_memory=False)
nt = pd.read_csv(NEW / "features" / "vessel_features_test_v2.csv", dtype={"vessel_id": str}, low_memory=False)
same_ids = set(ot["vessel_id"]) == set(nt["vessel_id"])
num = [c for c in ot.columns if c in nt.columns and pd.api.types.is_numeric_dtype(ot[c])]
a = ot.set_index("vessel_id")[num].sort_index()
b = nt.set_index("vessel_id")[num].reindex(a.index)
diff = (~np.isclose(a.values, b.values, equal_nan=True)).sum()
print(f"Same test vessels: {same_ids} ({len(ot):,} vs {len(nt):,}) | differing feature values: {diff:,}")
print("PASS - test set identical, comparisons stay fair." if same_ids and diff == 0 else
      "CHECK - test set changed; paste this section before going further.")
print("\nDone.")
