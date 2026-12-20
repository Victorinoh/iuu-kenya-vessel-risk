"""
03d_build_extended_workspace.py
Remedy row 5 (part 2): builds a SEPARATE workspace, ext\, holding the extended
dataset (development 2017-2024, test 2025 unchanged). Your frozen 2021-2025 files
in data\ are never touched.

What it does
  1. Creates ext\data\raw\ with each raw file = 2021-2025 file (data\raw) + the
     2017-2020 yearly files (data\raw_hist, from 01d), duplicates removed.
  2. Copies data\external\ and the pipeline scripts into ext\.
  3. In the copy of 03_data_preparation.py ONLY, sets DEV_YEARS = 2017..2024.
     Everything else (bounding box, cleaning, features, the vessel-level split rule)
     is identical, so the test set (vessels active in 2025, 2025 records only) is the
     same as before.

Run from project root:
    python scripts\\03d_build_extended_workspace.py              (2017-2024)
    python scripts\\03d_build_extended_workspace.py --from 2019  (2019-2024)
Re-running rebuilds ext\\ from scratch for the chosen start year. Then follow the run order it prints (or ext\\README_ext.txt).
"""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW, HIST = BASE / "data" / "raw", BASE / "data" / "raw_hist"
EXT = BASE / "ext"
START = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 2017
DEV_YEARS_EXT = list(range(START, 2025))
SCRIPTS = ["03_data_preparation.py", "04_feature_engineering.py", "06b_diagnostics.py",
           "04b_exposure_normalised_features.py", "03c_gfw_identity_pull.py",
           "06_unsupervised_risk_model.py", "06c_stratified_scores_and_review.py",
           "06e_fishing_population_check.py", "06f_insufficient_data_flag.py"]

if not HIST.exists() or not any(HIST.glob("*.csv")):
    raise SystemExit("data\\raw_hist\\ is empty - run 01d_acquire_2017_2020.py first.")

if EXT.exists():
    shutil.rmtree(EXT)                       # always rebuild cleanly for the chosen start year
print(f"Development years in ext: {DEV_YEARS_EXT[0]}-{DEV_YEARS_EXT[-1]}")
for d in ("data/raw", "data/processed", "data/features", "data/external", "scripts", "logs",
          "outputs/tables", "outputs/figures"):
    (EXT / d).mkdir(parents=True, exist_ok=True)

print("=" * 80 + "\n1. MERGING RAW FILES (2017-2020 + 2021-2025)\n" + "=" * 80)
rows = []
for stem in ("events_gaps", "events_encounters", "events_port_visits", "events_loitering", "fishing_effort"):
    parts = []
    cur = RAW / f"{stem}.csv"
    if cur.exists():
        parts.append(pd.read_csv(cur, low_memory=False))
    hist = [h for h in sorted(HIST.glob(f"{stem}_20*.csv")) if int(h.stem[-4:]) >= START]
    hist_n = 0
    for h in hist:
        d = pd.read_csv(h, low_memory=False)
        hist_n += len(d)
        parts.append(d)
    if not parts:
        print(f"  {stem}: nothing found")
        continue
    m = pd.concat(parts, ignore_index=True)
    before = len(m)
    key = "id" if "id" in m.columns and stem.startswith("events") else None
    m = m.drop_duplicates(subset=[key] if key else None)
    m.to_csv(EXT / "data" / "raw" / f"{stem}.csv", index=False)
    rows.append({"file": stem, "2021-2025": len(parts[0]) if cur.exists() else 0,
                 "2017-2020": hist_n, "duplicates_removed": before - len(m), "merged": len(m)})
print(pd.DataFrame(rows).to_string(index=False))

for f in ("vessel_identity.csv", "manifest.json"):
    if (RAW / f).exists():
        shutil.copy2(RAW / f, EXT / "data" / "raw" / f)
for f in (BASE / "data" / "external").glob("*"):
    if f.is_file():
        shutil.copy2(f, EXT / "data" / "external" / f.name)

print("\n" + "=" * 80 + "\n2. COPYING SCRIPTS\n" + "=" * 80)
for s in SCRIPTS:
    src = BASE / "scripts" / s
    if not src.exists():
        print(f"  {s}: not found in scripts\\ (skip; copy it later if needed)")
        continue
    txt = src.read_text(encoding="utf-8")
    if s == "03_data_preparation.py":
        new, n = re.subn(r"DEV_YEARS\s*=\s*\[[^\]]*\]", f"DEV_YEARS  = {DEV_YEARS_EXT}", txt, count=1)
        if n != 1:
            raise SystemExit("Could not find DEV_YEARS in 03_data_preparation.py - paste its top lines.")
        txt = new
        print(f"  {s}: copied, DEV_YEARS set to {DEV_YEARS_EXT[0]}-{DEV_YEARS_EXT[-1]}")
    else:
        print(f"  {s}: copied unchanged")
    (EXT / "scripts" / s).write_text(txt, encoding="utf-8")
if (BASE / ".env").exists():
    shutil.copy2(BASE / ".env", EXT / ".env")

steps = r"""RUN ORDER (extended dataset). Run each line on its own, starting in the ext folder:

    cd ext
    python scripts\03_data_preparation.py
    python scripts\04_feature_engineering.py
    python scripts\06b_diagnostics.py > outputs\06b_log.txt
    python scripts\04b_exposure_normalised_features.py > outputs\04b_log.txt
    cd ..
    python scripts\03e_compare_extended.py > outputs\03e_log.txt
    type outputs\03e_log.txt

Notes: 06b will say risk_scores are missing - that is expected (no model has been run on ext yet).
       Do NOT run any model in ext until 03e has been checked.
"""
(EXT / "README_ext.txt").write_text(steps, encoding="utf-8")
print("\n" + steps)
