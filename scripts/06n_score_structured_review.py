"""
06n_score_structured_review.py
Scores the STRUCTURED RE-REVIEW of the 2025 primary population (E01-E30) alongside the original
researcher review, without changing the frozen model or the pre-declared analysis of 06k.

What it reports
  1. Population description: how many of the 30 vessels fished inside Kenya's EEZ (AIS apparent
     fishing), had other at-sea activity there, or qualified through port visits only.
  2. Pre-declared test, for EACH review: one-sided Spearman between the suspicion rating and the
     frozen risk score, vessels with sufficient data (06f rule); then all assessable vessels;
     Mann-Whitney High/Very High vs Low/Medium.
  3. 'NA' handling: a rating of NA (insufficient evidence to judge) is excluded from the tests.
     Sensitivity: the same tests with NA coded as 1 (the original protocol's rule).
  4. Exploratory subgroups (declared as such): vessels that fished inside the EEZ; vessels with
     any at-sea activity inside the EEZ.
  5. Consistency between the two reviews: weighted kappa and Spearman. Because both reviews were
     made by the researcher this is INTRA-rater consistency, unless --independent is given.
  6. Indicator frequencies in the structured re-review, overall and by model band.

Input workbooks (same layout as eez_census_review_R1.xlsx, sheet 'Review', header on row 3):
  original review : outputs\\review\\eez_census_review_R1.xlsx
  re-review       : outputs\\review\\eez_census_review_R1b.xlsx   (or --book <path>)
  The 'Suspicion rating (1-5)' column takes 1-5 or NA. Indicator columns take Y (blank = not seen).

Run from project root, one line at a time:
  Make a clean re-review workbook (only if you do not already have one):
    python scripts\\06n_score_structured_review.py --make-book
  Score, once ALL ratings are entered and frozen:
    python scripts\\06n_score_structured_review.py > outputs\\06n_log.txt
    type outputs\\06n_log.txt
Options: --book <path>   --label <name, default R1b>   --independent (second rater was a different person)
         --na E28,E30   treat these Review IDs as NA (cannot assess) for the analysis only
         --set E23=3,E28=3   verified ratings for a sensitivity analysis (workbook unchanged)
Single review: python scripts\06n_score_structured_review.py --book outputs\review\eez_census_review_R1.xlsx --label R1 --na E28,E30
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

BASE = Path(__file__).resolve().parent.parent
FEAT, REVIEW, TABLES = BASE / "data" / "features", BASE / "outputs" / "review", BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
KEY = REVIEW / "ANSWER_KEY_eez_census_do_not_share.csv"
ORIGINAL = REVIEW / "eez_census_review_R1.xlsx"
BLANK = REVIEW / "eez_census_review_R2.xlsx"


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


LABEL = arg("--label", "R1b")
BOOK = Path(arg("--book", REVIEW / f"eez_census_review_{LABEL}.xlsx"))
RATING = "Suspicion rating (1-5)"
INDICATORS = ["AIS gaps in/near EEZ", "Loitering or meeting at sea", "Fishing pattern inside EEZ",
              "Identity inconsistency (name/flag/MMSI)", "Unusual port behaviour", "Other"]
RUBRIC = [
    ("1", "No concern", "Observable activity with no concerning behaviour."),
    ("2", "Minor", "A weak or isolated indicator, or limited evidence, with a plausible innocent explanation."),
    ("3", "Some concern", "One clear behavioural or contextual indicator."),
    ("4", "Suspicious", "Repeated strong behaviour, or two or more meaningful indicators together."),
    ("5", "Highly suspicious", "A strong combination of repeated, independent indicators warranting the highest priority."),
    ("NA", "Cannot assess", "Too little observable activity to judge. Not the same as 1 (no concern)."),
]
pd.set_option("display.width", 220)


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def mm(v):
    try:
        f = float(v)
        return str(int(f)) if f > 0 else ""
    except (TypeError, ValueError):
        return ""


# ------------------------------------------------------------------ make a clean workbook
if "--make-book" in sys.argv:
    from openpyxl import load_workbook
    if BOOK.exists():
        sys.exit(f"{BOOK.name} already exists - not overwritten.")
    if not BLANK.exists():
        sys.exit("Blank census workbook (eez_census_review_R2.xlsx) not found - run 06k first.")
    shutil.copy2(BLANK, BOOK)
    wb = load_workbook(BOOK)
    wb["Instructions"]["A1"] = ("Structured re-review - fishing-related vessels active in Kenya's EEZ, 2025 "
                                f"(review {LABEL})")
    g = wb["Rating guide"]
    for i, (r, lab, txt) in enumerate(RUBRIC, start=2):
        g.cell(i, 1, r), g.cell(i, 2, lab), g.cell(i, 3, txt)
    g.cell(9, 1, "Membership of this list means fishing-related activity associated with Kenya's EEZ in 2025; "
                 "it does not mean the vessel fished inside the EEZ. Record where fishing took place in Notes.")
    ws = wb["Review"]
    ws["D3"] = RATING
    ws["A2"] = "Rating: 1-5, or NA if there is too little activity to judge. Indicators: Y if seen."
    wb.save(BOOK)
    print(f"Created {BOOK.relative_to(BASE)} (Review IDs and MMSIs as in the census; model scores not included).")
    sys.exit()


# ------------------------------------------------------------------ read reviews
def read_review(path):
    rv = pd.read_excel(path, sheet_name="Review", header=2, dtype=str, keep_default_na=False)  # keep "NA" as text
    rv = rv[rv["Review ID"].astype(str).str.match(r"^E\d+")].set_index("Review ID")
    raw = rv[RATING].astype(str).str.strip().str.upper()
    na = raw.isin(["NA", "N/A", "INSUFFICIENT", "CANNOT ASSESS"])
    rating = pd.to_numeric(raw.where(~na), errors="coerce")
    out = pd.DataFrame({"rating": rating, "is_na": na, "MMSI_review": rv["MMSI"].map(mm)})
    for c in INDICATORS:
        out[c] = rv[c].astype(str).str.strip().str.upper().eq("Y") if c in rv.columns else False
    out["notes"] = rv.get("Notes", pd.Series("", index=rv.index)).fillna("")
    # --set E23=3,E28=3 : verified ratings for a sensitivity analysis (the workbook itself stays frozen)
    for pair in (arg("--set", "") or "").split(","):
        if "=" in pair:
            rid, val = [x.strip() for x in pair.split("=", 1)]
            if val.upper() != "NA" and val not in {"1", "2", "3", "4", "5"}:
                sys.exit(f"--set {rid}={val}: the rating must be 1, 2, 3, 4, 5 or NA (e.g. --set E23=3,E28=4).")
            if rid in out.index:
                out.loc[rid, ["rating", "is_na"]] = [np.nan, True] if val.upper() == "NA" else [float(val), False]
    # --na E28,E30 : treat these ratings as NA (cannot assess) without editing the frozen workbook
    for rid in (arg("--na", "") or "").split(","):
        if rid.strip() in out.index:
            out.loc[rid.strip(), ["rating", "is_na"]] = [np.nan, True]
    return out


if not KEY.exists():
    sys.exit("Answer key not found - run 06k first.")
if not BOOK.exists():
    sys.exit(f"{BOOK.relative_to(BASE)} not found. Use --book <path>, or --make-book to create it.")
key = pd.read_csv(KEY, dtype={"vessel_id": str}).set_index("Review ID")
key["score"] = pd.to_numeric(key["risk_score_stratified"], errors="coerce")
new = read_review(BOOK)
done = new["rating"].notna() | new["is_na"]
print(f"Re-review {LABEL}: {int(done.sum())} of {len(new)} vessels completed "
      f"({int(new['is_na'].sum())} rated NA) - {BOOK.name}")
if done.sum() < len(new):
    print("WARNING: not all vessels are rated. Score only once the review is complete and frozen.")
reviews = {LABEL: new}
if ORIGINAL.exists() and ORIGINAL.resolve() != BOOK.resolve():
    reviews["R1 (original)"] = read_review(ORIGINAL)

# ------------------------------------------------------------------ 1. population description
line("1. WHAT 'ACTIVE IN KENYA'S EEZ' MEANT FOR THESE VESSELS (2025 primary population)")
pp = pd.read_csv(FEAT / "eez_primary_population_test.csv", dtype=str)
num = [c for c in ("fishing_hours_eez", "gaps_in", "loitering_in", "encounters_in", "port_visits_in") if c in pp.columns]
for c in num:
    pp[c] = pd.to_numeric(pp[c], errors="coerce").fillna(0)
pp["MMSI"] = pp["MMSI"].map(mm)
by = pp.groupby("MMSI")[num].sum()
by["fished_in_eez"] = by["fishing_hours_eez"] > 0
at_sea = by[[c for c in ("gaps_in", "loitering_in", "encounters_in") if c in by]].sum(axis=1) > 0
by["at_sea_in_eez"] = by["fished_in_eez"] | at_sea
by["port_only"] = ~by["at_sea_in_eez"] & (by.get("port_visits_in", 0) > 0)
print(f"Distinct vessels: {len(by)} | apparent fishing inside the EEZ: {int(by['fished_in_eez'].sum())} | "
      f"other at-sea activity only: {int((by['at_sea_in_eez'] & ~by['fished_in_eez']).sum())} | "
      f"port visits only: {int(by['port_only'].sum())}")
print("Reading: membership means fishing-related activity associated with the EEZ, not fishing inside it.")

frame = key.join(new.add_prefix("new_"))
frame["MMSI"] = frame["new_MMSI_review"]
frame = frame.join(by[["fished_in_eez", "at_sea_in_eez", "port_only"]], on="MMSI")
for name, rv in reviews.items():
    frame[name] = rv["rating"]
    frame[name + "_na"] = rv["is_na"]


# ------------------------------------------------------------------ 2-4. tests
def test(d, col, na_as_one=False):
    r = d[col].where(~(d[col + "_na"] & na_as_one), 1.0) if na_as_one else d[col]
    d = d.assign(r=r).dropna(subset=["r", "score"])
    if len(d) < 5:
        return None
    rho, p2 = spearmanr(d["score"], d["r"])
    p1 = p2 / 2 if rho > 0 else 1 - p2 / 2
    hi = d[d["risk_band_stratified"].isin(["High", "Very High"])]["r"]
    lo = d[d["risk_band_stratified"].isin(["Low", "Medium"])]["r"]
    mw = mannwhitneyu(hi, lo, alternative="greater") if len(hi) and len(lo) else None
    return {"n": len(d), "spearman_rho": round(rho, 3), "p_one_sided": round(p1, 4),
            "mean_high_vh": round(hi.mean(), 2) if len(hi) else np.nan, "n_high_vh": len(hi),
            "mean_low_med": round(lo.mean(), 2) if len(lo) else np.nan, "n_low_med": len(lo),
            "MannWhitney_p": round(mw.pvalue, 4) if mw else np.nan}


SUBSETS = [("PRE-DECLARED: sufficient data", lambda d: d["data_sufficiency"] == "Sufficient"),
           ("all vessels", lambda d: pd.Series(True, index=d.index)),
           ("exploratory: fished inside EEZ", lambda d: d["fished_in_eez"].fillna(False).astype(bool)),
           ("exploratory: any at-sea activity in EEZ", lambda d: d["at_sea_in_eez"].fillna(False).astype(bool))]
rows = []
for name in reviews:
    for sname, f in SUBSETS:
        for na_rule in ("NA excluded", "NA coded as 1"):
            res = test(frame[f(frame)], name, na_as_one=(na_rule == "NA coded as 1"))
            if res:
                rows.append({"review": name, "vessels": sname, "NA rule": na_rule, **res})
res = pd.DataFrame(rows)
line("2-4. DOES SUSPICION RISE WITH THE MODEL'S RISK SCORE? (one-sided Spearman)")
show = res[res["NA rule"] == "NA excluded"].drop(columns="NA rule")
print(show.to_string(index=False))
line("SENSITIVITY: NA coded as 1 (the original protocol's rule)")
print(res[res["NA rule"] == "NA coded as 1"].drop(columns="NA rule").to_string(index=False))
res.to_csv(TABLES / f"06n_review_results_{LABEL}.csv", index=False)
print("\nReport the PRE-DECLARED row of EACH review. Subgroup rows are exploratory (defined after the first review).")

# ------------------------------------------------------------------ 5. consistency
if len(reviews) == 2:
    other = [n for n in reviews if n != LABEL][0]
    kind = "INTER-rater agreement (different people)" if "--independent" in sys.argv else \
           "INTRA-rater consistency (same researcher, two occasions)"
    line(f"5. {kind}: {other} vs {LABEL}")
    both = frame.dropna(subset=[other, LABEL])
    if len(both) >= 5:
        from sklearn.metrics import cohen_kappa_score
        kap = cohen_kappa_score(both[other].astype(int), both[LABEL].astype(int), weights="quadratic")
        print(f"Vessels rated 1-5 in both: {len(both)} | quadratic-weighted kappa {kap:.2f} | "
              f"Spearman {spearmanr(both[other], both[LABEL]).correlation:.2f}")
        print(pd.crosstab(both[other].astype(int), both[LABEL].astype(int),
                          rownames=[other], colnames=[LABEL]).to_string())
        moved = both[(both[other] - both[LABEL]).abs() >= 2]
        print(f"Vessels whose rating changed by 2 or more points: {len(moved)}")

# ------------------------------------------------------------------ 6. indicators
line(f"6. INDICATORS RECORDED IN {LABEL} (number of vessels)")
ind = pd.DataFrame({c: frame["new_" + c] for c in INDICATORS})
print("All vessels:", {c: int(ind[c].sum()) for c in INDICATORS})
grp = frame["risk_band_stratified"].map(lambda b: "High/Very High" if b in ("High", "Very High") else "Low/Medium")
print(ind.groupby(grp).sum().astype(int).to_string())

frame.drop(columns=[c for c in frame.columns if c.startswith("new_") and c[4:] in INDICATORS]).reset_index().to_csv(
    TABLES / f"06n_review_with_key_{LABEL}.csv", index=False)
print(f"\nSaved outputs\\tables\\06n_review_results_{LABEL}.csv and 06n_review_with_key_{LABEL}.csv")
print("Done.")
