"""
06c_stratified_scores_and_review.py
Final (frozen) scoring step + blind analyst review.

MODE 1 (default): build
  * Takes the v2 ensemble scores (06_unsupervised_risk_model.py --v2).
  * Re-ranks every vessel WITHIN its exposure group (months observed:
    1 | 2-3 | 4-6 | 7+) against the dev vessels of the same group, so the
    remaining exposure effect (rho ~ +0.27) cannot drive the ranking.
    This rule was fixed before looking at any results.
  * Assigns the four risk bands on the stratified percentile.
  * Builds a BLIND review workbook for 2025 (test) vessels:
      20 highest-risk vessels + 20 random Low-band vessels, shuffled,
      with no scores or group shown. The answer key is saved separately.

MODE 2: --score
  * Reads the completed review workbook + answer key and tests whether
    analysts rated the high-risk group as more suspicious than controls.

Run from project root:
  python scripts\\06c_stratified_scores_and_review.py > outputs\\06c_log.txt
  type outputs\\06c_log.txt
  ... reviewer completes outputs\\review\\blind_review_2025.xlsx ...
  python scripts\\06c_stratified_scores_and_review.py --score
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
TABLES = BASE / "outputs" / "tables"
REVIEW = BASE / "outputs" / "review"
TABLES.mkdir(parents=True, exist_ok=True)
REVIEW.mkdir(parents=True, exist_ok=True)

SEED = 2025
N_TOP, N_CONTROL = 20, 20
EXPO_BINS = [0, 1, 3, 6, 10_000]
EXPO_LABELS = ["1", "2-3", "4-6", "7+"]
BANDS = [(0, 50, "Low"), (50, 80, "Medium"), (80, 95, "High"), (95, 100.01, "Very High")]
BAND_ORDER = [b[2] for b in BANDS]
WORKBOOK = REVIEW / "blind_review_2025.xlsx"
KEY = REVIEW / "ANSWER_KEY_do_not_share.csv"

INDICATORS = ["AIS gaps in/near EEZ", "Loitering or meeting at sea", "Fishing pattern inside EEZ",
              "Identity inconsistency (name/flag/MMSI)", "Unusual port behaviour", "Other"]
RATING_GUIDE = [
    (1, "No concern", "Track consistent with normal transit or fishing; AIS continuous."),
    (2, "Minor", "An isolated oddity with a plausible innocent explanation."),
    (3, "Some concern", "One clear indicator (e.g. unexplained AIS gap near the EEZ)."),
    (4, "Suspicious", "Two or more indicators that together suggest possible IUU activity."),
    (5, "Highly suspicious", "Strong, consistent pattern (e.g. repeated dark periods with fishing "
                             "inside the EEZ, or at-sea meetings with carriers)."),
]


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def band(p):
    for lo, hi, name in BANDS:
        if lo <= p < hi:
            return name
    return BANDS[-1][2]


# ======================================================================
# MODE 2: score the completed review
# ======================================================================
if "--score" in sys.argv:
    line("SCORING THE BLIND REVIEW")
    rv = pd.read_excel(WORKBOOK, sheet_name="Review", header=2)
    key = pd.read_csv(KEY)
    rv = rv.rename(columns={"Suspicion rating (1-5)": "rating"})
    m = key.merge(rv[["Review ID", "rating"]], on="Review ID", how="left")
    m["rating"] = pd.to_numeric(m["rating"], errors="coerce")
    done = m["rating"].notna().sum()
    print(f"Ratings completed: {done} of {len(m)}")
    if done < len(m):
        print("  Missing:", ", ".join(m.loc[m["rating"].isna(), "Review ID"]))
    m = m.dropna(subset=["rating"])
    if m.empty or m["group"].nunique() < 2:
        sys.exit("\nNo usable ratings yet. Complete the 'Suspicion rating (1-5)' column in "
                 f"{WORKBOOK.name}, save it, then run --score again.")
    top, ctl = m[m["group"] == "high_risk"]["rating"], m[m["group"] == "control"]["rating"]
    u = mannwhitneyu(top, ctl, alternative="greater")
    a, b = int((top >= 4).sum()), int((ctl >= 4).sum())
    odds, p_f = fisher_exact([[a, len(top) - a], [b, len(ctl) - b]], alternative="greater")
    res = pd.DataFrame([
        {"group": "High-risk (top 20)", "n": len(top), "mean_rating": round(top.mean(), 2),
         "median_rating": top.median(), "rated_4_or_5": a, "share_4_or_5_%": round(100 * a / max(1, len(top)), 1)},
        {"group": "Control (random Low)", "n": len(ctl), "mean_rating": round(ctl.mean(), 2),
         "median_rating": ctl.median(), "rated_4_or_5": b, "share_4_or_5_%": round(100 * b / max(1, len(ctl)), 1)},
    ])
    print(res.to_string(index=False))
    print(f"\nMann-Whitney U (high-risk > control): U = {u.statistic:.1f}, one-sided p = {u.pvalue:.4f}")
    print(f"Fisher exact on 'rated 4-5':          odds ratio = {odds:.2f}, one-sided p = {p_f:.4f}")
    print(f"Precision at {len(top)} (share of top vessels rated 4-5): {100 * a / max(1, len(top)):.1f}%")
    res.to_csv(TABLES / "06c_blind_review_results.csv", index=False)
    print(f"\nSaved: {TABLES / '06c_blind_review_results.csv'}")

    # ---- Secondary (exploratory): which score tracks the ratings better? ----
    print("\n" + "=" * 80)
    print("SECONDARY (exploratory): ISOLATION FOREST vs ENSEMBLE against analyst ratings")
    print("=" * 80)
    fs = pd.read_csv(FEATURES / "risk_scores_test_final.csv", dtype={"vessel_id": str},
                     usecols=lambda c: c in {"vessel_id", "pct_IsolationForest", "pct_Ensemble",
                                             "risk_score_stratified"})
    mm = m.merge(fs.drop(columns=[c for c in ("risk_score_stratified",) if c in m.columns],
                         errors="ignore"), on="vessel_id", how="left")
    scores = {"Ensemble (final, stratified)": "risk_score_stratified",
              "Ensemble (unstratified)": "pct_Ensemble",
              "Isolation Forest": "pct_IsolationForest"}
    from scipy.stats import spearmanr
    sec = []
    for label, col in scores.items():
        if col not in mm.columns or mm[col].isna().all():
            continue
        d = mm.dropna(subset=[col])
        rho = spearmanr(d[col], d["rating"])
        top10 = d.nlargest(10, col)
        sec.append({"score": label, "n": len(d), "spearman_rho_vs_rating": round(rho.correlation, 3),
                    "p_value": round(rho.pvalue, 4),
                    "mean_rating_top10_by_this_score": round(top10["rating"].mean(), 2),
                    "share_4_or_5_top10_%": round(100 * (top10["rating"] >= 4).mean(), 1)})
    sec = pd.DataFrame(sec)
    print(sec.to_string(index=False))
    print("\nCaveat: the 40 vessels were SAMPLED on the ensemble score (top 20 + random Low),")
    print("so this comparison is conditional on that sample. Treat it as exploratory evidence")
    print("for or against the Isolation Forest recommendation, not as a definitive test.")
    sec.to_csv(TABLES / "06c_blind_review_score_comparison.csv", index=False)
    print(f"Saved: {TABLES / '06c_blind_review_score_comparison.csv'}")
    sys.exit(0)

# ======================================================================
# MODE 1: stratified scores + review workbook
# ======================================================================
line("1. EXPOSURE-STRATIFIED RISK SCORES")
scored = {}
for split in ("dev", "test"):
    rs = pd.read_csv(FEATURES / f"risk_scores_{split}_v2.csv", dtype={"vessel_id": str})
    fx = pd.read_csv(FEATURES / f"vessel_features_{split}_v2.csv", dtype={"vessel_id": str},
                     low_memory=False)
    keep = ["vessel_id", "ref_exposure_months"] + [c for c in ("vessel_flag", "vessel_type") if c in fx.columns]
    rs = rs.merge(fx[keep], on="vessel_id", how="left")
    rs["ref_exposure_months"] = rs["ref_exposure_months"].fillna(1)
    rs["exposure_group"] = pd.cut(rs["ref_exposure_months"], EXPO_BINS, labels=EXPO_LABELS)
    scored[split] = rs

dev, test = scored["dev"], scored["test"]
ref = {g: np.sort(dev.loc[dev["exposure_group"] == g, "pct_Ensemble"].values) for g in EXPO_LABELS}
print("Dev vessels per exposure group:", {g: len(v) for g, v in ref.items()})


def strat_pct(df):
    out = np.empty(len(df))
    for i, (g, s) in enumerate(zip(df["exposure_group"], df["pct_Ensemble"])):
        r = ref[g]
        out[i] = 100.0 * np.searchsorted(r, s, side="right") / len(r)
    return out


for name, df in (("dev", dev), ("test", test)):
    df["risk_score_stratified"] = strat_pct(df).round(2)
    df["risk_band_stratified"] = [band(p) for p in df["risk_score_stratified"]]
    rho_old = spearmanr(df["pct_Ensemble"], df["ref_exposure_months"]).correlation
    rho_new = spearmanr(df["risk_score_stratified"], df["ref_exposure_months"]).correlation
    print(f"{name.upper()}: Spearman(risk, months observed)  before {rho_old:+.3f}  ->  after {rho_new:+.3f}")
    df.sort_values("risk_score_stratified", ascending=False).to_csv(
        FEATURES / f"risk_scores_{name}_final.csv", index=False)
    print(f"  Saved: {FEATURES / f'risk_scores_{name}_final.csv'}")

bc = pd.DataFrame({s: scored[s]["risk_band_stratified"].value_counts().reindex(BAND_ORDER, fill_value=0)
                   for s in ("dev", "test")})
bc["dev_%"] = (100 * bc["dev"] / bc["dev"].sum()).round(1)
bc["test_%"] = (100 * bc["test"] / bc["test"].sum()).round(1)
print("\nRisk bands (stratified):")
print(bc.to_string())
bc.to_csv(TABLES / "06c_band_counts_final.csv")

line("2. FINAL PRE-SPECIFIED CHECK - IUU-LISTED VESSELS (reported once, not used to tune)")
lst = dev[dev["iuu_listed"].astype(str).str.lower() == "true"]
if len(lst):
    print(lst[["iuu_name", "ref_exposure_months", "pct_Ensemble", "risk_score_stratified",
               "risk_band_stratified"]].to_string(index=False))
    rng = np.random.default_rng(SEED)
    obs = lst["risk_score_stratified"].mean()
    pool = dev["risk_score_stratified"].values
    null = np.array([pool[rng.choice(len(pool), len(lst), replace=False)].mean() for _ in range(10000)])
    print(f"Mean stratified percentile {obs:.1f} vs chance 50 | permutation p = "
          f"{(np.sum(null >= obs) + 1) / 10001:.4f}")
    lst.to_csv(TABLES / "06c_listed_vessels_final.csv", index=False)

# ----------------------------------------------------------------------
line("3. BLIND REVIEW SAMPLE (2025 test vessels)")
if WORKBOOK.exists() and "--rebuild" not in sys.argv:
    sys.exit(f"{WORKBOOK.name} already exists - not overwritten (a reviewer may have started).\n"
             f"Add --rebuild to replace it, or run with --score to analyse it.")
rng = np.random.default_rng(SEED)
t = test.sort_values("risk_score_stratified", ascending=False)
top = t.head(N_TOP).assign(group="high_risk")
low_pool = t[t["risk_band_stratified"] == "Low"]
ctl = low_pool.iloc[rng.choice(len(low_pool), N_CONTROL, replace=False)].assign(group="control")
sample = pd.concat([top, ctl]).sample(frac=1, random_state=SEED).reset_index(drop=True)
sample["Review ID"] = [f"R{i + 1:02d}" for i in range(len(sample))]
mmsi_col = next((c for c in ("ssvid", "mmsi", "vessel_ssvid") if c in sample.columns), None)
sample["MMSI"] = (sample[mmsi_col].astype(str).str.replace(r"\.0$", "", regex=True)
                  if mmsi_col else "")

sample[["Review ID", "vessel_id", "MMSI", "group", "risk_score_stratified",
        "risk_band_stratified", "ref_exposure_months"]].to_csv(KEY, index=False)
print(f"Sample: {N_TOP} high-risk + {N_CONTROL} random Low-band vessels, shuffled.")
print(f"Answer key (keep away from the reviewer): {KEY}")

# ---------- workbook ----------
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

wb = Workbook()
HEAD = PatternFill("solid", fgColor="1F3A5F")
INPUT = PatternFill("solid", fgColor="FFF7E0")
thin = Side(style="thin", color="C9C9C9")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
WHITE_B = Font(bold=True, color="FFFFFF", name="Arial", size=10)
BODY = Font(name="Arial", size=10)

# Sheet 1: instructions
ws = wb.active
ws.title = "Instructions"
text = [
    ("Blind vessel review - Kenya EEZ, 2025", True),
    ("", False),
    ("Purpose: an independent check of the risk model. Each vessel below was chosen by the model "
     "either because it ranked very high or at random from the lowest-risk group. Which is which is "
     "deliberately hidden. Please judge each vessel only on what you see in its track.", False),
    ("", False),
    ("How to review each vessel", True),
    ("1. Open Global Fishing Watch Map (globalfishingwatch.org/map) and search the MMSI shown.", False),
    ("2. Set the time range to 1 Jan 2025 - 31 Dec 2025 and focus on activity in or near Kenya's EEZ.", False),
    ("3. Look at AIS gaps, loitering, encounters, apparent fishing, port visits and identity history.", False),
    ("4. On the 'Review' sheet, give a suspicion rating (1-5, see 'Rating guide'), mark any indicators "
     "seen (Y), and add brief notes.", False),
    ("5. Rate every vessel independently. Do not look up the model outputs.", False),
    ("", False),
    ("If a vessel cannot be found or has too little data, rate it 1 and write 'insufficient data' in Notes.", False),
]
for r, (s, bold) in enumerate(text, 1):
    c = ws.cell(row=r, column=1, value=s)
    c.font = Font(name="Arial", size=12 if r == 1 else 10, bold=bold)
    c.alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 110

# Sheet 2: rating guide
g = wb.create_sheet("Rating guide")
for j, h in enumerate(["Rating", "Label", "What it means"], 1):
    c = g.cell(row=1, column=j, value=h)
    c.font, c.fill, c.border = WHITE_B, HEAD, BOX
for i, (n, lab, desc) in enumerate(RATING_GUIDE, 2):
    for j, v in enumerate([n, lab, desc], 1):
        c = g.cell(row=i, column=j, value=v)
        c.font, c.border = BODY, BOX
        c.alignment = Alignment(wrap_text=True, vertical="top")
g.column_dimensions["A"].width = 8
g.column_dimensions["B"].width = 20
g.column_dimensions["C"].width = 90

# Sheet 3: review form
rv = wb.create_sheet("Review")
rv["A1"] = "Reviewer name:"
rv["C1"] = "Review date:"
for ref_ in ("A1", "C1"):
    rv[ref_].font = Font(name="Arial", size=10, bold=True)
rv["B1"].fill = INPUT
rv["D1"].fill = INPUT
headers = ["Review ID", "MMSI", "GFW vessel ID", "Suspicion rating (1-5)"] + INDICATORS + ["Notes"]
for j, h in enumerate(headers, 1):
    c = rv.cell(row=3, column=j, value=h)
    c.font, c.fill, c.border = WHITE_B, HEAD, BOX
    c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
rv.row_dimensions[3].height = 45

dv_rating = DataValidation(type="whole", operator="between", formula1="1", formula2="5",
                           showErrorMessage=True, error="Enter a whole number from 1 to 5.")
dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
rv.add_data_validation(dv_rating)
rv.add_data_validation(dv_yn)
for i, r in sample.iterrows():
    row = 4 + i
    vals = [r["Review ID"], r["MMSI"], r["vessel_id"], None] + [None] * len(INDICATORS) + [None]
    for j, v in enumerate(vals, 1):
        c = rv.cell(row=row, column=j, value=v)
        c.font, c.border = BODY, BOX
        if j >= 4:
            c.fill = INPUT
    rv.cell(row=row, column=2).number_format = "@"
    dv_rating.add(rv.cell(row=row, column=4))
    for j in range(5, 5 + len(INDICATORS)):
        dv_yn.add(rv.cell(row=row, column=j))
widths = [10, 14, 40, 12] + [14] * len(INDICATORS) + [50]
for j, w in enumerate(widths, 1):
    rv.column_dimensions[rv.cell(row=3, column=j).column_letter].width = w
rv.freeze_panes = "D4"
wb.active = wb.index(ws)
wb.save(WORKBOOK)
print(f"Review workbook: {WORKBOOK}")
print("Done.")
