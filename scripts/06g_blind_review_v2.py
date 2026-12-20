"""
06g_blind_review_v2.py
Remedy row 6: blind analyst review, redesigned BEFORE any ratings were made.

Why a v2: the first workbook (06c) sampled the top 20 of ALL scored objects. Since then
we found that ~2/3 of objects are gear buoys and that, in 2025, ~2/3 of the Very High
band are vessels seen only once ("insufficient data"). Reviewing buoys and single
glimpses would test nothing useful. The original workbook had no ratings (unchanged
since creation), so the design can still be fixed in advance without bias.

PRE-DECLARED DESIGN (fixed before any rating)
  Population : 2025 test vessels that are FISHING / CARRIER / BUNKER (GFW class)
               AND have sufficient data (06f rule).
  Score      : frozen ensemble, re-ranked within that population (06e, risk_score_fishing).
  Sample     : top 20 + 20 random from the lower half (score < 50), shuffled, seed 2025.
  Reviewers  : R1 (you) and, ideally, R2 (e.g. a KeFS / KCGS officer) - same vessels,
               same order, separate files, rated independently.
  Primary    : rating, top vs control, one-sided Mann-Whitney, by the INDEPENDENT reviewer
               (R2). R1 (the researcher) already knows some vessels from the IOTC/identity
               checks, so R1 is only partly blind and is reported as secondary. If no R2 can
               be found, R1 becomes primary and this limitation is stated.
  Secondary  : share rated 4-5 (precision at 20, Fisher exact); inter-rater agreement
               (quadratic-weighted Cohen's kappa) if both reviewers completed.

MODE 1 (default): build the workbooks + answer key
    python scripts\\06g_blind_review_v2.py > outputs\\06g_log.txt
MODE 2: score once ratings are in
    python scripts\\06g_blind_review_v2.py --score > outputs\\06g_score_log.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

BASE = Path(__file__).resolve().parent.parent
FEATURES, REVIEW, TABLES = BASE / "data" / "features", BASE / "outputs" / "review", BASE / "outputs" / "tables"
REVIEW.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
SEED, N_TOP, N_CTL = 2025, 20, 20
BOOKS = {"R1": REVIEW / "blind_review_v2_R1.xlsx", "R2": REVIEW / "blind_review_v2_R2.xlsx"}
KEY = REVIEW / "ANSWER_KEY_v2_do_not_share.csv"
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


# =========================================================== MODE 2: score
if "--score" in sys.argv:
    key = pd.read_csv(KEY, dtype=str)
    ratings = {}
    for rid, path in BOOKS.items():
        if not path.exists():
            continue
        rv = pd.read_excel(path, sheet_name="Review", header=2, dtype=str)
        rv = rv.rename(columns={"Suspicion rating (1-5)": "rating"})
        r = pd.to_numeric(rv.set_index("Review ID")["rating"], errors="coerce").dropna()
        print(f"{rid}: {len(r)} of {len(key)} vessels rated")
        if len(r):
            ratings[rid] = r
    if not ratings:
        sys.exit("No ratings yet - complete the 'Suspicion rating (1-5)' column and save, then re-run.")
    R = pd.DataFrame(ratings)
    key = key.set_index("Review ID").join(R)
    key["rating"] = key[list(ratings)].mean(axis=1)
    m = key.dropna(subset=["rating"])

    line("PRIMARY: are the model's top vessels rated more suspicious than controls?")
    rows = []
    for lab, src in [("combined", "rating")] + [(k, k) for k in ratings]:
        d = m.dropna(subset=[src])
        top, ctl = d[d["group"] == "high_risk"][src], d[d["group"] == "control"][src]
        if len(top) == 0 or len(ctl) == 0:
            continue
        u = mannwhitneyu(top, ctl, alternative="greater")
        a, b = int((top >= 4).sum()), int((ctl >= 4).sum())
        _, pf = fisher_exact([[a, len(top) - a], [b, len(ctl) - b]], alternative="greater")
        rows.append({"reviewer": lab, "n_top": len(top), "n_ctl": len(ctl),
                     "mean_top": round(top.mean(), 2), "mean_ctl": round(ctl.mean(), 2),
                     "AUC": round(u.statistic / (len(top) * len(ctl)), 3), "MannWhitney_p": round(u.pvalue, 4),
                     "top_rated_4_5": a, "ctl_rated_4_5": b, "Fisher_p": round(pf, 4)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(TABLES / "06g_review_results.csv", index=False)
    print("\nPrimary = the R2 row (independent reviewer); R1 and 'combined' are secondary."
          if "R2" in ratings else "\nOnly R1 available: R1 is primary (partly unblinded - state as a limitation).")

    if len(ratings) == 2:
        line("INTER-RATER AGREEMENT (R1 vs R2)")
        both = key.dropna(subset=["R1", "R2"])
        try:
            from sklearn.metrics import cohen_kappa_score
            kap = cohen_kappa_score(both["R1"].astype(int), both["R2"].astype(int), weights="quadratic")
        except Exception:
            kap = np.nan
        rho = spearmanr(both["R1"], both["R2"]).correlation
        print(f"Vessels rated by both: {len(both)} | weighted kappa = {kap:.2f} | Spearman = {rho:.2f}")
        print("Kappa guide: <0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate, 0.6-0.8 substantial, >0.8 almost perfect")
    key.reset_index().to_csv(TABLES / "06g_review_with_key.csv", index=False)
    print("\nDone.")
    sys.exit()

# =========================================================== MODE 1: build
if any(p.exists() for p in BOOKS.values()) and "--rebuild" not in sys.argv:
    sys.exit("v2 workbooks already exist - not overwritten (ratings may have started). Use --rebuild to replace.")

line("1. ELIGIBLE POPULATION (2025, fishing/carrier/bunker, sufficient data)")
fish = pd.read_csv(FEATURES / "risk_scores_test_fishing.csv", dtype={"vessel_id": str}, low_memory=False)
flg = pd.read_csv(FEATURES / "risk_scores_test_final_flagged.csv", dtype={"vessel_id": str},
                  usecols=lambda c: c in {"vessel_id", "data_sufficiency"})
t = fish.merge(flg, on="vessel_id", how="left")
print(f"Fishing/carrier/bunker test vessels: {len(t):,}")
t = t[t["data_sufficiency"] == "Sufficient"].copy()
print(f"... with sufficient data: {len(t):,}")
t["risk_score_fishing"] = pd.to_numeric(t["risk_score_fishing"], errors="coerce")
t = t.dropna(subset=["risk_score_fishing"]).sort_values("risk_score_fishing", ascending=False)

rng = np.random.default_rng(SEED)
top = t.head(N_TOP).assign(group="high_risk")
pool = t[(t["risk_score_fishing"] < 50) & ~t["vessel_id"].isin(top["vessel_id"])]
n_ctl = min(N_CTL, len(pool))
ctl = pool.iloc[rng.choice(len(pool), n_ctl, replace=False)].assign(group="control")
sample = pd.concat([top, ctl]).sample(frac=1, random_state=SEED).reset_index(drop=True)
sample["Review ID"] = [f"V{i + 1:02d}" for i in range(len(sample))]
def first_mmsi(r):
    for c in ("mmsi_id", "mmsi", "ssvid", "vessel_ssvid"):
        v = str(r.get(c, "")).replace(".0", "").strip()
        if v and v.lower() != "nan" and v != "0":
            return v
    return ""


sample["MMSI"] = sample.apply(first_mmsi, axis=1)
print(f"Vessels without any MMSI (reviewer must search the GFW vessel ID): {(sample['MMSI'] == '').sum()}")
print(f"Sample: {len(top)} top + {n_ctl} controls (score < 50, pool {len(pool)}), shuffled.")
print("Top-group score range: "
      f"{top['risk_score_fishing'].min():.1f}-{top['risk_score_fishing'].max():.1f} | "
      f"control range: {ctl['risk_score_fishing'].min():.1f}-{ctl['risk_score_fishing'].max():.1f}")
keep = ["Review ID", "vessel_id", "MMSI", "group", "risk_score_fishing", "risk_band_fishing",
        "gfw_shiptype", "gfw_geartype", "ais_flag"]
sample[[c for c in keep if c in sample.columns]].to_csv(KEY, index=False)
print(f"Answer key (keep away from reviewers): {KEY.relative_to(BASE)}")

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402

HEAD, INPUT = PatternFill("solid", fgColor="1F3A5F"), PatternFill("solid", fgColor="FFF7E0")
thin = Side(style="thin", color="C9C9C9")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
WHITE_B, BODY = Font(bold=True, color="FFFFFF", name="Arial", size=10), Font(name="Arial", size=10)


def build(path, rid):
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    text = [
        (f"Blind vessel review - Kenya EEZ, 2025 (reviewer {rid})", True), ("", False),
        ("Purpose: an independent check of a risk model. Each fishing or carrier vessel below was chosen "
         "either because the model ranked it high or at random from the lower-risk half. Which is which is "
         "hidden. Judge each vessel only on what you see in its 2025 activity.", False), ("", False),
        ("How to review each vessel", True),
        ("1. Open Global Fishing Watch Map (globalfishingwatch.org/map) and search the MMSI shown.", False),
        ("2. Set the time range to 1 Jan 2025 - 31 Dec 2025; focus on activity in or near Kenya's EEZ.", False),
        ("3. Look at AIS gaps, loitering, encounters, apparent fishing, port visits and identity history.", False),
        ("4. On the 'Review' sheet give a suspicion rating (1-5, see 'Rating guide'), mark indicators seen (Y), "
         "add brief notes and how long the review took.", False),
        ("5. Work alone. Do not discuss vessels with the other reviewer, and do not look up model outputs, "
         "IUU lists or authorisation registers - judge the behaviour only.", False), ("", False),
        ("If a vessel cannot be found or shows too little activity, rate it 1 and write 'insufficient data'.", False),
    ]
    for r, (s, bold) in enumerate(text, 1):
        c = ws.cell(row=r, column=1, value=s)
        c.font = Font(name="Arial", size=12 if r == 1 else 10, bold=bold)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 110
    g = wb.create_sheet("Rating guide")
    for j, h in enumerate(["Rating", "Label", "What it means"], 1):
        c = g.cell(row=1, column=j, value=h)
        c.font, c.fill, c.border = WHITE_B, HEAD, BOX
    for i, (n, lab, desc) in enumerate(RATING_GUIDE, 2):
        for j, v in enumerate([n, lab, desc], 1):
            c = g.cell(row=i, column=j, value=v)
            c.font, c.border = BODY, BOX
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for col, w in zip("ABC", (8, 20, 90)):
        g.column_dimensions[col].width = w
    rv = wb.create_sheet("Review")
    rv["A1"], rv["C1"] = "Reviewer name / role:", "Review date:"
    for ref_ in ("A1", "C1"):
        rv[ref_].font = Font(name="Arial", size=10, bold=True)
    rv["B1"].fill = rv["D1"].fill = INPUT
    headers = (["Review ID", "MMSI", "GFW vessel ID", "Suspicion rating (1-5)"] + INDICATORS
               + ["Notes", "Minutes spent"])
    for j, h in enumerate(headers, 1):
        c = rv.cell(row=3, column=j, value=h)
        c.font, c.fill, c.border = WHITE_B, HEAD, BOX
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    rv.row_dimensions[3].height = 45
    dv_r = DataValidation(type="whole", operator="between", formula1="1", formula2="5",
                          showErrorMessage=True, error="Enter a whole number from 1 to 5.")
    dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    rv.add_data_validation(dv_r)
    rv.add_data_validation(dv_yn)
    for i, r in sample.iterrows():
        row = 4 + i
        vals = [r["Review ID"], r["MMSI"], r["vessel_id"], None] + [None] * len(INDICATORS) + [None, None]
        for j, v in enumerate(vals, 1):
            c = rv.cell(row=row, column=j, value=v)
            c.font, c.border = BODY, BOX
            if j >= 4:
                c.fill = INPUT
        rv.cell(row=row, column=2).number_format = "@"
        dv_r.add(rv.cell(row=row, column=4))
        for j in range(5, 5 + len(INDICATORS)):
            dv_yn.add(rv.cell(row=row, column=j))
    for j, w in enumerate([10, 14, 40, 12] + [14] * len(INDICATORS) + [50, 10], 1):
        rv.column_dimensions[rv.cell(row=3, column=j).column_letter].width = w
    rv.freeze_panes = "D4"
    wb.active = 0
    wb.save(path)


for rid, path in BOOKS.items():
    build(path, rid)
    print(f"Workbook for {rid}: {path.relative_to(BASE)}")
print("\nThe old 06c workbook (no ratings) is superseded; keep it only as a record.")
print("Done.")
