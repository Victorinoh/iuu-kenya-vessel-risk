"""
06k_eez_primary_population.py
Aligns the reported results with the proposal (Sections 3.4 and 3.5) WITHOUT changing the frozen model.

  * The frozen model, fitted on all study-area traffic 2021-2024, is the BEHAVIOURAL BENCHMARK
    (Section 3.5: broader activity "may be retained ... for behavioural benchmarking").
  * Results are reported for the PRIMARY POPULATION (Section 3.5):
        fishing-related vessels   - GFW event vessel type, or GFW identity class, is fishing,
                                    carrier or bunker, or the vessel has GFW fishing effort
                                    (which was pulled for Kenya's EEZ only)
        AND active inside Kenya's EEZ in that period - at least one event tagged by GFW with
                                    Kenya's EEZ (Marine Regions 8349) or any fishing effort.
    Each vessel's records just outside the boundary are kept, as Section 3.4 allows "where
    required to interpret vessel movements directly associated with activity within the EEZ".
  * Blind review = CENSUS of the 2025 primary population (all vessels, shuffled), because the
    population is too small for a top-20 / control-20 sample.

PRE-DECLARED REVIEW ANALYSIS (fixed before any rating)
  Primary   : one-sided Spearman correlation between the independent reviewer's (R2) suspicion
              rating and the frozen risk score, vessels with sufficient data (06f rule).
  Secondary : the same for R1 (partly unblinded) and for all vessels including insufficient data;
              Mann-Whitney High/Very High vs Medium/Low; weighted kappa R1 vs R2.

MODE 1 (default) - build population tables + census workbooks:
    python scripts\\06k_eez_primary_population.py > outputs\\06k_log.txt
    type outputs\\06k_log.txt
MODE 2 - score the review once ratings are in:
    python scripts\\06k_eez_primary_population.py --score > outputs\\06k_score_log.txt
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

BASE = Path(__file__).resolve().parent.parent
FEAT, PROC = BASE / "data" / "features", BASE / "data" / "processed"
REVIEW, TABLES = BASE / "outputs" / "review", BASE / "outputs" / "tables"
REVIEW.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
KENYA = "8349"
FISHING_RELATED = {"fishing", "carrier", "bunker"}
SEED = 2025
BOOKS = {"R1": REVIEW / "eez_census_review_R1.xlsx", "R2": REVIEW / "eez_census_review_R2.xlsx"}
KEY = REVIEW / "ANSWER_KEY_eez_census_do_not_share.csv"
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
BANDS = ["Low", "Medium", "High", "Very High", "Insufficient data"]
EEZ_RE = re.compile(r"'eez':\s*\[([^\]]*)\]")
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)


def line(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def mm(v):
    try:
        f = float(v)
        return str(int(f)) if f > 0 else ""
    except (TypeError, ValueError):
        return ""


# =========================================================== MODE 2: score
if "--score" in sys.argv:
    key = pd.read_csv(KEY, dtype={"vessel_id": str})
    ratings = {}
    for rid, path in BOOKS.items():
        if path.exists():
            rv = pd.read_excel(path, sheet_name="Review", header=2, dtype=str)
            r = pd.to_numeric(rv.set_index("Review ID")["Suspicion rating (1-5)"], errors="coerce").dropna()
            print(f"{rid}: {len(r)} of {len(key)} vessels rated")
            if len(r):
                ratings[rid] = r
    if not ratings:
        sys.exit("No ratings yet - complete the 'Suspicion rating (1-5)' column, save, then re-run.")
    key = key.set_index("Review ID").join(pd.DataFrame(ratings))
    key["score"] = pd.to_numeric(key["risk_score_stratified"], errors="coerce")
    line("PRIMARY: does the analysts' suspicion rise with the model's risk score? (one-sided Spearman)")
    rows = []
    for rid in ratings:
        for subset, d in (("sufficient data", key[key["data_sufficiency"] == "Sufficient"]), ("all vessels", key)):
            d = d.dropna(subset=[rid, "score"])
            if len(d) < 5:
                continue
            rho, p2 = spearmanr(d["score"], d[rid])
            p1 = p2 / 2 if rho > 0 else 1 - p2 / 2
            hi = d[d["risk_band_stratified"].isin(["High", "Very High"])][rid]
            lo = d[d["risk_band_stratified"].isin(["Low", "Medium"])][rid]
            mw = mannwhitneyu(hi, lo, alternative="greater") if len(hi) and len(lo) else None
            rows.append({"reviewer": rid, "vessels": subset, "n": len(d), "spearman_rho": round(rho, 3),
                         "p_one_sided": round(p1, 4), "n_high_vh": len(hi), "mean_high_vh": round(hi.mean(), 2) if len(hi) else np.nan,
                         "n_low_med": len(lo), "mean_low_med": round(lo.mean(), 2) if len(lo) else np.nan,
                         "AUC": round(mw.statistic / (len(hi) * len(lo)), 3) if mw else np.nan,
                         "MannWhitney_p": round(mw.pvalue, 4) if mw else np.nan})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(TABLES / "06k_review_results.csv", index=False)
    print("\nPrimary result = R2, sufficient data." if "R2" in ratings else
          "\nOnly R1 available: R1 becomes primary (partly unblinded - state as a limitation).")
    if len(ratings) == 2:
        line("INTER-RATER AGREEMENT")
        both = key.dropna(subset=["R1", "R2"])
        from sklearn.metrics import cohen_kappa_score
        kap = cohen_kappa_score(both["R1"].astype(int), both["R2"].astype(int), weights="quadratic")
        print(f"Vessels rated by both: {len(both)} | weighted kappa {kap:.2f} | "
              f"Spearman {spearmanr(both['R1'], both['R2']).correlation:.2f}")
    line("INDICATORS MOST OFTEN SEEN (R2 if available)")
    rv = pd.read_excel(BOOKS["R2" if "R2" in ratings else "R1"], sheet_name="Review", header=2, dtype=str)
    print({c: int((rv[c].astype(str).str.upper() == "Y").sum()) for c in INDICATORS if c in rv.columns})
    key.reset_index().to_csv(TABLES / "06k_review_with_key.csv", index=False)
    print("\nDone.")
    sys.exit()

# =========================================================== MODE 1: population
line("1. PRIMARY POPULATION: FISHING-RELATED VESSELS ACTIVE INSIDE KENYA'S EEZ")
pops = {}
for split in ("dev", "test"):
    ev = []
    for stem in ("gaps", "loitering", "encounters", "port_visits"):
        p = PROC / f"{stem}_{split}.csv"
        if p.exists():
            d = pd.read_csv(p, dtype=str, low_memory=False,
                            usecols=lambda c: c in {"vessel_id", "vessel_type", "regions", "vessel_name",
                                                    "vessel_flag", "vessel_ssvid"})
            if len(d):
                d["event"] = stem
                d["in_eez"] = d["regions"].astype(str).map(lambda r: KENYA in ((EEZ_RE.search(r) or [None, ""])[1]))
                ev.append(d)
    ev = pd.concat(ev, ignore_index=True)
    fe = pd.read_csv(PROC / f"fishing_{split}.csv", dtype={"vessel_id": str}, low_memory=False)
    fe["hours"] = pd.to_numeric(fe["hours"], errors="coerce").fillna(0)
    fish_h = fe.groupby("vessel_id")["hours"].sum()

    rs = pd.read_csv(FEAT / f"risk_scores_{split}_final_flagged.csv", dtype={"vessel_id": str}, low_memory=False)
    idt_p = FEAT / f"vessel_identity_{split}.csv"
    idt = pd.read_csv(idt_p, dtype=str, low_memory=False) if idt_p.exists() else pd.DataFrame(columns=["vessel_id"])
    keep = [c for c in ("vessel_id", "ais_name", "ais_flag", "mmsi", "gfw_geartype", "id_rfmo_auths") if c in idt.columns]
    rs = rs.drop(columns=[c for c in keep if c != "vessel_id" and c in rs.columns]).merge(idt[keep], on="vessel_id", how="left")

    g = ev.groupby("vessel_id")
    per = pd.DataFrame({"ev_type": g["vessel_type"].agg(lambda s: s.dropna().astype(str).str.lower().mode().iat[0]
                                                       if s.notna().any() else ""),
                        "events": g.size(), "events_in_eez": g["in_eez"].sum(),
                        "ev_name": g["vessel_name"].first(), "ev_flag": g["vessel_flag"].first(),
                        "ev_mmsi": g["vessel_ssvid"].first()})
    for e in ("gaps", "loitering", "encounters", "port_visits"):
        sub = ev[ev["event"] == e].groupby("vessel_id")["in_eez"]
        per[f"{e}_in"], per[f"{e}_out"] = sub.sum(), sub.size() - sub.sum()
    rs = rs.merge(per, left_on="vessel_id", right_index=True, how="left")
    rs["fishing_hours_eez"] = rs["vessel_id"].map(fish_h).fillna(0)
    shiptype = rs.get("gfw_shiptype", pd.Series("", index=rs.index)).astype(str).str.lower()
    rs["fishing_related"] = (rs["ev_type"].fillna("").isin(FISHING_RELATED) | shiptype.isin(FISHING_RELATED)
                             | (rs["fishing_hours_eez"] > 0))
    rs["active_in_eez"] = (rs["events_in_eez"].fillna(0) > 0) | (rs["fishing_hours_eez"] > 0)
    pop = rs[rs["fishing_related"] & rs["active_in_eez"]].copy()
    pop["name"] = pop["ais_name"].fillna(pop["ev_name"])
    pop["flag"] = pop["ais_flag"].fillna(pop["ev_flag"])
    pop["MMSI"] = [mm(a) or mm(b) or mm(c) for a, b, c in zip(pop.get("mmsi"), pop.get("ev_mmsi"), pop.get("ssvid"))]
    pop["score"] = pd.to_numeric(pop["risk_score_stratified"], errors="coerce")
    pop["rank_in_population"] = pop["score"].rank(ascending=False, method="min").astype(int)
    pop["pct_in_population"] = (pop["score"].rank(pct=True) * 100).round(1)
    pop["share_events_in_eez"] = (pop["events_in_eez"] / pop["events"]).round(2)
    pops[split] = pop
    print(f"\n{split.upper()}: scored {len(rs):,} | fishing-related {int(rs['fishing_related'].sum()):,} | "
          f"active in EEZ {int(rs['active_in_eez'].sum()):,} | PRIMARY POPULATION {len(pop):,}")
    print("  Reported bands (frozen benchmark score):",
          pop["band_reported"].value_counts().reindex(BANDS, fill_value=0).to_dict())
    suff = pop[pop["data_sufficiency"] == "Sufficient"]
    print(f"  Sufficient data: {len(suff)} | mean benchmark percentile {suff['score'].mean():.1f} "
          f"(50 = typical of the whole study-area fleet)")
    ec = {e: (int(pop[f'{e}_in'].fillna(0).sum()), int(pop[f'{e}_out'].fillna(0).sum()))
          for e in ("gaps", "loitering", "encounters", "port_visits")}
    print("  Their events (inside EEZ, just outside):", ec, f"| fishing hours in EEZ {pop['fishing_hours_eez'].sum():,.0f}")
    cols = ["rank_in_population", "name", "flag", "MMSI", "ev_type", "score", "band_reported", "data_sufficiency",
            "events_in_eez", "events", "fishing_hours_eez"]
    print(pop.sort_values("score", ascending=False)[cols].head(25).to_string(index=False))
    out_cols = ["vessel_id"] + cols + ["pct_in_population", "risk_band_stratified", "ref_exposure_months", "share_events_in_eez"] + \
               [f"{e}_{w}" for e in ("gaps", "loitering", "encounters", "port_visits") for w in ("in", "out")]
    pop.sort_values("score", ascending=False)[[c for c in out_cols if c in pop.columns]].to_csv(
        FEAT / f"eez_primary_population_{split}.csv", index=False)
    print(f"  Saved data\\features\\eez_primary_population_{split}.csv")

line("2. EXTERNAL CASE VESSELS IN THE PRIMARY POPULATION")
cases = []
for f, grp in (("iuu_positive_labels.csv", "IUU-listed"), ("open_source_labels.csv", "Alleged in media"),
               ("rav_labels.csv", "Not on IOTC RAV (standard)")):
    p = FEAT / f
    if not p.exists():
        continue
    d = pd.read_csv(p, dtype=str).fillna("")
    if "confidence" in d.columns:
        d = d[d["confidence"].str.contains("standard")]
    ids = set()
    for c in ("vessel_id", "vessel_ids"):
        if c in d.columns:
            for v in d[c]:
                ids |= {x.strip() for x in v.split(";") if x.strip()}
    for s, pop in pops.items():
        for _, r in pop[pop["vessel_id"].isin(ids)].iterrows():
            cases.append({"group": grp, "split": s, "vessel": r["name"], "score": r["score"],
                          "band": r["band_reported"], "rank": f"{r['rank_in_population']} of {len(pop)}"})
print(pd.DataFrame(cases).to_string(index=False) if cases else "No case vessels in the primary population.")

# =========================================================== census workbooks
line("3. BLIND REVIEW: CENSUS OF THE 2025 PRIMARY POPULATION")
if any(p.exists() for p in BOOKS.values()) and "--rebuild" not in sys.argv:
    print("Census workbooks already exist - not overwritten (ratings may have started). Use --rebuild to replace.")
else:
    # one review row per physical vessel: GFW can hold several identities for one MMSI. The identity
    # with the most events represents the vessel (rule fixed before rating); the others are listed in the key.
    t0 = pops["test"].copy()
    t0["grp"] = np.where(t0["MMSI"] != "", t0["MMSI"], t0["vessel_id"])
    t0 = t0.sort_values(["grp", "events"], ascending=[True, False], na_position="last")
    other = t0.groupby("grp")["vessel_id"].apply(lambda s: ";".join(s.iloc[1:]))
    t = t0.drop_duplicates("grp").copy()
    t["other_identities"] = t["grp"].map(other)
    print(f"Population identities: {len(t0)} | distinct vessels (by MMSI): {len(t)}")
    t = t.sample(frac=1, random_state=SEED).reset_index(drop=True)
    t["Review ID"] = [f"E{i + 1:02d}" for i in range(len(t))]
    t[["Review ID", "vessel_id", "MMSI", "name", "flag", "ev_type", "score", "risk_score_stratified",
       "risk_band_stratified", "band_reported", "data_sufficiency", "other_identities"]].to_csv(KEY, index=False)
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    HEAD, INPUT = PatternFill("solid", fgColor="1F3A5F"), PatternFill("solid", fgColor="FFF7E0")
    thin = Side(style="thin", color="C9C9C9")
    BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
    WB, BODY = Font(bold=True, color="FFFFFF", name="Arial", size=10), Font(name="Arial", size=10)

    def build(path, rid):
        wb = Workbook()
        ws = wb.active
        ws.title = "Instructions"
        text = [(f"Blind vessel review - fishing-related vessels active in Kenya's EEZ, 2025 (reviewer {rid})", True), ("", False),
                (f"Purpose: an independent check of a risk model. The list below contains EVERY fishing, carrier or bunker "
                 f"vessel recorded inside Kenya's EEZ in 2025 that carried AIS ({len(t)} vessels), in random order. "
                 "Judge each vessel only on what you see in its 2025 activity.", False), ("", False),
                ("How to review each vessel", True),
                ("1. Open Global Fishing Watch Map (globalfishingwatch.org/map) and search the MMSI shown.", False),
                ("2. Set the time range to 1 Jan 2025 - 31 Dec 2025; focus on activity in or near Kenya's EEZ.", False),
                ("3. Look at AIS gaps, loitering, encounters, apparent fishing, port visits and identity history.", False),
                ("4. On the 'Review' sheet give a suspicion rating (1-5, see 'Rating guide'), mark indicators seen (Y), "
                 "add brief notes and how long the review took.", False),
                ("5. Work alone. Do not discuss vessels with the other reviewer, and do not look up model outputs, "
                 "IUU lists or authorisation registers - judge the behaviour only.", False), ("", False),
                ("If a vessel cannot be found or shows too little activity, rate it 1 and write 'insufficient data'.", False)]
        for r, (s, b) in enumerate(text, 1):
            c = ws.cell(row=r, column=1, value=s)
            c.font = Font(name="Arial", size=12 if r == 1 else 10, bold=b)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions["A"].width = 110
        g = wb.create_sheet("Rating guide")
        for j, h in enumerate(["Rating", "Label", "What it means"], 1):
            c = g.cell(row=1, column=j, value=h)
            c.font, c.fill, c.border = WB, HEAD, BOX
        for i, row in enumerate(RATING_GUIDE, 2):
            for j, v in enumerate(row, 1):
                c = g.cell(row=i, column=j, value=v)
                c.font, c.border, c.alignment = BODY, BOX, Alignment(wrap_text=True, vertical="top")
        for col, w in zip("ABC", (8, 20, 90)):
            g.column_dimensions[col].width = w
        rv = wb.create_sheet("Review")
        rv["A1"], rv["C1"] = "Reviewer name / role:", "Review date:"
        rv["A1"].font = rv["C1"].font = Font(name="Arial", size=10, bold=True)
        rv["B1"].fill = rv["D1"].fill = INPUT
        heads = ["Review ID", "MMSI", "GFW vessel ID", "Suspicion rating (1-5)"] + INDICATORS + ["Notes", "Minutes spent"]
        for j, h in enumerate(heads, 1):
            c = rv.cell(row=3, column=j, value=h)
            c.font, c.fill, c.border = WB, HEAD, BOX
            c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        rv.row_dimensions[3].height = 45
        dv_r = DataValidation(type="whole", operator="between", formula1="1", formula2="5", showErrorMessage=True,
                              error="Enter a whole number from 1 to 5.")
        dv_y = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
        rv.add_data_validation(dv_r)
        rv.add_data_validation(dv_y)
        for i, r in t.iterrows():
            vals = [r["Review ID"], r["MMSI"], r["vessel_id"], None] + [None] * len(INDICATORS) + [None, None]
            for j, v in enumerate(vals, 1):
                c = rv.cell(row=4 + i, column=j, value=v)
                c.font, c.border = BODY, BOX
                if j >= 4:
                    c.fill = INPUT
            rv.cell(row=4 + i, column=2).number_format = "@"
            dv_r.add(rv.cell(row=4 + i, column=4))
            for j in range(5, 5 + len(INDICATORS)):
                dv_y.add(rv.cell(row=4 + i, column=j))
        for j, w in enumerate([10, 14, 40, 12] + [14] * len(INDICATORS) + [50, 10], 1):
            rv.column_dimensions[rv.cell(row=3, column=j).column_letter].width = w
        rv.freeze_panes = "D4"
        wb.active = 0
        wb.save(path)

    for rid, path in BOOKS.items():
        build(path, rid)
        print(f"Workbook for {rid}: {path.relative_to(BASE)}")
    print(f"Vessels in the census: {len(t)} | without MMSI: {(t['MMSI'] == '').sum()} | "
          f"sufficient data: {(t['data_sufficiency'] == 'Sufficient').sum()}")
    print(f"Answer key (keep away from reviewers): {KEY.relative_to(BASE)}")
    print("These workbooks replace the v2 top-20/control-20 workbooks.")
print("\nThe frozen model is unchanged; this script only selects and reports the primary population.")
print("Done.")
