"""
06e_fishing_population_check.py
Sensitivity analysis prompted by 03c: most scored "vessels" are not fishing vessels
(GFW shiptype GEAR = AIS-equipped fishing-gear buoys, plus cargo, passenger, etc.).

The frozen model is NOT changed. Its frozen scores (risk_score_stratified) are simply
re-ranked inside an eligibility population fixed by vessel class only:
    ELIGIBLE = GFW shiptype in {FISHING, CARRIER, BUNKER}
(a rule that does not use any label or validation result).

Re-ranking is done within the same exposure groups as 06c (1 / 2-3 / 4-6 / 7+ months).
The secondary checks (IUU-listed, alleged, confirmed, RAV-unauthorised) are then re-run
against fishing vessels only, which is the fair comparison pool for fishing vessels.

Inputs : data/features/risk_scores_{split}_final.csv     (06c)
         data/features/vessel_identity_{split}.csv        (03c)
         case label files (05a, 05b, 05c) as in 06d
Outputs: data/features/risk_scores_{split}_fishing.csv
         outputs/tables/06e_*.csv

Run from project root:
    python scripts\\06e_fishing_population_check.py > outputs\\06e_log.txt
    type outputs\\06e_log.txt
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", FutureWarning)
BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
TABLES = BASE / "outputs" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
ELIGIBLE = {"FISHING", "CARRIER", "BUNKER"}
SEED = 7
RAV_STANDARD_ONLY = True
pd.set_option("display.width", 250)


def clean(s):
    return str(s).replace(".0", "").strip()


def band(p):
    return np.select([p >= 95, p >= 80, p >= 50], ["Very High", "High", "Medium"], "Low")


def exp_group(m):
    m = pd.to_numeric(m, errors="coerce")
    return pd.cut(m, [0, 1, 3, 6, np.inf], labels=["1", "2-3", "4-6", "7+"], include_lowest=True).astype(str)


# ---- 1. composition ------------------------------------------------------
print("=" * 80 + "\n1. WHAT IS IN THE SCORED POPULATION?\n" + "=" * 80)
scored = {}
for split in ("dev", "test"):
    rs = pd.read_csv(FEATURES / f"risk_scores_{split}_final.csv", dtype=str, low_memory=False)
    idt = pd.read_csv(FEATURES / f"vessel_identity_{split}.csv", dtype=str, low_memory=False)
    keep = [c for c in ("vessel_id", "gfw_shiptype", "gfw_geartype", "ais_name", "ais_flag", "mmsi",
                        "reg_imo", "id_risk_count") if c in idt.columns]
    rs = rs.merge(idt[keep], on="vessel_id", how="left", suffixes=("", "_id"))
    rs["gfw_shiptype"] = rs["gfw_shiptype"].fillna("").replace("", "UNKNOWN")
    rs["score"] = pd.to_numeric(rs["risk_score_stratified"], errors="coerce")
    rs["eligible"] = rs["gfw_shiptype"].isin(ELIGIBLE)
    scored[split] = rs
    comp = rs["gfw_shiptype"].value_counts()
    print(f"\n{split}: {len(rs):,} scored | eligible (fishing/carrier/bunker) {int(rs['eligible'].sum()):,} "
          f"({rs['eligible'].mean():.1%})")
    print((comp / len(rs) * 100).round(1).astype(str).add("%").to_string())
    vh = rs[rs["risk_band_stratified"] == "Very High"]
    print(f"   Very High band: {len(vh):,} vessels, of which eligible {int(vh['eligible'].sum()):,} "
          f"({vh['eligible'].mean():.1%})")

# sanity check: names of GEAR-class vessels (buoys usually carry %, V, BUOY, NET, numbers)
g = scored["dev"][scored["dev"]["gfw_shiptype"] == "GEAR"]
name_col = "ais_name" if "ais_name" in g.columns else None
if name_col:
    print("\nRandom sample of GEAR-class names (should look like buoys / net markers):")
    print(g[name_col].dropna().sample(min(25, len(g)), random_state=1).tolist())

# ---- 2. re-rank frozen scores inside the eligible population -------------------
print("\n" + "=" * 80 + "\n2. RE-RANKED WITHIN FISHING / CARRIER / BUNKER VESSELS\n" + "=" * 80)
for split, rs in scored.items():
    el = rs[rs["eligible"]].copy()
    grp_col = "ref_exposure_months" if "ref_exposure_months" in el.columns else None
    if grp_col:
        el["exp_group"] = exp_group(el[grp_col])
        el["risk_score_fishing"] = el.groupby("exp_group")["score"].rank(pct=True) * 100
    else:
        el["risk_score_fishing"] = el["score"].rank(pct=True) * 100
    el["risk_band_fishing"] = band(el["risk_score_fishing"])
    el.to_csv(FEATURES / f"risk_scores_{split}_fishing.csv", index=False)
    scored[split] = rs.merge(el[["vessel_id", "risk_score_fishing", "risk_band_fishing"]],
                             on="vessel_id", how="left")
    print(f"\n{split}: {len(el):,} eligible vessels | bands: {el['risk_band_fishing'].value_counts().to_dict()}")
    cols = [c for c in ("ais_name", "ais_flag", "gfw_shiptype", "gfw_geartype", "reg_imo",
                        "ref_exposure_months", "risk_score_fishing", "score", "id_risk_count")
            if c in el.columns]
    print("Top 20 (fishing population):")
    print(el.sort_values("risk_score_fishing", ascending=False)[cols].head(20)
          .round(1).to_string(index=False))
    el.sort_values("risk_score_fishing", ascending=False)[["vessel_id"] + cols] \
        .to_csv(TABLES / f"06e_fishing_ranking_{split}.csv", index=False)
    print(f"Saved data/features/risk_scores_{split}_fishing.csv")

# ---- 3. case vessels: whole population vs fishing population -------------------
print("\n" + "=" * 80 + "\n3. SECONDARY CHECKS: ALL VESSELS vs FISHING VESSELS ONLY\n" + "=" * 80)
cases = []
p = FEATURES / "open_source_labels.csv"
if p.exists():
    for _, r in pd.read_csv(p, dtype=str).fillna("").iterrows():
        cases.append(("confirmed_enf" if r["evidence_tier"] == "confirmed_enforcement" else "alleged_media",
                      r["vessel_name"], None, {clean(r["vessel_id"]), clean(r["mmsi"])} - {""}))
p = FEATURES / "rav_labels.csv"
if p.exists():
    rv = pd.read_csv(p, dtype=str).fillna("")
    if RAV_STANDARD_ONLY:
        rv = rv[rv["confidence"].str.contains("standard")]
    for _, r in rv.iterrows():
        cases.append(("rav_unauthorised", r["vessel_name"], r["split"],
                      {clean(r["vessel_id"]), clean(r["mmsi"])} - {""}))
p = FEATURES / "iuu_positive_labels.csv"
if p.exists():
    for _, r in pd.read_csv(p, dtype=str).fillna("").iterrows():
        ids = set()
        for c in ("vessel_ids", "mmsi"):
            if c in r.index:
                ids |= {clean(x) for x in str(r[c]).split(";") if x}
        cases.append(("iuu_listed", r.get("iuu_name", "?"), None, ids - {""}))

rows = []
for split, rs in scored.items():
    idv = rs["vessel_id"].map(clean)
    mm = rs["mmsi"].map(clean) if "mmsi" in rs.columns else pd.Series("", index=rs.index)
    for grp, name, sp, ids in cases:
        if sp and sp != split:
            continue
        hit = idv.isin(ids) | mm.isin(ids)
        for _, r in rs[hit].iterrows():
            rows.append({"group": grp, "vessel": name, "split": split, "vessel_id": r["vessel_id"],
                         "shiptype": r["gfw_shiptype"], "score_all": r["score"],
                         "band_all": r["risk_band_stratified"],
                         "score_fishing": r["risk_score_fishing"], "band_fishing": r["risk_band_fishing"]})
res = pd.DataFrame(rows).drop_duplicates(subset=["group", "vessel_id", "split"])
if res.empty:
    raise SystemExit("No case vessels found.")
print(res.sort_values(["group", "split", "score_fishing"], ascending=[True, True, False])
      .round(1).to_string(index=False))
res.to_csv(TABLES / "06e_case_vessels_all_vs_fishing.csv", index=False)

rng = np.random.default_rng(SEED)


def perm_p(vals, pool):
    vals = vals.dropna()
    if len(vals) == 0 or len(pool) < len(vals):
        return np.nan, len(vals), np.nan
    obs = vals.mean()
    null = np.array([pool[rng.choice(len(pool), len(vals), replace=False)].mean() for _ in range(10000)])
    return round(obs, 1), len(vals), round((np.sum(null >= obs) + 1) / 10001, 4)


tests = []
for (grp, split), d in res.groupby(["group", "split"]):
    pool_all = scored[split]["score"].dropna().values
    pool_f = scored[split]["risk_score_fishing"].dropna().values
    m_a, n_a, p_a = perm_p(d["score_all"], pool_all)
    m_f, n_f, p_f = perm_p(d["score_fishing"], pool_f)
    tests.append({"group": grp, "split": split,
                  "n_all": n_a, "mean_all": m_a, "p_all": p_a,
                  "HVH_all": int(d["band_all"].isin(["High", "Very High"]).sum()),
                  "n_fishing": n_f, "mean_fishing": m_f, "p_fishing": p_f,
                  "HVH_fishing": int(d["band_fishing"].isin(["High", "Very High"]).sum())})
t = pd.DataFrame(tests)
print("\nGroup tests (one-sided permutation; chance mean = 50; chance share High/Very High = 20%):")
print(t.to_string(index=False))
t.to_csv(TABLES / "06e_group_tests_all_vs_fishing.csv", index=False)
print("\nCase vessels that are not FISHING/CARRIER/BUNKER drop out of the fishing columns (n_fishing).")
# ---- 4. matched control: unauthorised vs AUTHORISED vessels with the same activity ----
print("\n" + "=" * 80 + "\n4. MATCHED CONTROL: NOT-ON-RAV vs ON-RAV VESSELS (both fished in the EEZ with IOTC gear)\n" + "=" * 80)
vmp = FEATURES / "rav_vessel_months.csv"
if vmp.exists():
    from scipy.stats import mannwhitneyu
    vm = pd.read_csv(vmp, dtype=str, low_memory=False)
    unauth = res[res["group"] == "rav_unauthorised"]
    out = []
    for split, rs in scored.items():
        on = set(vm.loc[(vm["split"] == split) & (vm["status"] == "ON_RAV"), "vessel_id"].map(clean))
        un = set(unauth.loc[unauth["split"] == split, "vessel_id"].map(clean))
        on -= un
        idv = rs["vessel_id"].map(clean)
        for col, lab in (("score", "all vessels"), ("risk_score_fishing", "fishing only")):
            a = rs.loc[idv.isin(un), col].dropna()
            b = rs.loc[idv.isin(on), col].dropna()
            if len(a) and len(b):
                u = mannwhitneyu(a, b, alternative="greater")
                obs = a.mean() - b.mean()
                both = np.concatenate([a.values, b.values])
                null = []
                for _ in range(10000):
                    rng.shuffle(both)
                    null.append(both[:len(a)].mean() - both[len(a):].mean())
                pp = (np.sum(np.array(null) >= obs) + 1) / 10001
                out.append({"split": split, "ranking": lab, "n_not_on_rav": len(a), "mean_not_on_rav": round(a.mean(), 1),
                            "n_on_rav": len(b), "mean_on_rav": round(b.mean(), 1), "difference": round(obs, 1),
                            "mannwhitney_p": round(u.pvalue, 4), "permutation_p": round(pp, 4),
                            "AUC": round(u.statistic / (len(a) * len(b)), 3)})
    mc = pd.DataFrame(out)
    print(mc.to_string(index=False))
    mc.to_csv(TABLES / "06e_matched_control_rav.csv", index=False)
    print("\nAUC = probability a random not-on-RAV vessel outranks a random on-RAV vessel (0.5 = chance).")
    print("This removes the 'they simply fish more' explanation: both groups fished in the EEZ with IOTC gear.")
print("Done.")
