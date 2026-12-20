"""
22_pu_experiment_table.py - re-runs the 06 --v2 positive-unlabelled comparison exactly (same seed and
random draws), checks it reproduces Table 4.11, and adds metrics and rank agreement.
Writes only outputs\\tables\\22_pu_experiment.csv and copies in outputs\\tables\\22_pu_rerun\\.
    python scripts\\22_pu_experiment_table.py > outputs\\22_log.txt

06_unsupervised_risk_model.py  (redesigned Phase 6)
=====================================================
Why this design
---------------
* GFW returned no IUU status for any vessel, and matching the Combined IUU
  Vessel List (TMT) gave only 3 strong (Tier A) matches, all in dev, none in
  test. That is too few to train or test a supervised model credibly.
* So the PRIMARY model is unsupervised anomaly scoring (Isolation Forest,
  Local Outlier Factor, DBSCAN-distance), combined into one ensemble risk
  score and mapped to four risk bands.
* The IUU-listed vessels are NEVER used for training or tuning. They are used
  only as an independent external check: where do they rank?
* The supervised models (LR, RF, SVM, XGBoost) are kept as a comparison using
  leave-one-positive-out P-vs-U, to document how they behave with 3 positives.

Leakage rules kept from earlier phases
--------------------------------------
* The six label-rule columns are excluded from every model.
* All transforms, scalers, thresholds and models are fitted on DEV only and
  applied unchanged to TEST (2025).

Inputs
  data/features/vessel_features_dev.csv
  data/features/vessel_features_test.csv
  data/features/iuu_positive_labels.csv      (from 05a_match_iuu_list.py)

Outputs
  data/features/risk_scores_dev.csv / risk_scores_test.csv
  outputs/tables/06_*.csv
  outputs/figures/06_*.png

Run from project root:
  python scripts\\06_unsupervised_risk_model.py > outputs\\06_run_log.txt
  type outputs\\06_run_log.txt
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

SEED = 42
V = "_v2"   # 22: always the frozen feature set (v2)
BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
TABLES = BASE / "outputs" / "tables" / "22_pu_rerun"   # re-run copies; frozen files are never touched
MAIN_TABLES = BASE / "outputs" / "tables"
FIGS = TABLES
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

# Label-rule columns: must never be model inputs
EXCLUDED = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
            "is_flag_of_convenience", "foreign_port_pct", "loitering_count"]
ID_COLS = ["vessel_id", "mmsi", "ssvid", "vessel_ssvid"]
LABEL_HINTS = ("label", "tier", "risk", "target", "class", "split", "is_positive", "iuu")

# Risk bands on the ensemble percentile (dev distribution). Adjust to match
# the proposal's operational definitions if they specify different cut-offs.
BANDS = [(0, 50, "Low"), (50, 80, "Medium"), (80, 95, "High"), (95, 100.01, "Very High")]
BAND_ORDER = [b[2] for b in BANDS]

# Chart colours (validated reference palette)
C_MAIN, C_HILITE = "#2a78d6", "#eb6834"
C_TEXT, C_MUTED, C_GRID = "#0b0b0b", "#52514e", "#e4e3df"
BAND_COLOURS = ["#c6dcf5", "#86b4ea", "#2a78d6", "#174a8a"]


def line(t=""):
    print("\n" + "=" * 80 + (f"\n{t}\n" + "=" * 80 if t else ""))


# ============================================================
# 1. Load data and choose features
# ============================================================
line("1. DATA AND FEATURES")
dev = pd.read_csv(FEATURES / f"vessel_features_dev{V}.csv", low_memory=False)
test = pd.read_csv(FEATURES / f"vessel_features_test{V}.csv", low_memory=False)
id_col = next(c for c in ID_COLS if c in dev.columns)
print(f"Feature set: {dict(_v2='v2 (per-month rates)', _v3='v3 (per-month rates + radar)').get(V, 'v1 (original totals)')}")
print(f"Dev {dev.shape} | Test {test.shape} | id column: {id_col}")

numeric = [c for c in dev.select_dtypes(include=[np.number]).columns
           if c in test.columns
           and c not in ID_COLS
           and c not in EXCLUDED
           and not c.startswith("ref_")
           and not any(h in c.lower() for h in LABEL_HINTS)]
feat = [c for c in numeric if dev[c].nunique(dropna=True) > 1]
dropped_const = sorted(set(numeric) - set(feat))
print(f"Excluded label-rule columns present: {[c for c in EXCLUDED if c in dev.columns]}")
if dropped_const:
    print(f"Dropped constant columns: {dropped_const}")
print(f"Model features ({len(feat)}): {feat}")


def transform(df, medians):
    X = df[feat].astype(float).fillna(medians)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X


medians = dev[feat].median()
scaler = RobustScaler().fit(transform(dev, medians))
Xd = scaler.transform(transform(dev, medians))
Xt = scaler.transform(transform(test, medians))
Xd = np.clip(Xd, -50, 50)
Xt = np.clip(Xt, -50, 50)

# ============================================================
# 2. Validation vessels (IUU-listed) - NOT used in training
# ============================================================
line("2. IUU-LISTED VALIDATION VESSELS (not used for training)")
pos_path = FEATURES / "iuu_positive_labels.csv"
pos_ids = set()
pos_names = {}
if pos_path.exists():
    pl = pd.read_csv(pos_path, dtype=str)
    for _, r in pl.iterrows():
        ids = set()
        for c in ("vessel_ids", "mmsi"):
            if c in pl.columns and pd.notna(r.get(c)):
                ids |= {x for x in str(r[c]).split(";") if x}
        pos_ids |= ids
        for i in ids:
            pos_names[i] = r.get("iuu_name", "?")


def match_ids(df):
    cols = [c for c in ID_COLS if c in df.columns]
    m = np.zeros(len(df), dtype=bool)
    name = pd.Series("", index=df.index)
    for c in cols:
        s = df[c].astype(str).str.replace(r"\.0$", "", regex=True)
        hit = s.isin(pos_ids)
        m |= hit.values
        name[hit] = s[hit].map(pos_names)
    return m, name


dev["iuu_listed"], dev["iuu_name"] = match_ids(dev)
test["iuu_listed"], test["iuu_name"] = match_ids(test)
print(f"IUU-listed vessels found in dev: {int(dev['iuu_listed'].sum())} | "
      f"test: {int(test['iuu_listed'].sum())}")
for _, r in dev[dev["iuu_listed"]].iterrows():
    print(f"   dev: {r['iuu_name']} ({r[id_col]})")

# ============================================================
# 3. Unsupervised models (fit on dev only)
# ============================================================
line("3. UNSUPERVISED MODELS")
scores_d, scores_t = {}, {}

# 3a Isolation Forest
iso = IsolationForest(n_estimators=500, contamination="auto", random_state=SEED, n_jobs=-1).fit(Xd)
scores_d["IsolationForest"] = -iso.score_samples(Xd)
scores_t["IsolationForest"] = -iso.score_samples(Xt)
print("Isolation Forest: 500 trees, fitted on dev")

# 3b Local Outlier Factor (novelty mode so test can be scored)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(Xd)
scores_d["LOF"] = -lof.negative_outlier_factor_
scores_t["LOF"] = -lof.score_samples(Xt)
print("Local Outlier Factor: k=20, fitted on dev")

# 3c DBSCAN - score = distance to nearest dev core point (noise = far from dense regions)
pca = PCA(n_components=0.95, random_state=SEED).fit(Xd)
Pd, Pt = pca.transform(Xd), pca.transform(Xt)
MIN_S = 10
kdist = NearestNeighbors(n_neighbors=MIN_S).fit(Pd).kneighbors(Pd)[0][:, -1]
eps = float(np.percentile(kdist, 95))
db = DBSCAN(eps=eps, min_samples=MIN_S, n_jobs=-1).fit(Pd)
core = Pd[db.core_sample_indices_]
nn_core = NearestNeighbors(n_neighbors=1).fit(core)
# A dev core point must not be measured against itself (distance 0), otherwise
# dev scores are biased low relative to test. Use its nearest OTHER core point.
d2 = nn_core.kneighbors(Pd, n_neighbors=2)[0]
is_core = np.zeros(len(Pd), dtype=bool)
is_core[db.core_sample_indices_] = True
scores_d["DBSCAN"] = np.where(is_core, d2[:, 1], d2[:, 0])
scores_t["DBSCAN"] = nn_core.kneighbors(Pt)[0][:, 0]
n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
print(f"DBSCAN: PCA {pca.n_components_} comps (95% var), eps={eps:.3f} (95th pct of "
      f"{MIN_S}-NN dist), clusters={n_clusters}, noise={np.mean(db.labels_ == -1):.1%}")


# Convert raw scores to percentiles of the DEV distribution (0-100, higher = riskier)
def to_pct(dev_scores, x):
    ref = np.sort(dev_scores)
    return 100.0 * np.searchsorted(ref, x, side="right") / len(ref)


pct_d = {m: to_pct(s, s) for m, s in scores_d.items()}
pct_t = {m: to_pct(scores_d[m], s) for m, s in scores_t.items()}
pct_d["Ensemble"] = np.mean([pct_d[m] for m in scores_d], axis=0)
pct_t["Ensemble"] = np.mean([pct_t[m] for m in scores_t], axis=0)
# Re-express ensemble on the dev scale so bands mean the same in dev and test
ens_ref = pct_d["Ensemble"].copy()
pct_d["Ensemble"] = to_pct(ens_ref, ens_ref)
pct_t["Ensemble"] = to_pct(ens_ref, pct_t["Ensemble"])
MODELS = list(scores_d) + ["Ensemble"]


def band(p):
    for lo, hi, name in BANDS:
        if lo <= p < hi:
            return name
    return BANDS[-1][2]


# Agreement between models
line("4. MODEL AGREEMENT (dev)")
agree = []
names = list(scores_d)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        rho = spearmanr(pct_d[a], pct_d[b]).correlation
        top_a = set(np.where(pct_d[a] >= 95)[0])
        top_b = set(np.where(pct_d[b] >= 95)[0])
        jac = len(top_a & top_b) / max(1, len(top_a | top_b))
        agree.append({"model_a": a, "model_b": b, "spearman_rho": round(rho, 3),
                      "top5pct_jaccard": round(jac, 3)})
agree = pd.DataFrame(agree)
print(agree.to_string(index=False))
agree.to_csv(TABLES / f"06{V}_model_agreement.csv", index=False)

# Isolation Forest seed stability
seed_scores = [-IsolationForest(n_estimators=500, random_state=s, n_jobs=-1).fit(Xd).score_samples(Xd)
               for s in range(5)]
rhos = [spearmanr(seed_scores[0], s).correlation for s in seed_scores[1:]]
print(f"\nIsolation Forest seed stability (5 seeds): Spearman rho min {min(rhos):.3f}, "
      f"mean {np.mean(rhos):.3f}")

# Exposure check: risk should NOT rise with months observed
if "ref_exposure_months" in dev.columns:
    print("\nExposure check - Spearman(risk percentile, months observed), dev:")
    for m in MODELS:
        print(f"   {m:<16} {spearmanr(pct_d[m], dev['ref_exposure_months']).correlation:+.3f}")
    print("   (target: close to 0; v1 run gave IsolationForest +0.468, Ensemble +0.386)")

# ============================================================
# 5. External validation with IUU-listed vessels
# ============================================================
line("5. EXTERNAL VALIDATION - WHERE DO IUU-LISTED VESSELS RANK?")
val_rows, perm_rows = [], []
pos_idx = np.where(dev["iuu_listed"].values)[0]
rng = np.random.default_rng(SEED)
if len(pos_idx):
    for m in MODELS:
        for i in pos_idx:
            val_rows.append({"model": m, "vessel": dev["iuu_name"].iat[i],
                             id_col: dev[id_col].iat[i],
                             "percentile": round(pct_d[m][i], 1), "band": band(pct_d[m][i])})
        obs = pct_d[m][pos_idx].mean()
        null = np.array([pct_d[m][rng.choice(len(Xd), len(pos_idx), replace=False)].mean()
                         for _ in range(10000)])
        p = (np.sum(null >= obs) + 1) / (len(null) + 1)
        perm_rows.append({"model": m, "n_listed": len(pos_idx),
                          "mean_percentile": round(obs, 1),
                          "random_expectation": 50.0, "permutation_p": round(p, 4)})
    val = pd.DataFrame(val_rows)
    perm = pd.DataFrame(perm_rows)
    print(val.pivot_table(index="vessel", columns="model", values="percentile").round(1).to_string())
    print("\nIs the listed group ranked higher than chance? (10,000 random draws)")
    print(perm.to_string(index=False))
    val.to_csv(TABLES / f"06{V}_validation_listed_vessels.csv", index=False)
    perm.to_csv(TABLES / f"06{V}_validation_permutation.csv", index=False)

    # What drives each listed vessel's score (robust z-scores)
    print("\nTop 5 features driving each listed vessel (robust z, + = above typical):")
    drv = []
    for i in pos_idx:
        z = pd.Series(Xd[i], index=feat)
        top = z.reindex(z.abs().sort_values(ascending=False).index)[:5]
        print(f"   {dev['iuu_name'].iat[i]}: " + ", ".join(f"{k} {v:+.1f}" for k, v in top.items()))
        for k, v in top.items():
            drv.append({"vessel": dev["iuu_name"].iat[i], "feature": k, "robust_z": round(v, 2)})
    pd.DataFrame(drv).to_csv(TABLES / f"06{V}_listed_vessel_drivers.csv", index=False)
else:
    print("No IUU-listed vessels found in dev - external validation skipped.")

# ============================================================
# 6. Supervised comparison: leave-one-positive-out P-vs-U
# ============================================================
line("6. SUPERVISED COMPARISON (leave-one-positive-out P-vs-U)")
sup_rows = []
if len(pos_idx) >= 2:
    sup = {
        "LogisticRegression": lambda: LogisticRegression(class_weight="balanced", max_iter=2000),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                       min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "SVM": lambda: SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
    }
    if HAVE_XGB:
        sup["XGBoost"] = lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                               scale_pos_weight=len(Xd) / 2, random_state=SEED,
                                               eval_metric="logloss", verbosity=0)
    EXTRA = []
    u_idx = np.setdiff1d(np.arange(len(Xd)), pos_idx)
    for held in pos_idx:
        train_pos = np.setdiff1d(pos_idx, [held])
        u_hold = rng.choice(u_idx, size=len(u_idx) // 5, replace=False)
        u_train = np.setdiff1d(u_idx, u_hold)
        tr = np.concatenate([train_pos, u_train])
        y = np.r_[np.ones(len(train_pos)), np.zeros(len(u_train))]
        ev = np.r_[u_hold, [held]]
        for name, make in sup.items():
            clf = make().fit(Xd[tr], y)
            s = clf.decision_function(Xd[ev]) if hasattr(clf, "decision_function") \
                else clf.predict_proba(Xd[ev])[:, 1]
            pct = 100.0 * np.mean(s[:-1] < s[-1])
            st_ = clf.decision_function(Xt) if hasattr(clf, "decision_function") else clf.predict_proba(Xt)[:, 1]
            EXTRA.append({"model": name, "held": dev["iuu_name"].iat[held], "u_hold": u_hold,
                          "s_u": s[:-1], "s_h": s[-1], "s_test": st_})
            sup_rows.append({"model": name, "held_out_vessel": dev["iuu_name"].iat[held],
                             "trained_on_positives": len(train_pos),
                             "held_out_percentile_vs_unlabelled": round(pct, 1)})
    sup_df = pd.DataFrame(sup_rows)
    print(sup_df.pivot_table(index="held_out_vessel", columns="model",
                             values="held_out_percentile_vs_unlabelled").round(1).to_string())
    print("\nMean held-out percentile by model:")
    print(sup_df.groupby("model")["held_out_percentile_vs_unlabelled"].mean().round(1).to_string())
    print("\nNote: each supervised model learns from only "
          f"{len(pos_idx) - 1} positives per fold; treat as indicative, not as performance.")
    sup_df.to_csv(TABLES / f"06{V}_supervised_lopo.csv", index=False)
    if not HAVE_XGB:
        print("(XGBoost not installed - skipped. pip install xgboost to include it.)")
else:
    print("Fewer than 2 listed vessels in dev - supervised comparison skipped.")

# ============================================================
# 22. PU EXPERIMENT TABLE: metrics and rank agreement (added Dec 2026)
# ============================================================
line("22. POSITIVE-UNLABELLED EXPERIMENT - METRICS AND RANK AGREEMENT")
frozen = pd.read_csv(MAIN_TABLES / "06_v2_supervised_lopo.csv")
chk = sup_df.merge(frozen, on=["model", "held_out_vessel"], suffixes=("", "_frozen"))
dmax = (chk["held_out_percentile_vs_unlabelled"] - chk["held_out_percentile_vs_unlabelled_frozen"]).abs().max()
print(f"Reproduces the frozen Table 4.11 values: max difference {dmax:.2f} percentile points")
ens_d, ens_t = pct_d["Ensemble"], pct_t["Ensemble"]
rows = []
for e in EXTRA:
    su, sh = e["s_u"], e["s_h"]
    other = [x for x in EXTRA if x["model"] == e["model"] and x["held"] != e["held"]][0]
    rows.append({"algorithm": e["model"], "trained_on_positive": other["held"], "held_out_positive": e["held"],
                 "n_unlabelled_train": int(len(u_idx) - len(su)), "n_unlabelled_held_out": int(len(su)),
                 "held_out_percentile_strict": round(100 * np.mean(su < sh), 1),
                 "auc_single_positive": round(np.mean(su < sh) + 0.5 * np.mean(su == sh), 3),
                 "unlabelled_tied_with_positive": int(np.sum(su == sh)),
                 "rho_vs_ensemble_dev_heldout": round(spearmanr(su, ens_d[e["u_hold"]]).correlation, 3),
                 "rho_vs_ensemble_2025": round(spearmanr(e["s_test"], ens_t).correlation, 3),
                 "rho_between_folds_2025": round(spearmanr(e["s_test"], other["s_test"]).correlation, 3),
                 "distinct_scores_2025": int(len(np.unique(np.round(e["s_test"], 10))))})
pu = pd.DataFrame(rows)
print(pu.to_string(index=False))
pu.to_csv(MAIN_TABLES / "22_pu_experiment.csv", index=False)
print("\nSaved outputs/tables/22_pu_experiment.csv (frozen scores and tables unchanged)")
print("Done.")
sys.exit(0)

# ============================================================
# 7. Save scores and bands
# ============================================================
line("7. RISK SCORES AND BANDS")


def assemble(df, pct):
    out = df[[c for c in ID_COLS if c in df.columns] + ["iuu_listed", "iuu_name"]].copy()
    for m in MODELS:
        out[f"pct_{m}"] = np.round(pct[m], 2)
    out["risk_score"] = out["pct_Ensemble"]
    out["risk_band"] = [band(p) for p in out["risk_score"]]
    return out.sort_values("risk_score", ascending=False)


rd, rt = assemble(dev, pct_d), assemble(test, pct_t)
rd.to_csv(FEATURES / f"risk_scores_dev{V}.csv", index=False)
rt.to_csv(FEATURES / f"risk_scores_test{V}.csv", index=False)
bc = pd.DataFrame({
    "dev": rd["risk_band"].value_counts().reindex(BAND_ORDER, fill_value=0),
    "test": rt["risk_band"].value_counts().reindex(BAND_ORDER, fill_value=0)})
bc["dev_pct"] = (100 * bc["dev"] / bc["dev"].sum()).round(1)
bc["test_pct"] = (100 * bc["test"] / bc["test"].sum()).round(1)
print(bc.to_string())
bc.to_csv(TABLES / f"06{V}_band_counts.csv")
print(f"\nSaved: {FEATURES / f'risk_scores_dev{V}.csv'}")
print(f"Saved: {FEATURES / f'risk_scores_test{V}.csv'}")
print("\nTop 10 highest-risk TEST vessels (2025):")
print(rt.head(10)[[id_col, "risk_score", "risk_band"]].to_string(index=False))

# ============================================================
# 8. Figures
# ============================================================
plt.rcParams.update({"font.size": 10, "axes.edgecolor": C_MUTED, "axes.labelcolor": C_TEXT,
                     "xtick.color": C_MUTED, "ytick.color": C_MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})

# Fig 1: raw ensemble score (mean of model percentiles) with band cut-offs
# and the IUU-listed vessels marked (percentile ranks are uniform by
# construction, so the raw ensemble score is what shows the shape).
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
ax.hist(ens_ref, bins=60, color=C_MAIN, edgecolor="white", linewidth=0.6)
ymax = ax.get_ylim()[1]
for lo, _, name in BANDS[1:]:
    cut = np.percentile(ens_ref, lo)
    ax.axvline(cut, color=C_MUTED, lw=0.8, ls="--")
    ax.text(cut + 0.5, ymax * 0.97, name, color=C_MUTED, fontsize=8, va="top")
mk = ["o", "s", "D", "^", "v"]
for k, i in enumerate(pos_idx):
    ax.scatter(ens_ref[i], ymax * (0.12 + 0.1 * k), s=55, marker=mk[k % 5], color=C_HILITE,
               edgecolor="white", linewidth=1.2, zorder=4, label=dev["iuu_name"].iat[i])
ax.set_xlabel("Ensemble score (mean model percentile)")
ax.set_ylabel("Number of vessels")
ax.set_title("Ensemble risk score, dev vessels, with IUU-listed vessels marked", loc="left",
             color=C_TEXT, fontsize=11)
if len(pos_idx):
    ax.legend(frameon=False, fontsize=8, loc="upper left", title="IUU-listed",
              title_fontsize=8)
ax.grid(axis="y", color=C_GRID, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIGS / f"06{V}_ensemble_score_distribution.png")
plt.close(fig)

# Fig 2: band composition, dev vs test
fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
x = np.arange(len(BAND_ORDER))
w = 0.38
b1 = ax.bar(x - w / 2 - 0.01, bc["dev_pct"], w, color=C_MAIN, label="Dev (2021-2024)")
b2 = ax.bar(x + w / 2 + 0.01, bc["test_pct"], w, color=C_HILITE, label="Test (2025)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{r.get_height():.1f}%",
                ha="center", fontsize=8, color=C_TEXT)
ax.set_xticks(x, BAND_ORDER)
ax.set_ylabel("Share of vessels (%)")
ax.set_title("Risk band composition: dev vs independent test", loc="left", color=C_TEXT, fontsize=11)
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", color=C_GRID, lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIGS / f"06{V}_band_composition.png")
plt.close(fig)

# Fig 3: percentile of each listed vessel under each model
if len(pos_idx):
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    ys = np.arange(len(MODELS))
    markers = ["o", "s", "D"]
    for k, i in enumerate(pos_idx):
        ax.scatter([pct_d[m][i] for m in MODELS], ys + (k - (len(pos_idx) - 1) / 2) * 0.18,
                   s=40, marker=markers[k % 3], color=[C_MAIN, C_HILITE, "#1baf7a"][k % 3],
                   edgecolor="white", linewidth=1, label=dev["iuu_name"].iat[i], zorder=3)
    ax.axvline(50, color=C_MUTED, lw=0.8, ls=":")
    ax.text(50.8, -0.45, "chance level (50)", fontsize=7, color=C_MUTED, va="bottom")
    ax.set_yticks(ys, MODELS)
    ax.set_xlim(0, 101)
    ax.set_xlabel("Risk percentile among dev vessels")
    ax.set_title("Where IUU-listed vessels rank under each model", loc="left", color=C_TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(axis="x", color=C_GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGS / f"06{V}_listed_vessel_ranks.png")
    plt.close(fig)

print(f"\nFigures saved to {FIGS}")
print("Done.")
