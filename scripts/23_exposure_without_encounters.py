"""
23_exposure_without_encounters.py - check for the encounter aggregation error (supervisor comment).
Re-fits the 06 --v2 monthly-rate models WITHOUT the two encounter indicators and reports the
Spearman correlation of each score with months observed, to separate the effect of monthly-rate
normalisation from the restored encounter indicators. Writes only outputs\\tables\\23_no_encounters\\.
    python scripts\\23_exposure_without_encounters.py --v2 > outputs\\23_log.txt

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
V = "_v3" if "--v3" in sys.argv else ("_v2" if "--v2" in sys.argv else "")  # v2 = per-month rates (04b); v3 = v2 + radar (04c)
BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "data" / "features"
TABLES = BASE / "outputs" / "tables" / "23_no_encounters"
FIGS = TABLES
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

# Label-rule columns: must never be model inputs
EXCLUDED = ["gap_intentional_count", "gap_intentional_pct", "encounter_with_carrier_count",
            "is_flag_of_convenience", "foreign_port_pct", "loitering_count",
            "encounter_count_per_month", "encounter_total_hours_per_month"]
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
print("\nCompare: frozen model with encounter indicators, Ensemble +0.267 (06_v2_log.txt); totals model +0.396 (06b).")
print("Done.")
sys.exit(0)
