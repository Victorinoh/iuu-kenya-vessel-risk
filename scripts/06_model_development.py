"""
06_model_development.py
=======================
IUU Fishing Risk Identification — Kenya EEZ
Phase 6: Model Development and Comparison

CRISP-DM Phase: Modelling

KEY DESIGN DECISION — Feature/Label Separation:
  The Tier 2 labelling rules used six indicator features
  (gap_intentional_count, gap_intentional_pct, loitering_count,
   encounter_with_carrier_count, is_flag_of_convenience, foreign_port_pct).
  These are EXCLUDED from model training to prevent circularity.
  Models are trained on the 22 underlying continuous measurements
  that the rules summarise. This ensures models learn behavioural
  patterns rather than reproducing the labelling rules.

Six candidate models:
  Supervised (labelled vessels):
    1. Logistic Regression (baseline)
    2. Random Forest
    3. XGBoost
    4. Support Vector Machine
  Unsupervised (full population):
    5. Isolation Forest
    6. DBSCAN

Usage: python scripts/06_model_development.py
"""

import logging
import warnings
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    f1_score, recall_score, precision_score,
    precision_recall_curve, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import DBSCAN
from sklearn.impute import SimpleImputer
import xgboost as xgb

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

FEATURES_DIR = Path("data/features")
MODELS_DIR   = Path("outputs/models")
TABLES_DIR   = Path("outputs/tables")
FIGURES_DIR  = Path("outputs/figures")
LOGS_DIR     = Path("logs")

for d in [MODELS_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE  = 42
N_FOLDS       = 5
N_BOOTSTRAP   = 1000
RECALL_TARGET = 0.80

# Columns to ALWAYS exclude (non-feature columns)
NON_FEATURE_COLS = {
    "vessel_id", "high_risk_label", "label_source",
    "flag", "gear_type", "vessel_type", "ssvid", "mmsi",
    "gap_vessel_flag", "gap_vessel_type",
    "flag_x", "flag_y", "vessel_type_x", "vessel_type_y",
}

# Columns used in labelling rules — EXCLUDED from model training
# to prevent circularity (models would otherwise reproduce the rules)
LABEL_RULE_COLS = {
    "gap_intentional_count",       # Rule A, C, D
    "gap_intentional_pct",         # Rule B
    "encounter_with_carrier_count",# Rule A, D
    "is_flag_of_convenience",      # Rule B, D
    "foreign_port_pct",            # Rule D
    "loitering_count",             # Rule C, D
}

EXCLUDE_COLS = NON_FEATURE_COLS | LABEL_RULE_COLS

# ─────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────

log_path = LOGS_DIR / "06_model_development.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def get_feature_cols(df: pd.DataFrame) -> list:
    """Return numeric model training features (excludes label rule cols)."""
    cols = [c for c in df.select_dtypes(include=[np.number]).columns
            if c not in EXCLUDE_COLS]
    return cols


def load_labelled(split: str):
    path = FEATURES_DIR / f"vessel_features_{split}_labelled.csv"
    df   = pd.read_csv(path, low_memory=False)
    labelled = df[df["high_risk_label"].notna()].copy()
    feat_cols = get_feature_cols(labelled)

    log.info(f"  {split} — {len(labelled):,} labelled vessels  "
             f"(+:{(labelled['high_risk_label']==1).sum()}  "
             f"-:{(labelled['high_risk_label']==0).sum()})")
    log.info(f"  Training features ({len(feat_cols)}): {feat_cols}")
    log.info(f"  Excluded (label rules): {sorted(LABEL_RULE_COLS)}")

    X   = labelled[feat_cols].values.astype(float)
    y   = labelled["high_risk_label"].values.astype(int)
    ids = labelled["vessel_id"].values
    return X, y, ids, feat_cols, labelled


def load_full(split: str):
    path = FEATURES_DIR / f"vessel_features_{split}_labelled.csv"
    df   = pd.read_csv(path, low_memory=False)
    feat_cols = get_feature_cols(df)
    X = df[feat_cols].values.astype(float)
    return X, df["vessel_id"].values, df, feat_cols


def find_recall_threshold(y_true, y_prob, target=RECALL_TARGET):
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    for r, t in zip(rec, thresholds):
        if r >= target:
            return float(t)
    return float(thresholds[-1]) if len(thresholds) else 0.5


def metrics_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(threshold, 3),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def bootstrap_ci(y_true, y_prob, n=N_BOOTSTRAP):
    scores = []
    rng = np.random.default_rng(RANDOM_STATE)
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            scores.append(average_precision_score(y_true[idx], y_prob[idx]))
        except Exception:
            pass
    if not scores:
        return np.nan, np.nan
    return (round(float(np.percentile(scores, 2.5)), 4),
            round(float(np.percentile(scores, 97.5)), 4))


# ─────────────────────────────────────────────────────────────────
# SUPERVISED MODELS
# ─────────────────────────────────────────────────────────────────

def get_models(pos_weight: float) -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("model",   LogisticRegression(
                class_weight="balanced", max_iter=1000,
                random_state=RANDOM_STATE, C=1.0,
            )),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model",   RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ]),
        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model",   xgb.XGBClassifier(
                n_estimators=300, scale_pos_weight=pos_weight,
                max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=RANDOM_STATE, eval_metric="aucpr",
                verbosity=0,
            )),
        ]),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("model",   SVC(
                kernel="rbf", class_weight="balanced",
                probability=True, random_state=RANDOM_STATE, C=1.0,
            )),
        ]),
    }


def cv_model(name, pipeline, X, y):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)
    fold_results = []
    oof_probs  = np.zeros(len(y))
    oof_labels = np.zeros(len(y))

    for fold, (tr, val) in enumerate(skf.split(X, y)):
        pipeline.fit(X[tr], y[tr])
        y_prob = pipeline.predict_proba(X[val])[:, 1]
        oof_probs[val]  = y_prob
        oof_labels[val] = y[val]

        auc_pr  = average_precision_score(y[val], y_prob)
        auc_roc = roc_auc_score(y[val], y_prob)
        thresh  = find_recall_threshold(y[val], y_prob)
        m       = metrics_at_threshold(y[val], y_prob, thresh)

        fold_results.append({
            "model": name, "fold": fold+1,
            "auc_pr": round(auc_pr, 4), "auc_roc": round(auc_roc, 4),
            "recall": m["recall"], "precision": m["precision"],
            "f1": m["f1"], "threshold": m["threshold"],
        })
        log.info(f"    Fold {fold+1}: AUC-PR={auc_pr:.4f}  "
                 f"AUC-ROC={auc_roc:.4f}  Recall={m['recall']:.3f}  "
                 f"F1={m['f1']:.3f}")

    return fold_results, oof_probs, oof_labels


def run_supervised_cv(X, y, feat_cols):
    log.info("\n=== Supervised Cross-Validation ===")
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    pos_weight = n_neg / max(n_pos, 1)
    log.info(f"  +:{n_pos}  -:{n_neg}  pos_weight={pos_weight:.3f}")

    models = get_models(pos_weight)
    all_folds = []
    model_oof = {}

    for name, pipeline in models.items():
        log.info(f"\n  --- {name} ---")
        try:
            folds, oof_probs, oof_labels = cv_model(name, pipeline, X, y)
            all_folds.extend(folds)
            model_oof[name] = (oof_probs, oof_labels, pipeline)
            df_f = pd.DataFrame(folds)
            log.info(f"  Mean AUC-PR  : {df_f['auc_pr'].mean():.4f} "
                     f"± {df_f['auc_pr'].std():.4f}")
            log.info(f"  Mean AUC-ROC : {df_f['auc_roc'].mean():.4f} "
                     f"± {df_f['auc_roc'].std():.4f}")
            log.info(f"  Mean Recall  : {df_f['recall'].mean():.4f} "
                     f"± {df_f['recall'].std():.4f}")
            log.info(f"  Mean F1      : {df_f['f1'].mean():.4f} "
                     f"± {df_f['f1'].std():.4f}")
        except Exception as e:
            log.error(f"  {name} failed: {e}")

    fold_df = pd.DataFrame(all_folds)
    fold_df.to_csv(TABLES_DIR / "model_cv_results.csv", index=False)
    return fold_df, model_oof


def compare_models(fold_df, model_oof):
    log.info("\n=== Model Comparison ===")
    agg = fold_df.groupby("model").agg(
        mean_auc_pr  =("auc_pr",  "mean"),
        std_auc_pr   =("auc_pr",  "std"),
        mean_auc_roc =("auc_roc", "mean"),
        mean_recall  =("recall",  "mean"),
        mean_f1      =("f1",      "mean"),
    ).round(4).reset_index()

    # Bootstrap 95% CIs
    ci_rows = []
    for name, (probs, labels, _) in model_oof.items():
        lo, hi = bootstrap_ci(labels, probs)
        ci_rows.append({"model": name, "auc_pr_ci_lo": lo, "auc_pr_ci_hi": hi})
    agg = agg.merge(pd.DataFrame(ci_rows), on="model", how="left")

    best = agg.loc[agg["mean_auc_pr"].idxmax(), "model"]
    log.info(f"\n  {'Model':<25} {'AUC-PR':>8} {'±':>6} "
             f"{'95% CI':>14} {'AUC-ROC':>8} {'Recall':>8} {'F1':>7}")
    log.info(f"  {'-'*78}")
    for _, row in agg.iterrows():
        marker = " ← BEST" if row["model"] == best else ""
        log.info(
            f"  {row['model']:<25} {row['mean_auc_pr']:>8.4f} "
            f"±{row['std_auc_pr']:>5.4f} "
            f"[{row['auc_pr_ci_lo']:.4f},{row['auc_pr_ci_hi']:.4f}] "
            f"{row['mean_auc_roc']:>8.4f} {row['mean_recall']:>8.4f} "
            f"{row['mean_f1']:>7.4f}{marker}"
        )

    agg.to_csv(TABLES_DIR / "model_comparison.csv", index=False)

    # PR curves
    fig, ax = plt.subplots(figsize=(10, 7))
    colours = {"Logistic Regression": "#aec7e8", "Random Forest": "#1c7293",
               "XGBoost": "#d62728", "SVM": "#ff7f0e"}
    for name, (probs, labels, _) in model_oof.items():
        p, r, _ = precision_recall_curve(labels, probs)
        ap = average_precision_score(labels, probs)
        ax.plot(r, p, label=f"{name} (AUC-PR={ap:.3f})",
                color=colours.get(name, "grey"), linewidth=2)
    baseline = (next(iter(model_oof.values()))[1] == 1).mean()
    ax.axhline(baseline, color="grey", linestyle="--",
               label=f"Baseline ({baseline:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — OOF Predictions (Dev Set)\n"
                 "(Label-rule features excluded from training)")
    ax.legend(); plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pr_curves_comparison.png", dpi=150)
    plt.close()

    return best


def train_final(best_name, model_oof, X, y, feat_cols):
    log.info(f"\n=== Training final model: {best_name} ===")
    _, _, pipeline = model_oof[best_name]
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODELS_DIR / "best_model.pkl")
    joblib.dump(feat_cols, MODELS_DIR / "feature_cols.pkl")
    (MODELS_DIR / "best_model.txt").write_text(best_name)
    log.info("  Saved: best_model.pkl")

    # Feature importance for tree models
    if best_name in ("Random Forest", "XGBoost"):
        try:
            imp = pipeline.named_steps["model"].feature_importances_
            imp_df = pd.DataFrame({"feature": feat_cols, "importance": imp})
            imp_df = imp_df.sort_values("importance", ascending=False)
            imp_df.to_csv(TABLES_DIR / "feature_importance.csv", index=False)
            fig, ax = plt.subplots(figsize=(10, 8))
            top = imp_df.head(20)
            ax.barh(top["feature"][::-1], top["importance"][::-1],
                    color="#1c7293", alpha=0.8)
            ax.set_xlabel("Importance"); ax.set_title(f"Top 20 features — {best_name}")
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
            plt.close()
            log.info("  Feature importance saved")
        except Exception as e:
            log.warning(f"  Feature importance failed: {e}")

    return pipeline


# ─────────────────────────────────────────────────────────────────
# UNSUPERVISED
# ─────────────────────────────────────────────────────────────────

def run_isolation_forest(X_full, df_full, split):
    log.info(f"\n=== Isolation Forest ({split}) ===")
    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(X_full)

    iforest = IsolationForest(n_estimators=300, contamination=0.08,
                               random_state=RANDOM_STATE, n_jobs=-1)
    iforest.fit(X_imp)

    raw = iforest.decision_function(X_imp)
    scores = -raw
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
    preds  = iforest.predict(X_imp)

    results = df_full[["vessel_id", "high_risk_label"]].copy()
    results["if_anomaly_score"] = scores
    results["if_prediction"]    = (preds == -1).astype(int)

    n_anom = (preds == -1).sum()
    log.info(f"  Anomalies detected: {n_anom:,} ({100*n_anom/len(preds):.1f}%)")

    known = results[results["high_risk_label"].notna()]
    if len(known) > 10:
        try:
            auc_roc = roc_auc_score(known["high_risk_label"],
                                     known["if_anomaly_score"])
            auc_pr  = average_precision_score(known["high_risk_label"],
                                               known["if_anomaly_score"])
            log.info(f"  Against known labels: AUC-ROC={auc_roc:.4f}  "
                     f"AUC-PR={auc_pr:.4f}")
        except Exception as e:
            log.warning(f"  Evaluation: {e}")

    results.to_csv(TABLES_DIR / f"isolation_forest_scores_{split}.csv", index=False)
    return results


def run_dbscan(X_full, df_full, split):
    log.info(f"\n=== DBSCAN ({split}) ===")
    imp    = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_clean = scaler.fit_transform(imp.fit_transform(X_full))

    dbscan = DBSCAN(eps=2.5, min_samples=5, n_jobs=-1)
    labels = dbscan.fit_predict(X_clean)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    log.info(f"  Clusters: {n_clusters}  Outliers: {n_noise:,} "
             f"({100*n_noise/len(labels):.1f}%)")

    results = df_full[["vessel_id", "high_risk_label"]].copy()
    results["dbscan_cluster"] = labels
    results["dbscan_outlier"] = (labels == -1).astype(int)

    known = results[results["high_risk_label"].notna()]
    if len(known) > 10:
        try:
            from sklearn.metrics import matthews_corrcoef
            mcc = matthews_corrcoef(known["high_risk_label"],
                                     known["dbscan_outlier"])
            log.info(f"  MCC (outlier vs high-risk label): {mcc:.4f}")
        except Exception:
            pass

    results.to_csv(TABLES_DIR / f"dbscan_results_{split}.csv", index=False)
    return results


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("IUU Kenya EEZ — Phase 6: Model Development")
    log.info("=" * 60)
    log.info("")
    log.info("Label-rule features EXCLUDED from training:")
    for c in sorted(LABEL_RULE_COLS):
        log.info(f"  {c}")

    # Load labelled dev data
    log.info("\n--- Loading dev data ---")
    X_dev, y_dev, ids_dev, feat_cols, dev_df = load_labelled("dev")

    # Supervised CV
    fold_df, model_oof = run_supervised_cv(X_dev, y_dev, feat_cols)

    # Compare and select
    best_name = compare_models(fold_df, model_oof)

    # Train final on full dev
    train_final(best_name, model_oof, X_dev, y_dev, feat_cols)

    # Unsupervised on full dev population
    X_full, ids_full, df_full, _ = load_full("dev")
    run_isolation_forest(X_full, df_full, "dev")
    run_dbscan(X_full, df_full, "dev")

    # Summary
    log.info("\n" + "=" * 60)
    log.info("MODEL DEVELOPMENT COMPLETE")
    log.info("=" * 60)
    log.info(f"  Best supervised model : {best_name}")
    log.info(f"  Training features     : {len(feat_cols)}")
    log.info(f"  Excluded (circularity): {len(LABEL_RULE_COLS)}")
    log.info(f"  CV results            : outputs/tables/model_cv_results.csv")
    log.info(f"  Comparison table      : outputs/tables/model_comparison.csv")
    log.info(f"  PR curves             : outputs/figures/pr_curves_comparison.png")
    log.info("")
    log.info("Next: python scripts/07_model_evaluation.py")


if __name__ == "__main__":
    main()
