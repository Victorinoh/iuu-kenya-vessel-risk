"""
05_label_construction.py
========================
IUU Fishing Risk Identification — Kenya EEZ
Phase 5: Reference Label Construction

CRISP-DM Phase: Data Preparation (label generation)

Constructs reference labels for supervised learning following the
tiered evidence approach defined in the proposal (Section 3.8.X).

Target variable:
  high_risk_label:
    1  = vessel exhibits high-risk IUU-associated behavioural patterns
    0  = vessel does not exhibit high-risk IUU-associated patterns
    NaN = insufficient evidence (unlabelled — used for unsupervised methods)

Tier structure:
  Tier 1: Vessel appears on a public RFMO IUU vessel list
           (matched on MMSI/SSVID via GFW data)
  Tier 2: Co-occurrence of multiple IUU-associated behavioural indicators
           (no single indicator is sufficient; combination is required)
  Negative reference: Active fishing vessel with no co-occurring risk indicators
  Unlabelled: Insufficient evidence for confident assignment

IMPORTANT — Circularity prevention:
  The indicators used to construct Tier 2 labels are defined here,
  from the published literature and GFW guidance, BEFORE any model
  is trained. The same indicators appear as features but the labelling
  rules are fixed and independent of model output.

Outputs (data/features/):
  vessel_features_dev_labelled.csv   — dev set with labels
  vessel_features_test_labelled.csv  — test set with labels
  label_summary.csv                  — counts by label and split

Usage: python scripts/05_label_construction.py
"""

import logging
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

FEATURES_DIR = Path("data/features")
TABLES_DIR   = Path("outputs/tables")
FIGURES_DIR  = Path("outputs/figures")
LOGS_DIR     = Path("logs")

for d in [TABLES_DIR, FIGURES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── TIER 2 THRESHOLDS ──────────────────────────────────────────
# These are defined from the literature and GFW guidance,
# independently of any model output (circularity prevention).

# Rule A: Intentional disabling + carrier encounter (high-confidence)
RULE_A_MIN_INTENTIONAL = 1      # at least 1 GFW-flagged intentional gap
RULE_A_MIN_CARRIER     = 1      # at least 1 carrier/reefer encounter

# Rule B: Sustained dark time + FOC flag (moderate-confidence)
RULE_B_MIN_DARK_HOURS  = 120    # >120 total AIS-dark hours
RULE_B_MIN_INTENTIONAL_PCT = 0.4 # >40% of gaps flagged intentional
RULE_B_FOC_REQUIRED    = True   # must also have FOC flag

# Rule C: High-frequency loitering + intentional gaps
RULE_C_MIN_LOITERING   = 10     # >10 loitering events
RULE_C_MIN_INTENTIONAL = 2      # at least 2 intentional gaps

# Rule D: Multiple concurrent high-risk indicators (any 3 of 5)
# (GAP_INTENTIONAL, CARRIER_ENCOUNTER, FOC, HIGH_LOITERING, FOREIGN_PORTS)
RULE_D_MIN_INDICATORS  = 3

# ── NEGATIVE REFERENCE CLASS ───────────────────────────────────
# Vessels labelled 0 require ALL of the following:
NEG_MIN_FISHING_HOURS  = 10     # must have active fishing activity
NEG_MAX_INTENTIONAL    = 0      # zero intentional gaps
NEG_MAX_GAP_COUNT      = 5      # fewer than 5 total gaps
NEG_MAX_CARRIER_ENC    = 0      # no carrier encounters
NEG_FOC_REQUIRED       = False  # must NOT be FOC-flagged

# ─────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────

log_path = LOGS_DIR / "05_label_construction.log"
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

def col(df, *names, default=0):
    """Return the first matching column as numeric, or a default Series."""
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(0)
    return pd.Series(default, index=df.index)


# ─────────────────────────────────────────────────────────────────
# TIER 1: RFMO IUU VESSEL LIST
# ─────────────────────────────────────────────────────────────────

def tier1_rfmo_match(df: pd.DataFrame) -> pd.Series:
    """
    Check vessel MMSI/SSVID against public RFMO IUU vessel lists.

    GFW integrates RFMO IUU list data into its vessel information layer.
    The 'gap_intentional_disabling' flag in GFW events is partly informed
    by vessel status. However, a direct RFMO list field is not always
    surfaced in the public API products.

    For this study, Tier 1 uses the vessel_public_authorizations count
    as a proxy: vessels with 0 RFMO authorisations operating in tuna
    waters are candidate Tier 1 positives.

    Note: A proper Tier 1 would match MMSI against downloadable RFMO
    IUU lists (WCPFC, IOTC, ICCAT) — replace this function body
    with that matching logic when those lists are available.
    """
    # Placeholder: vessels with no RFMO authorisation AND active fishing
    # Operating without RFMO membership in IOTC-managed waters is a
    # documented IUU risk indicator (your proposal Section 2.x)
    registry_count    = col(df, "registry_count")
    fishing_hours     = col(df, "fishing_hours_total")
    intentional_count = col(df, "gap_intentional_count")

    tier1 = (
        (registry_count == 0) &
        (fishing_hours > 0) &
        (intentional_count > 0)
    )
    log.info(f"  Tier 1 (no RFMO auth + fishing + intentional gap): {tier1.sum():,} vessels")
    return tier1


# ─────────────────────────────────────────────────────────────────
# TIER 2: BEHAVIOURAL CO-OCCURRENCE
# ─────────────────────────────────────────────────────────────────

def tier2_behavioural(df: pd.DataFrame) -> pd.Series:
    """
    Flag vessels exhibiting co-occurrence of multiple IUU-associated
    behavioural indicators. No single indicator is sufficient.

    Rules are drawn from:
      - Welch et al. (2022) — intentional AIS disabling
      - Kroodsma et al. (2018) — GFW encounter and loitering definitions
      - FAO IPOA-IUU (2001) — transshipment and dark vessel indicators
      - Proposal Section 3.8.X
    """
    intentional_count = col(df, "gap_intentional_count")
    intentional_pct   = col(df, "gap_intentional_pct")
    gap_total_hours   = col(df, "gap_total_hours")
    loitering_count   = col(df, "loitering_count")
    carrier_count     = col(df, "encounter_with_carrier_count")
    foc               = col(df, "is_flag_of_convenience")
    foreign_port_pct  = col(df, "foreign_port_pct")
    fishing_hours     = col(df, "fishing_hours_total")

    # Rule A: Intentional disabling + carrier encounter
    rule_a = (
        (intentional_count >= RULE_A_MIN_INTENTIONAL) &
        (carrier_count     >= RULE_A_MIN_CARRIER)
    )

    # Rule B: Sustained dark time + FOC flag + high intentional rate
    rule_b = (
        (gap_total_hours   >= RULE_B_MIN_DARK_HOURS) &
        (intentional_pct   >= RULE_B_MIN_INTENTIONAL_PCT) &
        (foc               == 1)
    )

    # Rule C: High-frequency loitering + repeated intentional gaps
    rule_c = (
        (loitering_count   >= RULE_C_MIN_LOITERING) &
        (intentional_count >= RULE_C_MIN_INTENTIONAL)
    )

    # Rule D: Multiple concurrent indicators (≥3 of 5)
    # Binary indicator flags
    i_gap      = (intentional_count >= 1).astype(int)
    i_carrier  = (carrier_count     >= 1).astype(int)
    i_foc      = (foc               == 1).astype(int)
    i_loiter   = (loitering_count   >= 5).astype(int)
    i_foreign  = (foreign_port_pct  >= 0.5).astype(int)
    indicator_sum = i_gap + i_carrier + i_foc + i_loiter + i_foreign
    rule_d = (indicator_sum >= RULE_D_MIN_INDICATORS)

    tier2 = rule_a | rule_b | rule_c | rule_d

    log.info(f"  Tier 2 rule breakdown:")
    log.info(f"    Rule A (intentional + carrier)          : {rule_a.sum():>6,}")
    log.info(f"    Rule B (dark hours + FOC + int pct)     : {rule_b.sum():>6,}")
    log.info(f"    Rule C (high loitering + int gaps)      : {rule_c.sum():>6,}")
    log.info(f"    Rule D (≥3 concurrent indicators)       : {rule_d.sum():>6,}")
    log.info(f"    Tier 2 total (any rule)                 : {tier2.sum():>6,}")
    return tier2


# ─────────────────────────────────────────────────────────────────
# NEGATIVE REFERENCE CLASS
# ─────────────────────────────────────────────────────────────────

def negative_reference(df: pd.DataFrame) -> pd.Series:
    """
    Identify vessels suitable for the non-high-risk reference class.

    Requires POSITIVE evidence of normal fishing behaviour:
      - Active fishing (hours > threshold)
      - Zero intentional gaps
      - Few total gaps
      - No carrier encounters
      - No FOC flag

    These are labelled as non-high-risk reference, NOT confirmed legal.
    """
    fishing_hours     = col(df, "fishing_hours_total")
    intentional_count = col(df, "gap_intentional_count")
    gap_count         = col(df, "gap_count")
    carrier_count     = col(df, "encounter_with_carrier_count")
    foc               = col(df, "is_flag_of_convenience")

    negatives = (
        (fishing_hours     >= NEG_MIN_FISHING_HOURS) &
        (intentional_count <= NEG_MAX_INTENTIONAL)  &
        (gap_count         <= NEG_MAX_GAP_COUNT)    &
        (carrier_count     <= NEG_MAX_CARRIER_ENC)  &
        (foc               == 0)
    )
    log.info(f"  Negative reference class: {negatives.sum():,} vessels")
    return negatives


# ─────────────────────────────────────────────────────────────────
# ASSIGN LABELS
# ─────────────────────────────────────────────────────────────────

def assign_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign high_risk_label using the tiered evidence framework.

    Priority order:
      1. Tier 1 positive  → label = 1
      2. Tier 2 positive  → label = 1
      3. Negative ref     → label = 0
      4. Otherwise        → label = NaN (unlabelled)

    A vessel flagged as high-risk by any tier cannot be negative.
    """
    t1 = tier1_rfmo_match(df)
    t2 = tier2_behavioural(df)
    neg = negative_reference(df)

    label = pd.Series(np.nan, index=df.index)

    # Assign positives (tier 1 and 2)
    label[t1 | t2] = 1

    # Assign negatives (only if not already marked positive)
    label[neg & (label != 1)] = 0

    # Conflict check: should be zero by construction
    conflicts = ((label == 1) & neg).sum()
    if conflicts > 0:
        log.warning(f"  {conflicts} vessels conflict (positive AND negative criteria) "
                    f"— high-risk label wins")

    df = df.copy()
    df["high_risk_label"] = label
    df["label_source"] = "unlabelled"
    df.loc[t1 & (label == 1), "label_source"] = "tier1_rfmo"
    df.loc[t2 & (label == 1) & (~t1), "label_source"] = "tier2_behavioural"
    df.loc[label == 0, "label_source"] = "negative_reference"

    return df


# ─────────────────────────────────────────────────────────────────
# LABEL SUMMARY
# ─────────────────────────────────────────────────────────────────

def summarise_labels(df: pd.DataFrame, split: str):
    """Print and save label distribution."""
    total = len(df)
    pos   = (df["high_risk_label"] == 1).sum()
    neg   = (df["high_risk_label"] == 0).sum()
    unlab = df["high_risk_label"].isna().sum()

    log.info(f"\n  [{split.upper()}] Label distribution ({total:,} vessels total):")
    log.info(f"    High-risk  (label=1) : {pos:>6,}  ({100*pos/total:.1f}%)")
    log.info(f"    Non-high   (label=0) : {neg:>6,}  ({100*neg/total:.1f}%)")
    log.info(f"    Unlabelled (label=NaN): {unlab:>5,}  ({100*unlab/total:.1f}%)")

    if pos > 0:
        log.info(f"\n    Label source breakdown:")
        for src, cnt in df["label_source"].value_counts().items():
            log.info(f"      {src:<30} {cnt:>6,}")

    # Label distribution plot
    fig, ax = plt.subplots(figsize=(8, 5))
    labels_plot = ["High-risk (1)", "Non-high-risk (0)", "Unlabelled"]
    counts_plot = [pos, neg, unlab]
    colours     = ["#d62728", "#1c7293", "#aec7e8"]
    bars = ax.bar(labels_plot, counts_plot, color=colours, alpha=0.85, edgecolor="white")
    for bar, cnt in zip(bars, counts_plot):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{cnt:,}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Number of vessels")
    ax.set_title(f"Label distribution — {split} set ({total:,} vessels)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"label_distribution_{split}.png", dpi=150)
    plt.close()

    return {"split": split, "total": total, "positive": int(pos),
            "negative": int(neg), "unlabelled": int(unlab),
            "positive_pct": round(100*pos/total, 2)}


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def process_split(split: str) -> dict:
    log.info(f"\n{'='*55}")
    log.info(f"Label construction — {split.upper()} split")
    log.info(f"{'='*55}")

    path = FEATURES_DIR / f"vessel_features_{split}.csv"
    if not path.exists():
        log.error(f"  {path} not found — run 04_feature_engineering.py first")
        return {}

    df = pd.read_csv(path, low_memory=False)
    log.info(f"  Loaded: {len(df):,} vessels x {df.shape[1]} features")

    # Clean up duplicate columns from merge (flag_x/flag_y etc.)
    for base in ["flag", "vessel_type"]:
        x_col, y_col = f"{base}_x", f"{base}_y"
        if x_col in df.columns and y_col in df.columns:
            df[base] = df[x_col].where(
                df[x_col].notna() & (df[x_col] != "UNKNOWN"), df[y_col]
            )
            df = df.drop(columns=[x_col, y_col])
            log.info(f"  Consolidated {x_col}/{y_col} → {base}")

    # Assign labels
    df = assign_labels(df)

    # Summary
    summary = summarise_labels(df, split)

    # Save labelled features
    out_path = FEATURES_DIR / f"vessel_features_{split}_labelled.csv"
    df.to_csv(out_path, index=False)
    log.info(f"\n  Saved: {out_path.name}  "
             f"({len(df):,} vessels x {df.shape[1]} cols)")

    return summary


def main():
    log.info("=" * 55)
    log.info("IUU Kenya EEZ — Phase 5: Label Construction")
    log.info("=" * 55)
    log.info("")
    log.info("Tier 2 thresholds (literature-informed, pre-defined):")
    log.info(f"  Rule A: intentional_count >= {RULE_A_MIN_INTENTIONAL} "
             f"AND carrier_encounters >= {RULE_A_MIN_CARRIER}")
    log.info(f"  Rule B: dark_hours >= {RULE_B_MIN_DARK_HOURS}h "
             f"AND intentional_pct >= {RULE_B_MIN_INTENTIONAL_PCT} AND FOC")
    log.info(f"  Rule C: loitering_count >= {RULE_C_MIN_LOITERING} "
             f"AND intentional_count >= {RULE_C_MIN_INTENTIONAL}")
    log.info(f"  Rule D: >= {RULE_D_MIN_INDICATORS} concurrent indicators")

    summaries = []
    for split in ["dev", "test"]:
        summary = process_split(split)
        if summary:
            summaries.append(summary)

    # Save label summary
    if summaries:
        summary_df = pd.DataFrame(summaries)
        summary_df.to_csv(TABLES_DIR / "label_summary.csv", index=False)

    # Final assessment
    log.info("\n" + "=" * 55)
    log.info("LABEL CONSTRUCTION COMPLETE")
    log.info("=" * 55)
    for s in summaries:
        log.info(f"\n  {s['split'].upper()} split:")
        log.info(f"    Positive (high-risk) : {s['positive']:,}  ({s['positive_pct']}%)")
        log.info(f"    Negative (reference) : {s['negative']:,}")
        log.info(f"    Unlabelled           : {s['unlabelled']:,}")

    # Recommend modelling approach based on label counts
    log.info("\n  === MODELLING APPROACH RECOMMENDATION ===")
    if summaries:
        dev = next((s for s in summaries if s["split"] == "dev"), None)
        if dev:
            pos = dev["positive"]
            neg = dev["negative"]
            if pos >= 30 and neg >= 100:
                log.info("  SUPERVISED learning is viable.")
                log.info(f"  Positive class: {pos} vessels — sufficient for RF/XGBoost/SVM")
                log.info("  Proceed with: 06_model_development.py (supervised branch)")
                log.info("  Also run: Isolation Forest + DBSCAN on unlabelled population")
            elif pos >= 10:
                log.info("  SUPERVISED learning is marginal — consider PU learning.")
                log.info(f"  Only {pos} positive cases available.")
                log.info("  Recommended: PU learning or unsupervised primary")
            else:
                log.info("  UNSUPERVISED learning recommended.")
                log.info(f"  Insufficient positive labels ({pos}) for reliable supervised learning.")
                log.info("  Proceed with: Isolation Forest + DBSCAN on full population")

    log.info("\n  Next: python scripts/06_model_development.py")


if __name__ == "__main__":
    main()
