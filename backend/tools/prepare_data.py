"""
Step 1 — Data Preparation
=========================
Loads the raw SCF 2022 dataset, removes households with zero investments,
computes percentage portfolio allocations as the ML target, and saves two
clean CSV files to data/processed/.

Why two files?
  clean_data.csv  — full 18-column dataset for EDA and reporting
  features.csv    — 11 input features + 6 target % columns for model training

Run directly:
    python backend/tools/prepare_data.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths — resolved relative to THIS file so the script works from any cwd
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA     = PROJECT_ROOT / "data" / "raw" / "SCFP2022_clean.xlsx"
PROCESSED    = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Column names — must match what's in the Excel file exactly
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "age", "education_level", "is_married", "num_kids", "in_workforce",
    "race_category", "occupation_type", "annual_income",
    "is_saver", "accepts_high_risk", "avoids_all_risk",
]

INVESTMENT_COLS = [
    "stocks_value", "bonds_value", "mutual_funds_value",
    "deposits_value", "real_estate_value", "retirement_value",
]

# The 6 ML targets we'll create — each is the % share of that asset class
TARGET_COLS = [
    "pct_stocks", "pct_bonds", "pct_mutual_funds",
    "pct_deposits", "pct_real_estate", "pct_retirement",
]

CONTEXT_COLS = ["net_worth"]  # kept in clean_data but not used as ML feature


# ---------------------------------------------------------------------------
# Step 1 of 5: Load raw Excel
# ---------------------------------------------------------------------------
def load_data(filepath: Path) -> pd.DataFrame:
    """Read the Excel file and validate that all expected columns are present."""
    print(f"\n[1/5] Loading: {filepath.name}")
    df = pd.read_excel(filepath)
    print(f"      Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Hard check: every column we reference must exist
    required = FEATURE_COLS + INVESTMENT_COLS + CONTEXT_COLS
    missing  = [c for c in required if c not in df.columns]
    if missing:
        print("\n  Columns found in file:")
        for c in df.columns:
            print(f"    {c}")
        raise ValueError(
            f"\n  ERROR: These expected columns were NOT found: {missing}\n"
            "  Check the column names in the Excel file and update the lists above."
        )
    print("      All expected columns found ✓")
    return df


# ---------------------------------------------------------------------------
# Step 2 of 5: Filter out non-investors
# ---------------------------------------------------------------------------
def filter_investors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove households where every investment column equals zero.
    These records have no portfolio to allocate — they can't teach
    the model anything useful about percentage splits.
    """
    print("\n[2/5] Filtering non-investors...")
    rows_before = len(df)

    # True where ALL 6 investment columns are 0 → these are the non-investors
    all_zero_mask = (df[INVESTMENT_COLS] == 0).all(axis=1)
    df = df[~all_zero_mask].copy()

    rows_after  = len(df)
    removed     = rows_before - rows_after
    print(f"      Before : {rows_before:,} rows")
    print(f"      After  : {rows_after:,}  rows")
    print(f"      Removed: {removed:,} zero-investment households "
          f"({removed / rows_before * 100:.1f}% of total)")
    return df


# ---------------------------------------------------------------------------
# Step 3 of 5: Build percentage-allocation targets
# ---------------------------------------------------------------------------
def compute_targets(df: pd.DataFrame, epsilon: float = 0.01) -> pd.DataFrame:
    """
    Convert raw dollar holdings into percentage allocations that sum to 100%.

    epsilon (default 0.01):
        A tiny amount added to every asset class BEFORE dividing.
        This prevents any class from being permanently stuck at 0%
        in the model's predictions, and improves numerical stability.
        It does not meaningfully distort the real-world data.

    Example for one row:
        stocks=$50k, bonds=$0, mutual_funds=$0, deposits=$10k,
        real_estate=$200k, retirement=$100k
        total = 360k + 6×0.01 ≈ 360k
        pct_stocks = (50k + 0.01) / 360k × 100 ≈ 13.89%
    """
    print(f"\n[3/5] Computing portfolio targets  (ε={epsilon})...")

    # Clip to 0 — the SCF shouldn't have negatives, but safety first
    values   = df[INVESTMENT_COLS].clip(lower=0)
    smoothed = values + epsilon
    total    = smoothed.sum(axis=1)

    for inv_col, tgt_col in zip(INVESTMENT_COLS, TARGET_COLS):
        df[tgt_col] = (smoothed[inv_col] / total * 100).round(4)

    # Verify rows sum to 100 (within floating-point rounding)
    row_sums = df[TARGET_COLS].sum(axis=1)
    max_deviation = (row_sums - 100).abs().max()
    assert max_deviation < 0.01, f"Target rows don't sum to 100! Max deviation: {max_deviation}"
    print(f"      Row sums verified: all ≈ 100% ✓  (max deviation: {max_deviation:.6f})")
    return df


# ---------------------------------------------------------------------------
# Step 4 of 5: Print distribution summary + imbalance warnings
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    """
    Show mean allocation per asset class.
    Warns on classes with mean < 5% — these are the 'minority' classes
    in this multi-output regression problem.

    CLASS IMBALANCE in multi-output regression
    ------------------------------------------
    Unlike classification, we can't use SMOTE or oversampling here.
    The 'imbalance' is that most SCF households hold most wealth in
    real estate and retirement, leaving very small allocations to
    bonds, mutual funds, and deposits.

    Your options (explained):
    1. Train as-is [RECOMMENDED for this project]
       Pro: Reflects real-world distribution; model is honest.
       Con: Model learns to mostly predict high real_estate / retirement.

    2. Log-transform investment values before computing %
       Apply log1p(value) before computing percentages.
       Pro: Reduces dominance of large classes.
       Con: Targets no longer represent true dollar allocation.

    3. Sample weights
       Upweight training rows with more diversified portfolios.
       Pro: More balanced learning signal.
       Con: Distorts population statistics slightly.

    4. Epsilon smoothing (already applied above, ε=0.01)
       Pro: Prevents the model from predicting 0% for any class.
       Con: Tiny systematic bias toward equal allocation.

    For this project: option 1 + 4 (as-is + epsilon smoothing).
    Document the imbalance in your model card / final report.
    """
    print("\n[4/5] Target distribution (mean % allocation per asset class):\n")
    header = f"  {'Asset Class':<20} {'Mean %':>8} {'Std %':>8} {'Min %':>8} {'Max %':>8}  Note"
    print(header)
    print("  " + "-" * 70)

    warnings_found = []
    for col in TARGET_COLS:
        label = col.replace("pct_", "").replace("_", " ").title()
        mean  = df[col].mean()
        std   = df[col].std()
        mn    = df[col].min()
        mx    = df[col].max()
        flag  = "⚠ LOW (<5%)" if mean < 5 else ""
        print(f"  {label:<20} {mean:>8.2f} {std:>8.2f} {mn:>8.2f} {mx:>8.2f}  {flag}")
        if mean < 5:
            warnings_found.append(label)

    if warnings_found:
        print(f"\n  ⚠  Warning: {len(warnings_found)} asset classes have mean allocation < 5%:")
        for w in warnings_found:
            print(f"       - {w}")
        print("     The model will have lower accuracy for these classes.")
        print("     Document this in your model card (this is expected given SCF data).")
    else:
        print("\n  All asset classes above 5% mean allocation ✓")


# ---------------------------------------------------------------------------
# Step 5 of 5: Save outputs
# ---------------------------------------------------------------------------
def save_outputs(df: pd.DataFrame) -> None:
    """
    Write two CSV files to data/processed/:

    clean_data.csv  — all 18 original columns (post-filter, no pct_ columns)
                      Used by Crew 1 for EDA and business insights.

    features.csv    — 11 feature columns + 6 pct_ target columns (17 total)
                      Used by Crew 2 for model training.
    """
    print("\n[5/5] Saving outputs...")
    PROCESSED.mkdir(parents=True, exist_ok=True)

    clean_cols = FEATURE_COLS + INVESTMENT_COLS + CONTEXT_COLS
    clean_path = PROCESSED / "clean_data.csv"
    df[clean_cols].to_csv(clean_path, index=False)
    size_kb = clean_path.stat().st_size / 1024
    print(f"      clean_data.csv  — {len(df):,} rows × {len(clean_cols)} cols  ({size_kb:.0f} KB)")

    feat_path = PROCESSED / "features.csv"
    df[FEATURE_COLS + TARGET_COLS].to_csv(feat_path, index=False)
    size_kb = feat_path.stat().st_size / 1024
    print(f"      features.csv    — {len(df):,} rows × {len(FEATURE_COLS + TARGET_COLS)} cols  ({size_kb:.0f} KB)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("  SCF 2022 — Data Preparation  (Step 1 of 7)")
    print("=" * 72)

    df = load_data(RAW_DATA)
    df = filter_investors(df)
    df = compute_targets(df)
    print_summary(df)
    save_outputs(df)

    print("\n" + "=" * 72)
    print("  Done! Next step: python backend/tools/train_model.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
