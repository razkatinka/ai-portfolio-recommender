"""
CrewAI Tool: Feature Engineering Reporter
==========================================
Loads backend/models/model.pkl and extracts the actual fitted parameters
from the ColumnTransformer — OHE categories and StandardScaler stats.
Returns a structured string for the Feature Engineering Agent to use
when writing outputs/feature_engineering_report.md.
"""

from pathlib import Path

import joblib
import numpy as np
from crewai.tools import tool

PROJECT_ROOT  = Path(__file__).resolve().parents[2]
MODELS_DIR    = PROJECT_ROOT / "backend" / "models"

# Column groups — must match train_model.py exactly
CATEGORICAL_COLS = ["race_category", "occupation_type"]
NUMERIC_COLS     = ["age", "education_level", "num_kids", "annual_income"]
BINARY_COLS      = ["is_married", "in_workforce", "is_saver", "accepts_high_risk", "avoids_all_risk"]


@tool("Get Feature Engineering Summary")
def get_feature_engineering_summary(query: str) -> str:
    """
    Loads the trained pipeline from backend/models/model.pkl and extracts
    all fitted preprocessing parameters: OneHotEncoder categories and
    StandardScaler mean/std for each column group. Returns a formatted
    text summary for the Feature Engineering Agent.
    Call this tool with any string — the model path is fixed internally.
    """
    model_path = MODELS_DIR / "model.pkl"
    if not model_path.exists():
        return f"ERROR: {model_path} not found. Run train_model.py first."

    artifact     = joblib.load(model_path)
    pipeline     = artifact["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]

    # ── OneHotEncoder: extract fitted categories ──────────────────────────
    ohe         = preprocessor.named_transformers_["cat"]
    race_cats   = ohe.categories_[0].tolist()   # race_category categories
    occ_cats    = ohe.categories_[1].tolist()   # occupation_type categories

    # ── StandardScaler: extract fitted mean and std ───────────────────────
    scaler = preprocessor.named_transformers_["num"]
    scaler_stats = {
        col: {"mean": float(scaler.mean_[i]), "std": float(scaler.scale_[i])}
        for i, col in enumerate(NUMERIC_COLS)
    }

    # ── Count total features after preprocessing ─────────────────────────
    try:
        n_features_out = len(preprocessor.get_feature_names_out())
    except Exception:
        n_features_out = len(race_cats) + len(occ_cats) + len(NUMERIC_COLS) + len(BINARY_COLS)

    # ── Build report string ───────────────────────────────────────────────
    lines = [
        "=" * 70,
        "  FEATURE ENGINEERING SUMMARY — Extracted from model.pkl",
        "=" * 70,
        "",
        "PIPELINE ARCHITECTURE:",
        "  Input (11 raw columns)",
        "    ↓",
        "  ColumnTransformer (3 branches run in parallel)",
        "    ├── 'cat'  → OneHotEncoder  → race_category, occupation_type",
        "    ├── 'num'  → StandardScaler → age, education_level, num_kids, annual_income",
        "    └── 'bin'  → passthrough    → is_married, in_workforce, is_saver,",
        "                                  accepts_high_risk, avoids_all_risk",
        "    ↓",
        f"  Concatenated feature vector ({n_features_out} columns)",
        "    ↓",
        "  MultiOutputRegressor(RandomForestRegressor)",
        "    ↓",
        "  6 target predictions (pct_stocks, pct_bonds, ...)",
        "",
        "─" * 70,
        "SECTION 1: CATEGORICAL FEATURES — OneHotEncoder",
        "  handle_unknown='ignore'  →  unseen categories at inference → all-zeros",
        "  sparse_output=False      →  dense array output",
        "",
        f"  race_category   ({len(race_cats)} unique values):",
    ]
    for cat in sorted(race_cats):
        lines.append(f"    '{cat}'")

    lines += [
        "",
        f"  occupation_type ({len(occ_cats)} unique values):",
    ]
    for cat in sorted(occ_cats):
        lines.append(f"    '{cat}'")

    lines += [
        "",
        f"  Total OHE output columns: {len(race_cats) + len(occ_cats)}",
        "",
        "─" * 70,
        "SECTION 2: NUMERIC FEATURES — StandardScaler",
        "  Formula: x_scaled = (x - mean) / std",
        "  Effect: zero mean, unit variance",
        "  Why: LinearRegression coefficients are scale-sensitive.",
        "       Without scaling, annual_income (range 0-1M) would dwarf age (range 18-95).",
        "       RandomForest is scale-invariant, but scaling is included for consistency.",
        "",
        f"  {'Column':<22} {'Fitted Mean':>14} {'Fitted Std':>12}",
        "  " + "-" * 50,
    ]
    for col, stats in scaler_stats.items():
        lines.append(f"  {col:<22} {stats['mean']:>14,.2f} {stats['std']:>12,.2f}")

    lines += [
        "",
        "─" * 70,
        "SECTION 3: BINARY FEATURES — Passthrough (no transformation)",
        "  These 5 columns are already 0 or 1:",
    ]
    for col in BINARY_COLS:
        lines.append(f"    {col}")

    lines += [
        "  Scaling binary flags would compress [0, 1] → approx [-1.5, 1.5],",
        "  which adds no information and makes coefficients harder to interpret.",
        "",
        "─" * 70,
        "SECTION 4: EXCLUDED FEATURE — net_worth",
        "  net_worth is in clean_data.csv but was NOT included in features.csv.",
        "  Reason: DATA LEAKAGE",
        "    net_worth = sum(all_assets) - all_liabilities",
        "    Since the 6 investment columns are a subset of assets,",
        "    net_worth is partially DETERMINED by the target variables.",
        "    Including it would let the model use the answer to predict the answer.",
        "    This would inflate training R² artificially and fail at inference",
        "    when a new user doesn't know their precise net worth breakdown.",
        "",
        "─" * 70,
        "SECTION 5: WHY SAVE THE FULL PIPELINE (not just model weights)",
        "  The Pipeline object chains preprocessor + model together.",
        "  At inference time, pipeline.predict(raw_user_input) does:",
        "    1. ColumnTransformer.transform() — applies OHE + StandardScaler",
        "    2. MultiOutputRegressor.predict() — runs the 6 RF models",
        "  Benefits:",
        "    - Zero manual preprocessing at inference (no leakage risk)",
        "    - Scaler means/stds are frozen from training (not refit on user data)",
        "    - OHE categories are frozen (no unexpected new columns)",
        "    - Single artifact to deploy, version, and audit",
        "=" * 70,
    ]
    return "\n".join(lines)
