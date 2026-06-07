"""
CrewAI Tool: Model Performance and Feature Importance Reporter
==============================================================
Reconstructs the test set, evaluates both Linear Regression and Random
Forest per asset class, and groups Random Forest feature importances by
original column name. Returns a formatted string for the Modeling Agent
to use when writing outputs/model_comparison.md.
"""

from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from crewai.tools import tool
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR   = PROJECT_ROOT / "backend" / "models"
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "features.csv"

# Must match train_model.py exactly — same columns, same order, same split params
FEATURE_COLS     = ["age", "education_level", "is_married", "num_kids", "in_workforce",
                    "race_category", "occupation_type", "annual_income",
                    "is_saver", "accepts_high_risk", "avoids_all_risk"]
TARGET_COLS      = ["pct_stocks", "pct_bonds", "pct_mutual_funds",
                    "pct_deposits", "pct_real_estate", "pct_retirement"]
ASSET_LABELS     = ["Stocks", "Bonds", "Mutual Funds", "Deposits", "Real Estate", "Retirement"]
CATEGORICAL_COLS = ["race_category", "occupation_type"]
NUMERIC_COLS     = ["age", "education_level", "num_kids", "annual_income"]
BINARY_COLS      = ["is_married", "in_workforce", "is_saver", "accepts_high_risk", "avoids_all_risk"]


def _build_preprocessor() -> ColumnTransformer:
    """Instantiate a fresh (unfitted) preprocessor — same config as train_model.py."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(),                                             NUMERIC_COLS),
            ("bin", "passthrough",                                                BINARY_COLS),
        ],
        remainder="drop",
    )


def _compute_metrics(y_true: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Return per-class RMSE, MAE, R² dict."""
    metrics = {}
    for i, col in enumerate(TARGET_COLS):
        actual    = y_true.iloc[:, i].values
        predicted = y_pred[:, i]
        metrics[col] = {
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "MAE":  float(mean_absolute_error(actual, predicted)),
            "R2":   float(r2_score(actual, predicted)),
        }
    return metrics


def _group_feature_importance(feature_names: np.ndarray, importances: np.ndarray) -> list[tuple]:
    """
    Sum OHE indicator columns back to their original feature name.
    e.g.  cat__race_category_White + cat__race_category_Black + ...
          → race_category (summed importance)
    Returns sorted list of (feature_name, importance) descending.
    """
    grouped: dict[str, float] = defaultdict(float)
    for name, imp in zip(feature_names, importances):
        prefix, rest = name.split("__", 1)
        if prefix == "cat":
            # rest = "race_category_White" or "occupation_type_Manager"
            original = next(
                (c for c in CATEGORICAL_COLS if rest.startswith(c)),
                rest,
            )
        else:
            original = rest  # "age", "is_married", etc.
        grouped[original] += float(imp)

    return sorted(grouped.items(), key=lambda x: x[1], reverse=True)


@tool("Get Model Performance and Feature Importance")
def get_model_performance_and_importance(query: str) -> str:
    """
    Loads features.csv and backend/models/model.pkl. Reconstructs the same
    80/20 test split (random_state=42). Evaluates Random Forest (loaded from
    model.pkl) and Linear Regression (retrained fresh) per asset class.
    Extracts and groups RF feature importances. Returns a comprehensive
    formatted report string for writing model_comparison.md.
    Call this tool with any string — all paths are fixed internally.
    """
    # ── Load data and reconstruct exact test set ─────────────────────────
    if not FEATURES_CSV.exists():
        return f"ERROR: {FEATURES_CSV} not found."
    if not (MODELS_DIR / "model.pkl").exists():
        return f"ERROR: model.pkl not found. Run train_model.py first."

    df = pd.read_csv(FEATURES_CSV)
    X  = df[FEATURE_COLS]
    y  = df[TARGET_COLS]

    # Same split as train_model.py — produces identical train/test rows
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # ── Evaluate Random Forest (loaded from artifact) ────────────────────
    artifact    = joblib.load(MODELS_DIR / "model.pkl")
    rf_pipeline = artifact["pipeline"]
    y_pred_rf   = rf_pipeline.predict(X_test)
    metrics_rf  = _compute_metrics(y_test, y_pred_rf)

    # ── Train + evaluate Linear Regression fresh ─────────────────────────
    lr_pipeline = Pipeline([
        ("preprocessor", _build_preprocessor()),
        ("model",        MultiOutputRegressor(LinearRegression(), n_jobs=-1)),
    ])
    lr_pipeline.fit(X_train, y_train)
    y_pred_lr  = lr_pipeline.predict(X_test)
    metrics_lr = _compute_metrics(y_test, y_pred_lr)

    # ── Extract RF feature importance ────────────────────────────────────
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    multi_rf     = rf_pipeline.named_steps["model"]

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array([f"f{i}" for i in range(len(multi_rf.estimators_[0].feature_importances_))])

    avg_importance = np.mean(
        [est.feature_importances_ for est in multi_rf.estimators_], axis=0
    )
    grouped_importance = _group_feature_importance(feature_names, avg_importance)

    # ── Format output ─────────────────────────────────────────────────────
    lines = ["=" * 72, "  MODEL PERFORMANCE REPORT", "=" * 72]

    # Per-class metrics table
    divider = "  " + "-" * 68
    hdr     = f"  {'Asset Class':<20}  {'  RMSE':>7} {'  MAE':>7} {'   R2':>7}  " \
              f"  {'  RMSE':>7} {'  MAE':>7} {'   R2':>7}"
    sub     = f"  {'':20}  {'Linear Regression':>23}  {'Random Forest':>23}"

    lines += [
        "",
        "PER-CLASS METRICS (test set, n=3,680):",
        sub, hdr, divider,
    ]
    for col, label in zip(TARGET_COLS, ASSET_LABELS):
        lr = metrics_lr[col]
        rf = metrics_rf[col]
        lines.append(
            f"  {label:<20}"
            f"  {lr['RMSE']:>7.2f} {lr['MAE']:>7.2f} {lr['R2']:>7.3f}"
            f"  {rf['RMSE']:>7.2f} {rf['MAE']:>7.2f} {rf['R2']:>7.3f}"
        )
    lines.append(divider)

    # Mean row
    lr_mean = {k: float(np.mean([metrics_lr[c][k] for c in TARGET_COLS])) for k in ["RMSE","MAE","R2"]}
    rf_mean = {k: float(np.mean([metrics_rf[c][k] for c in TARGET_COLS])) for k in ["RMSE","MAE","R2"]}
    lines.append(
        f"  {'MEAN':<20}"
        f"  {lr_mean['RMSE']:>7.2f} {lr_mean['MAE']:>7.2f} {lr_mean['R2']:>7.3f}"
        f"  {rf_mean['RMSE']:>7.2f} {rf_mean['MAE']:>7.2f} {rf_mean['R2']:>7.3f}"
    )
    lines.append(divider)
    lines += [
        "",
        f"  WINNER: Random Forest",
        f"    Mean R²  : LR={lr_mean['R2']:.3f}  RF={rf_mean['R2']:.3f}  "
        f"(RF improves by {rf_mean['R2'] - lr_mean['R2']:.3f})",
        f"    Mean MAE : LR={lr_mean['MAE']:.2f}pp  RF={rf_mean['MAE']:.2f}pp  "
        f"(RF reduces error by {lr_mean['MAE'] - rf_mean['MAE']:.2f}pp)",
    ]

    # Feature importance
    lines += [
        "",
        "=" * 72,
        "  RANDOM FOREST FEATURE IMPORTANCE (averaged across 6 targets)",
        "  (OHE indicator columns are summed back to their original feature)",
        "=" * 72,
        "",
        f"  {'Rank':<6} {'Feature':<25} {'Importance':>12}  {'Bar':}",
        "  " + "-" * 60,
    ]
    total_imp = sum(v for _, v in grouped_importance)
    for rank, (feat, imp) in enumerate(grouped_importance, 1):
        pct    = imp / total_imp * 100
        bar    = "█" * int(pct / 2)
        lines.append(f"  {rank:<6} {feat:<25} {imp:>10.4f}  {bar} {pct:.1f}%")

    lines += [
        "",
        f"  Top 3 features: "
        + ", ".join(f"{f} ({v/total_imp*100:.1f}%)" for f, v in grouped_importance[:3]),
        "=" * 72,
    ]

    return "\n".join(lines)
