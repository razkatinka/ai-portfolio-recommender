"""
Step 2 — ML Model Training
==========================
Loads features.csv, preprocesses features, trains two models, compares them
on per-class metrics, and saves the best pipeline to backend/models/model.pkl.

Two models compared
-------------------
  Model A — LinearRegression       (fast baseline)
  Model B — RandomForestRegressor  (main model; handles non-linearity)

Both are wrapped in MultiOutputRegressor, which trains one regressor per
target column. The full preprocessing pipeline is bundled in the saved
artifact so prediction on new data needs no extra transformation.

Run directly:
    python backend/tools/train_model.py
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "features.csv"
MODELS_DIR   = PROJECT_ROOT / "backend" / "models"

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "age", "education_level", "is_married", "num_kids", "in_workforce",
    "race_category", "occupation_type", "annual_income",
    "is_saver", "accepts_high_risk", "avoids_all_risk",
]

TARGET_COLS = [
    "pct_stocks", "pct_bonds", "pct_mutual_funds",
    "pct_deposits", "pct_real_estate", "pct_retirement",
]

# Preprocessing groups
CATEGORICAL_COLS = ["race_category", "occupation_type"]
NUMERIC_COLS     = ["age", "education_level", "num_kids", "annual_income"]
# net_worth is NOT in features.csv (EDA-only column in clean_data.csv)
BINARY_COLS      = ["is_married", "in_workforce", "is_saver", "accepts_high_risk", "avoids_all_risk"]


# ---------------------------------------------------------------------------
# Step 1 of 5: Load data
# ---------------------------------------------------------------------------
def load_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load features.csv and split into X (11 input cols) and y (6 target cols)."""
    print(f"\n[1/5] Loading: {FEATURES_CSV.name}")
    df = pd.read_csv(FEATURES_CSV)
    print(f"      Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COLS].copy()
    print(f"      X: {X.shape}   y: {y.shape}")

    row_sums = y.sum(axis=1)
    print(f"      Target row-sum: mean={row_sums.mean():.2f}, max_dev={abs(row_sums - 100).max():.4f} OK")
    return X, y


# ---------------------------------------------------------------------------
# Step 2 of 5: Build preprocessor
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """
    ColumnTransformer applies different transformations to different column groups.

    OneHotEncoder (race_category, occupation_type)
        Converts string categories into binary indicator columns.
        handle_unknown="ignore" -> unseen categories at prediction time become all-zeros.
        sparse_output=False     -> dense array; required by some estimators.

    StandardScaler (age, education_level, num_kids, annual_income)
        x_scaled = (x - mean) / std  ->  zero mean, unit variance.
        Essential for LinearRegression. Good practice for RandomForest too.

    Passthrough (binary flags)
        is_married, in_workforce, is_saver, accepts_high_risk, avoids_all_risk
        are already 0/1 — scaling them would compress meaningful signal.
    """
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(),                                             NUMERIC_COLS),
            ("bin", "passthrough",                                                BINARY_COLS),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Step 3 of 5: Train one model and return metrics
# ---------------------------------------------------------------------------
def train_and_evaluate(
    model_label: str,
    base_estimator,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
) -> tuple[Pipeline, dict]:
    """
    Build Pipeline -> fit -> predict -> compute per-class metrics.

    Pipeline structure:
        ColumnTransformer  ->  MultiOutputRegressor(base_estimator)

    MultiOutputRegressor trains one clone of base_estimator per target column.
    For 6 targets + RandomForest that means 6 separate forests trained in
    parallel (n_jobs=-1 uses all CPU cores).

    Metrics per asset class:
        RMSE  -- Root Mean Squared Error (in percentage points, penalises large errors)
        MAE   -- Mean Absolute Error (avg error in pp; easier to interpret)
        R2    -- 1.0=perfect, 0.0=no better than predicting the mean, <0=bad
    """
    print(f"    {model_label}... ", end="", flush=True)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model",        MultiOutputRegressor(base_estimator, n_jobs=-1)),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print("done.")

    metrics = {}
    for i, col in enumerate(TARGET_COLS):
        actual    = y_test.iloc[:, i].values
        predicted = y_pred[:, i]
        metrics[col] = {
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "MAE":  float(mean_absolute_error(actual, predicted)),
            "R2":   float(r2_score(actual, predicted)),
        }
    return pipeline, metrics


# ---------------------------------------------------------------------------
# Step 4 of 5: Print comparison table and pick winner
# ---------------------------------------------------------------------------
def print_comparison_table(results: dict) -> str:
    """
    Print a side-by-side metrics table. Returns label of the best model (mean R2).

    How to read the output:
        R2 = 1.0   perfect predictions
        R2 = 0.0   no better than always predicting the training mean
        R2 < 0.0   worse than the mean (a red flag)
        MAE = 5.0  means the model is off by ~5 percentage points on average

    Expect real_estate and retirement to have moderate R2 (most data).
    Expect bonds, deposits, mutual_funds to have lower R2 (class imbalance).
    """
    print("\n[4/5] Model Comparison\n")
    model_names = list(results.keys())

    divider = "  " + "-" * (24 + 26 * len(model_names))
    print(divider)

    # Column headers
    hdr = f"  {'Asset Class':<22}"
    for name in model_names:
        hdr += f"  {'RMSE':>6} {'MAE':>6} {'R2':>6}"
    print(hdr)

    sub = f"  {'':22}"
    for name in model_names:
        short = name.replace("Model A — ", "A:").replace("Model B — ", "B:")
        sub += f"  {short:<20}"
    print(sub)
    print(divider)

    # Per-class rows
    for col in TARGET_COLS:
        label = col.replace("pct_", "").replace("_", " ").title()
        row = f"  {label:<22}"
        for name in model_names:
            m = results[name][col]
            row += f"  {m['RMSE']:>6.2f} {m['MAE']:>6.2f} {m['R2']:>6.3f}"
        print(row)

    print(divider)

    # Mean summary
    mean_r2s = {}
    mean_row = f"  {'MEAN (all classes)':<22}"
    for name in model_names:
        mr   = float(np.mean([results[name][c]["RMSE"] for c in TARGET_COLS]))
        ma   = float(np.mean([results[name][c]["MAE"]  for c in TARGET_COLS]))
        mr2  = float(np.mean([results[name][c]["R2"]   for c in TARGET_COLS]))
        mean_r2s[name] = mr2
        mean_row += f"  {mr:>6.2f} {ma:>6.2f} {mr2:>6.3f}"
    print(mean_row)
    print(divider)

    best = max(mean_r2s, key=mean_r2s.get)
    best_mae = float(np.mean([results[best][c]["MAE"] for c in TARGET_COLS]))
    print(f"\n  Winner : {best}")
    print(f"           mean R2={mean_r2s[best]:.3f}  mean MAE={best_mae:.2f} pp")
    print(f"  (MAE in percentage points: 5.0 pp means +/-5% allocation error on average)")
    return best


# ---------------------------------------------------------------------------
# Step 5 of 5: Save best pipeline
# ---------------------------------------------------------------------------
def save_model(pipeline: Pipeline, model_label: str) -> Path:
    """
    Save the full Pipeline (preprocessor + model) as a single .pkl artifact.

    Saving the entire pipeline means:
      - Prediction on raw user input needs zero manual preprocessing
      - Feature encoding is frozen at training time (no data leakage)
      - The CrewAI tools in Step 3 can call predict() from this file directly

    The artifact dict stores metadata so loading code knows the expected schema.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "model.pkl"

    artifact = {
        "pipeline":     pipeline,
        "model_label":  model_label,
        "feature_cols": FEATURE_COLS,
        "target_cols":  TARGET_COLS,
    }
    joblib.dump(artifact, out_path)

    size_kb = out_path.stat().st_size / 1024
    print(f"\n[5/5] Saved: backend/models/model.pkl  ({size_kb:.0f} KB)")
    print(f"      Model : {model_label}")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print("  SCF 2022 -- Model Training  (Step 2 of 7)")
    print("=" * 72)

    X, y = load_features()

    print("\n[2/5] Train/test split  (80/20, random_state=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"      Train: {len(X_train):,} rows   Test: {len(X_test):,} rows")

    print("\n[3/5] Training models...")
    pipeline_A, metrics_A = train_and_evaluate(
        "Model A -- Linear Regression",
        LinearRegression(),
        build_preprocessor(),
        X_train, X_test, y_train, y_test,
    )

    pipeline_B, metrics_B = train_and_evaluate(
        "Model B -- Random Forest",
        RandomForestRegressor(
            n_estimators=100,    # 100 trees: good accuracy/speed tradeoff
            min_samples_leaf=5,  # each leaf needs >=5 samples -> prevents overfitting
            random_state=42,
            n_jobs=-1,           # use all CPU cores
        ),
        build_preprocessor(),
        X_train, X_test, y_train, y_test,
    )

    results = {
        "Model A -- Linear Regression": metrics_A,
        "Model B -- Random Forest":     metrics_B,
    }
    best_label = print_comparison_table(results)

    best_pipeline = pipeline_A if "Linear" in best_label else pipeline_B
    save_model(best_pipeline, best_label)

    print("\n" + "=" * 72)
    print("  Done! Next: Step 3 -- CrewAI tools")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Public API  (imported by CrewAI tools in Step 3)
# ---------------------------------------------------------------------------
def load_model() -> dict:
    """Load the saved model artifact. Returns dict with pipeline + metadata."""
    path = MODELS_DIR / "model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run train_model.py first."
        )
    return joblib.load(path)


def predict(user_input: dict) -> dict:
    """
    Run inference for one user profile dict.

    Args:
        user_input: dict with keys matching FEATURE_COLS
            e.g. {"age": 35, "annual_income": 75000, "race_category": "White",
                  "occupation_type": "Professional", "is_married": 1,
                  "num_kids": 2, "in_workforce": 1, "education_level": 3,
                  "is_saver": 1, "accepts_high_risk": 0, "avoids_all_risk": 0}

    Returns:
        dict mapping each target column to its predicted percentage (sums to 100)
        e.g. {"pct_stocks": 12.3, "pct_bonds": 2.1, "pct_real_estate": 58.4, ...}
    """
    artifact = load_model()
    pipeline = artifact["pipeline"]
    row      = pd.DataFrame([user_input])[FEATURE_COLS]
    preds    = pipeline.predict(row)[0]

    preds = np.clip(preds, 0, None)   # no negatives
    preds = preds / preds.sum() * 100  # re-normalise to exactly 100

    return {col: round(float(val), 2) for col, val in zip(TARGET_COLS, preds)}


if __name__ == "__main__":
    main()
