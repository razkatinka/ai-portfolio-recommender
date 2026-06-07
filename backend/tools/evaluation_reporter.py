"""
CrewAI Tool: Evaluation Artifact Generator
===========================================
Generates two deterministic output files:
  outputs/feature_importance_chart.html  — interactive Plotly bar chart
  outputs/model_card.md                  — formal model card with all required sections

Returns a summary string (with full metrics) for the Evaluation Agent to
use when writing outputs/evaluation_report.md.
"""

from collections import defaultdict
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from crewai.tools import tool
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR   = PROJECT_ROOT / "backend" / "models"
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "features.csv"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"

FEATURE_COLS     = ["age", "education_level", "is_married", "num_kids", "in_workforce",
                    "race_category", "occupation_type", "annual_income",
                    "is_saver", "accepts_high_risk", "avoids_all_risk"]
TARGET_COLS      = ["pct_stocks", "pct_bonds", "pct_mutual_funds",
                    "pct_deposits", "pct_real_estate", "pct_retirement"]
ASSET_LABELS     = ["Stocks", "Bonds", "Mutual Funds", "Deposits", "Real Estate", "Retirement"]
CATEGORICAL_COLS = ["race_category", "occupation_type"]
NUMERIC_COLS     = ["age", "education_level", "num_kids", "annual_income"]
BINARY_COLS      = ["is_married", "in_workforce", "is_saver", "accepts_high_risk", "avoids_all_risk"]


def _build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(),                                             NUMERIC_COLS),
            ("bin", "passthrough",                                                BINARY_COLS),
        ],
        remainder="drop",
    )


def _group_importance(feature_names, importances):
    grouped = defaultdict(float)
    for name, imp in zip(feature_names, importances):
        prefix, rest = name.split("__", 1)
        if prefix == "cat":
            original = next((c for c in CATEGORICAL_COLS if rest.startswith(c)), rest)
        else:
            original = rest
        grouped[original] += float(imp)
    return sorted(grouped.items(), key=lambda x: x[1], reverse=True)


def _compute_metrics(y_true, y_pred):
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


def _make_importance_chart(grouped_importance: list) -> go.Figure:
    """Horizontal bar chart of feature importances (grouped by original feature)."""
    features   = [f for f, _ in grouped_importance][::-1]  # reverse for bottom-to-top
    values     = [v for _, v in grouped_importance][::-1]
    total      = sum(v for _, v in grouped_importance)
    pct_labels = [f"{v/total*100:.1f}%" for v in values]

    colors = ["#636EFA" if i >= len(features) - 3 else "#ADB5BD"
              for i in range(len(features))]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",
        marker_color=colors,
        text=pct_labels,
        textposition="outside",
    ))
    fig.update_layout(
        title="Random Forest Feature Importance<br>"
              "<sup>Averaged across 6 target estimators; OHE columns summed per original feature</sup>",
        xaxis_title="Mean Importance",
        yaxis_title="Feature",
        height=max(350, len(features) * 40),
        margin=dict(l=160, r=80, t=80, b=50),
        plot_bgcolor="#f7f8fa",
        paper_bgcolor="white",
    )
    return fig


def _write_model_card(metrics_rf: dict, metrics_lr: dict, grouped_importance: list) -> Path:
    """Write outputs/model_card.md with all required sections."""
    rf_mean_r2  = float(np.mean([metrics_rf[c]["R2"]   for c in TARGET_COLS]))
    rf_mean_mae = float(np.mean([metrics_rf[c]["MAE"]  for c in TARGET_COLS]))
    lr_mean_r2  = float(np.mean([metrics_lr[c]["R2"]   for c in TARGET_COLS]))
    lr_mean_mae = float(np.mean([metrics_lr[c]["MAE"]  for c in TARGET_COLS]))

    top3 = ", ".join(f for f, _ in grouped_importance[:3])

    metrics_table = "| Asset Class | RMSE | MAE (pp) | R² |\n|-------------|------|----------|-----|\n"
    for col, label in zip(TARGET_COLS, ASSET_LABELS):
        m = metrics_rf[col]
        metrics_table += f"| {label} | {m['RMSE']:.2f} | {m['MAE']:.2f} | {m['R2']:.3f} |\n"
    metrics_table += f"| **MEAN** | **{float(np.mean([metrics_rf[c]['RMSE'] for c in TARGET_COLS])):.2f}** | **{rf_mean_mae:.2f}** | **{rf_mean_r2:.3f}** |\n"

    importance_table = "| Rank | Feature | Importance |\n|------|---------|------------|\n"
    total_imp = sum(v for _, v in grouped_importance)
    for rank, (feat, imp) in enumerate(grouped_importance, 1):
        importance_table += f"| {rank} | {feat} | {imp/total_imp*100:.1f}% |\n"

    content = f"""# Model Card — SCF 2022 Portfolio Allocation Recommender

## 1. Model Overview

| Field | Value |
|-------|-------|
| **Model Name** | Portfolio Allocation Recommender |
| **Version** | 1.0.0 |
| **Algorithm** | Random Forest Regressor (MultiOutputRegressor) |
| **Date Created** | {date.today()} |
| **Purpose** | Educational — AI/ML course final project |
| **Framework** | scikit-learn {_get_sklearn_version()}, CrewAI, Streamlit |

## 2. Dataset

| Field | Value |
|-------|-------|
| **Source** | U.S. Federal Reserve Survey of Consumer Finances (SCF) 2022 |
| **URL** | https://www.federalreserve.gov/econres/scfindex.htm |
| **Training rows** | 14,718 (80% of 18,398 post-filter households) |
| **Test rows** | 3,680 (20%) |
| **Split seed** | random_state=42 |
| **Filter applied** | Households with zero investment in all 6 asset classes removed |

## 3. Input Features (11 total)

| Feature | Type | Preprocessing |
|---------|------|---------------|
| age | Numeric | StandardScaler |
| education_level | Ordinal (1–4) | StandardScaler |
| is_married | Binary | Passthrough |
| num_kids | Numeric | StandardScaler |
| in_workforce | Binary | Passthrough |
| race_category | Categorical | OneHotEncoder |
| occupation_type | Categorical | OneHotEncoder |
| annual_income | Numeric (USD) | StandardScaler |
| is_saver | Binary | Passthrough |
| accepts_high_risk | Binary | Passthrough |
| avoids_all_risk | Binary | Passthrough |

**Excluded:** `net_worth` — excluded to prevent data leakage (net worth is partially determined by the portfolio itself).

## 4. Target Variables (6 outputs)

Each prediction is a percentage allocation; all 6 values sum to 100%.

| Target | Description | Mean (train) |
|--------|-------------|-------------|
| pct_stocks | Direct stock/equity holdings | ~10.0% |
| pct_bonds | Bonds and fixed income | ~1.2% |
| pct_mutual_funds | Mutual funds and ETFs | ~0.7% |
| pct_deposits | CDs and savings accounts | ~1.6% |
| pct_real_estate | Investment real estate | ~57.0% |
| pct_retirement | Tax-advantaged retirement accounts (401k, IRA) | ~29.0% |

## 5. Performance Metrics (Test Set — n=3,680)

{metrics_table}

**Model Comparison:**

| Model | Mean R² | Mean MAE |
|-------|---------|----------|
| Linear Regression (baseline) | {lr_mean_r2:.3f} | {lr_mean_mae:.2f} pp |
| **Random Forest (selected)** | **{rf_mean_r2:.3f}** | **{rf_mean_mae:.2f} pp** |

## 6. Feature Importance (Random Forest)

{importance_table}

**Top 3 most important features:** {top3}

## 7. Known Limitations

- **U.S.-centric data:** Trained exclusively on U.S. households. Results will not generalise to other countries, legal systems, or tax regimes.
- **Class imbalance:** real_estate (~57%) and retirement (~29%) dominate predictions. Bonds (~1.2%), mutual funds (~0.7%), and deposits (~1.6%) are severely underrepresented — the model is systematically less accurate for these classes.
- **Cross-sectional snapshot:** Data reflects household portfolios at a single point in time (2022). The model does not capture portfolio evolution, market cycles, or life events.
- **Survey measurement error:** All values are self-reported; respondents may under- or over-report sensitive financial information.
- **Demographic aggregations:** Race and occupation categories are broad; within-category variance is high. Predictions for sub-groups within categories may be unreliable.
- **Behavioral non-determinism:** Human investment decisions are influenced by psychology, advice, and events not captured in the 11 features. A ceiling on R² exists regardless of model complexity.

## 8. Ethical Disclaimer

> ⚠️ **This model is an educational tool developed as a course project.**
> It **must not** be used as actual financial advice.
> Investment decisions should be made with a licensed financial advisor.
> Past population-level patterns do not guarantee future individual performance.

## 9. Intended Use

| Use Case | Permitted |
|----------|-----------|
| Portfolio allocation guidance for demonstration | ✅ Yes |
| Educational showcase of ML in behavioral finance | ✅ Yes |
| Student coursework and research | ✅ Yes |
| Real investment decisions | ❌ No |
| Regulatory compliance | ❌ No |
| Commercial deployment without further validation | ❌ No |
"""

    out_path = OUTPUT_DIR / "model_card.md"
    out_path.write_text(content, encoding="utf-8")
    return out_path


def _get_sklearn_version() -> str:
    try:
        import sklearn
        return sklearn.__version__
    except Exception:
        return "unknown"


@tool("Generate Evaluation Artifacts")
def generate_evaluation_artifacts(query: str) -> str:
    """
    Loads model.pkl and features.csv, reconstructs the test set, computes
    RF and LR metrics, extracts feature importances, then writes:
      outputs/feature_importance_chart.html  (Plotly bar chart)
      outputs/model_card.md                  (formal model card)
    Returns a full metrics summary for the Evaluation Agent to write
    outputs/evaluation_report.md.
    Call this tool with any string — all paths are fixed internally.
    """
    if not (MODELS_DIR / "model.pkl").exists():
        return "ERROR: model.pkl not found. Run train_model.py first."
    if not FEATURES_CSV.exists():
        return f"ERROR: {FEATURES_CSV} not found."

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data + reconstruct test set ────────────────────────────────
    df = pd.read_csv(FEATURES_CSV)
    X  = df[FEATURE_COLS]
    y  = df[TARGET_COLS]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # ── Evaluate RF ──────────────────────────────────────────────────────
    artifact    = joblib.load(MODELS_DIR / "model.pkl")
    rf_pipeline = artifact["pipeline"]
    y_pred_rf   = rf_pipeline.predict(X_test)
    metrics_rf  = _compute_metrics(y_test, y_pred_rf)

    # ── Retrain + evaluate LR ────────────────────────────────────────────
    lr_pipeline = Pipeline([
        ("preprocessor", _build_preprocessor()),
        ("model",        MultiOutputRegressor(LinearRegression(), n_jobs=-1)),
    ])
    lr_pipeline.fit(X_train, y_train)
    metrics_lr = _compute_metrics(y_test, lr_pipeline.predict(X_test))

    # ── Feature importance ───────────────────────────────────────────────
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    multi_rf     = rf_pipeline.named_steps["model"]
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = np.array([f"f{i}" for i in range(len(multi_rf.estimators_[0].feature_importances_))])

    avg_importance   = np.mean([est.feature_importances_ for est in multi_rf.estimators_], axis=0)
    grouped_imp      = _group_importance(feature_names, avg_importance)

    # ── Generate feature importance chart ────────────────────────────────
    chart_fig  = _make_importance_chart(grouped_imp)
    chart_path = OUTPUT_DIR / "feature_importance_chart.html"
    chart_fig.write_html(str(chart_path))

    # ── Generate model card ───────────────────────────────────────────────
    card_path = _write_model_card(metrics_rf, metrics_lr, grouped_imp)

    # ── Build return summary ─────────────────────────────────────────────
    rf_mean = {k: float(np.mean([metrics_rf[c][k] for c in TARGET_COLS])) for k in ["RMSE", "MAE", "R2"]}
    lr_mean = {k: float(np.mean([metrics_lr[c][k] for c in TARGET_COLS])) for k in ["RMSE", "MAE", "R2"]}

    lines = [
        "=" * 70,
        "  EVALUATION ARTIFACTS GENERATED",
        "=" * 70,
        f"  feature_importance_chart.html  ({chart_path.stat().st_size//1024} KB)",
        f"  model_card.md                  ({card_path.stat().st_size//1024} KB)",
        "",
        "FULL PER-CLASS METRICS (Random Forest, test set n=3,680):",
        f"  {'Asset Class':<20} {'RMSE':>8} {'MAE':>8} {'R2':>8}",
        "  " + "-" * 48,
    ]
    for col, label in zip(TARGET_COLS, ASSET_LABELS):
        m = metrics_rf[col]
        lines.append(f"  {label:<20} {m['RMSE']:>8.2f} {m['MAE']:>8.2f} {m['R2']:>8.3f}")

    lines += [
        "  " + "-" * 48,
        f"  {'MEAN':<20} {rf_mean['RMSE']:>8.2f} {rf_mean['MAE']:>8.2f} {rf_mean['R2']:>8.3f}",
        "",
        f"  Linear Regression baseline: mean R²={lr_mean['R2']:.3f}, mean MAE={lr_mean['MAE']:.2f}pp",
        f"  Random Forest:              mean R²={rf_mean['R2']:.3f}, mean MAE={rf_mean['MAE']:.2f}pp",
        f"  RF improvement over LR:     ΔR²=+{rf_mean['R2']-lr_mean['R2']:.3f}, ΔMAE=-{lr_mean['MAE']-rf_mean['MAE']:.2f}pp",
        "",
        "TOP FEATURES (grouped importance):",
    ]
    total_imp = sum(v for _, v in grouped_imp)
    for rank, (feat, imp) in enumerate(grouped_imp, 1):
        lines.append(f"  {rank}. {feat:<25}  {imp/total_imp*100:.1f}%")

    lines += ["", "=" * 70]
    return "\n".join(lines)
