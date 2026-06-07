"""
CrewAI Tool: Data Validator
===========================
Validates clean_data.csv and writes outputs/dataset_contract.json.
Called by the Data Ingestion Agent in Crew 1.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd
from crewai.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_CSV    = PROJECT_ROOT / "data" / "processed" / "clean_data.csv"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"

# Human-readable descriptions for each feature column
FEATURE_DESCRIPTIONS = {
    "age":              "Respondent age in years",
    "education_level":  "Education level: 1=no HS diploma, 2=HS diploma, 3=some college, 4=college degree or higher",
    "is_married":       "Binary flag: 1=currently married, 0=not married",
    "num_kids":         "Number of dependent children in household",
    "in_workforce":     "Binary flag: 1=respondent is employed, 0=not employed",
    "race_category":    "Self-reported race/ethnicity category (string)",
    "occupation_type":  "Broad occupational category (string)",
    "annual_income":    "Total gross household annual income in USD",
    "is_saver":         "Binary flag: 1=household self-identifies as a saver",
    "accepts_high_risk":"Binary flag: 1=willing to take above-average financial risk for above-average return",
    "avoids_all_risk":  "Binary flag: 1=unwilling to take any financial risk",
}

TARGET_DESCRIPTIONS = {
    "pct_stocks":       "Percentage of investment portfolio held in direct stock/equity holdings",
    "pct_bonds":        "Percentage held in bonds and fixed-income instruments",
    "pct_mutual_funds": "Percentage held in mutual funds and ETFs",
    "pct_deposits":     "Percentage held in certificates of deposit and savings accounts",
    "pct_real_estate":  "Percentage held in real estate (investment property)",
    "pct_retirement":   "Percentage held in tax-advantaged retirement accounts (401k, IRA, etc.)",
}


@tool("Validate Dataset and Create Contract")
def validate_and_contract(query: str) -> str:
    """
    Loads clean_data.csv from data/processed/, validates its shape, columns,
    data types, and missing values, then writes outputs/dataset_contract.json.
    Returns a validation summary string.
    Call this tool with any string as input — the file path is fixed.
    """
    # ── Load ────────────────────────────────────────────────────────────────
    if not CLEAN_CSV.exists():
        return f"ERROR: {CLEAN_CSV} not found. Run prepare_data.py first."

    df = pd.read_csv(CLEAN_CSV)

    # ── Validate columns ────────────────────────────────────────────────────
    expected_features = list(FEATURE_DESCRIPTIONS.keys())
    investment_cols   = ["stocks_value", "bonds_value", "mutual_funds_value",
                         "deposits_value", "real_estate_value", "retirement_value"]
    context_cols      = ["net_worth"]
    all_expected      = expected_features + investment_cols + context_cols

    missing_cols = [c for c in all_expected if c not in df.columns]
    extra_cols   = [c for c in df.columns if c not in all_expected]

    # ── Missing values ───────────────────────────────────────────────────────
    missing_per_col = df.isnull().sum()
    missing_dict    = missing_per_col[missing_per_col > 0].to_dict()

    # ── Data types ───────────────────────────────────────────────────────────
    dtypes_dict = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # ── Basic stats for investment columns ──────────────────────────────────
    total_invested = df[investment_cols].sum(axis=1)
    zero_rows      = (df[investment_cols] == 0).all(axis=1).sum()

    # ── Build contract ───────────────────────────────────────────────────────
    contract = {
        "dataset_name":   "U.S. Federal Reserve Survey of Consumer Finances 2022 (SCF 2022)",
        "dataset_source": "Federal Reserve Board of Governors",
        "url":            "https://www.federalreserve.gov/econres/scfindex.htm",
        "version":        "SCFP2022 (public use microdata, processed)",
        "rows":           int(len(df)),
        "columns":        int(len(df.columns)),
        "column_names":   list(df.columns),
        "missing_cols_vs_spec": missing_cols,
        "extra_cols_vs_spec":   extra_cols,
        "features": FEATURE_DESCRIPTIONS,
        "investment_value_columns": {
            c: f"Raw USD value of household holdings in {c.replace('_value','').replace('_',' ')}"
            for c in investment_cols
        },
        "context_columns": {
            "net_worth": "Total household net worth in USD (assets minus liabilities). "
                         "Used for EDA only — excluded from ML features to prevent leakage."
        },
        "target_variables": TARGET_DESCRIPTIONS,
        "data_quality": {
            "total_missing_values": int(missing_per_col.sum()),
            "missing_by_column":    {k: int(v) for k, v in missing_dict.items()},
            "data_types":           dtypes_dict,
            "rows_with_zero_investment": int(zero_rows),
        },
        "known_limitations": [
            "U.S.-centric data — results may not generalise to other countries or economic systems",
            "Class imbalance in portfolio allocations: real_estate ~57%, retirement ~29%, "
            "stocks ~10%, deposits ~1.6%, bonds ~1.2%, mutual_funds ~0.7%",
            "Survey data — self-reported values contain measurement error and social-desirability bias",
            "Cross-sectional snapshot — does not capture how individual portfolios evolve over time",
            "Households with zero investments in all 6 categories were removed before ML training",
            "Race and occupation categories are broad aggregations; within-category variation is high",
        ],
        "date_created": str(date.today()),
    }

    # ── Write JSON ───────────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "dataset_contract.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2)

    # ── Return summary for the agent ─────────────────────────────────────────
    lines = [
        f"Dataset loaded successfully.",
        f"  Rows   : {len(df):,}",
        f"  Columns: {len(df.columns)}",
        f"  Missing values (total): {missing_per_col.sum()}",
        f"  Missing columns vs spec: {missing_cols if missing_cols else 'none'}",
        f"  Zero-investment rows: {zero_rows}",
        f"  Contract written: {out_path.relative_to(PROJECT_ROOT)}",
    ]
    return "\n".join(lines)
