"""
CrewAI Tool: Portfolio Statistics Generator
============================================
Computes demographic breakdowns of portfolio allocations from features.csv.
Returns a structured string for the Business Insights Agent to use when
writing outputs/insights.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from crewai.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "features.csv"

TARGET_COLS  = ["pct_stocks", "pct_bonds", "pct_mutual_funds",
                "pct_deposits", "pct_real_estate", "pct_retirement"]
ASSET_LABELS = ["Stocks", "Bonds", "Mutual Funds", "Deposits", "Real Estate", "Retirement"]


def _pct_row(label: str, series: pd.Series, df_means: pd.DataFrame) -> str:
    """Format one grouped-mean row as a readable string."""
    vals = " | ".join(f"{df_means.loc[label, c]:5.1f}%" for c in TARGET_COLS)
    return f"  {label:<22} {vals}"


@tool("Compute Portfolio Statistics")
def compute_portfolio_statistics(query: str) -> str:
    """
    Loads features.csv and computes mean portfolio allocation percentages
    broken down by age group, risk tolerance, education level, and income quartile.
    Also returns the overall class distribution (mean allocation per asset class).
    Returns a formatted text report for use in writing insights.md.
    Call this tool with any string input — data path is fixed internally.
    """
    if not FEATURES_CSV.exists():
        return f"ERROR: {FEATURES_CSV} not found. Run prepare_data.py first."

    df = pd.read_csv(FEATURES_CSV)

    lines = ["=" * 70, "  PORTFOLIO STATISTICS — SCF 2022", "=" * 70]
    header = "  " + " " * 22 + " | ".join(f"{l:>10}" for l in ASSET_LABELS)

    # ── Overall mean allocation ──────────────────────────────────────────────
    overall = df[TARGET_COLS].mean()
    lines += ["", "OVERALL MEAN ALLOCATION (%):", header]
    lines.append("  " + "-" * 68)
    row = "  " + f"{'All households':<22}"
    for c in TARGET_COLS:
        row += f" {overall[c]:>10.2f}"
    lines.append(row)

    # ── By age group ─────────────────────────────────────────────────────────
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 35, 50, 65, 120],
        labels=["20-35", "36-50", "51-65", "65+"],
    )
    age_means = df.groupby("age_group", observed=True)[TARGET_COLS].mean()

    lines += ["", "MEAN ALLOCATION BY AGE GROUP (%):", header, "  " + "-" * 68]
    for grp in age_means.index:
        row = "  " + f"{str(grp):<22}"
        for c in TARGET_COLS:
            row += f" {age_means.loc[grp, c]:>10.2f}"
        lines.append(row)

    # ── By risk tolerance ────────────────────────────────────────────────────
    def risk_label(r):
        if r["accepts_high_risk"] == 1:
            return "High Risk"
        if r["avoids_all_risk"] == 1:
            return "Avoids All Risk"
        return "Moderate Risk"

    df["risk_profile"] = df.apply(risk_label, axis=1)
    risk_means = df.groupby("risk_profile")[TARGET_COLS].mean()

    lines += ["", "MEAN ALLOCATION BY RISK TOLERANCE (%):", header, "  " + "-" * 68]
    for grp in ["High Risk", "Moderate Risk", "Avoids All Risk"]:
        if grp in risk_means.index:
            row = "  " + f"{grp:<22}"
            for c in TARGET_COLS:
                row += f" {risk_means.loc[grp, c]:>10.2f}"
            lines.append(row)

    # ── By education level ───────────────────────────────────────────────────
    edu_map = {1: "1-No HS", 2: "2-HS Diploma", 3: "3-Some College", 4: "4-College+"}
    df["edu_label"] = df["education_level"].map(edu_map)
    edu_means = df.groupby("edu_label")[TARGET_COLS].mean()

    lines += ["", "MEAN ALLOCATION BY EDUCATION LEVEL (%):", header, "  " + "-" * 68]
    for grp in sorted(edu_means.index):
        row = "  " + f"{grp:<22}"
        for c in TARGET_COLS:
            row += f" {edu_means.loc[grp, c]:>10.2f}"
        lines.append(row)

    # ── By income quartile ───────────────────────────────────────────────────
    df["income_q"] = pd.qcut(
        df["annual_income"],
        q=4,
        labels=["Q1 (Bottom 25%)", "Q2", "Q3", "Q4 (Top 25%)"],
        duplicates="drop",
    )
    inc_means = df.groupby("income_q", observed=True)[TARGET_COLS].mean()

    lines += ["", "MEAN ALLOCATION BY INCOME QUARTILE (%):", header, "  " + "-" * 68]
    for grp in inc_means.index:
        row = "  " + f"{str(grp):<22}"
        for c in TARGET_COLS:
            row += f" {inc_means.loc[grp, c]:>10.2f}"
        lines.append(row)

    # ── Class imbalance summary ──────────────────────────────────────────────
    lines += ["", "CLASS IMBALANCE SUMMARY:", "  " + "-" * 50]
    for col, label in zip(TARGET_COLS, ASSET_LABELS):
        mean = overall[col]
        flag = " << MINORITY CLASS (<2%)" if mean < 2 else (" < moderate (<5%)" if mean < 5 else "")
        lines.append(f"  {label:<18} mean={mean:5.2f}%{flag}")

    # ── Key findings ─────────────────────────────────────────────────────────
    # Which age group has the most stocks?
    top_stock_age = age_means["pct_stocks"].idxmax()
    top_stock_val = age_means.loc[top_stock_age, "pct_stocks"]

    # Which risk group has the most stocks?
    top_stock_risk = risk_means["pct_stocks"].idxmax()
    top_stock_risk_val = risk_means.loc[top_stock_risk, "pct_stocks"]

    # Which age group has the most retirement?
    top_ret_age = age_means["pct_retirement"].idxmax()
    top_ret_val = age_means.loc[top_ret_age, "pct_retirement"]

    # Which income quartile has the most stocks?
    top_stock_inc = inc_means["pct_stocks"].idxmax()
    top_stock_inc_val = inc_means.loc[top_stock_inc, "pct_stocks"]

    lines += [
        "",
        "KEY FINDINGS:",
        f"  Highest stock allocation: Age {top_stock_age} ({top_stock_val:.1f}%)",
        f"  Highest stock allocation by risk: {top_stock_risk} ({top_stock_risk_val:.1f}%)",
        f"  Highest stock allocation by income: {top_stock_inc} ({top_stock_inc_val:.1f}%)",
        f"  Highest retirement allocation: Age {top_ret_age} ({top_ret_val:.1f}%)",
        f"  Sample size: {len(df):,} households",
        "=" * 70,
    ]

    return "\n".join(lines)
