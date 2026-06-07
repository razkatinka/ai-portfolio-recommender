"""
CrewAI Tool: EDA Report Generator
===================================
Generates an interactive HTML report with Plotly charts saved to
outputs/eda_report.html. Called by the EDA Agent in Crew 1.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from crewai.tools import tool
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "features.csv"
CLEAN_CSV    = PROJECT_ROOT / "data" / "processed" / "clean_data.csv"
OUTPUT_DIR   = PROJECT_ROOT / "outputs"

TARGET_COLS  = ["pct_stocks", "pct_bonds", "pct_mutual_funds",
                "pct_deposits", "pct_real_estate", "pct_retirement"]
ASSET_LABELS = ["Stocks", "Bonds", "Mutual Funds", "Deposits", "Real Estate", "Retirement"]

# Consistent colour palette across all charts
COLORS = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"]


# ---------------------------------------------------------------------------
# Individual chart builders
# ---------------------------------------------------------------------------

def _chart_distributions(df: pd.DataFrame) -> go.Figure:
    """Chart 1: Distribution histogram for each of the 6 pct_* columns."""
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=ASSET_LABELS,
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )
    for i, (col, label, color) in enumerate(zip(TARGET_COLS, ASSET_LABELS, COLORS)):
        row, col_idx = divmod(i, 3)
        fig.add_trace(
            go.Histogram(
                x=df[col],
                name=label,
                marker_color=color,
                nbinsx=60,
                showlegend=False,
            ),
            row=row + 1,
            col=col_idx + 1,
        )
    fig.update_layout(
        title_text="Chart 1 — Distribution of Portfolio Allocations (%)",
        height=500,
        margin=dict(t=60, b=40),
    )
    fig.update_xaxes(title_text="% Allocation")
    fig.update_yaxes(title_text="Households")
    return fig


def _chart_by_age_group(df: pd.DataFrame) -> go.Figure:
    """Chart 2: Mean allocation (stacked %) by age group."""
    df = df.copy()
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 35, 50, 65, 120],
        labels=["20-35", "36-50", "51-65", "65+"],
    )
    means = df.groupby("age_group", observed=True)[TARGET_COLS].mean()

    fig = go.Figure()
    for col, label, color in zip(TARGET_COLS, ASSET_LABELS, COLORS):
        fig.add_trace(go.Bar(
            name=label,
            x=means.index.tolist(),
            y=means[col].round(2),
            marker_color=color,
        ))
    fig.update_layout(
        barmode="stack",
        title_text="Chart 2 — Mean Portfolio Allocation by Age Group",
        xaxis_title="Age Group",
        yaxis_title="Mean Allocation (%)",
        legend_title="Asset Class",
        height=420,
        margin=dict(t=60, b=40),
    )
    return fig


def _chart_by_risk(df: pd.DataFrame) -> go.Figure:
    """Chart 3: Mean allocation by risk tolerance profile."""
    df = df.copy()

    def risk_label(r):
        if r["accepts_high_risk"] == 1:
            return "High Risk"
        if r["avoids_all_risk"] == 1:
            return "Avoids All Risk"
        return "Moderate Risk"

    df["risk_profile"] = df.apply(risk_label, axis=1)
    order  = ["High Risk", "Moderate Risk", "Avoids All Risk"]
    means  = df.groupby("risk_profile")[TARGET_COLS].mean().reindex(order)

    fig = go.Figure()
    for col, label, color in zip(TARGET_COLS, ASSET_LABELS, COLORS):
        fig.add_trace(go.Bar(
            name=label,
            x=means.index.tolist(),
            y=means[col].round(2),
            marker_color=color,
        ))
    fig.update_layout(
        barmode="stack",
        title_text="Chart 3 — Mean Portfolio Allocation by Risk Tolerance",
        xaxis_title="Risk Profile",
        yaxis_title="Mean Allocation (%)",
        legend_title="Asset Class",
        height=420,
        margin=dict(t=60, b=40),
    )
    return fig


def _chart_by_education(df: pd.DataFrame) -> go.Figure:
    """Chart 4: Mean allocation by education level (1-4)."""
    edu_map = {1: "1 - No HS", 2: "2 - HS Diploma", 3: "3 - Some College", 4: "4 - College+"}
    df = df.copy()
    df["edu_label"] = df["education_level"].map(edu_map)
    means = df.groupby("edu_label")[TARGET_COLS].mean().sort_index()

    fig = go.Figure()
    for col, label, color in zip(TARGET_COLS, ASSET_LABELS, COLORS):
        fig.add_trace(go.Bar(
            name=label,
            x=means.index.tolist(),
            y=means[col].round(2),
            marker_color=color,
        ))
    fig.update_layout(
        barmode="stack",
        title_text="Chart 4 — Mean Portfolio Allocation by Education Level",
        xaxis_title="Education Level",
        yaxis_title="Mean Allocation (%)",
        legend_title="Asset Class",
        height=420,
        margin=dict(t=60, b=40),
    )
    return fig


def _chart_by_income(df: pd.DataFrame) -> go.Figure:
    """Chart 5: Mean allocation by income quartile."""
    df = df.copy()
    df["income_q"] = pd.qcut(
        df["annual_income"],
        q=4,
        labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"],
        duplicates="drop",
    )
    means = df.groupby("income_q", observed=True)[TARGET_COLS].mean()

    fig = go.Figure()
    for col, label, color in zip(TARGET_COLS, ASSET_LABELS, COLORS):
        fig.add_trace(go.Bar(
            name=label,
            x=means.index.tolist(),
            y=means[col].round(2),
            marker_color=color,
        ))
    fig.update_layout(
        barmode="stack",
        title_text="Chart 5 — Mean Portfolio Allocation by Income Quartile",
        xaxis_title="Income Quartile",
        yaxis_title="Mean Allocation (%)",
        legend_title="Asset Class",
        height=420,
        margin=dict(t=60, b=40),
    )
    return fig


def _chart_correlation(df: pd.DataFrame, net_worth: pd.Series) -> go.Figure:
    """Chart 6: Correlation heatmap of numeric features + net_worth."""
    numeric_features = [
        "age", "education_level", "is_married", "num_kids", "in_workforce",
        "annual_income", "is_saver", "accepts_high_risk", "avoids_all_risk",
    ]
    corr_df = df[numeric_features].copy()
    corr_df["net_worth"] = net_worth.values
    corr_matrix = corr_df.corr().round(3)

    labels = numeric_features + ["net_worth"]
    fig = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=labels,
        y=labels,
        colorscale="RdBu",
        zmid=0,
        zmin=-1,
        zmax=1,
        text=corr_matrix.values.round(2),
        texttemplate="%{text}",
        textfont={"size": 9},
        colorbar=dict(title="r"),
    ))
    fig.update_layout(
        title_text="Chart 6 — Correlation Heatmap (Input Features + Net Worth)",
        height=520,
        margin=dict(t=60, b=80, l=120, r=40),
        xaxis=dict(tickangle=30),
    )
    return fig


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>SCF 2022 EDA Report</title>
  <style>
    body  {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
             background: #f7f8fa; margin: 0; padding: 24px; color: #1a1a2e; }}
    h1    {{ font-size: 1.8rem; margin-bottom: 4px; }}
    .meta {{ color: #666; font-size: 0.9rem; margin-bottom: 32px; }}
    .card {{ background: white; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,.08);
             padding: 20px 24px; margin-bottom: 28px; }}
    h2    {{ font-size: 1.1rem; color: #2c3e50; margin-top: 0; }}
    .note {{ font-size: 0.85rem; color: #666; margin: 6px 0 14px; }}
  </style>
</head>
<body>
  <h1>SCF 2022 — Portfolio EDA Report</h1>
  <p class="meta">
    Dataset: U.S. Federal Reserve Survey of Consumer Finances 2022 &nbsp;|&nbsp;
    Rows: {rows:,} &nbsp;|&nbsp; Generated: {date}
  </p>

  <div class="card">
    <h2>1. Portfolio Allocation Distributions</h2>
    <p class="note">
      Histograms showing how often each allocation percentage appears across
      all {rows:,} households. Note the heavy right-skew for Real Estate and
      Retirement, and the heavy left-skew (near-zero) for Bonds, Mutual Funds,
      and Deposits — this is the class imbalance challenge.
    </p>
    {chart1}
  </div>

  <div class="card">
    <h2>2. Mean Allocation by Age Group</h2>
    <p class="note">
      Stacked bars show the average portfolio mix for each age bracket.
      Each bar sums to approximately 100%.
    </p>
    {chart2}
  </div>

  <div class="card">
    <h2>3. Mean Allocation by Risk Tolerance</h2>
    <p class="note">
      Risk profile derived from: accepts_high_risk=1 → "High Risk",
      avoids_all_risk=1 → "Avoids All Risk", neither → "Moderate Risk".
    </p>
    {chart3}
  </div>

  <div class="card">
    <h2>4. Mean Allocation by Education Level</h2>
    <p class="note">
      1=no HS diploma, 2=HS diploma, 3=some college, 4=college degree or higher.
    </p>
    {chart4}
  </div>

  <div class="card">
    <h2>5. Mean Allocation by Income Quartile</h2>
    <p class="note">
      Households split into four equal groups by annual income.
      Q1=bottom 25%, Q4=top 25%.
    </p>
    {chart5}
  </div>

  <div class="card">
    <h2>6. Feature Correlation Heatmap</h2>
    <p class="note">
      Pearson correlation between numeric input features and net worth.
      Red=positive correlation, Blue=negative.
      Note: occupation_type and race_category are excluded (categorical strings).
    </p>
    {chart6}
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CrewAI tool entry point
# ---------------------------------------------------------------------------

@tool("Generate EDA Report")
def generate_eda_report(query: str) -> str:
    """
    Loads features.csv and clean_data.csv, generates 6 interactive Plotly charts,
    and saves a standalone HTML report to outputs/eda_report.html.
    Returns a summary of what was generated and key statistics from each chart.
    Call this tool with any string input — data paths are fixed internally.
    """
    # ── Load data ────────────────────────────────────────────────────────────
    if not FEATURES_CSV.exists():
        return f"ERROR: {FEATURES_CSV} not found. Run prepare_data.py first."
    if not CLEAN_CSV.exists():
        return f"ERROR: {CLEAN_CSV} not found. Run prepare_data.py first."

    df_feat  = pd.read_csv(FEATURES_CSV)
    df_clean = pd.read_csv(CLEAN_CSV)

    # ── Build charts (first chart includes Plotly.js CDN link) ───────────────
    charts = [
        _chart_distributions(df_feat),
        _chart_by_age_group(df_feat),
        _chart_by_risk(df_feat),
        _chart_by_education(df_feat),
        _chart_by_income(df_feat),
        _chart_correlation(df_feat, df_clean["net_worth"]),
    ]

    chart_divs = []
    for i, fig in enumerate(charts):
        include_js = "cdn" if i == 0 else False
        chart_divs.append(fig.to_html(include_plotlyjs=include_js, full_html=False))

    # ── Render HTML ──────────────────────────────────────────────────────────
    html = HTML_TEMPLATE.format(
        rows=len(df_feat),
        date=str(date.today()),
        chart1=chart_divs[0],
        chart2=chart_divs[1],
        chart3=chart_divs[2],
        chart4=chart_divs[3],
        chart5=chart_divs[4],
        chart6=chart_divs[5],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "eda_report.html"
    out_path.write_text(html, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024

    # ── Build return summary with key statistics ─────────────────────────────
    overall_means = df_feat[TARGET_COLS].mean()

    df_feat["age_group"] = pd.cut(
        df_feat["age"], bins=[0, 35, 50, 65, 120],
        labels=["20-35", "36-50", "51-65", "65+"],
    )
    age_means = df_feat.groupby("age_group", observed=True)[TARGET_COLS].mean()
    top_stock_age = age_means["pct_stocks"].idxmax()
    top_stock_val = age_means.loc[top_stock_age, "pct_stocks"]

    df_feat["income_q"] = pd.qcut(
        df_feat["annual_income"], q=4,
        labels=["Q1 Low", "Q2", "Q3", "Q4 High"], duplicates="drop",
    )
    inc_means = df_feat.groupby("income_q", observed=True)[TARGET_COLS].mean()
    top_stock_inc = inc_means["pct_stocks"].idxmax()
    top_stock_inc_val = inc_means.loc[top_stock_inc, "pct_stocks"]

    summary = [
        f"EDA report generated: {out_path.relative_to(PROJECT_ROOT)} ({size_kb:.0f} KB)",
        f"Charts included: 6 (distributions, age group, risk, education, income, correlation)",
        "",
        "KEY STATISTICS:",
        f"  Overall mean allocations:",
    ]
    for col, label in zip(TARGET_COLS, ASSET_LABELS):
        summary.append(f"    {label:<18}: {overall_means[col]:.2f}%")
    summary += [
        "",
        f"  Highest stock allocation by age: {top_stock_age} ({top_stock_val:.1f}%)",
        f"  Highest stock allocation by income: {top_stock_inc} ({top_stock_inc_val:.1f}%)",
        f"  Dominant asset class: Real Estate ({overall_means['pct_real_estate']:.1f}%)",
        f"  Second largest: Retirement ({overall_means['pct_retirement']:.1f}%)",
        f"  Minority classes (< 2%): Bonds ({overall_means['pct_bonds']:.2f}%), "
        f"Mutual Funds ({overall_means['pct_mutual_funds']:.2f}%), "
        f"Deposits ({overall_means['pct_deposits']:.2f}%)",
    ]
    return "\n".join(summary)
