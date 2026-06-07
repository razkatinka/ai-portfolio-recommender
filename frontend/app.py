"""
Step 6 — Streamlit Frontend
============================
Two-page app:
  Page 1: Input form (10 visible fields; race_category averaged internally)
  Page 2: Results — pie chart, asset breakdown, similar-profiles comparison, disclaimer

Run:
    streamlit run frontend/app.py

Requires:
    OPENAI_API_KEY in .env  (only needed if running the full flow)
    backend/models/model.pkl   (run train_model.py first)
    data/processed/features.csv (run prepare_data.py first)
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from backend.tools.train_model import load_model

# ── Page config (must be the very first Streamlit call) ───────────────────────
st.set_page_config(
    page_title="AI Portfolio Recommender",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Column definitions (must match train_model.py exactly) ────────────────────
FEATURE_COLS = [
    "age", "education_level", "is_married", "num_kids", "in_workforce",
    "race_category", "occupation_type", "annual_income",
    "is_saver", "accepts_high_risk", "avoids_all_risk",
]
TARGET_COLS  = [
    "pct_stocks", "pct_bonds", "pct_mutual_funds",
    "pct_deposits", "pct_real_estate", "pct_retirement",
]
ASSET_LABELS = ["Stocks", "Bonds", "Mutual Funds", "Deposits", "Real Estate", "Retirement"]
ASSET_COLORS = ["#d4ff5e", "#4cc9f0", "#f72585", "#7209b7", "#3a86ff", "#fb8500"]

# is_married in the SCF data uses 1=married, 2=not married (not 0/1)
MARRIED_MAP = {"Married": 1, "Not married": 2}

EDU_OPTIONS = {
    "Less than high school":      1,
    "High school diploma / GED":  2,
    "Some college / Associate's": 3,
    "Bachelor's degree or higher": 4,
}

OCC_OPTIONS = {
    "Managerial / Professional":    1,
    "Technical / Sales / Admin":    2,
    "Service / Production / Labor": 3,
    "Not working / Retired":        4,
}


# ── Cached resources ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model…")
def _get_artifact() -> dict:
    """Load model.pkl once and share across all sessions."""
    return load_model()


@st.cache_data(show_spinner=False)
def _load_features() -> pd.DataFrame:
    """Load features.csv once for the comparison section."""
    path = _PROJECT_ROOT / "data" / "processed" / "features.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


# ── Prediction ─────────────────────────────────────────────────────────────────

def _predict_averaged(user_input: dict, artifact: dict) -> dict:
    """
    Run inference for every race_category value the OHE was trained on,
    then return the mean — so race never influences the recommendation.
    """
    pipeline     = artifact["pipeline"]
    feature_cols = artifact["feature_cols"]
    target_cols  = artifact["target_cols"]

    preprocessor = pipeline.named_steps["preprocessor"]
    race_cats    = preprocessor.named_transformers_["cat"].categories_[0].tolist()

    preds = []
    for race_val in race_cats:
        row    = {**user_input, "race_category": race_val}
        df_row = pd.DataFrame([row])[feature_cols]
        p      = np.clip(pipeline.predict(df_row)[0], 0, None)
        preds.append(p)

    avg = np.mean(preds, axis=0)
    avg = avg / avg.sum() * 100  # renormalize to exactly 100

    return {col: round(float(v), 2) for col, v in zip(target_cols, avg)}


# ── Similar profiles ──────────────────────────────────────────────────────────

def _similar_profiles(user_input: dict, df: pd.DataFrame) -> tuple[dict, int]:
    """
    Filter features.csv for households with similar age, education, income,
    and risk profile. Returns (mean_alloc_dict, n).
    If n < 10, falls back to dataset-wide average; returned n is then negative
    (abs(n) == full dataset size) to signal the fallback to the caller.
    """
    if df.empty:
        return {}, 0

    age    = user_input["age"]
    edu    = user_input["education_level"]
    income = user_input["annual_income"]
    hr     = user_input["accepts_high_risk"]
    ar     = user_input["avoids_all_risk"]

    mask = (
        df["age"].between(age - 7, age + 7)
        & (df["education_level"]  == edu)
        & (df["accepts_high_risk"] == hr)
        & (df["avoids_all_risk"]   == ar)
    )
    if income > 0:
        mask &= df["annual_income"].between(income * 0.7, income * 1.3)

    subset = df[mask]
    n      = len(subset)

    if n >= 10:
        means = subset[TARGET_COLS].mean()
        return {c: round(float(means[c]), 2) for c in TARGET_COLS}, n

    # Fallback to overall average
    means = df[TARGET_COLS].mean()
    return {c: round(float(means[c]), 2) for c in TARGET_COLS}, -len(df)


# ── CSS theme ─────────────────────────────────────────────────────────────────

def _inject_css() -> None:
    st.markdown("""
<style>
/* Global background */
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background-color: #0a0e1a;
}
.main .block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

/* Headings */
h1, h2, h3, h4 { color: #e8eaf0 !important; }

/* Widget labels */
label,
p[data-testid="stWidgetLabel"],
.stRadio > label,
.stSelectbox > label,
.stSlider > label,
.stNumberInput > label {
    color: #b0b8d0 !important;
    font-size: 0.9rem !important;
}

/* Radio text */
.stRadio [data-testid="stMarkdownContainer"] p { color: #e8eaf0 !important; }

/* Selectbox dropdown */
.stSelectbox [data-testid="stMarkdownContainer"] p { color: #e8eaf0 !important; }

/* Number input */
[data-testid="stNumberInput"] input {
    background-color: #12182b !important;
    color: #e8eaf0 !important;
    border-color: #2a3454 !important;
}

/* Primary button (Start Over) */
[data-testid="stButton"] > button {
    background-color: #1e2840;
    color: #d4ff5e;
    font-weight: 600;
    border: 1px solid #d4ff5e;
    border-radius: 8px;
    font-size: 0.9rem;
    padding: 0.4rem 1rem;
}
[data-testid="stButton"] > button:hover {
    background-color: #2a3a60;
}

/* Form submit button */
[data-testid="stFormSubmitButton"] > button {
    background-color: #d4ff5e;
    color: #0a0e1a;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    font-size: 1rem;
    padding: 0.65rem 1rem;
}
[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #c0ef30;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #12182b;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    border: 1px solid #2a3454;
}
[data-testid="stMetricLabel"] { color: #8899bb !important; font-size: 0.85rem !important; }
[data-testid="stMetricValue"] { color: #d4ff5e !important; font-size: 1.4rem !important; }

/* Divider */
hr { border-color: #1e2840 !important; }

/* Asset breakdown rows */
.asset-row {
    display: flex;
    align-items: center;
    margin-bottom: 0.55rem;
    gap: 0.75rem;
}
.asset-label { width: 120px; color: #b0b8d0; font-size: 0.88rem; }
.asset-bar-bg {
    flex: 1;
    background-color: #1e2840;
    border-radius: 4px;
    height: 11px;
    overflow: hidden;
}
.asset-pct {
    width: 52px;
    text-align: right;
    color: #e8eaf0;
    font-size: 0.88rem;
    font-weight: 600;
}

/* Page subtitle */
.subtitle {
    color: #6a7a99;
    font-size: 0.93rem;
    margin-top: -0.4rem;
    margin-bottom: 1.8rem;
}

/* Disclaimer */
.disclaimer {
    background-color: #1a1500;
    border: 1px solid #7a6000;
    border-radius: 10px;
    padding: 1rem 1.5rem;
    color: #c8b84e;
    font-size: 0.85rem;
    margin-top: 1.5rem;
    line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)


# ── Page 1: Input form ────────────────────────────────────────────────────────

def show_input_page() -> None:
    st.markdown(
        "<h1>📊 AI-Powered Investment Portfolio Recommender</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subtitle">Based on real data from 22,975 U.S. households '
        '· Federal Reserve Survey of Consumer Finances 2022</p>',
        unsafe_allow_html=True,
    )

    with st.form("profile_form"):
        col_l, col_r = st.columns([6, 4])

        with col_l:
            age = st.slider("Age", 18, 90, 40)

            edu_label = st.selectbox(
                "Education Level",
                options=list(EDU_OPTIONS.keys()),
                index=2,
            )

            married_label = st.radio(
                "Marital Status",
                options=["Married", "Not married"],
                horizontal=True,
            )

            num_kids = st.slider("Number of Children", 0, 10, 1)

            workforce_label = st.radio(
                "Currently in Workforce?",
                options=["Yes", "No"],
                horizontal=True,
            )

            occ_label = st.selectbox(
                "Occupation Type",
                options=list(OCC_OPTIONS.keys()),
                index=0,
            )

        with col_r:
            annual_income = st.number_input(
                "Annual Income ($)",
                min_value=0,
                max_value=500_000,
                value=75_000,
                step=1_000,
                format="%d",
            )

            saver_label = st.radio(
                "Regular Saver?",
                options=["Yes", "No"],
                help="Do you regularly set money aside from income?",
                horizontal=True,
            )

            risk_label = st.radio(
                "Willing to Accept High Investment Risk?",
                options=["Yes", "No"],
                horizontal=True,
            )

            avoid_label = st.radio(
                "Prefer to Avoid All Investment Risk?",
                options=["Yes", "No"],
                horizontal=True,
            )

        submitted = st.form_submit_button(
            "Get My Portfolio Recommendation →",
            use_container_width=True,
        )

    if submitted:
        user_input = {
            "age":               int(age),
            "education_level":   int(EDU_OPTIONS[edu_label]),
            "is_married":        int(MARRIED_MAP[married_label]),
            "num_kids":          int(num_kids),
            "in_workforce":      int(workforce_label == "Yes"),
            "occupation_type":   int(OCC_OPTIONS[occ_label]),
            "annual_income":     float(annual_income),
            "is_saver":          int(saver_label == "Yes"),
            "accepts_high_risk": int(risk_label == "Yes"),
            "avoids_all_risk":   int(avoid_label == "Yes"),
        }

        with st.spinner("Running prediction…"):
            artifact   = _get_artifact()
            prediction = _predict_averaged(user_input, artifact)

        st.session_state["user_input"]  = user_input
        st.session_state["prediction"]  = prediction
        st.session_state["edu_label"]   = edu_label
        st.session_state["occ_label"]   = occ_label
        st.session_state["page"]        = "results"
        st.rerun()


# ── Page 2: Results ───────────────────────────────────────────────────────────

def show_results_page() -> None:
    user_input = st.session_state["user_input"]
    prediction = st.session_state["prediction"]

    # ── Back button ───────────────────────────────────────────────────────────
    if st.button("← Start Over"):
        st.session_state["page"] = "input"
        st.rerun()

    st.markdown("<h1>📈 Your Portfolio Recommendation</h1>", unsafe_allow_html=True)

    # ── Profile summary metrics ───────────────────────────────────────────────
    risk_profile = (
        "High Risk Tolerance" if user_input["accepts_high_risk"]
        else ("Risk Averse" if user_input["avoids_all_risk"] else "Moderate Risk")
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Age", f"{user_input['age']} years")
    m2.metric("Annual Income", f"${user_input['annual_income']:,.0f}")
    m3.metric("Risk Profile", risk_profile)

    st.markdown("---")

    # ── Pie chart + asset breakdown ───────────────────────────────────────────
    col_chart, col_table = st.columns([55, 45])
    values = [prediction[col] for col in TARGET_COLS]

    with col_chart:
        st.markdown("### Recommended Allocation")
        fig_pie = go.Figure(go.Pie(
            labels=ASSET_LABELS,
            values=values,
            marker=dict(colors=ASSET_COLORS, line=dict(color="#0a0e1a", width=2)),
            textinfo="label+percent",
            textposition="outside",
            hole=0.38,
            textfont=dict(size=12, color="#e8eaf0"),
            pull=[0.03] * 6,
        ))
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8eaf0"),
            legend=dict(
                orientation="v",
                bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e8eaf0", size=11),
            ),
            margin=dict(t=20, b=10, l=10, r=10),
            height=380,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_table:
        st.markdown("### Asset Breakdown")
        st.markdown("<br>", unsafe_allow_html=True)
        for label, col, color in zip(ASSET_LABELS, TARGET_COLS, ASSET_COLORS):
            pct = prediction[col]
            st.markdown(
                f'<div class="asset-row">'
                f'  <span class="asset-label">{label}</span>'
                f'  <div class="asset-bar-bg">'
                f'    <div style="width:{min(pct,100):.1f}%;background:{color};'
                f'height:11px;border-radius:4px;"></div>'
                f'  </div>'
                f'  <span class="asset-pct">{pct:.1f}%</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div style="color:#6a7a99;font-size:0.78rem;margin-top:0.8rem;">'
            'Prediction averaged across demographic groups to remove bias.</div>',
            unsafe_allow_html=True,
        )

    # ── Similar profiles comparison ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("### How Similar Profiles Invest")

    features_df          = _load_features()
    similar_alloc, n_sig = _similar_profiles(user_input, features_df)

    if similar_alloc:
        if n_sig > 0:
            comp_label = f"Avg of {n_sig:,} similar households"
            caption    = (
                f"Filtered by: age ±7 yrs, same education level, "
                f"similar income (±30%), same risk profile. n={n_sig:,}"
            )
        else:
            comp_label = f"Dataset average (n={abs(n_sig):,})"
            caption    = "No close matches found — showing overall dataset average."

        sim_values = [similar_alloc[c] for c in TARGET_COLS]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            name="Your Recommendation",
            x=ASSET_LABELS,
            y=values,
            marker_color=ASSET_COLORS,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(size=10, color="#e8eaf0"),
        ))
        fig_bar.add_trace(go.Bar(
            name=comp_label,
            x=ASSET_LABELS,
            y=sim_values,
            marker_color=["rgba(180,200,240,0.18)"] * 6,
            marker_line_color=["rgba(180,200,240,0.5)"] * 6,
            marker_line_width=1,
            text=[f"{v:.1f}%" for v in sim_values],
            textposition="outside",
            textfont=dict(size=10, color="#8899bb"),
        ))
        fig_bar.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8eaf0"),
            xaxis=dict(tickfont=dict(color="#b0b8d0"), gridcolor="#1e2840", linecolor="#1e2840"),
            yaxis=dict(
                title="Allocation (%)",
                tickfont=dict(color="#b0b8d0"),
                gridcolor="#1e2840",
                zeroline=False,
                linecolor="#1e2840",
            ),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e8eaf0", size=11)),
            margin=dict(t=30, b=40, l=40, r=20),
            height=320,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.caption(caption)
    else:
        st.info("Comparison unavailable — features.csv not found.")

    # ── Disclaimer ─────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="disclaimer">'
        "⚠️ <strong>Educational Tool Only — Not Financial Advice</strong><br>"
        "This application was developed as a university course project using historical "
        "survey data from the U.S. Federal Reserve. Predictions are based on "
        "population-level statistical patterns and do not account for your full "
        "financial situation, tax obligations, time horizon, or personal goals. "
        "<strong>Always consult a licensed financial advisor before making any "
        "investment decisions.</strong>"
        "</div>",
        unsafe_allow_html=True,
    )


# ── App entry point ───────────────────────────────────────────────────────────

def main() -> None:
    _inject_css()

    if "page" not in st.session_state:
        st.session_state["page"] = "input"

    if st.session_state["page"] == "input":
        show_input_page()
    else:
        show_results_page()


main()
