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

import streamlit.components.v1 as components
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
ASSET_COLORS = ["#00dbe9", "#4cc9f0", "#f72585", "#7209b7", "#3a86ff", "#fb8500"]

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

@st.cache_resource(show_spinner="Loading model...")
def _get_artifact() -> dict:
    try:
        return load_model()
    except FileNotFoundError:
        from backend.tools.train_model import main as train_model
        train_model()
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
    and risk profile. Returns (median_alloc_dict, n).
    If n < 10, falls back to dataset-wide median; returned n is then negative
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


# ── Stitch HTML template ──────────────────────────────────────────────────────
# Placeholders: {{AGE}}, {{INCOME}}, {{RISK_PROFILE}},
#   {{PCT_STOCKS/BONDS/MUTUAL/DEPOSITS/REALESTATE/RETIREMENT}},
#   {{TOP_PCT}}, {{TOP_ASSET}},
#   {{OFF_BONDS/MUTUAL/DEPOSITS/REALESTATE/RETIREMENT}}

STITCH_HTML_TEMPLATE = """<!DOCTYPE html>
<html class="dark" lang="en">
<head>
<meta charset="utf-8">
<meta content="width=device-width, initial-scale=1.0" name="viewport">
<title>Investment Portfolio Results</title>
<script src="https://cdn.tailwindcss.com?plugins=forms,container-queries"></script>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Geist:wght@100..900&family=JetBrains+Mono:wght@100..800&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=swap" rel="stylesheet">
<style>
  body { font-family: 'Geist', sans-serif; background-color: #0e1322; }
  .glass-card { background: #1a1f2f; border: 1px solid #2f3445; transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1); }
  .glass-card:hover { border-color: #00dbe9; box-shadow: 0 0 20px rgba(0, 219, 233, 0.1); }
  .donut-segment { transition: stroke-dashoffset 1s ease-in-out; }
  @keyframes slideUpFade { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
  .animate-card { animation: slideUpFade 0.6s ease-out forwards; opacity: 0; }
</style>
</head>
<body class="min-h-screen" style="background-color:#0e1322;color:#e8eaf0;">

<header class="w-full top-0 sticky backdrop-blur-md border-b z-50 flex justify-between items-center px-6 py-3"
        style="background-color:rgba(14,19,34,0.85);border-color:#2f3445;">
  <h1 class="font-semibold" style="font-size:20px;color:#00dbe9;">Portfolio Recommender</h1>
</header>

<main class="mx-auto px-6 py-12 space-y-12 pb-32" style="max-width:1280px;">

  <!-- Profile Summary Bar -->
  <section class="flex flex-wrap gap-3 pb-2 animate-card" style="animation-delay:0s;">
    <div class="glass-card rounded-xl px-6 py-3 flex items-center gap-3">
      <span style="color:#6b7a99;font-size:0.85rem;">Age</span>
      <span id="profile-age" style="color:#00dbe9;font-weight:600;">{{AGE}} Years</span>
    </div>
    <div class="glass-card rounded-xl px-6 py-3 flex items-center gap-3">
      <span style="color:#6b7a99;font-size:0.85rem;">Income</span>
      <span id="profile-income" style="color:#00dbe9;font-weight:600;">${{INCOME}}k / Year</span>
    </div>
    <div class="glass-card rounded-xl px-6 py-3 flex items-center gap-3">
      <span style="color:#6b7a99;font-size:0.85rem;">Risk Profile</span>
      <span id="profile-risk" style="color:#00dbe9;font-weight:600;">{{RISK_PROFILE}}</span>
    </div>
  </section>

  <!-- Donut Chart + Progress Bars -->
  <div class="grid gap-6" style="grid-template-columns: 7fr 5fr;">

    <!-- Donut Chart -->
    <div class="glass-card rounded-xl p-12 flex flex-col items-center animate-card" style="animation-delay:0.1s;">
      <h2 class="font-semibold mb-6" style="font-size:24px;color:#e8eaf0;">Asset Allocation</h2>
      <div class="relative" style="width:256px;height:256px;">
        <svg class="w-full h-full" style="transform:rotate(-90deg);" viewBox="0 0 36 36">
          <!-- Background ring -->
          <circle cx="18" cy="18" fill="none" r="16" stroke="#2f3445" stroke-width="3"></circle>
          <!-- Stocks -->
          <circle class="donut-segment" cx="18" cy="18" fill="none" r="16"
            stroke="#00dbe9"
            stroke-dasharray="{{PCT_STOCKS}} 100"
            stroke-width="3.5"></circle>
          <!-- Bonds -->
          <circle class="donut-segment" cx="18" cy="18" fill="none" r="16"
            stroke="#ffffff"
            stroke-dasharray="{{PCT_BONDS}} 100"
            stroke-dashoffset="-{{OFF_BONDS}}"
            stroke-width="3.5"></circle>
          <!-- Mutual Funds -->
          <circle class="donut-segment" cx="18" cy="18" fill="none" r="16"
            stroke="#006970"
            stroke-dasharray="{{PCT_MUTUAL}} 100"
            stroke-dashoffset="-{{OFF_MUTUAL}}"
            stroke-width="3.5"></circle>
          <!-- Deposits -->
          <circle class="donut-segment" cx="18" cy="18" fill="none" r="16"
            stroke="#3a4666"
            stroke-dasharray="{{PCT_DEPOSITS}} 100"
            stroke-dashoffset="-{{OFF_DEPOSITS}}"
            stroke-width="3.5"></circle>
          <!-- Real Estate -->
          <circle class="donut-segment" cx="18" cy="18" fill="none" r="16"
            stroke="#849495"
            stroke-dasharray="{{PCT_REALESTATE}} 100"
            stroke-dashoffset="-{{OFF_REALESTATE}}"
            stroke-width="3.5"></circle>
          <!-- Retirement -->
          <circle class="donut-segment" cx="18" cy="18" fill="none" r="16"
            stroke="#525e7f"
            stroke-dasharray="{{PCT_RETIREMENT}} 100"
            stroke-dashoffset="-{{OFF_RETIREMENT}}"
            stroke-width="3.5"></circle>
        </svg>
        <!-- Center label -->
        <div class="absolute inset-0 flex flex-col items-center justify-center">
          <span style="font-size:40px;font-weight:700;color:#ffffff;line-height:1;">{{TOP_PCT}}%</span>
          <span style="color:#00dbe9;text-transform:uppercase;font-size:0.85rem;margin-top:4px;">{{TOP_ASSET}}</span>
        </div>
      </div>
      <!-- Legend -->
      <div class="mt-6 w-full" style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.75rem;">
        <div style="display:flex;align-items:center;gap:6px;"><div style="width:8px;height:8px;border-radius:50%;background:#00dbe9;flex-shrink:0;"></div><span style="font-size:0.75rem;color:#e8eaf0;text-transform:uppercase;">Stocks</span></div>
        <div style="display:flex;align-items:center;gap:6px;"><div style="width:8px;height:8px;border-radius:50%;background:#ffffff;flex-shrink:0;"></div><span style="font-size:0.75rem;color:#e8eaf0;text-transform:uppercase;">Bonds</span></div>
        <div style="display:flex;align-items:center;gap:6px;"><div style="width:8px;height:8px;border-radius:50%;background:#006970;flex-shrink:0;"></div><span style="font-size:0.75rem;color:#e8eaf0;text-transform:uppercase;">Mutual Funds</span></div>
        <div style="display:flex;align-items:center;gap:6px;"><div style="width:8px;height:8px;border-radius:50%;background:#3a4666;flex-shrink:0;"></div><span style="font-size:0.75rem;color:#e8eaf0;text-transform:uppercase;">Deposits</span></div>
        <div style="display:flex;align-items:center;gap:6px;"><div style="width:8px;height:8px;border-radius:50%;background:#849495;flex-shrink:0;"></div><span style="font-size:0.75rem;color:#e8eaf0;text-transform:uppercase;">Real Estate</span></div>
        <div style="display:flex;align-items:center;gap:6px;"><div style="width:8px;height:8px;border-radius:50%;background:#525e7f;flex-shrink:0;"></div><span style="font-size:0.75rem;color:#e8eaf0;text-transform:uppercase;">Retirement</span></div>
      </div>
    </div>

    <!-- Progress Bars -->
    <div class="glass-card rounded-xl p-12 animate-card" style="animation-delay:0.2s;">
      <h3 class="font-semibold mb-6" style="font-size:20px;color:#e8eaf0;">Allocation Details</h3>
      <div style="display:flex;flex-direction:column;gap:1rem;">

        <div>
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#e8eaf0;font-size:0.9rem;">Stocks</span>
            <span style="color:#00dbe9;font-size:0.9rem;font-weight:600;">{{PCT_STOCKS}}%</span>
          </div>
          <div style="width:100%;background:#2f3445;height:8px;border-radius:999px;overflow:hidden;">
            <div style="background:#00dbe9;height:100%;border-radius:999px;width:{{PCT_STOCKS}}%;"></div>
          </div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#e8eaf0;font-size:0.9rem;">Bonds</span>
            <span style="color:#00dbe9;font-size:0.9rem;font-weight:600;">{{PCT_BONDS}}%</span>
          </div>
          <div style="width:100%;background:#2f3445;height:8px;border-radius:999px;overflow:hidden;">
            <div style="background:#00dbe9;height:100%;border-radius:999px;width:{{PCT_BONDS}}%;"></div>
          </div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#e8eaf0;font-size:0.9rem;">Mutual Funds</span>
            <span style="color:#00dbe9;font-size:0.9rem;font-weight:600;">{{PCT_MUTUAL}}%</span>
          </div>
          <div style="width:100%;background:#2f3445;height:8px;border-radius:999px;overflow:hidden;">
            <div style="background:#00dbe9;height:100%;border-radius:999px;width:{{PCT_MUTUAL}}%;"></div>
          </div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#e8eaf0;font-size:0.9rem;">Deposits</span>
            <span style="color:#00dbe9;font-size:0.9rem;font-weight:600;">{{PCT_DEPOSITS}}%</span>
          </div>
          <div style="width:100%;background:#2f3445;height:8px;border-radius:999px;overflow:hidden;">
            <div style="background:#00dbe9;height:100%;border-radius:999px;width:{{PCT_DEPOSITS}}%;"></div>
          </div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#e8eaf0;font-size:0.9rem;">Real Estate</span>
            <span style="color:#00dbe9;font-size:0.9rem;font-weight:600;">{{PCT_REALESTATE}}%</span>
          </div>
          <div style="width:100%;background:#2f3445;height:8px;border-radius:999px;overflow:hidden;">
            <div style="background:#00dbe9;height:100%;border-radius:999px;width:{{PCT_REALESTATE}}%;"></div>
          </div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="color:#e8eaf0;font-size:0.9rem;">Retirement</span>
            <span style="color:#00dbe9;font-size:0.9rem;font-weight:600;">{{PCT_RETIREMENT}}%</span>
          </div>
          <div style="width:100%;background:#2f3445;height:8px;border-radius:999px;overflow:hidden;">
            <div style="background:#00dbe9;height:100%;border-radius:999px;width:{{PCT_RETIREMENT}}%;"></div>
          </div>
        </div>

      </div>
    </div>
  </div>


</main>
</body>
</html>"""


def _build_stitch_html(prediction: dict, user_input: dict) -> str:
    """Inject live prediction values into the Stitch HTML template."""
    pct_s   = round(prediction["pct_stocks"],       1)
    pct_b   = round(prediction["pct_bonds"],        1)
    pct_m   = round(prediction["pct_mutual_funds"], 1)
    pct_d   = round(prediction["pct_deposits"],     1)
    pct_r   = round(prediction["pct_real_estate"],  1)
    pct_ret = round(prediction["pct_retirement"],   1)

    # Cumulative donut offsets — each segment starts where the previous ended
    off_b   = round(pct_s,                         1)
    off_m   = round(pct_s + pct_b,                 1)
    off_d   = round(pct_s + pct_b + pct_m,         1)
    off_r   = round(pct_s + pct_b + pct_m + pct_d, 1)
    off_ret = round(pct_s + pct_b + pct_m + pct_d + pct_r, 1)

    # Center label — dominant asset class
    allocs   = {"STOCKS": pct_s, "BONDS": pct_b, "MUTUAL FUNDS": pct_m,
                "DEPOSITS": pct_d, "REAL ESTATE": pct_r, "RETIREMENT": pct_ret}
    top_asset = max(allocs, key=allocs.get)
    top_pct   = int(allocs[top_asset])

    # Risk label
    if user_input["accepts_high_risk"]:
        risk = "High Risk"
    elif user_input["avoids_all_risk"]:
        risk = "No Risk"
    else:
        risk = "Moderate"

    income_k = round(user_input["annual_income"] / 1000)

    return (STITCH_HTML_TEMPLATE
        .replace("{{AGE}}",            str(user_input["age"]))
        .replace("{{INCOME}}",         str(income_k))
        .replace("{{RISK_PROFILE}}",   risk)
        .replace("{{PCT_STOCKS}}",     str(pct_s))
        .replace("{{PCT_BONDS}}",      str(pct_b))
        .replace("{{PCT_MUTUAL}}",     str(pct_m))
        .replace("{{PCT_DEPOSITS}}",   str(pct_d))
        .replace("{{PCT_REALESTATE}}", str(pct_r))
        .replace("{{PCT_RETIREMENT}}", str(pct_ret))
        .replace("{{TOP_PCT}}",        str(top_pct))
        .replace("{{TOP_ASSET}}",      top_asset)
        .replace("{{OFF_BONDS}}",      str(off_b))
        .replace("{{OFF_MUTUAL}}",     str(off_m))
        .replace("{{OFF_DEPOSITS}}",   str(off_d))
        .replace("{{OFF_REALESTATE}}", str(off_r))
        .replace("{{OFF_RETIREMENT}}", str(off_ret))
    )


# ── CSS theme (Stitch design) ─────────────────────────────────────────────────

def _inject_css() -> None:
    st.markdown("""
<style>
/* ── Geist font ── */
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600;700&display=swap');

/* ── Entry animation ── */
@keyframes slideUpFade {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Global background + font ── */
[data-testid="stAppViewContainer"] {
    background-color: #0e1322;
    font-family: 'Geist', -apple-system, BlinkMacSystemFont, sans-serif;
}
* { font-family: 'Geist', -apple-system, BlinkMacSystemFont, sans-serif !important; }

/* ── Sticky header with backdrop blur ── */
[data-testid="stHeader"] {
    background-color: rgba(14, 19, 34, 0.85) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid #2f3445;
}

.main .block-container {
    padding-top: 2rem;
    max-width: 1100px;
    padding-bottom: 5rem;
}

/* ── Typography ── */
h1, h2, h3, h4 { color: #e8eaf0 !important; letter-spacing: -0.01em; }

/* ── Widget labels ── */
label,
p[data-testid="stWidgetLabel"],
.stRadio > label,
.stSelectbox > label,
.stSlider > label,
.stNumberInput > label {
    color: #a0aec0 !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
}

/* ── Radio + selectbox text ── */
.stRadio [data-testid="stMarkdownContainer"] p { color: #e8eaf0 !important; }
.stSelectbox [data-testid="stMarkdownContainer"] p { color: #e8eaf0 !important; }

/* ── Number input ── */
[data-testid="stNumberInput"] input {
    background-color: #1a1f2f !important;
    color: #e8eaf0 !important;
    border-color: #2f3445 !important;
    border-radius: 8px !important;
}

/* ── Start Over button ── */
[data-testid="stButton"] > button {
    background-color: #00dbe9;
    color: #0e1322;
    font-weight: 700;
    border: none;
    border-radius: 9999px;
    font-size: 0.9rem;
    padding: 0.45rem 1.3rem;
    transition: background-color 0.2s, box-shadow 0.2s, transform 0.15s;
}
[data-testid="stButton"] > button:hover {
    background-color: #00c5d2;
    transform: translateY(-1px);
    box-shadow: 0 4px 18px rgba(0, 219, 233, 0.35);
}

/* ── Form submit button ── */
[data-testid="stFormSubmitButton"] > button {
    background-color: #00dbe9;
    color: #0e1322;
    font-weight: 700;
    border: none;
    border-radius: 12px;
    font-size: 1rem;
    padding: 0.7rem 1rem;
    transition: background-color 0.2s, box-shadow 0.2s, transform 0.15s;
    letter-spacing: 0.01em;
}
[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #00c5d2;
    transform: translateY(-1px);
    box-shadow: 0 4px 22px rgba(0, 219, 233, 0.35);
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background-color: #1a1f2f;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    border: 1px solid #2f3445;
    transition: border-color 0.2s, box-shadow 0.2s;
    animation: slideUpFade 0.4s ease both;
}
[data-testid="stMetric"]:hover {
    border-color: #00dbe9;
    box-shadow: 0 0 0 1px rgba(0, 219, 233, 0.12), 0 6px 24px rgba(0, 219, 233, 0.08);
}
[data-testid="stMetricLabel"] {
    color: #6b7a99 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}
[data-testid="stMetricValue"] {
    color: #00dbe9 !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
}

/* ── Divider ── */
hr { border-color: #2f3445 !important; }

/* ── Stitch card (custom sections) ── */
.stitch-card {
    background-color: #1a1f2f;
    border: 1px solid #2f3445;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    transition: border-color 0.25s, box-shadow 0.25s;
    animation: slideUpFade 0.45s ease both;
}
.stitch-card:hover {
    border-color: #00dbe9;
    box-shadow: 0 0 0 1px rgba(0, 219, 233, 0.1), 0 8px 28px rgba(0, 219, 233, 0.07);
}

/* ── Asset breakdown rows ── */
.asset-row {
    display: flex;
    align-items: center;
    margin-bottom: 0.6rem;
    gap: 0.8rem;
}
.asset-label {
    width: 120px;
    color: #a0aec0;
    font-size: 0.875rem;
    font-weight: 500;
}
.asset-bar-bg {
    flex: 1;
    background-color: #252c40;
    border-radius: 6px;
    height: 10px;
    overflow: hidden;
}
.asset-pct {
    width: 52px;
    text-align: right;
    color: #e8eaf0;
    font-size: 0.875rem;
    font-weight: 600;
}

/* ── Page subtitle ── */
.subtitle {
    color: #6b7a99;
    font-size: 0.92rem;
    margin-top: -0.3rem;
    margin-bottom: 1.8rem;
    font-weight: 400;
}

/* ── Disclaimer ── */
.disclaimer {
    background-color: rgba(0, 219, 233, 0.04);
    border: 1px solid rgba(0, 219, 233, 0.2);
    border-radius: 12px;
    padding: 1.1rem 1.5rem;
    color: #88c8cc;
    font-size: 0.84rem;
    margin-top: 1.5rem;
    line-height: 1.7;
    animation: slideUpFade 0.5s ease 0.25s both;
}

/* ── Slider thumb ── */
[data-testid="stSlider"] [role="slider"] { background-color: #00dbe9 !important; }
[data-testid="stSlider"] div[data-baseweb="slider"] div[role="slider"] {
    border-color: #00dbe9 !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #0e1322 !important;
    border-right: 1px solid #2f3445;
}
[data-testid="stSidebarNav"] a {
    color: #a0aec0;
    font-weight: 500;
    border-radius: 6px;
    padding: 6px 12px;
}
[data-testid="stSidebarNav"] a:hover,
[data-testid="stSidebarNav"] a[aria-current="page"] {
    color: #00dbe9;
    background-color: rgba(0, 219, 233, 0.08);
}
</style>
""", unsafe_allow_html=True)


# ── Page 1: Input form ────────────────────────────────────────────────────────

def show_input_page() -> None:
    st.markdown(
        "<h1>AI-Powered Investment Portfolio Recommender</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subtitle">Based on real data from 22,975 U.S. households '
        '&nbsp;·&nbsp; Federal Reserve Survey of Consumer Finances 2022</p>',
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
    values     = [prediction[col] for col in TARGET_COLS]

    # ── Stitch HTML: profile bar + donut + progress bars ─────────────────────
    components.html(_build_stitch_html(prediction, user_input), height=680, scrolling=False)

    # ── "How Similar Profiles Invest" — Streamlit Plotly chart ───────────────
    st.markdown("### How Similar Profiles Invest")

    features_df          = _load_features()
    similar_alloc, n_sig = _similar_profiles(user_input, features_df)

    if similar_alloc:
        if n_sig > 0:
            comp_label = f"Avg of {n_sig:,} similar households"
            caption    = (
                f"Filtered by: age ±7 yrs, same education level, "
                f"similar income (±30%), same risk profile  ·  n={n_sig:,}"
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
            marker_color="#00dbe9",
            marker_line_color="#0e1322",
            marker_line_width=1,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(size=10, color="#e8eaf0"),
        ))
        fig_bar.add_trace(go.Bar(
            name=comp_label,
            x=ASSET_LABELS,
            y=sim_values,
            marker_color="rgba(0,219,233,0.15)",
            marker_line_color="rgba(0,219,233,0.4)",
            marker_line_width=1,
            text=[f"{v:.1f}%" for v in sim_values],
            textposition="outside",
            textfont=dict(size=10, color="#6b7a99"),
        ))
        fig_bar.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e8eaf0", family="Geist, sans-serif"),
            xaxis=dict(tickfont=dict(color="#a0aec0"), gridcolor="#2f3445", linecolor="#2f3445"),
            yaxis=dict(
                title="Allocation (%)",
                tickfont=dict(color="#a0aec0"),
                gridcolor="#2f3445",
                zeroline=False,
                linecolor="#2f3445",
            ),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#a0aec0", size=11)),
            margin=dict(t=30, b=40, l=40, r=20),
            height=300,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.caption(caption)
    else:
        st.info("Comparison unavailable — features.csv not found.")

    # ── Start Over button ─────────────────────────────────────────────────────
    st.markdown("<div style='height:2rem;'></div>", unsafe_allow_html=True)
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        if st.button("START OVER →", key="start_over", use_container_width=True):
            for key in ["page", "user_input", "prediction"]:
                st.session_state.pop(key, None)
            st.rerun()

    # ── Disclaimer ────────────────────────────────────────────────────────────
    st.markdown(
        '<hr style="border-color:#2f3445;margin:2rem 0;">'
        '<p style="text-align:center;font-size:0.75rem;color:#6b7a99;'
        'max-width:42rem;margin:0 auto;line-height:1.7;">'
        "Educational tool only — not financial advice. "
        "Based on U.S. household data (Federal Reserve SCF 2022). "
        "Results reflect U.S. market patterns and may not apply to non-U.S. investors. "
        "Consult a licensed financial advisor before investing."
        "</p>",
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
