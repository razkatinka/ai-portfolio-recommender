# AI-Powered Investment Portfolio Recommender

An end-to-end machine learning application that predicts personalized investment portfolio allocations across 6 asset classes, trained on data from 18,398 U.S. households (Federal Reserve Survey of Consumer Finances 2022).

Built with **CrewAI**, **scikit-learn**, and **Streamlit** as a final project for an AI/ML course.

---

## What It Does

Enter your financial profile (age, income, education, risk tolerance, etc.) and the system recommends how similar U.S. households actually allocate their investments across:

| Asset Class | Description |
|-------------|-------------|
| Stocks | Direct equity holdings |
| Bonds | Fixed income securities |
| Mutual Funds | Pooled investment funds and ETFs |
| Deposits | CDs and savings accounts |
| Real Estate | Investment property |
| Retirement | 401(k), IRA, and other tax-advantaged accounts |

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  frontend/app.py          Streamlit UI               │
│    └─ User profile form → Pie chart + breakdown      │
└───────────────────┬─────────────────────────────────┘
                    │ calls predict()
┌───────────────────▼─────────────────────────────────┐
│  backend/tools/train_model.py   ML Inference         │
│    └─ RandomForestRegressor (MultiOutputRegressor)   │
│    └─ model.pkl  (sklearn Pipeline, joblib)          │
└───────────────────┬─────────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────────┐
│  backend/flow.py            CrewAI Flow              │
│    ├─ Crew 1: Data Analyst                           │
│    │    ├─ Agent 1: Data Ingestion                   │
│    │    ├─ Agent 2: EDA                              │
│    │    └─ Agent 3: Business Insights                │
│    └─ Crew 2: Data Scientist                         │
│         ├─ Agent 1: Feature Engineering              │
│         ├─ Agent 2: Modeling                         │
│         └─ Agent 3: Evaluation                       │
└─────────────────────────────────────────────────────┘
```

---

## Project Structure

```
Final Project/
├── backend/
│   ├── crews/
│   │   ├── crew1_analyst/          # Crew 1: EDA + Business Insights
│   │   │   ├── config/
│   │   │   │   ├── agents.yaml
│   │   │   │   └── tasks.yaml
│   │   │   └── crew.py
│   │   └── crew2_scientist/        # Crew 2: Feature Eng + Modeling + Eval
│   │       ├── config/
│   │       │   ├── agents.yaml
│   │       │   └── tasks.yaml
│   │       └── crew.py
│   ├── models/                     # model.pkl (gitignored)
│   ├── tools/
│   │   ├── prepare_data.py         # Step 1: data cleaning + target creation
│   │   ├── train_model.py          # Step 2: model training + public predict() API
│   │   ├── data_validator.py       # CrewAI tool: dataset contract
│   │   ├── eda_generator.py        # CrewAI tool: Plotly EDA report
│   │   ├── insights_generator.py   # CrewAI tool: portfolio statistics
│   │   ├── feature_reporter.py     # CrewAI tool: preprocessing summary
│   │   ├── model_reporter.py       # CrewAI tool: LR vs RF comparison
│   │   └── evaluation_reporter.py  # CrewAI tool: model card + charts
│   └── flow.py                     # Chains Crew 1 → Crew 2 via CrewAI Flow
├── data/
│   ├── raw/                        # SCFP2022_clean.xlsx (gitignored)
│   └── processed/
│       ├── clean_data.csv          # 18,398 rows × 18 cols (post-filter)
│       └── features.csv            # 18,398 rows × 17 cols (11 features + 6 targets)
├── frontend/
│   └── app.py                      # Streamlit two-page app
├── outputs/                        # CrewAI reports (gitignored)
├── .env.example                    # API key template
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | scikit-learn — RandomForestRegressor in MultiOutputRegressor |
| Preprocessing | ColumnTransformer: OneHotEncoder + StandardScaler + passthrough |
| AI Agents | CrewAI (>= 0.28.0) with @CrewBase, @agent, @task decorators |
| Orchestration | CrewAI Flow with @start / @listen event-driven chaining |
| LLM | OpenAI GPT-4o-mini (via OPENAI_API_KEY) |
| Frontend | Streamlit + Plotly |
| Data | U.S. Federal Reserve SCF 2022 (22,975 households → 18,398 after filter) |
| Language | Python 3.11 |

---

## Setup

### 1. Create the Conda environment

```bash
conda create -n portfolio python=3.11 -y
conda activate portfolio
pip install -r requirements.txt
```

### 2. Configure your API key

```bash
cp .env.example .env
```

Edit `.env` and replace `sk-...` with your real OpenAI API key:

```
OPENAI_API_KEY=sk-your-real-key-here
```

### 3. Add the raw data file

Place `SCFP2022_clean.xlsx` (Federal Reserve SCF 2022) into:

```
data/raw/SCFP2022_clean.xlsx
```

---

## How to Run

All commands are run from the project root with the `portfolio` conda environment active.

### Step 1 — Data preparation

```bash
python backend/tools/prepare_data.py
```

Generates `data/processed/clean_data.csv` and `data/processed/features.csv`.

### Step 2 — Train the ML model

```bash
python backend/tools/train_model.py
```

Trains Linear Regression and Random Forest, selects the winner (RF, mean R²=0.573),
and saves the full sklearn Pipeline to `backend/models/model.pkl`.

### Step 3 — Run the full CrewAI pipeline (optional)

```bash
python backend/flow.py
```

Runs Crew 1 (Data Analyst) then Crew 2 (Data Scientist) sequentially.
Generates 8 reports in `outputs/` including EDA HTML, model card, and evaluation report.
Requires a valid `OPENAI_API_KEY` and takes 5–15 minutes depending on LLM speed.

You can also run each crew independently:

```bash
python backend/crews/crew1_analyst/crew.py
python backend/crews/crew2_scientist/crew.py
```

### Step 4 — Launch the Streamlit app

```bash
streamlit run frontend/app.py
```

Opens at `http://localhost:8501`.

---

## Model Performance

Trained on 14,718 households (80%), tested on 3,680 (20%).

| Asset Class | MAE (pp) | R² |
|-------------|----------|-----|
| Stocks | 7.01 | 0.542 |
| Bonds | 0.88 | 0.316 |
| Mutual Funds | 0.64 | 0.220 |
| Deposits | 1.64 | 0.298 |
| Real Estate | 18.46 | 0.574 |
| Retirement | 12.87 | 0.580 |
| **Mean** | **6.58** | **0.422** |

> Real estate and retirement dominate predictions (mean allocations ~57% and ~29%)
> because these reflect the actual distribution in the SCF 2022 dataset.

---

## Key Design Decisions

- **Epsilon smoothing (ε=0.01)**: Added to every investment value before computing percentage targets, preventing zero predictions.
- **net_worth excluded**: Excluded from features to prevent data leakage (net worth is partially determined by the portfolio itself).
- **Race-neutral predictions**: The Streamlit app averages predictions across all demographic groups so that race never influences a recommendation.
- **Full pipeline saved**: The sklearn Pipeline (preprocessor + model) is saved as a single artifact, so inference needs no manual preprocessing.

---

## Disclaimer

> ⚠️ **This is an educational tool developed as a university course project.**
> It must not be used as actual financial advice.
> Investment decisions should be made with a licensed financial advisor.
> Past population-level patterns do not guarantee future individual performance.

---

## Data Source

Federal Reserve Board — Survey of Consumer Finances (SCF) 2022
https://www.federalreserve.gov/econres/scfindex.htm
