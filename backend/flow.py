"""
CrewAI Flow — Full Portfolio Analysis Pipeline
===============================================
Connects Crew 1 (Data Analyst) and Crew 2 (Data Scientist) sequentially.

Execution order:
  1. Crew 1 — Data Analyst
       └─ Agent 1: Data Ingestion   → outputs/dataset_contract.json
       └─ Agent 2: EDA              → outputs/eda_report.html
       └─ Agent 3: Business Insights → outputs/insights.md

  2. Crew 2 — Data Scientist
       └─ Agent 1: Feature Engineering → outputs/feature_engineering_report.md
       └─ Agent 2: Modeling            → outputs/model_comparison.md
       └─ Agent 3: Evaluation          → outputs/feature_importance_chart.html
                                          outputs/model_card.md
                                          outputs/evaluation_report.md

State is shared across both crews via PortfolioFlowState (Pydantic model).
After Crew 1, key statistics from dataset_contract.json are loaded into
state so Crew 2 has access to them.

Run directly:
    python backend/flow.py

Pre-requisites (must be run first):
    python backend/tools/prepare_data.py     (creates features.csv, clean_data.csv)
    python backend/tools/train_model.py      (creates model.pkl)

Requires:
    OPENAI_API_KEY in .env
"""

import json
import sys
import time
from pathlib import Path

# ── sys.path fix: add project root so `backend` is importable ───────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(_PROJECT_ROOT / ".env")

# CrewAI Flow imports — handle minor API variations across versions
try:
    from crewai.flow.flow import Flow, listen, start
except ImportError:
    from crewai.flow import Flow, listen, start

from backend.crews.crew1_analyst.crew  import Crew1Analyst
from backend.crews.crew2_scientist.crew import Crew2Scientist


# ---------------------------------------------------------------------------
# Shared state — persists across all Flow methods
# ---------------------------------------------------------------------------

class PortfolioFlowState(BaseModel):
    """
    Pydantic model that holds state shared between Crew 1 and Crew 2.

    CrewAI Flow passes this state object to every method, so data learned
    during Crew 1 is available to Crew 2 without writing extra files.

    Fields populated after Crew 1:
        crew1_result   — the final output text from Crew 1
        dataset_rows   — loaded from dataset_contract.json
        dataset_cols   — loaded from dataset_contract.json
        known_limitations — the key class-imbalance note for Crew 2

    Fields populated after Crew 2:
        crew2_result   — the final output text from Crew 2
    """

    # Crew 1 context
    crew1_result:      str  = ""
    dataset_rows:      int  = 0
    dataset_cols:      int  = 0
    known_limitations: list = []

    # Crew 2 context
    crew2_result: str = ""

    # Timing
    crew1_elapsed_s: float = 0.0
    crew2_elapsed_s: float = 0.0


# ---------------------------------------------------------------------------
# Flow definition
# ---------------------------------------------------------------------------

class PortfolioFlow(Flow[PortfolioFlowState]):
    """
    PortfolioFlow chains Crew 1 and Crew 2 using CrewAI's event-driven Flow.

    How CrewAI Flow works:
    ──────────────────────
    @start()  marks the entry point. It runs first when flow.kickoff() is called.

    @listen(method_name)  marks a method that runs automatically after the named
    method returns. The return value of the preceding method is injected as the
    first argument. This creates a dependency graph without manual orchestration.

    State (self.state):
    ───────────────────
    All methods share the same PortfolioFlowState instance. Data written to
    self.state in run_data_analyst() is readable in run_data_scientist().
    This is how Crew 1 passes context to Crew 2 — via state, not just
    by returning a string.
    """

    # ── STEP 1: Crew 1 (Data Analyst) ────────────────────────────────────────

    @start()
    def run_data_analyst(self) -> str:
        """
        Entry point — runs first.
        Kicks off Crew 1 and stores results + dataset stats in shared state.
        """
        _print_banner(1, "Crew 1 — Data Analyst", [
            "Agent 1: Data Ingestion  → outputs/dataset_contract.json",
            "Agent 2: EDA             → outputs/eda_report.html",
            "Agent 3: Business Insights → outputs/insights.md",
        ])

        t0     = time.time()
        result = Crew1Analyst().crew().kickoff()
        elapsed = time.time() - t0

        # Store result in state
        self.state.crew1_result      = str(result)
        self.state.crew1_elapsed_s   = round(elapsed, 1)

        # Read dataset_contract.json to pull validated stats into shared state
        _load_contract_into_state(self.state, _PROJECT_ROOT)

        _print_done(1, elapsed, [
            "outputs/dataset_contract.json",
            "outputs/eda_report.html",
            "outputs/insights.md",
        ])

        # Return value is injected into run_data_scientist() as first argument
        return self.state.crew1_result

    # ── STEP 2: Crew 2 (Data Scientist) ──────────────────────────────────────

    @listen(run_data_analyst)
    def run_data_scientist(self, crew1_output: str) -> str:
        """
        Triggered automatically after run_data_analyst() returns.
        crew1_output is the string returned by run_data_analyst.

        The state object already contains dataset_rows, dataset_cols, and
        known_limitations extracted from dataset_contract.json — these give
        Crew 2 verified context about the dataset without re-running queries.
        """
        _print_banner(2, "Crew 2 — Data Scientist", [
            "Agent 1: Feature Engineering → outputs/feature_engineering_report.md",
            "Agent 2: Modeling            → outputs/model_comparison.md",
            "Agent 3: Evaluation          → outputs/model_card.md",
            "                               outputs/feature_importance_chart.html",
            "                               outputs/evaluation_report.md",
        ])

        # Log the context being passed from Crew 1
        print(f"\n  Context from Crew 1:")
        print(f"    Dataset rows : {self.state.dataset_rows:,}")
        print(f"    Dataset cols : {self.state.dataset_cols}")
        if self.state.known_limitations:
            print(f"    Limitations  : {len(self.state.known_limitations)} documented in contract")

        t0     = time.time()
        result = Crew2Scientist().crew().kickoff()
        elapsed = time.time() - t0

        self.state.crew2_result    = str(result)
        self.state.crew2_elapsed_s = round(elapsed, 1)

        _print_done(2, elapsed, [
            "outputs/feature_engineering_report.md",
            "outputs/model_comparison.md",
            "outputs/feature_importance_chart.html",
            "outputs/model_card.md",
            "outputs/evaluation_report.md",
        ])

        return self.state.crew2_result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_banner(step: int, title: str, agents: list[str]) -> None:
    print("\n" + "=" * 72)
    print(f"  [{step}/2] Starting {title}")
    print("=" * 72)
    for line in agents:
        print(f"  {line}")


def _print_done(step: int, elapsed: float, outputs: list[str]) -> None:
    mins, secs = divmod(int(elapsed), 60)
    print(f"\n  Step {step}/2 complete  ({mins}m {secs}s)")
    print("  Outputs written:")
    for out in outputs:
        print(f"    {out}")


def _load_contract_into_state(state: PortfolioFlowState, project_root: Path) -> None:
    """
    Read outputs/dataset_contract.json (created by Crew 1's Data Ingestion Agent)
    and populate the shared state with dataset stats for Crew 2 to reference.
    Fails silently if the file doesn't exist yet.
    """
    try:
        contract_path = project_root / "outputs" / "dataset_contract.json"
        if contract_path.exists():
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            state.dataset_rows      = int(contract.get("rows", 0))
            state.dataset_cols      = int(contract.get("columns", 0))
            state.known_limitations = contract.get("known_limitations", [])
    except Exception as exc:
        print(f"  [warn] Could not read dataset_contract.json: {exc}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the full pipeline end-to-end.
    Pre-requisites: prepare_data.py and train_model.py must have completed.
    """
    # ── Pre-flight checks ────────────────────────────────────────────────────
    print("=" * 72)
    print("  Portfolio Recommender — Full Pipeline")
    print("  Crew 1 (Data Analyst) → Crew 2 (Data Scientist)")
    print("=" * 72)

    checks = {
        "data/processed/clean_data.csv":  _PROJECT_ROOT / "data" / "processed" / "clean_data.csv",
        "data/processed/features.csv":    _PROJECT_ROOT / "data" / "processed" / "features.csv",
        "backend/models/model.pkl":        _PROJECT_ROOT / "backend" / "models" / "model.pkl",
    }
    missing = [name for name, path in checks.items() if not path.exists()]
    if missing:
        print("\n  ERROR: Missing pre-requisite files:")
        for m in missing:
            print(f"    {m}")
        print("\n  Run these first:")
        print("    python backend/tools/prepare_data.py")
        print("    python backend/tools/train_model.py")
        return

    print("\n  Pre-flight checks: all prerequisites found ✓")
    print(f"  OPENAI_API_KEY: {'set' if _openai_key_set() else 'NOT SET — run will fail'}")

    pipeline_start = time.time()

    # ── Run the Flow ─────────────────────────────────────────────────────────
    flow   = PortfolioFlow()
    result = flow.kickoff()

    total_elapsed = time.time() - pipeline_start
    mins, secs    = divmod(int(total_elapsed), 60)

    # ── Final summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  Pipeline complete!")
    print(f"  Total time: {mins}m {secs}s")
    print(f"  Crew 1:     {flow.state.crew1_elapsed_s:.0f}s")
    print(f"  Crew 2:     {flow.state.crew2_elapsed_s:.0f}s")
    print()
    print("  All outputs in outputs/:")
    for fname in [
        "dataset_contract.json",
        "eda_report.html",
        "insights.md",
        "feature_engineering_report.md",
        "model_comparison.md",
        "feature_importance_chart.html",
        "model_card.md",
        "evaluation_report.md",
    ]:
        path   = _PROJECT_ROOT / "outputs" / fname
        status = "✓" if path.exists() else "✗ MISSING"
        size   = f"({path.stat().st_size // 1024} KB)" if path.exists() else ""
        print(f"    {status}  {fname:<42} {size}")
    print("=" * 72)


def _openai_key_set() -> bool:
    import os
    key = os.environ.get("OPENAI_API_KEY", "")
    return bool(key) and not key.startswith("sk-replace")


if __name__ == "__main__":
    main()
