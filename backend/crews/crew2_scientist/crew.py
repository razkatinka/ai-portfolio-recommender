"""
Crew 2 — Data Scientist
========================
Three agents work sequentially to produce the full ML documentation:

  Agent 1: Feature Engineering → outputs/feature_engineering_report.md
  Agent 2: Modeling            → outputs/model_comparison.md
  Agent 3: Evaluation          → outputs/feature_importance_chart.html
                                  outputs/model_card.md
                                  outputs/evaluation_report.md

Run directly:
    python backend/crews/crew2_scientist/crew.py

Requires:
    OPENAI_API_KEY in .env
    model.pkl must exist (run train_model.py first)
    features.csv must exist (run prepare_data.py first)
"""

import sys
from pathlib import Path

# Add project root to sys.path so `backend` is importable
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from backend.tools.feature_reporter    import get_feature_engineering_summary
from backend.tools.model_reporter      import get_model_performance_and_importance
from backend.tools.evaluation_reporter import generate_evaluation_artifacts


@CrewBase
class Crew2Scientist:
    """
    Crew 2: Data Scientist

    Agent roster
    ------------
    feature_engineering_agent  → documents all preprocessing decisions
    modeling_agent             → compares LR vs RF, extracts feature importance
    evaluation_agent           → writes evaluation report + model card

    Process: Sequential (agent 1 → 2 → 3)
    """

    agents_config = "config/agents.yaml"
    tasks_config  = "config/tasks.yaml"

    # ── Agents ───────────────────────────────────────────────────────────────

    @agent
    def feature_engineering_agent(self) -> Agent:
        """
        Agent 1: ML Engineer
        Tool: get_feature_engineering_summary
          → loads model.pkl, extracts OHE categories and StandardScaler stats
        Writes feature_engineering_report.md via output_file.
        """
        return Agent(
            config=self.agents_config["feature_engineering_agent"],
            tools=[get_feature_engineering_summary],
            verbose=True,
            allow_delegation=False,
        )

    @agent
    def modeling_agent(self) -> Agent:
        """
        Agent 2: Quantitative Researcher
        Tool: get_model_performance_and_importance
          → reconstructs test set, evaluates LR + RF, extracts feature importance
        Writes model_comparison.md via output_file.
        """
        return Agent(
            config=self.agents_config["modeling_agent"],
            tools=[get_model_performance_and_importance],
            verbose=True,
            allow_delegation=False,
        )

    @agent
    def evaluation_agent(self) -> Agent:
        """
        Agent 3: AI System Auditor
        Tool: generate_evaluation_artifacts
          → creates feature_importance_chart.html and model_card.md
          → returns full metrics for the LLM to write evaluation_report.md
        Writes evaluation_report.md via output_file.
        """
        return Agent(
            config=self.agents_config["evaluation_agent"],
            tools=[generate_evaluation_artifacts],
            verbose=True,
            allow_delegation=False,
        )

    # ── Tasks ────────────────────────────────────────────────────────────────

    @task
    def feature_engineering_task(self) -> Task:
        """Task 1: Document preprocessing pipeline → feature_engineering_report.md"""
        return Task(
            config=self.tasks_config["feature_engineering_task"],
            output_file="outputs/feature_engineering_report.md",
        )

    @task
    def modeling_task(self) -> Task:
        """Task 2: Compare models + feature importance → model_comparison.md"""
        return Task(
            config=self.tasks_config["modeling_task"],
            context=[self.feature_engineering_task()],
            output_file="outputs/model_comparison.md",
        )

    @task
    def evaluation_task(self) -> Task:
        """
        Task 3: Generate evaluation artifacts + evaluation_report.md
        The tool generates model_card.md and feature_importance_chart.html.
        The agent writes evaluation_report.md (saved via output_file).
        """
        return Task(
            config=self.tasks_config["evaluation_task"],
            context=[self.feature_engineering_task(), self.modeling_task()],
            output_file="outputs/evaluation_report.md",
        )

    # ── Crew ─────────────────────────────────────────────────────────────────

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_crew2(topic: str = "SCF 2022 Portfolio Model Documentation") -> str:
    """Run Crew 2 and return the final agent output (evaluation_report.md content)."""
    result = Crew2Scientist().crew().kickoff(inputs={"topic": topic})
    return str(result)


if __name__ == "__main__":
    print("=" * 72)
    print("  Crew 2 — Data Scientist  (Step 4 of 7)")
    print("=" * 72)
    print("\nPre-requisites: prepare_data.py and train_model.py must have run.\n")

    run_crew2()

    print("\n" + "=" * 72)
    print("  Crew 2 complete. Outputs written to:")
    print("    outputs/feature_engineering_report.md")
    print("    outputs/model_comparison.md")
    print("    outputs/feature_importance_chart.html")
    print("    outputs/model_card.md")
    print("    outputs/evaluation_report.md")
    print("=" * 72)
