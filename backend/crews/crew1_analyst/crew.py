"""
Crew 1 — Data Analyst
======================
Three agents work sequentially to:
  1. Load and validate the SCF 2022 dataset → outputs/dataset_contract.json
  2. Perform EDA and generate charts     → outputs/eda_report.html
  3. Write business insights report      → outputs/insights.md

Run directly:
    python backend/crews/crew1_analyst/crew.py

Requires:
    OPENAI_API_KEY in .env (copy .env.example → .env and add your key)

Output files produced:
    outputs/dataset_contract.json
    outputs/eda_report.html
    outputs/insights.md
"""

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `backend` is importable
# regardless of which directory the script is launched from.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from dotenv import load_dotenv

# Load OPENAI_API_KEY (or ANTHROPIC_API_KEY) from .env
load_dotenv(Path(__file__).resolve().parents[3] / ".env")

# Import the three custom tools
from backend.tools.data_validator  import validate_and_contract
from backend.tools.eda_generator   import generate_eda_report
from backend.tools.insights_generator import compute_portfolio_statistics


@CrewBase
class Crew1Analyst:
    """
    Crew 1: Data Analyst

    Agent roster
    ------------
    data_ingestion_agent   → validates dataset, creates dataset_contract.json
    eda_agent              → generates eda_report.html with 6 Plotly charts
    business_insights_agent → writes insights.md with 6 structured sections

    Process: Sequential (agent 1 → 2 → 3)
    Each agent receives the previous agents' outputs as context.
    """

    # Paths to YAML config files (relative to this file)
    agents_config = "config/agents.yaml"
    tasks_config  = "config/tasks.yaml"

    # ── Agents ───────────────────────────────────────────────────────────────

    @agent
    def data_ingestion_agent(self) -> Agent:
        """
        Agent 1: Data Engineer
        Tool available: validate_and_contract
          → loads clean_data.csv, validates it, writes dataset_contract.json
        """
        return Agent(
            config=self.agents_config["data_ingestion_agent"],
            tools=[validate_and_contract],
            verbose=True,
            allow_delegation=False,
        )

    @agent
    def eda_agent(self) -> Agent:
        """
        Agent 2: Data Scientist / Visualization Expert
        Tool available: generate_eda_report
          → generates eda_report.html with 6 interactive Plotly charts
        """
        return Agent(
            config=self.agents_config["eda_agent"],
            tools=[generate_eda_report],
            verbose=True,
            allow_delegation=False,
        )

    @agent
    def business_insights_agent(self) -> Agent:
        """
        Agent 3: Investment Strategist / Model Auditor
        Tool available: compute_portfolio_statistics
          → returns demographic breakdowns for the agent to cite in insights.md
        The agent's final text response is saved to outputs/insights.md
        via the output_file parameter on the task.
        """
        return Agent(
            config=self.agents_config["business_insights_agent"],
            tools=[compute_portfolio_statistics],
            verbose=True,
            allow_delegation=False,
        )

    # ── Tasks ────────────────────────────────────────────────────────────────

    @task
    def data_ingestion_task(self) -> Task:
        """
        Task 1: Validate dataset and create contract JSON.
        The agent calls validate_and_contract tool, then reports results.
        """
        return Task(
            config=self.tasks_config["data_ingestion_task"],
        )

    @task
    def eda_task(self) -> Task:
        """
        Task 2: Generate EDA HTML report.
        Context: receives Task 1 output (validation summary + contract confirmation).
        The agent calls generate_eda_report tool, then summarises key findings.
        """
        return Task(
            config=self.tasks_config["eda_task"],
            context=[self.data_ingestion_task()],
        )

    @task
    def business_insights_task(self) -> Task:
        """
        Task 3: Write insights.md.
        Context: receives Task 1 + Task 2 outputs.
        The agent calls compute_portfolio_statistics for numbers, then
        writes a full markdown report. output_file tells CrewAI to save
        the agent's final response directly to insights.md.
        """
        return Task(
            config=self.tasks_config["business_insights_task"],
            context=[self.data_ingestion_task(), self.eda_task()],
            output_file="outputs/insights.md",
        )

    # ── Crew ─────────────────────────────────────────────────────────────────

    @crew
    def crew(self) -> Crew:
        """
        Assemble the crew in sequential mode.

        Process.sequential means:
          - Agents run one after another in the order tasks are declared
          - Each agent gets the previous agents' outputs injected as context
          - No task starts until the previous one completes
        """
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_crew1(topic: str = "SCF 2022 Portfolio Analysis") -> str:
    """
    Run Crew 1 and return the final output (insights.md content).

    Args:
        topic: Optional context string passed to the crew as the starting input.
               Doesn't change what the agents do — all file paths are hardcoded
               in the tools — but gives the LLM a framing sentence.

    Returns:
        The final agent's output text (also saved to outputs/insights.md).
    """
    result = Crew1Analyst().crew().kickoff(inputs={"topic": topic})
    return str(result)


if __name__ == "__main__":
    print("=" * 72)
    print("  Crew 1 — Data Analyst  (Step 3 of 7)")
    print("=" * 72)
    print("\nRequired: OPENAI_API_KEY must be set in .env\n")

    output = run_crew1()

    print("\n" + "=" * 72)
    print("  Crew 1 complete. Outputs written to:")
    print("    outputs/dataset_contract.json")
    print("    outputs/eda_report.html")
    print("    outputs/insights.md")
    print("=" * 72)
