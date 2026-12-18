"""Planner: turns the user's question into a handful of targeted search tasks."""

from research_agent import llm
from research_agent.state import WORKERS, AgentState, Plan

SYSTEM = """You are the planning step of a biomedical research assistant.
Break the user's question into 2-6 short search tasks spread across these workers:
- pubmed: peer-reviewed literature (use keyword queries)
- clinical_trials: registered trials on ClinicalTrials.gov (use drug/condition keywords)
- openfda: FDA drug labels (use a single drug name, generic or brand, as the query)
Keep each query short (2-6 words). Do not answer the question."""


def planner_node(state: AgentState) -> dict:
    question = state["question"]
    errors: list[str] = []
    tasks: list[dict] = []
    try:
        plan = llm.structured(Plan).invoke([("system", SYSTEM), ("human", question)])
        seen = set()
        for task in plan.tasks:
            key = (task.worker, task.query.strip().lower())
            if task.worker in WORKERS and task.query.strip() and key not in seen:
                seen.add(key)
                tasks.append(task.model_dump())
    except Exception as exc:  # fall back to a safe default plan instead of failing the run
        errors.append(f"planner: {exc}")

    if not tasks:
        tasks = [{"worker": w, "query": question} for w in WORKERS]
    return {"plan": tasks, "revision_count": 0, "status": "researching", "errors": errors}
