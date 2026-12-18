"""Worker: runs one search task against one public API. Many run in parallel via Send."""

from collections.abc import Callable

from langgraph.types import Send

from research_agent.config import get_settings
from research_agent.state import AgentState, Source
from research_agent.tools.clinical_trials import search_trials
from research_agent.tools.openfda import search_labels
from research_agent.tools.pubmed import search_pubmed

TOOLS: dict[str, Callable[..., list[Source]]] = {
    "pubmed": search_pubmed,
    "clinical_trials": search_trials,
    "openfda": search_labels,
}


def fan_out(state: AgentState) -> list[Send]:
    """Conditional edge: one parallel worker invocation per planned task."""
    return [Send("worker", {"task": task}) for task in state["plan"]]


def worker_node(payload: dict) -> dict:
    task = payload["task"]
    name, query = task["worker"], task["query"]
    limit = get_settings().results_per_source
    try:
        found = TOOLS[name](query, limit)
        return {"sources": [s.model_dump() for s in found]}
    except Exception as exc:  # one failing API must not sink the whole run
        return {"sources": [], "errors": [f"{name}('{query}'): {type(exc).__name__}: {exc}"]}
