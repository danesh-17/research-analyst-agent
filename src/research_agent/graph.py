"""Assembles the LangGraph workflow."""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from research_agent.config import get_settings
from research_agent.nodes.finalize import finalize_node
from research_agent.nodes.human_review import human_review_node
from research_agent.nodes.planner import planner_node
from research_agent.nodes.synthesizer import synthesizer_node
from research_agent.nodes.validator import validator_node
from research_agent.nodes.workers import fan_out, worker_node
from research_agent.state import AgentState


def route_after_validation(state: AgentState) -> str:
    """Retry the draft while the validator objects and the retry budget lasts."""
    if state["validation"]["passed"]:
        return "human_review"
    if state.get("revision_count", 0) <= get_settings().max_revisions:
        return "synthesizer"
    return "human_review"  # budget spent: let the human see the draft, with warnings


def route_after_human(state: AgentState) -> str:
    if state.get("human_decision", {}).get("action") == "revise":
        return "synthesizer"
    return "finalize"


def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("worker", worker_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("validator", validator_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", fan_out, ["worker"])
    builder.add_edge("worker", "synthesizer")
    builder.add_edge("synthesizer", "validator")
    builder.add_conditional_edges(
        "validator",
        route_after_validation,
        {"synthesizer": "synthesizer", "human_review": "human_review"},
    )
    builder.add_conditional_edges(
        "human_review",
        route_after_human,
        {"synthesizer": "synthesizer", "finalize": "finalize"},
    )
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)


def make_checkpointer(path: str | None = None) -> SqliteSaver:
    """SQLite-backed checkpointer so runs survive restarts."""
    db_path = path or get_settings().db_path
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(db_path, check_same_thread=False))
