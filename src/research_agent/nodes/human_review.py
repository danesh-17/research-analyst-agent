"""Human-in-the-loop gate. The graph pauses here until a person responds."""

from langgraph.types import interrupt

from research_agent.state import AgentState, Brief

ACTIONS = ("approve", "edit", "revise", "reject")


def human_review_node(state: AgentState) -> dict:
    decision = interrupt(
        {
            "question": state["question"],
            "brief": state["brief"],
            "validation": state.get("validation", {}),
            "sources": state.get("sources", []),
            "instructions": "Resume with {'action': 'approve'|'edit'|'revise'|'reject', ...}",
        }
    )
    action = decision.get("action")
    if action not in ACTIONS:
        raise ValueError(f"Unknown review action: {action!r}")

    update: dict = {"human_decision": decision}
    if action == "edit":
        update["brief"] = Brief(**decision["brief"]).model_dump()
    elif action == "revise":
        update["feedback"] = decision.get("feedback") or "Reviewer requested a revision."
        update["revision_count"] = 0  # give the validator loop a fresh budget
        update["status"] = "revising"
    return update
