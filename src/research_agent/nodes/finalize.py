"""Finalize: render the approved brief as a Markdown report with a source list."""

from research_agent.state import AgentState, Brief


def render_report(state: AgentState) -> str:
    brief = Brief(**state["brief"])
    sources = {s["id"]: s for s in state.get("sources", [])}
    validation = state.get("validation", {})
    decision = state.get("human_decision", {})

    lines = [f"# {brief.title}", "", brief.summary, "", "## Key findings", ""]
    used: list[str] = []
    for n, claim in enumerate(brief.claims, 1):
        cites = " ".join(f"[{sid}]" for sid in claim.source_ids)
        lines.append(f"{n}. {claim.text} {cites}".rstrip())
        used.extend(sid for sid in claim.source_ids if sid not in used)

    lines += ["", "## Sources", ""]
    for sid in used:
        src = sources.get(sid)
        lines.append(f"- [{sid}] {src['title']} - {src['url']}" if src else f"- [{sid}] (unknown)")

    lines += ["", "## Review notes", ""]
    if validation.get("passed"):
        lines.append(f"- Automated validation: all {validation.get('checked', 0)} claims supported.")
    else:
        lines.append("- Automated validation: **some claims could not be verified**:")
        for issue in validation.get("issues", []):
            lines.append(f"  - \"{issue['claim']}\" ({issue['reason']})")
    lines.append(f"- Human decision: {decision.get('action', 'n/a')}")
    return "\n".join(lines)


def finalize_node(state: AgentState) -> dict:
    action = state.get("human_decision", {}).get("action")
    if action == "reject":
        reason = state["human_decision"].get("reason", "no reason given")
        return {"final_report": "", "status": f"rejected: {reason}"}
    return {"final_report": render_report(state), "status": "approved"}
