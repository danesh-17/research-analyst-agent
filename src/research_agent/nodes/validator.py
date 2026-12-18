"""Validator: checks every claim against the sources it cites."""

from research_agent import llm
from research_agent.state import AgentState, Brief, ValidationResult

SYSTEM = """You are a strict fact-checker. For each numbered claim you are given the claim and
the text of the source(s) it cites. Mark a claim supported=true ONLY if the cited text directly
states or clearly entails it. Mark it false if it adds details, numbers, dates, or conclusions
that the sources do not contain. Give a one-sentence reason for each claim.
Return one verdict per claim, using the claim's index."""


def validator_node(state: AgentState) -> dict:
    brief = Brief(**state["brief"])
    sources = {s["id"]: s for s in state.get("sources", [])}
    issues: list[dict] = []
    to_check: list[tuple[int, str, list[str]]] = []

    for i, claim in enumerate(brief.claims):
        valid_ids = [sid for sid in claim.source_ids if sid in sources]
        if not valid_ids:  # deterministic check: no citation, or citing something never fetched
            issues.append(
                {"claim_index": i, "claim": claim.text, "reason": "cites no valid source ID"}
            )
        else:
            to_check.append((i, claim.text, valid_ids))

    if to_check:
        blocks = []
        for i, text, ids in to_check:
            cited = "\n".join(f"[{sid}] {sources[sid]['snippet']}" for sid in ids)
            blocks.append(f"Claim {i}: {text}\nCited source text:\n{cited}")
        result = llm.structured(ValidationResult).invoke(
            [("system", SYSTEM), ("human", "\n\n---\n\n".join(blocks))]
        )
        by_index = {i: text for i, text, _ in to_check}
        for verdict in result.verdicts:
            if verdict.claim_index in by_index and not verdict.supported:
                issues.append(
                    {
                        "claim_index": verdict.claim_index,
                        "claim": by_index[verdict.claim_index],
                        "reason": verdict.reason,
                    }
                )

    passed = not issues
    revision_count = state.get("revision_count", 0)
    feedback = "\n".join(
        f'- Claim {x["claim_index"]}: "{x["claim"]}" -> {x["reason"]}' for x in issues
    )
    return {
        "validation": {"passed": passed, "issues": issues, "checked": len(brief.claims)},
        "feedback": "" if passed else feedback,
        "revision_count": revision_count if passed else revision_count + 1,
        "history": [
            {
                "attempt": len(state.get("history", [])) + 1,
                "claims": len(brief.claims),
                "unsupported": len(issues),
            }
        ],
        "status": "validated" if passed else "needs_revision",
    }
