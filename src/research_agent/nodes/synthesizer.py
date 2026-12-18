"""Synthesizer: writes a cited research brief from the collected sources."""

import json

from research_agent import llm
from research_agent.state import AgentState, Brief

SYSTEM = """You are a biomedical research analyst. Write a concise research brief answering
the question using ONLY the provided sources.
Rules:
- Every claim is ONE specific statement directly supported by the source(s) you cite.
- Cite using the exact source IDs shown in brackets (for example PMID:123, NCT01234567, FDA:abc).
- Do not add outside knowledge, numbers, or dates that do not appear in the sources.
- If the sources are insufficient to answer part of the question, say so in the summary.
- Write 5-10 claims."""


def format_sources(sources: list[dict]) -> str:
    return "\n\n".join(f"[{s['id']}] ({s['kind']}) {s['title']}\n{s['snippet']}" for s in sources)


def synthesizer_node(state: AgentState) -> dict:
    sources = state.get("sources", [])
    if not sources:
        empty = Brief(
            title="No sources found",
            summary="None of the search workers returned results, so no brief could be written.",
            claims=[],
        )
        return {"brief": empty.model_dump(), "status": "drafting"}

    prompt = f"Question: {state['question']}\n\nSources:\n{format_sources(sources)}"
    feedback = state.get("feedback")
    if feedback:
        previous = json.dumps(state.get("brief", {}), indent=2)
        prompt += (
            f"\n\nYour previous draft:\n{previous}\n\n"
            f"Fix these problems in the new draft:\n{feedback}"
        )
    brief = llm.structured(Brief).invoke([("system", SYSTEM), ("human", prompt)])
    return {"brief": brief.model_dump(), "status": "drafting"}
