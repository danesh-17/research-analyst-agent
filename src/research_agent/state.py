"""Typed state and data models shared by every node in the graph."""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

WORKERS = ("pubmed", "clinical_trials", "openfda")


class Source(BaseModel):
    id: str = Field(description="Stable ID such as PMID:123, an NCT number, or FDA:<set id>")
    kind: Literal["paper", "trial", "label"]
    title: str
    url: str
    snippet: str = ""


class PlanTask(BaseModel):
    worker: Literal["pubmed", "clinical_trials", "openfda"]
    query: str = Field(description="Short search query (drug, condition, or keywords)")


class Plan(BaseModel):
    tasks: list[PlanTask] = Field(description="1-6 search tasks spread across the workers")


class Claim(BaseModel):
    text: str = Field(description="One specific statement supported by the cited sources")
    source_ids: list[str] = Field(description="Exact source IDs that support this claim")


class Brief(BaseModel):
    title: str
    summary: str = Field(description="2-4 sentence overview")
    claims: list[Claim]


class ClaimVerdict(BaseModel):
    claim_index: int
    supported: bool
    reason: str


class ValidationResult(BaseModel):
    verdicts: list[ClaimVerdict]


def merge_sources(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Reducer: combine sources from parallel workers, de-duplicating by ID."""
    merged = {s["id"]: s for s in (left or [])}
    for s in right or []:
        merged.setdefault(s["id"], s)
    return list(merged.values())


class AgentState(TypedDict, total=False):
    question: str
    plan: list[dict]
    sources: Annotated[list[dict], merge_sources]
    brief: dict
    validation: dict
    feedback: str
    revision_count: int
    history: Annotated[list[dict], operator.add]  # one entry per validation pass
    errors: Annotated[list[str], operator.add]
    human_decision: dict
    final_report: str
    status: str
