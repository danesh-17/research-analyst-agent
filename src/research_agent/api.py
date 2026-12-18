"""FastAPI service: start runs, poll status, and submit the human review decision."""

import uuid
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel, Field

from research_agent.graph import build_graph, make_checkpointer
from research_agent.tracing import flush, run_config

app = FastAPI(title="Research Analyst Agent", version="0.1.0")

_graph = None
_run_state: dict[str, dict] = {}  # in-flight status only; durable state lives in the checkpointer


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph(make_checkpointer())
    return _graph


class RunRequest(BaseModel):
    question: str = Field(min_length=10, max_length=1000)


class ReviewRequest(BaseModel):
    action: Literal["approve", "edit", "revise", "reject"]
    brief: dict | None = None  # required for "edit"
    feedback: str | None = None  # used by "revise"
    reason: str | None = None  # used by "reject"


def _execute(run_id: str, graph_input) -> None:
    try:
        get_graph().invoke(graph_input, run_config(run_id))
        _run_state[run_id] = {"state": "idle"}
    except Exception as exc:
        _run_state[run_id] = {"state": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        flush()


def _describe(run_id: str) -> dict:
    local = _run_state.get(run_id, {})
    if local.get("state") == "running":
        return {"run_id": run_id, "status": "running"}
    if local.get("state") == "error":
        return {"run_id": run_id, "status": "error", "error": local["error"]}

    snap = get_graph().get_state(run_config(run_id))
    if not snap.values:
        raise HTTPException(404, "Unknown run_id")
    for task in snap.tasks:
        if task.interrupts:
            return {
                "run_id": run_id,
                "status": "awaiting_approval",
                "review": task.interrupts[0].value,
            }
    if not snap.next:
        return {
            "run_id": run_id,
            "status": snap.values.get("status", "completed"),
            "report": snap.values.get("final_report", ""),
            "errors": snap.values.get("errors", []),
        }
    return {"run_id": run_id, "status": "running"}


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/runs", status_code=202)
def create_run(req: RunRequest, background: BackgroundTasks) -> dict:
    run_id = uuid.uuid4().hex[:12]
    _run_state[run_id] = {"state": "running"}
    background.add_task(_execute, run_id, {"question": req.question})
    return {"run_id": run_id, "status": "running"}


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    return _describe(run_id)


@app.post("/runs/{run_id}/approve", status_code=202)
def review_run(run_id: str, req: ReviewRequest, background: BackgroundTasks) -> dict:
    current = _describe(run_id)
    if current["status"] != "awaiting_approval":
        raise HTTPException(409, f"Run is not awaiting review (status: {current['status']})")
    if req.action == "edit" and not req.brief:
        raise HTTPException(422, "action 'edit' requires a 'brief'")
    _run_state[run_id] = {"state": "running"}
    background.add_task(_execute, run_id, Command(resume=req.model_dump(exclude_none=True)))
    return {"run_id": run_id, "status": "running"}
