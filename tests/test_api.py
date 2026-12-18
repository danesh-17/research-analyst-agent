from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from research_agent import api
from research_agent.graph import build_graph
from research_agent.state import Brief, Plan, ValidationResult
from tests.test_graph import ALL_OK, GOOD, PLAN


def test_run_review_complete_flow(monkeypatch, patch_tools, install_llm):
    install_llm({Plan: [PLAN], Brief: [GOOD], ValidationResult: [ALL_OK]})
    monkeypatch.setattr(api, "_graph", build_graph(MemorySaver()))
    client = TestClient(api.app)

    run = client.post("/runs", json={"question": "GLP-1 drugs in Alzheimer's disease?"})
    assert run.status_code == 202
    run_id = run.json()["run_id"]

    status = client.get(f"/runs/{run_id}").json()
    assert status["status"] == "awaiting_approval"
    assert status["review"]["brief"]["title"] == "GLP-1 in AD"

    assert client.post(f"/runs/{run_id}/approve", json={"action": "approve"}).status_code == 202
    done = client.get(f"/runs/{run_id}").json()
    assert done["status"] == "approved"
    assert "GLP-1 in AD" in done["report"]

    assert client.post(f"/runs/{run_id}/approve", json={"action": "approve"}).status_code == 409


def test_unknown_run_is_404(monkeypatch):
    monkeypatch.setattr(api, "_graph", build_graph(MemorySaver()))
    assert TestClient(api.app).get("/runs/nope").status_code == 404


def test_question_too_short_is_rejected():
    assert TestClient(api.app).post("/runs", json={"question": "hi"}).status_code == 422
