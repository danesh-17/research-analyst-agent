from langgraph.types import Command

from research_agent.state import (
    Brief,
    Claim,
    ClaimVerdict,
    Plan,
    PlanTask,
    ValidationResult,
)
from tests.conftest import SOURCES, config

PLAN = Plan(tasks=[PlanTask(worker="pubmed", query="semaglutide alzheimer"),
                   PlanTask(worker="clinical_trials", query="semaglutide alzheimer")])
GOOD = Brief(title="GLP-1 in AD", summary="Early signals.",
             claims=[Claim(text="Semaglutide improved memory scores.", source_ids=["PMID:111"]),
                     Claim(text="A phase 3 trial is recruiting.", source_ids=["NCT0001"])])
BAD = Brief(title="GLP-1 in AD", summary="Early signals.",
            claims=[Claim(text="Invented claim.", source_ids=["PMID:999"])])
ALL_OK = ValidationResult(verdicts=[ClaimVerdict(claim_index=0, supported=True, reason="ok"),
                                    ClaimVerdict(claim_index=1, supported=True, reason="ok")])
ALL_BAD = ValidationResult(verdicts=[ClaimVerdict(claim_index=0, supported=False, reason="no"),
                                     ClaimVerdict(claim_index=1, supported=False, reason="no")])
QUESTION = "What is the GLP-1 trial landscape in Alzheimer's?"


def pending(graph, cfg):
    for task in graph.get_state(cfg).tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def test_happy_path_pauses_then_approves(graph, patch_tools, install_llm):
    install_llm({Plan: [PLAN], Brief: [GOOD], ValidationResult: [ALL_OK]})
    cfg = config()
    graph.invoke({"question": QUESTION}, cfg)

    review = pending(graph, cfg)
    assert review is not None, "graph should pause for human approval"
    assert review["validation"]["passed"] is True
    assert {s["id"] for s in review["sources"]} == {"PMID:111", "NCT0001"}  # de-duplicated

    graph.invoke(Command(resume={"action": "approve"}), cfg)
    final = graph.get_state(cfg).values
    assert final["status"] == "approved"
    assert "[PMID:111]" in final["final_report"]
    assert "## Sources" in final["final_report"]


def test_validator_sends_bad_draft_back_then_passes(graph, patch_tools, install_llm):
    fake = install_llm({Plan: [PLAN], Brief: [BAD, GOOD], ValidationResult: [ALL_OK]})
    cfg = config()
    graph.invoke({"question": QUESTION}, cfg)

    assert fake.calls[Brief] == 2, "synthesizer should run twice (one retry)"
    state = graph.get_state(cfg).values
    assert [h["unsupported"] for h in state["history"]] == [1, 0]
    assert state["validation"]["passed"] is True


def test_retry_budget_is_capped_then_human_sees_warnings(graph, patch_tools, install_llm):
    fake = install_llm({Plan: [PLAN], Brief: [GOOD], ValidationResult: [ALL_BAD]})
    cfg = config()
    graph.invoke({"question": QUESTION}, cfg)

    assert fake.calls[Brief] == 3, "1 draft + 2 retries, then stop"
    review = pending(graph, cfg)
    assert review["validation"]["passed"] is False

    graph.invoke(Command(resume={"action": "approve"}), cfg)
    assert "could not be verified" in graph.get_state(cfg).values["final_report"]


def test_human_revise_loops_back(graph, patch_tools, install_llm):
    fake = install_llm({Plan: [PLAN], Brief: [GOOD], ValidationResult: [ALL_OK]})
    cfg = config()
    graph.invoke({"question": QUESTION}, cfg)
    graph.invoke(Command(resume={"action": "revise", "feedback": "Add safety data"}), cfg)

    assert fake.calls[Brief] == 2
    assert pending(graph, cfg) is not None, "should pause for review again"


def test_human_reject_ends_without_report(graph, patch_tools, install_llm):
    install_llm({Plan: [PLAN], Brief: [GOOD], ValidationResult: [ALL_OK]})
    cfg = config()
    graph.invoke({"question": QUESTION}, cfg)
    graph.invoke(Command(resume={"action": "reject", "reason": "too thin"}), cfg)

    final = graph.get_state(cfg).values
    assert final["status"].startswith("rejected")
    assert final["final_report"] == ""


def test_failing_worker_is_recorded_not_fatal(graph, monkeypatch, install_llm):
    from research_agent.nodes import workers

    def boom(query, limit=5):
        raise RuntimeError("API down")

    monkeypatch.setitem(workers.TOOLS, "pubmed", boom)
    monkeypatch.setitem(workers.TOOLS, "clinical_trials", lambda q, limit=5: [SOURCES[1]])
    one_claim = Brief(title="t", summary="s", claims=[
        Claim(text="A phase 3 trial is recruiting.", source_ids=["NCT0001"])])
    one_ok = ValidationResult(verdicts=[ClaimVerdict(claim_index=0, supported=True, reason="ok")])
    install_llm({Plan: [PLAN], Brief: [one_claim], ValidationResult: [one_ok]})
    cfg = config()
    graph.invoke({"question": QUESTION}, cfg)

    state = graph.get_state(cfg).values
    assert any("API down" in e for e in state["errors"])
    assert pending(graph, cfg) is not None


def test_planner_falls_back_when_llm_fails(graph, patch_tools, install_llm):
    def explode(_messages):
        raise RuntimeError("LLM down")

    install_llm({Plan: [explode], Brief: [GOOD], ValidationResult: [ALL_OK]})
    cfg = config()
    graph.invoke({"question": QUESTION}, cfg)
    state = graph.get_state(cfg).values
    assert len(state["plan"]) == 3  # default: all three workers
