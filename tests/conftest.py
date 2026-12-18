from collections import defaultdict

import pytest
from langgraph.checkpoint.memory import MemorySaver

from research_agent import llm
from research_agent.graph import build_graph
from research_agent.nodes import workers
from research_agent.state import Source


class FakeLLM:
    """Replaces llm.structured; returns queued canned responses per output schema."""

    def __init__(self, responses: dict):
        self.responses = responses
        self.calls = defaultdict(int)

    def structured(self, schema):
        outer = self

        class Runner:
            def invoke(self, messages):
                queue = outer.responses[schema]
                item = queue[min(outer.calls[schema], len(queue) - 1)]
                outer.calls[schema] += 1
                return item(messages) if callable(item) else item

        return Runner()


SOURCES = [
    Source(id="PMID:111", kind="paper", title="GLP-1 and cognition", url="http://x/1",
           snippet="Semaglutide improved memory scores in a small cohort."),
    Source(id="NCT0001", kind="trial", title="Semaglutide in AD", url="http://x/2",
           snippet="Status: RECRUITING. Phase: PHASE3."),
]


@pytest.fixture
def graph():
    return build_graph(MemorySaver())


@pytest.fixture
def patch_tools(monkeypatch):
    def fake(query, limit=5):
        return SOURCES

    for name in ("pubmed", "clinical_trials", "openfda"):
        monkeypatch.setitem(workers.TOOLS, name, fake)


@pytest.fixture
def install_llm(monkeypatch):
    def _install(responses):
        fake = FakeLLM(responses)
        monkeypatch.setattr(llm, "structured", fake.structured)
        return fake

    return _install


def config(thread="t1"):
    return {"configurable": {"thread_id": thread}}
