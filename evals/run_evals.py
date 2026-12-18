"""Runs each question end to end (auto-approving) and reports validator stats, latency, sources.

Usage:  python evals/run_evals.py          (needs ANTHROPIC_API_KEY)
Writes evals/results.md, a table you can paste into the README.
"""

import json
import time
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from research_agent.graph import build_graph
from research_agent.tracing import run_config

HERE = Path(__file__).parent


def main() -> None:
    questions = json.loads((HERE / "questions.json").read_text())
    rows = []
    for q in questions:
        graph = build_graph(MemorySaver())
        cfg = run_config(uuid.uuid4().hex[:8])
        start = time.time()
        graph.invoke({"question": q}, cfg)
        graph.invoke(Command(resume={"action": "approve"}), cfg)
        s = graph.get_state(cfg).values
        hist = s.get("history", [])
        rows.append(
            {
                "q": q[:60],
                "sources": len(s.get("sources", [])),
                "claims": hist[-1]["claims"] if hist else 0,
                "first_pass_unsupported": hist[0]["unsupported"] if hist else 0,
                "final_unsupported": hist[-1]["unsupported"] if hist else 0,
                "revisions": max(len(hist) - 1, 0),
                "seconds": round(time.time() - start, 1),
            }
        )
        print(rows[-1])

    lines = [
        "| Question | Sources | Claims | Unsupported (1st draft) | Unsupported (final) | Revisions | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['q']}... | {r['sources']} | {r['claims']} | {r['first_pass_unsupported']} "
            f"| {r['final_unsupported']} | {r['revisions']} | {r['seconds']} |"
        )
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
