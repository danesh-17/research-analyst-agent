# Research Analyst Agent

A multi-agent biotech research assistant built with **LangGraph**. Ask a question like
*"What is the clinical trial landscape for GLP-1 drugs in Alzheimer's disease?"* and get back a
cited research brief that has been fact-checked by a validator and approved by a human.

Uses only free public data: **PubMed**, **ClinicalTrials.gov**, and **openFDA**.

## How it works

```mermaid
flowchart TD
    Q[User question] --> P[Planner]
    P --> W1[PubMed worker]
    P --> W2[ClinicalTrials.gov worker]
    P --> W3[openFDA worker]
    W1 & W2 & W3 --> S[Synthesizer: cited draft]
    S --> V{Validator: every claim checked against its source}
    V -- unsupported, retries left --> S
    V -- passed, or retries spent --> H[Human review: approve / edit / revise / reject]
    H -- revise --> S
    H -- approve / edit --> F[Final Markdown report]
```

| Feature | Implementation |
|---|---|
| Parallel tool-using workers | LangGraph `Send` fan-out, one worker per planned task |
| Validator with retries | Deterministic citation check + LLM claim-vs-source check, max 2 retries |
| Human-in-the-loop | `interrupt()` pauses the graph; resume with approve / edit / revise / reject |
| Persistent state | SQLite checkpointer: runs survive restarts and can be resumed by run ID |
| Resilience | HTTP retry with backoff; a failing worker is logged, not fatal; planner falls back to a default plan |
| Tracing | Optional Langfuse integration (set keys in `.env`) |
| Tests | 15 tests, LLM and APIs mocked, so CI needs no API key |

## Quick start

```bash
git clone https://github.com/danesh-17/research-analyst-agent.git
cd research-analyst-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,tracing]"
cp .env.example .env        # then add your ANTHROPIC_API_KEY
```

### Terminal demo
```bash
research-agent "What is the clinical trial landscape for GLP-1 drugs in Alzheimer's disease?"
research-agent --resume <run_id>        # pick up an interrupted run
```

### API
```bash
uvicorn research_agent.api:app --reload
curl -X POST localhost:8000/runs -H 'content-type: application/json' \
  -d '{"question": "GLP-1 drugs in Alzheimer'"'"'s disease?"}'
curl localhost:8000/runs/<run_id>                       # status, or the draft awaiting review
curl -X POST localhost:8000/runs/<run_id>/approve -H 'content-type: application/json' \
  -d '{"action": "approve"}'
```

### Docker
```bash
docker compose up --build
```

## Evaluation

```bash
python evals/run_evals.py     # writes evals/results.md
```

_Paste the results table here after running it._

## Project layout

```
src/research_agent/
  graph.py        workflow definition and routing
  state.py        typed state and Pydantic schemas
  nodes/          planner, workers, synthesizer, validator, human_review, finalize
  tools/          PubMed, ClinicalTrials.gov, openFDA clients
  api.py          FastAPI service
  cli.py          interactive terminal client
tests/            pytest suite (mocked LLM and HTTP)
evals/            question set and eval runner
```

## Limitations

- The validator checks claims against fetched abstracts and summaries, not full-text papers.
- openFDA label search matches on drug names, so very broad queries may return little.
- Output is a research aid, not medical advice.
