"""Interactive terminal client. Great for demos and for recording the README GIF."""

import argparse
import uuid

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from research_agent.graph import build_graph, make_checkpointer
from research_agent.tracing import flush, run_config

console = Console()


def _pending_review(graph, config) -> dict | None:
    for task in graph.get_state(config).tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def _stream(graph, graph_input, config) -> None:
    for update in graph.stream(graph_input, config, stream_mode="updates"):
        for node in update:
            if node != "__interrupt__":
                console.print(f"[green]✓[/green] {node}")


def _show_review(review: dict) -> None:
    brief, validation = review["brief"], review["validation"]
    console.print(Panel(f"[bold]{brief['title']}[/bold]\n\n{brief['summary']}", title="Draft brief"))
    for n, claim in enumerate(brief["claims"], 1):
        console.print(f"{n}. {claim['text']} [cyan]{' '.join(claim['source_ids'])}[/cyan]")
    if validation.get("passed"):
        console.print(f"\n[green]Validator: all {validation['checked']} claims supported[/green]")
    else:
        console.print("\n[yellow]Validator found unsupported claims:[/yellow]")
        for issue in validation.get("issues", []):
            console.print(f"  - {issue['claim']} [dim]({issue['reason']})[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Biotech research analyst agent")
    parser.add_argument("question", nargs="?", help="Research question to investigate")
    parser.add_argument("--resume", metavar="RUN_ID", help="Resume a saved run")
    parser.add_argument("--auto-approve", action="store_true", help="Skip the human review step")
    args = parser.parse_args()
    if not args.question and not args.resume:
        parser.error("provide a question, or --resume RUN_ID")

    graph = build_graph(make_checkpointer())
    run_id = args.resume or uuid.uuid4().hex[:12]
    config = run_config(run_id)
    console.print(f"[dim]run id: {run_id}[/dim]\n")

    if not args.resume:
        _stream(graph, {"question": args.question}, config)

    while (review := _pending_review(graph, config)) is not None:
        _show_review(review)
        if args.auto_approve:
            decision = {"action": "approve"}
        else:
            action = Prompt.ask(
                "\nDecision", choices=["approve", "revise", "reject"], default="approve"
            )
            decision = {"action": action}
            if action == "revise":
                decision["feedback"] = Prompt.ask("What should change?")
            elif action == "reject":
                decision["reason"] = Prompt.ask("Reason", default="not useful")
        _stream(graph, Command(resume=decision), config)

    final = graph.get_state(config).values
    console.print(f"\n[bold]Status:[/bold] {final.get('status')}")
    if final.get("final_report"):
        console.print(Markdown(final["final_report"]))
    for err in final.get("errors", []):
        console.print(f"[yellow]warning:[/yellow] {err}")
    flush()


if __name__ == "__main__":
    main()
