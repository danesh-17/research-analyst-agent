"""Optional Langfuse tracing. Silently disabled unless keys are configured."""

import os
from typing import Any


def get_callbacks() -> list[Any]:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:  # langfuse not installed
        return []
    return [CallbackHandler()]


def run_config(run_id: str, extra_callbacks: list[Any] | None = None) -> dict[str, Any]:
    """LangGraph config for one run: thread_id drives checkpointing, session id groups traces."""
    return {
        "configurable": {"thread_id": run_id},
        "callbacks": get_callbacks() + (extra_callbacks or []),
        "metadata": {"langfuse_session_id": run_id},
    }


def flush() -> None:
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        pass
