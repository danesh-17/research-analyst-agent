"""Thin wrapper around the Anthropic chat model so tests can swap it out easily."""

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from research_agent.config import get_settings


def get_llm(temperature: float = 0.0) -> ChatAnthropic:
    settings = get_settings()
    return ChatAnthropic(
        model=settings.model,
        temperature=temperature,
        max_tokens=4096,
        max_retries=3,
    )


def structured(schema: type[BaseModel]):
    """Return a runnable whose .invoke(messages) yields an instance of `schema`."""
    return get_llm().with_structured_output(schema)
