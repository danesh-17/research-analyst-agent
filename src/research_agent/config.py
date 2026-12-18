"""Runtime settings, read from environment variables (and a local .env file)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    model: str
    max_revisions: int
    db_path: str
    results_per_source: int
    http_timeout: float
    ncbi_api_key: str | None
    contact_email: str | None


def get_settings() -> Settings:
    """Build settings from the current environment (read at call time, so tests can override)."""
    return Settings(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        max_revisions=int(os.getenv("MAX_REVISIONS", "2")),
        db_path=os.getenv("CHECKPOINT_DB", "data/checkpoints.sqlite"),
        results_per_source=int(os.getenv("RESULTS_PER_SOURCE", "5")),
        http_timeout=float(os.getenv("HTTP_TIMEOUT", "20")),
        ncbi_api_key=os.getenv("NCBI_API_KEY") or None,
        contact_email=os.getenv("CONTACT_EMAIL") or None,
    )
