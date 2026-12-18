"""Shared HTTP helper with retry/backoff for transient failures."""

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from research_agent.config import get_settings

RETRY_STATUS = {429, 500, 502, 503, 504}


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in RETRY_STATUS


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.1, max=1),
    retry=retry_if_exception(_is_transient),
    reraise=True,
)
def get(client: httpx.Client, url: str, params: dict | None = None) -> httpx.Response:
    response = client.get(url, params=params)
    response.raise_for_status()
    return response


def make_client() -> httpx.Client:
    return httpx.Client(timeout=get_settings().http_timeout, follow_redirects=True)
