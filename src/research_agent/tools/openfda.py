"""openFDA drug label search (https://open.fda.gov/apis/drug/label/)."""

import httpx

from research_agent.state import Source
from research_agent.tools.http import get, make_client

URL = "https://api.fda.gov/drug/label.json"


def _first(value) -> str:
    if isinstance(value, list) and value:
        return str(value[0])
    return str(value) if value else ""


def parse_labels(payload: dict) -> list[Source]:
    sources: list[Source] = []
    for label in payload.get("results", []):
        meta = label.get("openfda", {})
        set_id = label.get("set_id") or _first(meta.get("spl_set_id"))
        if not set_id:
            continue
        brand = _first(meta.get("brand_name")) or "Unknown brand"
        generic = _first(meta.get("generic_name")) or "unknown generic"
        indications = _first(label.get("indications_and_usage")) or "No indications text."
        sources.append(
            Source(
                id=f"FDA:{set_id}",
                kind="label",
                title=f"{brand} ({generic}) FDA label",
                url=f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={set_id}",
                snippet=indications[:1500],
            )
        )
    return sources


def search_labels(query: str, limit: int = 3, client: httpx.Client | None = None) -> list[Source]:
    owns_client = client is None
    client = client or make_client()
    term = query.replace('"', "")
    search = (
        f'openfda.generic_name:"{term}" OR openfda.brand_name:"{term}" '
        f'OR indications_and_usage:"{term}"'
    )
    try:
        try:
            payload = get(client, URL, {"search": search, "limit": limit}).json()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:  # openFDA returns 404 for "no matches"
                return []
            raise
        return parse_labels(payload)
    finally:
        if owns_client:
            client.close()
