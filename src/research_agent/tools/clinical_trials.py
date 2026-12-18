"""ClinicalTrials.gov API v2 (https://clinicaltrials.gov/data-api/api)."""

import httpx

from research_agent.state import Source
from research_agent.tools.http import get, make_client

URL = "https://clinicaltrials.gov/api/v2/studies"


def parse_studies(payload: dict) -> list[Source]:
    sources: list[Source] = []
    for study in payload.get("studies", []):
        proto = study.get("protocolSection", {})
        ident = proto.get("identificationModule", {})
        nct = ident.get("nctId")
        if not nct:
            continue
        status = proto.get("statusModule", {}).get("overallStatus", "UNKNOWN")
        phases = ", ".join(proto.get("designModule", {}).get("phases", [])) or "N/A"
        sponsor = (
            proto.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "Unknown")
        )
        conditions = ", ".join(proto.get("conditionsModule", {}).get("conditions", []))
        summary = proto.get("descriptionModule", {}).get("briefSummary", "")
        snippet = (
            f"Status: {status}. Phase: {phases}. Sponsor: {sponsor}. "
            f"Conditions: {conditions or 'n/a'}. Summary: {summary}"
        )
        sources.append(
            Source(
                id=nct,
                kind="trial",
                title=ident.get("briefTitle", nct),
                url=f"https://clinicaltrials.gov/study/{nct}",
                snippet=snippet[:1500],
            )
        )
    return sources


def search_trials(query: str, limit: int = 5, client: httpx.Client | None = None) -> list[Source]:
    owns_client = client is None
    client = client or make_client()
    try:
        payload = get(
            client, URL, {"query.term": query, "pageSize": limit, "format": "json"}
        ).json()
        return parse_studies(payload)
    finally:
        if owns_client:
            client.close()
