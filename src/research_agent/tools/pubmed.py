"""PubMed search via NCBI E-utilities (https://www.ncbi.nlm.nih.gov/books/NBK25501/)."""

import xml.etree.ElementTree as ET

import httpx

from research_agent.config import get_settings
from research_agent.state import Source
from research_agent.tools.http import get, make_client

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _common_params() -> dict:
    s = get_settings()
    params = {"tool": "research-analyst-agent"}
    if s.contact_email:
        params["email"] = s.contact_email
    if s.ncbi_api_key:
        params["api_key"] = s.ncbi_api_key
    return params


def parse_articles(xml_text: str) -> list[Source]:
    root = ET.fromstring(xml_text)
    sources: list[Source] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        title_el = art.find(".//ArticleTitle")
        if not pmid or title_el is None:
            continue
        title = "".join(title_el.itertext()).strip()
        abstract = " ".join(
            "".join(t.itertext()).strip() for t in art.findall(".//Abstract/AbstractText")
        )
        journal = art.findtext(".//Journal/Title") or "Unknown journal"
        year = art.findtext(".//JournalIssue/PubDate/Year") or art.findtext(
            ".//JournalIssue/PubDate/MedlineDate"
        )
        snippet = f"{journal} ({year or 'n.d.'}). {abstract}".strip()
        sources.append(
            Source(
                id=f"PMID:{pmid}",
                kind="paper",
                title=title,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                snippet=snippet[:1500],
            )
        )
    return sources


def search_pubmed(query: str, limit: int = 5, client: httpx.Client | None = None) -> list[Source]:
    owns_client = client is None
    client = client or make_client()
    try:
        search = get(
            client,
            f"{BASE}/esearch.fcgi",
            {
                **_common_params(),
                "db": "pubmed",
                "term": query,
                "retmax": limit,
                "retmode": "json",
                "sort": "relevance",
            },
        ).json()
        ids = search.get("esearchresult", {}).get("idlist", [])
        if not ids:
            return []
        fetched = get(
            client,
            f"{BASE}/efetch.fcgi",
            {**_common_params(), "db": "pubmed", "id": ",".join(ids), "retmode": "xml"},
        )
        return parse_articles(fetched.text)
    finally:
        if owns_client:
            client.close()
