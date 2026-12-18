import httpx
import pytest

from research_agent.tools import http
from research_agent.tools.clinical_trials import search_trials
from research_agent.tools.openfda import search_labels
from research_agent.tools.pubmed import search_pubmed

PUBMED_XML = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID>
<Article><Journal><Title>Test Journal</Title><JournalIssue><PubDate><Year>2024</Year></PubDate>
</JournalIssue></Journal><ArticleTitle>GLP-1 and <i>cognition</i></ArticleTitle>
<Abstract><AbstractText>Memory improved.</AbstractText></Abstract></Article></MedlineCitation>
</PubmedArticle></PubmedArticleSet>"""


def test_pubmed_parses_search_and_fetch():
    def handler(request: httpx.Request) -> httpx.Response:
        if "esearch" in request.url.path:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["123"]}})
        return httpx.Response(200, text=PUBMED_XML)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    [src] = search_pubmed("glp-1", client=client)
    assert src.id == "PMID:123"
    assert src.title == "GLP-1 and cognition"
    assert "Memory improved." in src.snippet


def test_trials_parse():
    payload = {"studies": [{"protocolSection": {
        "identificationModule": {"nctId": "NCT01", "briefTitle": "A trial"},
        "statusModule": {"overallStatus": "RECRUITING"},
        "designModule": {"phases": ["PHASE3"]},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Acme"}},
        "descriptionModule": {"briefSummary": "Testing."}}}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload)))
    [src] = search_trials("x", client=client)
    assert src.id == "NCT01"
    assert "RECRUITING" in src.snippet and "Acme" in src.snippet


def test_openfda_parse_and_404_means_empty():
    payload = {"results": [{"set_id": "abc", "openfda": {"brand_name": ["Ozempic"],
               "generic_name": ["semaglutide"]}, "indications_and_usage": ["Type 2 diabetes."]}]}
    ok = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload)))
    [src] = search_labels("semaglutide", client=ok)
    assert src.id == "FDA:abc" and "Ozempic" in src.title

    missing = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404, json={})))
    assert search_labels("nothing", client=missing) == []


def test_http_retries_transient_errors():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert http.get(client, "https://example.test").json() == {"ok": True}
    assert calls["n"] == 3


def test_http_does_not_retry_client_errors():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        http.get(client, "https://example.test")
    assert calls["n"] == 1
