from concurrent.futures import ThreadPoolExecutor
from time import sleep
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api


@pytest.fixture
def client(monkeypatch, tmp_path):
    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"Fake PDF for unit tests")

    monkeypatch.setattr(api, "PDF_PATH", pdf)
    monkeypatch.setattr(api, "load_dotenv", Mock())
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-key")
    monkeypatch.setenv("CLOUDFLARE_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")

    monkeypatch.setattr(
        api,
        "process_uploaded_files",
        Mock(return_value=[Document(page_content="Test content")]),
    )

    monkeypatch.setattr(
        api,
        "get_embeddings",
        Mock(),
    )

    monkeypatch.setattr(
        api.Chroma,
        "from_documents",
        Mock(),
    )

    monkeypatch.setattr(
        api,
        "build_rag_chain",
        Mock(return_value=Mock()),
    )

    with TestClient(api.app) as test_client:
        yield test_client


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "Enterprise RAG API"


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_health_unavailable(client):
    api.app.state.rag_chain = None

    response = client.get("/health")

    assert response.status_code == 503


def test_query_success(client, monkeypatch):
    document = Document(
        page_content="Nova Atlas Technologies compte 87 collaborateurs.",
        metadata={"source": "test.pdf", "page": 1},
    )

    monkeypatch.setattr(
        api,
        "query_rag_chain",
        Mock(
            return_value={
                "answer": "87 collaborateurs.",
                "source_documents": [document, document],
            }
        ),
    )

    response = client.post(
        "/query",
        json={"question": "Combien de collaborateurs ?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "87 collaborateurs."
    assert len(response.json()["sources"]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {},
        {"question": "x" * 2001},
    ],
)
def test_invalid_question(client, payload):
    response = client.post("/query", json=payload)

    assert response.status_code == 422


def test_query_failure(client, monkeypatch):
    monkeypatch.setattr(
        api,
        "query_rag_chain",
        Mock(side_effect=RuntimeError("Cloudflare unavailable")),
    )

    response = client.post(
        "/query",
        json={"question": "Test question"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Unable to process question."


def test_missing_api_key(monkeypatch):
    monkeypatch.setattr(api, "load_dotenv", Mock())
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="CLOUDFLARE_API_TOKEN"), TestClient(api.app):
        pass


def test_missing_pdf(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "load_dotenv", Mock())
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-key")
    monkeypatch.setattr(
        api,
        "PDF_PATH",
        tmp_path / "missing.pdf",
    )

    with pytest.raises(FileNotFoundError), TestClient(api.app):
        pass


def test_metrics(client):
    health_response = client.get("/health")
    assert health_response.status_code == 200

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert "http_request_duration_seconds" in response.text
    assert 'handler="/health"' in response.text


def test_repeated_load(client, monkeypatch):
    def generate(chain, question):
        sleep(0.1)
        return {"answer": "87 collaborateurs", "source_documents": []}

    generate_mock = Mock(side_effect=generate)
    monkeypatch.setattr(api, "query_rag_chain", generate_mock)

    def post(_):
        response = client.post("/query", json={"question": "Effectif ?"})
        assert response.status_code == 200
        assert response.json()["answer"] == "87 collaborateurs"

    with ThreadPoolExecutor(max_workers=20) as pool:
        list(pool.map(post, range(200)))
    generate_mock.assert_called_once()
    metrics = client.get("/metrics").text
    assert 'rag_queries_total{outcome="inference"}' in metrics
    assert 'rag_queries_total{outcome="hit"}' in metrics


def test_cache_lifetime_and_failures(monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(api, "monotonic", clock)
    result = {"answer": "valid", "source_documents": []}
    generate = Mock(side_effect=[RuntimeError(), {"answer": ""}] + [result] * 4)
    monkeypatch.setattr(api, "query_rag_chain", generate)
    cache = api.QueryCache(capacity=1, ttl=60)
    with pytest.raises(RuntimeError):
        cache.resolve(None, "A")
    with pytest.raises(ValueError):
        cache.resolve(None, "A")
    assert cache.resolve(None, "A") == result
    assert cache.resolve(None, "A") == result
    assert generate.call_count == 3
    clock.return_value = 60
    cache.resolve(None, "A")
    cache.resolve(None, "B")
    cache.resolve(None, "A")
    assert generate.call_count == 6


def test_browser_home(client):
    response = client.get("/", headers={"Accept": "text/html"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "fetch('/query'" in response.text
