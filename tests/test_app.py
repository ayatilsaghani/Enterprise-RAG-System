from pathlib import Path
from unittest.mock import Mock

import pytest
import streamlit as st
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

import document_processor
import rag_pipeline

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "fake-test-key")

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.secrets["CLOUDFLARE_API_TOKEN"] = ""

    return at


def test_app_startup(app):
    app.run()

    assert len(app.exception) == 0
    assert app.session_state["chat_history"] == []
    assert app.session_state["vectorstore"] is None
    assert app.session_state["rag_chain"] is None
    assert app.session_state["docs_processed"] is False


def test_api_key_from_environment(app):
    app.run()

    assert any(
        "API key loaded from environment" in item.value for item in app.sidebar.success
    )


def test_api_key_from_secrets(app, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "")
    app.secrets["CLOUDFLARE_API_TOKEN"] = "fake-secret-key"

    app.run()

    assert any(
        "API key loaded from secrets" in item.value for item in app.sidebar.success
    )


def test_process_without_documents(app):
    app.run()
    app.sidebar.button[0].click().run()

    assert any(
        "Please upload at least one PDF" in item.value for item in app.sidebar.error
    )


def test_process_without_api_key(app, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "")
    monkeypatch.setattr(st, "file_uploader", Mock(return_value=[object()]))

    app.run()
    app.sidebar.button[0].click().run()

    assert any(
        "Please provide a Cloudflare API key" in item.value
        for item in app.sidebar.error
    )


def test_process_documents_success(app, monkeypatch):
    chunks = [Document(page_content="Nova Atlas has 87 employees.")]

    monkeypatch.setattr(st, "file_uploader", Mock(return_value=[object()]))
    monkeypatch.setattr(
        document_processor,
        "process_uploaded_files",
        Mock(return_value=chunks),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "get_embeddings",
        Mock(return_value="fake-embeddings"),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "build_vectorstore",
        Mock(return_value="fake-vectorstore"),
    )
    monkeypatch.setattr(
        rag_pipeline,
        "build_rag_chain",
        Mock(return_value="fake-chain"),
    )

    app.run()
    app.sidebar.button[0].click().run()

    assert len(app.exception) == 0
    assert app.session_state["docs_processed"] is True
    assert app.session_state["rag_chain"] == "fake-chain"
    assert app.session_state["vectorstore"] == "fake-vectorstore"


def test_process_documents_failure(app, monkeypatch):
    monkeypatch.setattr(st, "file_uploader", Mock(return_value=[object()]))
    monkeypatch.setattr(
        document_processor,
        "process_uploaded_files",
        Mock(side_effect=RuntimeError("Invalid PDF")),
    )

    app.run()
    app.sidebar.button[0].click().run()

    assert any("Processing failed" in item.value for item in app.sidebar.error)

    assert app.session_state["docs_processed"] is False


def test_question_without_documents(app):
    app.run()

    app.chat_input[0].set_value("What is the project budget?").run()

    assert any("Please upload and process" in item.value for item in app.error)


def test_question_with_documents(app, monkeypatch):
    document = Document(
        page_content="The project budget is 420000 DH.",
        metadata={"source": "test.pdf", "page": 1},
    )

    query_mock = Mock(
        return_value={
            "answer": "420000 DH",
            "source_documents": [document, document],
        }
    )

    monkeypatch.setattr(rag_pipeline, "query_rag_chain", query_mock)

    app.run()

    app.session_state["rag_chain"] = "fake-chain"
    app.session_state["docs_processed"] = True

    app.chat_input[0].set_value("What is the project budget?").run()

    history = app.session_state["chat_history"]

    assert len(app.exception) == 0
    assert len(history) == 2
    assert history[-1]["content"] == "420000 DH"
    assert history[-1]["role"] == "assistant"
    assert history[-1]["sources"] == [{"source": "test.pdf", "page": 1}]

    query_mock.assert_called_once_with("fake-chain", "What is the project budget?")


def test_question_failure(app, monkeypatch):
    monkeypatch.setattr(
        rag_pipeline,
        "query_rag_chain",
        Mock(side_effect=RuntimeError("API unavailable")),
    )

    app.run()
    app.session_state["rag_chain"] = "fake-chain"

    app.chat_input[0].set_value("Test question").run()

    assert any("Something went wrong" in item.value for item in app.error)

    assert app.session_state["chat_history"][-1]["role"] == "assistant"


def test_clear_chat_history(app):
    app.run()

    app.session_state["chat_history"] = [
        {
            "role": "user",
            "content": "Test question",
            "sources": [],
        },
        {
            "role": "assistant",
            "content": "Test answer",
            "sources": [{"source": "test.pdf", "page": 1}],
        },
    ]

    app.run()
    app.sidebar.button[1].click().run()

    assert app.session_state["chat_history"] == []
    assert len(app.exception) == 0
