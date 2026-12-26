from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import config
import rag_pipeline


def test_format_documents():
    documents = [
        Document(
            page_content="Le budget est de 420000 DH.",
            metadata={"source": "test.pdf", "page": 1},
        )
    ]

    result = rag_pipeline._format_docs_for_prompt(documents)

    assert "420000 DH" in result
    assert "test.pdf" in result
    assert "Page: 1" in result


def test_format_empty_documents():
    assert rag_pipeline._format_docs_for_prompt([]) == ""


def test_build_rag_chain(monkeypatch):
    document = Document(
        page_content="Nova Atlas compte 87 collaborateurs.",
        metadata={"source": "test.pdf", "page": 1},
    )

    vectorstore = Mock()

    vectorstore.as_retriever.return_value = RunnableLambda(lambda question: [document])

    def fake_answer(prompt):
        assert "87 collaborateurs" in prompt.to_string()
        return "87 collaborateurs"

    fake_llm = RunnableLambda(fake_answer)

    monkeypatch.setattr(
        rag_pipeline,
        "make_chat",
        Mock(return_value=fake_llm),
    )

    fake_key = "test-key"

    chain = rag_pipeline.build_rag_chain(
        vectorstore,
        api_token=fake_key,
    )

    result = rag_pipeline.query_rag_chain(
        chain,
        "Combien de collaborateurs compte Nova Atlas ?",
    )

    assert result["answer"] == "87 collaborateurs"
    assert result["source_documents"] == [document]

    vectorstore.as_retriever.assert_called_once_with(
        search_kwargs={"k": config.RETRIEVER_TOP_K}
    )


def test_query_rag_chain():
    chain = Mock()

    chain.invoke.return_value = {
        "answer": "420000 DH",
        "source_documents": [],
    }

    result = rag_pipeline.query_rag_chain(
        chain,
        "Quel est le budget ?",
    )

    assert result["answer"] == "420000 DH"


def test_query_rag_chain_error():
    chain = Mock()

    chain.invoke.side_effect = RuntimeError("LLM unavailable")

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        rag_pipeline.query_rag_chain(chain, "Test question")


def test_workers_ai_client(monkeypatch):
    account = "a" * 32
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", account)
    factory = Mock()
    monkeypatch.setattr(rag_pipeline, "ChatOpenAI", factory)
    rag_pipeline.make_chat(
        model_name=config.DEFAULT_MODEL, api_token="dummy", temperature=0
    )
    options = factory.call_args.kwargs
    assert (
        options["base_url"]
        == f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"
    )
    assert options["api_key"] == "dummy"
    assert options["model"] == config.DEFAULT_MODEL
    assert options["use_responses_api"] is False


@pytest.mark.parametrize(
    "account,token", [("", "dummy"), ("bad/id", "dummy"), ("b" * 32, " ")]
)
def test_workers_ai_invalid_credentials(monkeypatch, account, token):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", account)
    with pytest.raises(ValueError, match="CLOUDFLARE_"):
        rag_pipeline.make_chat(
            model_name=config.DEFAULT_MODEL, api_token=token, temperature=0
        )
