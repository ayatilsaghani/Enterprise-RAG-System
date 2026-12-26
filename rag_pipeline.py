"""
rag_pipeline.py
---------------
Core RAG logic: embeddings, vector store management, and the retrieval +
generation chain itself, built with modern LangChain Expression Language
(LCEL) and powered by Cloudflare API.
"""

import logging
import os
import re
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embeddings (Forced Local HF for Cloudflare)
# ---------------------------------------------------------------------------


def get_embeddings():
    """
    Embed passages locally with the configured HuggingFace sentence-transformer.
    """
    hf_model = getattr(config, "HUGGINGFACE_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    logger.info(
        "Using local HuggingFace embeddings (%s) for Cloudflare pipeline", hf_model
    )

    # Lazy import so dependencies are only loaded if needed
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=hf_model)


# ---------------------------------------------------------------------------
# Vector Store
# ---------------------------------------------------------------------------


def build_vectorstore(chunks: list[Document], embeddings) -> Chroma:
    """
    Build a fresh Chroma vector store from document chunks.
    """
    collection_name = getattr(config, "COLLECTION_NAME", "pdf_documents")
    persist_dir = getattr(config, "PERSIST_DIRECTORY", None)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )
    logger.info("Vector store built with %d chunks", len(chunks))
    return vectorstore


# ---------------------------------------------------------------------------
# RAG Chain (LCEL)
# You have to be familiar with LCEL concept
# ---------------------------------------------------------------------------


def _format_docs_for_prompt(docs: list[Document]) -> str:
    """
    Concatenate retrieved chunks into a single context string, tagging each
    chunk with its source and page.
    """
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        formatted.append(f"[Source: {source}, Page: {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def make_chat(*, model_name: str, api_token: str, temperature: float):
    """Use the same Workers AI endpoint for generation and RAGAS."""
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    if not re.fullmatch(r"[a-fA-F0-9]{32}", account):
        raise ValueError("CLOUDFLARE_ACCOUNT_ID is missing or invalid.")
    if not api_token.strip():
        raise ValueError("CLOUDFLARE_API_TOKEN is missing.")
    return ChatOpenAI(
        model=model_name,
        api_key=api_token.strip(),
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
        temperature=temperature,
        use_responses_api=False,
        timeout=60,
        max_retries=2,
    )


def build_rag_chain(
    vectorstore: Chroma,
    api_token: str,
    model_name: str = config.DEFAULT_MODEL,
    *,
    top_k: int | None = None,
):
    """
    Construct the full RAG chain using LCEL and Cloudflare API.
    """
    retriever_k = config.RETRIEVER_TOP_K if top_k is None else top_k
    temp = getattr(config, "LLM_TEMPERATURE", 0.2)
    sys_prompt = getattr(
        config,
        "SYSTEM_PROMPT",
        "You are an expert AI assistant for document Q&A. Answer strictly based on the provided context.\n\nContext:\n{context}",
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": retriever_k})

    llm = make_chat(
        model_name=model_name,
        temperature=temp,
        api_token=api_token,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", sys_prompt),
            ("human", "{question}"),
        ]
    )

    def _build_prompt_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
        return {
            "context": _format_docs_for_prompt(inputs["source_documents"]),
            "question": inputs["question"],
        }

    answer_chain = _build_prompt_inputs | prompt | llm | StrOutputParser()

    full_chain = RunnableParallel(
        source_documents=retriever,
        question=RunnablePassthrough(),
    ) | RunnableParallel(
        answer=answer_chain,
        source_documents=lambda x: x["source_documents"],
    )

    return full_chain


def query_rag_chain(chain, question: str) -> dict[str, Any]:
    """
    Thin wrapper around invoking the chain with basic error handling.
    """
    try:
        result = chain.invoke(question)
        return result
    except Exception as e:
        logger.error("RAG chain invocation failed: %s", type(e).__name__)
        raise
