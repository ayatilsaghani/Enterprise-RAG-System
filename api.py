import logging
import os
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from langchain_chroma import Chroma
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, StringConstraints

import config
from document_processor import process_uploaded_files
from rag_pipeline import (
    build_rag_chain,
    get_embeddings,
    query_rag_chain,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "evaluation_data" / "Document_Test_RAG.pdf"


class UploadedPDF(BytesIO):
    def __init__(self, path):
        super().__init__(path.read_bytes())
        self.name = path.name


class QueryRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=2000,
        ),
    ]


QUERY_COUNT = Counter("rag_queries", "RAG requests by cache outcome", ["outcome"])


class QueryCache:
    """One immutable PDF and model per API lifespan. Never cache failures."""

    def __init__(self, capacity=128, ttl=60):
        self.capacity = capacity
        self.ttl = ttl
        self.entries = OrderedDict()
        self.pending = {}
        self.lock = Lock()

    def resolve(self, chain, question):
        with self.lock:
            entry = self.entries.get(question)
            if entry and entry[0] > monotonic():
                self.entries.move_to_end(question)
                QUERY_COUNT.labels("hit").inc()
                return entry[1]
            pending = self.pending.get(question)
            owner = pending is None
            if owner:
                pending = self.pending[question] = Future()

        if not owner:
            QUERY_COUNT.labels("shared").inc()
            return pending.result()

        try:
            QUERY_COUNT.labels("inference").inc()
            result = query_rag_chain(chain, question)
            if not result["answer"].strip():
                raise ValueError("Empty RAG answer")
            with self.lock:
                self.entries[question] = (monotonic() + self.ttl, result)
                self.entries.move_to_end(question)
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
            pending.set_result(result)
            return result
        except Exception as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.pending[question]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("CLOUDFLARE_API_TOKEN")

    if not api_key:
        raise RuntimeError("CLOUDFLARE_API_TOKEN is missing.")

    if not PDF_PATH.is_file():
        raise FileNotFoundError(PDF_PATH)

    model_name = os.getenv(
        "CLOUDFLARE_MODEL",
        config.DEFAULT_MODEL,
    )

    chunks = process_uploaded_files([UploadedPDF(PDF_PATH)])

    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"api_docs_{uuid4().hex}",
    )

    app.state.rag_chain = build_rag_chain(
        vectorstore,
        api_token=api_key,
        model_name=model_name,
    )

    app.state.model_name = model_name
    app.state.query_cache = QueryCache()

    try:
        yield
    finally:
        app.state.rag_chain = None


app = FastAPI(
    title="Enterprise RAG API",
    description="REST API for document question answering.",
    version="1.0.0",
    lifespan=lifespan,
)
# Prometheus monitoring
Instrumentator(
    should_ignore_untemplated=True,
    excluded_handlers=["/metrics", "/docs", "/openapi.json"],
).instrument(app, latency_lowr_buckets=(0.1, 0.5, 1, 2, 5, 10, 15, 30, 60)).expose(app)


@app.get("/")
def root(request: Request):
    if "text/html" in request.headers.get("accept", ""):
        return FileResponse(BASE_DIR / "web" / "index.html")
    return {
        "application": "Enterprise RAG API",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/health")
def health(request: Request):
    if request.app.state.rag_chain is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline unavailable",
        )

    return {
        "status": "healthy",
        "top_k": config.RETRIEVER_TOP_K,
        "model": request.app.state.model_name,
    }


@app.post("/query")
def query(payload: QueryRequest, request: Request):
    try:
        result = request.app.state.query_cache.resolve(
            request.app.state.rag_chain,
            payload.question,
        )

        sources = []

        for doc in result["source_documents"]:
            source = {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "?"),
            }

            if source not in sources:
                sources.append(source)

        return {
            "question": payload.question,
            "answer": result["answer"],
            "sources": sources,
            "model": request.app.state.model_name,
        }

    except Exception as exc:
        logger.error(
            "RAG query failed: type=%s upstream_status=%s",
            type(exc).__name__,
            getattr(exc, "status_code", "unknown"),
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process question.",
        ) from exc
