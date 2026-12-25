import logging
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from langchain_chroma import Chroma
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, StringConstraints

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing.")

    if not PDF_PATH.is_file():
        raise FileNotFoundError(PDF_PATH)

    model_name = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b",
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
        groq_api_key=api_key,
        model_name=model_name,
    )

    app.state.model_name = model_name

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
def root():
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
        "model": request.app.state.model_name,
    }


@app.post("/query")
def query(payload: QueryRequest, request: Request):
    try:
        result = query_rag_chain(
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
        logger.exception("RAG query failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process question.",
        ) from exc
