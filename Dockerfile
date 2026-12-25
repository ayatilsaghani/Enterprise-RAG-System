FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip && \
    python -m pip install torch==2.16.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements-runtime.txt .

RUN python -m pip install -r requirements-runtime.txt && \
    python -m pip check
RUN useradd --create-home --uid 10001 appuser && \
    mkdir -p /app/chroma_db \
             /app/tmp_uploads \
             /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /home/appuser

COPY --chown=appuser:appuser app.py api.py config.py \
    document_processor.py rag_pipeline.py ./

COPY --chown=appuser:appuser \
    evaluation_data/Document_Test_RAG.pdf \
    ./evaluation_data/Document_Test_RAG.pdf

ARG RETRIEVER_TOP_K=4
ENV RETRIEVER_TOP_K=${RETRIEVER_TOP_K}
COPY --chown=appuser:appuser web/index.html ./web/index.html

USER appuser

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
