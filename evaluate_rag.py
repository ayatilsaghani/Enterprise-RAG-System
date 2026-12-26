import json
import os
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import mlflow
from dotenv import load_dotenv
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, Faithfulness
from ragas.run_config import RunConfig

import config
from document_processor import process_uploaded_files
from rag_pipeline import (
    build_rag_chain,
    build_vectorstore,
    get_embeddings,
    make_chat,
    query_rag_chain,
)

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "evaluation_data" / "Document_Test_RAG.pdf"
RESULTS_DIR = BASE_DIR / "evaluation_results" / "cloudflare"

MIN_FAITHFULNESS = 0.80
MIN_ANSWER_RELEVANCY = 0.80

QUESTIONS = [
    "Quelle est la date de création de Nova Atlas Technologies ?",
    "Combien de collaborateurs compte Nova Atlas Technologies ?",
    "Quel est le budget du projet Orion ?",
    "Quel est le code du projet Orion ?",
]


class UploadedPDF(BytesIO):
    def __init__(self, path):
        super().__init__(path.read_bytes())
        self.name = path.name


class GateRejected(RuntimeError):
    """Valid evaluation, but scores below threshold."""


def main(*, top_k=None, output=None):
    output = output or RESULTS_DIR
    top_k = config.RETRIEVER_TOP_K if top_k is None else top_k
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("CLOUDFLARE_API_TOKEN")
    model_name = os.getenv("CLOUDFLARE_MODEL", config.DEFAULT_MODEL)

    if not api_key:
        raise ValueError("CLOUDFLARE_API_TOKEN is missing.")

    if not PDF_PATH.is_file():
        raise FileNotFoundError(PDF_PATH)

    output.mkdir(parents=True, exist_ok=True)

    print("\n=== Building RAG pipeline ===")

    # Use an isolated, temporary vector store.
    config.PERSIST_DIRECTORY = None
    config.COLLECTION_NAME = f"ragas_eval_{uuid4().hex}"

    chunks = process_uploaded_files([UploadedPDF(PDF_PATH)])
    embeddings = get_embeddings()

    vectorstore = build_vectorstore(chunks, embeddings)

    chain = build_rag_chain(
        vectorstore,
        api_token=api_key,
        model_name=model_name,
        top_k=top_k,
    )

    samples = []

    print("\n=== Generating answers ===")

    for question in QUESTIONS:
        result = query_rag_chain(chain, question)

        answer = result["answer"]

        contexts = [doc.page_content for doc in result["source_documents"]]

        samples.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
            }
        )

        print(f"\nQuestion: {question}")
        print(f"Answer: {answer}")

    dataset = EvaluationDataset.from_list(samples)

    (output / "ragas_samples.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== RAGAS evaluation ===")

    evaluator_llm = LangchainLLMWrapper(
        make_chat(
            model_name=model_name,
            api_token=api_key,
            temperature=0,
        )
    )

    evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)

    results = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(strictness=1),
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=RunConfig(
            timeout=180,
            max_workers=1,
            max_retries=3,
        ),
        raise_exceptions=True,
    )

    dataframe = results.to_pandas()

    dataframe.to_csv(
        output / "ragas_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return record_scores(dataframe, output, model_name, top_k, samples)


def record_scores(dataframe, output, model_name, top_k, samples):
    # Cosine similarity can exceed 1 by a few floating-point units.
    scores = dataframe[["faithfulness", "answer_relevancy"]].round(14)

    if scores.empty or len(scores) != len(samples) or scores.isna().any().any():
        raise RuntimeError("Incomplete RAGAS evaluation.")

    if ((scores < 0) | (scores > 1)).any().any():
        raise RuntimeError("RAGAS Quality Gate FAILED: invalid individual score.")

    summary = {
        "faithfulness": float(scores["faithfulness"].mean()),
        "answer_relevancy": float(scores["answer_relevancy"].mean()),
        "number_of_questions": len(samples),
        "model": model_name,
        "top_k": top_k,
    }

    (output / "ragas_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # MLflow experiment tracking
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    mlflow.set_experiment("Enterprise-RAG-Cloudflare")

    with mlflow.start_run(run_name=f"RAGAS-k{top_k}") as run:

        mlflow.log_params(
            {
                "llm_provider": "Cloudflare",
                "llm_model": model_name,
                "embedding_model": config.HUGGINGFACE_EMBEDDING_MODEL,
                "chunk_size": config.CHUNK_SIZE,
                "chunk_overlap": config.CHUNK_OVERLAP,
                "retriever_top_k": top_k,
                "temperature": config.LLM_TEMPERATURE,
                "number_of_questions": len(samples),
                "answer_relevancy_strictness": 1,
                "min_faithfulness": MIN_FAITHFULNESS,
                "min_answer_relevancy": MIN_ANSWER_RELEVANCY,
            }
        )

        mlflow.log_metrics(
            {
                "faithfulness": summary["faithfulness"],
                "answer_relevancy": summary["answer_relevancy"],
            }
        )

        # Save evaluation artifacts
        mlflow.log_artifact(str(output / "ragas_results.csv"))

        mlflow.log_artifact(str(output / "ragas_summary.json"))

        mlflow.log_artifact(str(output / "ragas_samples.json"))

        print("Evaluation successfully logged to MLflow.")

        # RAGAS Quality Gate
        if not (
            MIN_FAITHFULNESS <= summary["faithfulness"] <= 1.0
            and MIN_ANSWER_RELEVANCY <= summary["answer_relevancy"] <= 1.0
        ):
            raise GateRejected(
                "RAGAS Quality Gate FAILED: evaluation scores below threshold "
                "or invalid."
            )

        print("RAGAS Quality Gate PASSED.")

    print("\n=== FINAL RESULTS ===")
    print(json.dumps(summary, indent=2))
    print(f"\nReports saved in: {output}")
    return dict(summary, run_id=run.info.run_id)


if __name__ == "__main__":
    main()
