import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pandas as pd
import pytest

import evaluate_rag


@pytest.fixture
def mock_evaluation(monkeypatch, tmp_path):
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"Mock PDF content")

    results_dir = tmp_path / "results"

    monkeypatch.setattr(evaluate_rag, "PDF_PATH", pdf_path)
    monkeypatch.setattr(evaluate_rag, "RESULTS_DIR", results_dir)

    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test-key")
    monkeypatch.setenv("CLOUDFLARE_MODEL", "test-model")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///test.db")

    monkeypatch.setattr(evaluate_rag.config, "PERSIST_DIRECTORY", None)

    monkeypatch.setattr(evaluate_rag.config, "COLLECTION_NAME", "test_collection")

    monkeypatch.setattr(evaluate_rag, "load_dotenv", Mock())

    monkeypatch.setattr(evaluate_rag, "process_uploaded_files", Mock(return_value=[]))

    monkeypatch.setattr(evaluate_rag, "get_embeddings", Mock())

    monkeypatch.setattr(evaluate_rag, "build_vectorstore", Mock())

    monkeypatch.setattr(evaluate_rag, "build_rag_chain", Mock())

    query_mock = Mock(
        return_value={
            "answer": "Test answer",
            "source_documents": [SimpleNamespace(page_content="Test context")],
        }
    )

    monkeypatch.setattr(evaluate_rag, "query_rag_chain", query_mock)

    monkeypatch.setattr(evaluate_rag, "EvaluationDataset", Mock())

    monkeypatch.setattr(evaluate_rag, "make_chat", Mock())

    monkeypatch.setattr(evaluate_rag, "LangchainLLMWrapper", Mock())

    monkeypatch.setattr(evaluate_rag, "LangchainEmbeddingsWrapper", Mock())

    monkeypatch.setattr(evaluate_rag, "Faithfulness", Mock())

    monkeypatch.setattr(evaluate_rag, "AnswerRelevancy", Mock())

    monkeypatch.setattr(evaluate_rag, "RunConfig", Mock())

    evaluation_result = Mock()

    evaluation_result.to_pandas.return_value = pd.DataFrame(
        {
            "faithfulness": [1.0] * 4,
            "answer_relevancy": [0.9] * 4,
        }
    )

    monkeypatch.setattr(
        evaluate_rag,
        "evaluate",
        Mock(return_value=evaluation_result),
    )

    mlflow_mock = MagicMock()

    monkeypatch.setattr(evaluate_rag, "mlflow", mlflow_mock)

    return SimpleNamespace(
        pdf_path=pdf_path,
        results_dir=results_dir,
        evaluation_result=evaluation_result,
        mlflow=mlflow_mock,
        query=query_mock,
    )


def test_uploaded_pdf(tmp_path):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"PDF content")

    uploaded = evaluate_rag.UploadedPDF(path)

    assert uploaded.name == "document.pdf"
    assert uploaded.read() == b"PDF content"


def test_evaluation_success(mock_evaluation):
    evaluate_rag.main()

    summary_path = mock_evaluation.results_dir / "ragas_summary.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["faithfulness"] == 1.0
    assert summary["answer_relevancy"] == pytest.approx(0.9)
    assert summary["number_of_questions"] == 4

    assert mock_evaluation.query.call_count == 4

    assert (mock_evaluation.results_dir / "ragas_results.csv").exists()

    assert (mock_evaluation.results_dir / "ragas_samples.json").exists()

    mock_evaluation.mlflow.log_metrics.assert_called_once()

    assert mock_evaluation.mlflow.log_artifact.call_count == 3

    mock_evaluation.mlflow.set_tracking_uri.assert_called_once_with("sqlite:///test.db")


@pytest.mark.parametrize(
    "faithfulness,relevancy",
    [
        (0.70, 0.90),
        (0.90, 0.70),
        (1.10, 0.90),
        (0.90, 1.10),
    ],
)
def test_quality_gate_failure(mock_evaluation, faithfulness, relevancy):
    mock_evaluation.evaluation_result.to_pandas.return_value = pd.DataFrame(
        {
            "faithfulness": [faithfulness] * 4,
            "answer_relevancy": [relevancy] * 4,
        }
    )

    with pytest.raises(RuntimeError, match="RAGAS Quality Gate FAILED"):
        evaluate_rag.main()


def test_incomplete_evaluation(mock_evaluation):
    mock_evaluation.evaluation_result.to_pandas.return_value = pd.DataFrame(
        {
            "faithfulness": [float("nan")] * 4,
            "answer_relevancy": [0.9] * 4,
        }
    )

    with pytest.raises(RuntimeError, match="Incomplete RAGAS evaluation"):
        evaluate_rag.main()


def test_missing_api_key(mock_evaluation, monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)

    with pytest.raises(ValueError, match="CLOUDFLARE_API_TOKEN is missing"):
        evaluate_rag.main()


def test_missing_pdf(mock_evaluation):
    mock_evaluation.pdf_path.unlink()

    with pytest.raises(FileNotFoundError):
        evaluate_rag.main()


@pytest.mark.parametrize("values", [[1.0] * 3, [1.1, 0.9, 0.9, 0.9]])
def test_evaluation_cannot_hide_bad_rows(mock_evaluation, values):
    mock_evaluation.evaluation_result.to_pandas.return_value = pd.DataFrame(
        {"faithfulness": values, "answer_relevancy": values}
    )
    with pytest.raises(RuntimeError, match="Incomplete RAGAS|RAGAS Quality Gate"):
        evaluate_rag.main()


def test_cosine_roundoff(mock_evaluation):
    mock_evaluation.evaluation_result.to_pandas.return_value = pd.DataFrame(
        {"faithfulness": [1.0] * 4, "answer_relevancy": [1.0000000000000002] * 4}
    )
    assert evaluate_rag.main()["answer_relevancy"] == 1.0
