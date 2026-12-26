from unittest.mock import Mock

import mlflow
import pytest

import select_champion as selection


def test_champion_registry(tmp_path, monkeypatch):
    uri = "sqlite:///" + (tmp_path / "registry.db").as_posix()
    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.create_experiment("test", artifact_location=tmp_path.as_uri())
    monkeypatch.setattr(selection.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(selection.evaluate_rag, "RESULTS_DIR", tmp_path)

    def candidate(top_k, output):
        run = client.create_run(experiment)
        client.set_terminated(run.info.run_id)
        return {
            "top_k": top_k,
            "run_id": run.info.run_id,
            "faithfulness": 1,
            "answer_relevancy": 0.95 if top_k == 1 else 0.81,
        }

    monkeypatch.setattr(selection.evaluate_rag, "main", candidate)
    assert selection.main()["top_k"] == 1
    winner = selection.main()
    alias = client.get_model_version_by_alias(selection.REGISTRY, "champion")
    assert alias.run_id == winner["run_id"]
    assert str(alias.version) == winner["version"] == "2"


def test_no_eligible_candidate(tmp_path, monkeypatch):
    output = tmp_path / "evaluation_results" / "cloudflare"
    monkeypatch.setattr(selection.evaluate_rag, "RESULTS_DIR", output)
    rejected = selection.evaluate_rag.GateRejected("below threshold")
    monkeypatch.setattr(selection.evaluate_rag, "main", Mock(side_effect=rejected))
    with pytest.raises(selection.evaluate_rag.GateRejected, match="No eligible"):
        selection.main()
    assert output.is_dir()
    assert not (output / "champion.json").exists()
