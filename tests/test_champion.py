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

    scores = {1: 0.95, 4: 0.81}

    def candidate(top_k, output):
        run = client.create_run(experiment)
        client.log_metric(run.info.run_id, "faithfulness", 1.0)
        client.log_metric(run.info.run_id, "answer_relevancy", scores[top_k])
        client.set_terminated(run.info.run_id)
        return {
            "top_k": top_k,
            "run_id": run.info.run_id,
            "faithfulness": 1,
            "answer_relevancy": scores[top_k],
        }

    monkeypatch.setattr(selection.evaluate_rag, "main", candidate)
    assert selection.main()["top_k"] == 1
    scores[4] = 0.95
    winner = selection.main()
    assert winner["top_k"] == 1
    alias = client.get_model_version_by_alias(selection.REGISTRY, "champion")
    assert alias.run_id == winner["run_id"]
    assert str(alias.version) == winner["version"] == "4"
    versions = client.search_model_versions(f"name='{selection.REGISTRY}'")
    assert len(versions) == 4
    assert {v.tags["retriever_top_k"] for v in versions} == {"1", "4"}
    scores[4] = 0.99
    switched = selection.main()
    assert switched["top_k"] == 4
    assert client.get_registered_model(selection.REGISTRY).aliases == {
        "champion": int(switched["version"])
    }
    scores[1] = 1.0
    assert selection.main()["top_k"] == 1
    assert client.get_registered_model(selection.REGISTRY).aliases == {"champion": 8}
    report = client.get_registered_model(selection.REGISTRY).description
    assert report.count("🏆") == 1
    assert "Version 8 · 🏆" in report
    assert "Version 5 · Candidat" in report
    assert "100,00%" in report


def test_no_eligible_candidate(tmp_path, monkeypatch):
    output = tmp_path / "evaluation_results" / "cloudflare"
    monkeypatch.setattr(selection.evaluate_rag, "RESULTS_DIR", output)
    rejected = selection.evaluate_rag.GateRejected("below threshold")
    monkeypatch.setattr(selection.evaluate_rag, "main", Mock(side_effect=rejected))
    with pytest.raises(selection.evaluate_rag.GateRejected, match="No eligible"):
        selection.main()
    assert output.is_dir()
    assert not (output / "champion.json").exists()
