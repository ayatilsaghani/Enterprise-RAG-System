"""Compare retrieval settings on the same PDF, questions and Cloudflare model."""

import json
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

import evaluate_rag

REGISTRY = "Enterprise-RAG-Cloudflare-Configuration"


def promote(client, winner):
    try:
        client.create_registered_model(REGISTRY)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    run_id = winner["run_id"]
    source = client.get_run(run_id).info.artifact_uri
    version = client.create_model_version(REGISTRY, source, run_id=run_id)
    client.set_registered_model_alias(REGISTRY, "champion", version.version)
    return str(version.version)


def main():
    root = Path(evaluate_rag.RESULTS_DIR)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "champion.json"
    manifest.unlink(missing_ok=True)
    passed = []
    for k in (4, 1):
        try:
            passed.append(evaluate_rag.main(top_k=k, output=root / f"k{k}"))
        except evaluate_rag.GateRejected as exc:
            print(f"k={k} rejected: {exc}")

    return select_and_register(passed, manifest)


def select_and_register(passed, manifest):
    if not passed:
        raise evaluate_rag.GateRejected("No eligible RAG configuration")
    winner = max(
        passed,
        key=lambda row: (
            row["faithfulness"] + row["answer_relevancy"],
            row["faithfulness"],
        ),
    )
    winner["version"] = promote(mlflow.MlflowClient(), winner)
    manifest.write_text(json.dumps(winner, indent=2), encoding="utf-8")
    print("Champion:", winner)
    return winner


if __name__ == "__main__":
    main()
