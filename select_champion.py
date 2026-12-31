"""Compare retrieval settings on the same PDF, questions and Cloudflare model."""

import json
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

import evaluate_rag
from registry_report import REGISTRY, refresh


def promote(client, candidates):
    previous_k = None
    try:
        client.create_registered_model(REGISTRY)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
        current = client.get_registered_model(REGISTRY).aliases.get("champion")
        if current:
            previous_k = client.get_model_version(REGISTRY, current).tags.get(
                "retriever_top_k"
            )
    winner = max(
        candidates,
        key=lambda row: (
            row["faithfulness"] + row["answer_relevancy"],
            row["faithfulness"],
            str(row["top_k"]) == previous_k,
        ),
    )
    versions = {}
    for row in candidates:
        run_id = row["run_id"]
        source = client.get_run(run_id).info.artifact_uri
        version = client.create_model_version(
            REGISTRY,
            source,
            run_id=run_id,
            tags={"retriever_top_k": str(row["top_k"])},
            description=f"RAGAS · k={row['top_k']}",
        )
        versions[run_id] = str(version.version)
    selected = versions[winner["run_id"]]
    client.set_registered_model_alias(REGISTRY, "champion", selected)
    refresh(client)
    return {**winner, "version": selected}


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
    winner = promote(mlflow.MlflowClient(), passed)
    manifest.write_text(json.dumps(winner, indent=2), encoding="utf-8")
    print("Champion:", winner)
    return winner


if __name__ == "__main__":
    main()
