"""Publish the RAGAS comparison inside the native MLflow model page."""

REGISTRY = "Enterprise-RAG-Cloudflare-Configuration"
LEGACY = "Enterprise-RAG-Configuration"
TITLE = "### Comparaison RAGAS"
END = "_La moyenne donne le même poids à la fidélité et à la pertinence._"


def percent(value):
    return "—" if value is None else f"{value:.2%}".replace(".", ",")


def refresh(client):
    model = client.get_registered_model(REGISTRY)
    champion = str(model.aliases.get("champion"))
    active, history = [], []
    count = None
    for name in (REGISTRY, LEGACY):
        page = client.search_model_versions(f"name='{name}'")
        while True:
            for version in page:
                run = client.get_run(version.run_id).data
                k = version.tags.get(
                    "retriever_top_k", run.params.get("retriever_top_k")
                )
                f = run.metrics.get("faithfulness")
                r = run.metrics.get("answer_relevancy")
                avg = None if None in (f, r) else (f + r) / 2
                label = "Historique" if name == LEGACY else "Candidat"
                if name == REGISTRY and str(version.version) == champion:
                    label = "🏆 **Champion**"
                    count = run.params.get("number_of_questions")
                provider = "Groq" if name == LEGACY else "Cloudflare"
                text = (
                    f"Version {version.version} · {label}　 ·　{provider}　 ·　`k={k}`"
                    f"　 ·　**{percent(avg)} de moyenne**\n\n"
                    f"Fidélité **{percent(f)}**　 ·　Pertinence **{percent(r)}**"
                )
                if name == LEGACY:
                    history.append(text)
                else:
                    active.append((str(version.version) != champion, f, r, text))
                desc = version.description or ""
                if desc.startswith(("RAGAS - k=", "RAGAS · k=")):
                    client.update_model_version(
                        name,
                        version.version,
                        description=f"RAGAS · k={k} · Moyenne {percent(avg)} · "
                        f"Fidélité {percent(f)} · Pertinence {percent(r)}",
                    )
            if not page.token:
                break
            page = client.search_model_versions(f"name='{name}'", page_token=page.token)
    active.sort(key=lambda item: item[0])
    lines = [TITLE]
    if active:
        lines.append(active[0][3])
        if count:
            lines.append(
                f"Sur **{count} questions** portant sur Nova Atlas Technologies, "
                "Llama 3.3 70B répond à partir des passages du PDF. "
                "Le paramètre `k` limite le nombre de passages consultés."
            )
        lines.extend(item[3] for item in active[1:])
        if len(active) == 2 and active[0][1:3] == active[1][1:3]:
            lines.append(
                "**Pourquoi ce choix ?** Les deux réglages obtiennent les mêmes "
                "scores. À égalité, le système conserve le réglage champion connu "
                "ou choisit le premier évalué lors de la sélection initiale."
            )
    if history:
        lines.extend(["---", "**Ancien registre · hors sélection**", *history])
    lines.extend(
        [
            "---",
            (
                "**Sélection automatique** — Chaque score doit atteindre 80 %. "
                "La meilleure moyenne l’emporte. À moyenne égale, la fidélité départage les candidats."
            ),
            END,
        ]
    )
    old = (model.description or "").replace("_Fin du comparatif automatique._", END)
    before, _, rest = old.partition(TITLE)
    if END in rest:
        old = before + rest.partition(END)[2]
    lines.append(old.strip())
    client.update_registered_model(REGISTRY, description="\n\n".join(lines).strip())


if __name__ == "__main__":
    from mlflow import MlflowClient

    refresh(MlflowClient(tracking_uri="sqlite:///mlflow.db"))
