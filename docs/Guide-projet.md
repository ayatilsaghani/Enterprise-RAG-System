# Enterprise RAG dans VS Code

## Contrôler la qualité en une commande

Ouvrir le dossier **Enterprise-RAG-System** sous Windows, démarrer Docker Desktop et appuyer sur **Ctrl + Maj + B**. La tâche **TP - Qualité complète** enchaîne ces contrôles et s'arrête au premier échec.

| Étape | Résultat attendu |
|---|---|
| Ruff | Aucune erreur de lint |
| Black | Aucun fichier à reformater |
| Pytest | Tests réussis et couverture d'au moins 80 % |
| SonarQube | Quality Gate validé, couverture ≥ 80 %, duplication ≤ 3 %, zéro bug et zéro vulnérabilité |

À l'enregistrement manuel d'un fichier Python, Ruff applique ses corrections automatiques et Black formate le fichier. Relire le diff avant de publier. Les tâches de contrôle vérifient les fichiers sans les réécrire.

[scripts/sonar_local.py](../scripts/sonar_local.py) utilise les rapports XML Pytest et le scanner pysonar du venv. Il démarre un conteneur temporaire sur un port local libre, lance l'analyse selon [sonar-project.properties](../sonar-project.properties) et réutilise le validateur de GitHub Actions. Le fichier **sonar-measures.json** à la racine conserve les dernières mesures récupérées. Vérifier aussi le statut final de la tâche. Le serveur permanent sur le port 9000 ne reçoit pas cette analyse. La validation locale ne lance ni Cloudflare ni le déploiement Azure.

Ouvrir le dossier **Enterprise-RAG-System**. Dans **Terminal → Exécuter la tâche**, choisir **TP - Validation locale** pour exécuter Ruff, Black et Pytest. Pour consulter les résultats existants, ouvrir **TP - MLflow local** si le serveur est arrêté. La tâche de comparaison relance les appels Cloudflare et consomme du quota.

## Parcours d'une question

1. [web/index.html](../web/index.html) affiche le formulaire servi par [api.py](../api.py). FastAPI gère la santé, les métriques, les questions, le cache et le regroupement des requêtes simultanées. [app.py](../app.py) fournit une interface Streamlit séparée pour les PDF importés.
2. [document_processor.py](../document_processor.py) sauvegarde, lit et découpe les PDF. [config.py](../config.py) centralise les paramètres et le prompt.
3. [rag_pipeline.py](../rag_pipeline.py) prépare les embeddings, recherche les passages avec Chroma et appelle Cloudflare Workers AI. Le paramètre top_k limite le nombre de passages récupérés.
4. [evaluation_data/Document_Test_RAG.pdf](../evaluation_data/Document_Test_RAG.pdf) sert de référence pour l'évaluation et la démonstration Docker.

## MLflow et RAGAS

registry_report.py met à jour la description dans MLflow après la sélection. scripts/versions.py propose une vue locale facultative sur le port 5055.

À chaque exécution de select_champion.py, les candidats admissibles sont classés selon la moyenne de la fidélité et de la pertinence, puis la fidélité. À égalité complète, le réglage du champion précédent est privilégié si le registre le connaît. Sinon, le premier candidat admissible l'emporte. L'alias unique pointe vers la nouvelle version gagnante. Sans candidat admissible, le pipeline s'arrête et l'alias existant reste inchangé.

Le registre historique Enterprise-RAG-Configuration reste consultable hors compétition. Seul Enterprise-RAG-Cloudflare-Configuration participe aux nouvelles sélections. Modifier manuellement une métrique ne déclenche aucune évaluation. Le registre local et la base temporaire de chaque exécution GitHub sont indépendants.

Dans **Model registry → Enterprise-RAG-Cloudflare-Configuration**, sélectionner les deux versions de la même évaluation et cliquer sur **Compare**. Chaque configuration admissible possède une version avec le tag retriever_top_k. Seule la gagnante reçoit l'alias champion. En cas de rejet d'un candidat, consulter **Runs** pour retrouver sa tentative.

[evaluate_rag.py](../evaluate_rag.py) calcule la fidélité et la pertinence sur quatre questions. [select_champion.py](../select_champion.py) compare les candidats du run courant, vérifie les seuils de 0,80 sur les deux métriques et attribue l'alias champion. Un échec de tous les candidats bloque la suite.

Dans [MLflow local](http://127.0.0.1:5000), choisir **Model training → Experiments → Enterprise-RAG-Cloudflare → Runs**. Comparer les lignes k=1 et k=4. Ouvrir une ligne puis **Artifacts** pour consulter ses fichiers. Dans **Model registry**, ouvrir **Enterprise-RAG-Cloudflare-Configuration** pour vérifier l'alias.

| Run GitHub 17 | Fidélité | Pertinence | Décision |
|---|---:|---:|---|
| k=4 | 100 % | 98,36 % | Premier à égalité, champion |
| k=1 | 100 % | 98,36 % | Admissible |

Un seul LLM distant, Llama 3.3 70B, a été évalué avec deux réglages. Le registre référence la configuration et ses rapports. Les poids restent chez Cloudflare. Une égalité sur quatre exemples ne démontre aucune supériorité générale.

La base locale mlflow.db contient les métadonnées. Les répertoires mlruns/ et mlartifacts/ servent au stockage local. Dans evaluation_results/cloudflare/, consulter k1/ et k4/ pour les scores, échantillons et CSV, puis champion.json pour le choix final. Les anciens résultats à la racine de evaluation_results/ sont historiques. Chaque exécution GitHub dispose de sa propre base.

## Tests dans tests/

Avec l'extension Python de VS Code, ouvrir la vue **Test** (icône éprouvette) pour exécuter un fichier ou un seul cas. Le fichier .vscode/settings.json active la découverte Pytest dans tests/ et masque les caches dans l'explorateur.

| Fichier | Ce que vérifie Pytest |
|---|---|
| test_api.py | Accueil HTML, santé, erreurs, métriques, cache et requêtes répétées |
| test_app.py | Session Streamlit, fichiers, questions et historique |
| test_config.py | Taille des passages, chevauchement, top_k et prompt |
| test_document_processor.py | Chargement simple, multiple, vide et erreurs de PDF |
| test_rag_pipeline.py | Chaîne RAG, formatage du contexte, client Workers AI et erreurs |
| test_evaluate_rag.py | Évaluation complète, seuils, données manquantes et arrondis |
| test_champion.py | Registre, sélection et absence de candidat admissible |
| test_pipeline.py | Dépendances des jobs, syntaxe Bash, image et restrictions de déploiement |
| test_performance_gate.py | Acceptation et rejet des mesures JMeter |
| test_sonar_gate.py | Seuils SonarQube |

Les tests comprennent des contrôles unitaires et de configuration. L'évaluation réelle du LLM se déroule dans training. Pour isoler un problème de sélection, exécuter `python -m pytest tests/test_champion.py -v` dans le terminal avec le venv actif. pytest-report.xml détaille les cas. coverage.xml alimente SonarQube. Le seuil de couverture de 80 % porte sur les huit modules Python déclarés.

## Livraison et performances

- [.github/workflows/ci.yml](../.github/workflows/ci.yml) orchestre quality et tests en parallèle, puis sonarqube, training, performance et deploy sur main. [.vscode/tasks.json](../.vscode/tasks.json) fournit les tâches Windows.
- [sonar-project.properties](../sonar-project.properties) déclare les sources, tests et rapports. performance_tests/validate_sonar.py vérifie les mesures globales. Le serveur éphémère ne conserve aucun historique entre deux exécutions.
- performance_tests/health_load_test.jmx et query_load_test.jmx exercent respectivement la santé et les questions. validate_jmeter.py contrôle les volumes, les erreurs et la latence. Le run 17 a traité 500 appels de santé et 200 questions identiques sans erreur. Le P95 de 4 ms sur les questions reflète surtout 196 réponses en cache, trois partagées et une inférence. Prévoir des questions variées pour mesurer le LLM.
- scripts/experiences_tp.py simule des contrôles réussis et bloqués hors ligne. Ces scénarios sont distincts des mesures réelles.
- Dockerfile construit l'image de l'API. docker-compose.yml assemble les services locaux. Le pipeline réutilise l'image testée pour Azure.

## Supervision dans monitoring/

| Fichier | Fonction |
|---|---|
| prometheus.yml | Collecte locale de l'API Docker et de Prometheus |
| azure.yml | Collecte à partir du fichier de cibles Azure |
| start-azure.ps1 | Prépare azure-targets.json et lance la supervision Azure |
| alerts.yml | Indisponibilité, P95 supérieur à 500 ms et erreurs serveur au-dessus de 5 % |
| grafana/datasources/rag.yml | Connexion Grafana à Prometheus |
| grafana/dashboards/rag.yml | Chargement du dossier de tableaux de bord |
| panels/production.json | Tableau de production actif, trafic, latence, erreurs, mémoire et alertes |

Vérifier la cible dans [Prometheus](http://localhost:9090/targets), puis le tableau Enterprise RAG dans [Grafana](http://localhost:3000). Les alertes surveillent le service en fonctionnement. Les contrôles bloquants s'exécutent dans GitHub Actions. Aucun workflow n8n ne figure dans le dépôt.

## Dépendances et fichiers locaux

- requirements.txt inclut requirements-runtime.txt pour l'application. requirements-dev.txt fournit les outils de qualité et de test. requirements-evaluation.txt fournit les dépendances d'évaluation. Les instantanés locaux requirements-before-*.txt et requirements-lock.txt restent hors Git.
- .env.example indique les variables à remplir dans .env. Garder ce dernier privé. .gitignore exclut les données locales du dépôt et .dockerignore limite le contexte de construction.
- .venv/ contient l'environnement Python. chroma_db/ stocke l'index et tmp_uploads/ les fichiers temporaires. Les caches Python, Pytest et Ruff, .scannerwork/, .coverage et les journaux sont générés localement.
- README.md contient les instructions d'installation. docs/archives/ conserve ci-backup.yml et grafana-dashboard.json en dehors des répertoires actifs.

## Preuves de la démonstration

Dans [Actions nº 17 → Summary → Artifacts](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions/runs/51869909622), retrouver ci-test-reports, sonar-analysis-reports, ragas-mlflow-reports, enterprise-rag-performance-reports et validated-image pendant leur durée de conservation. Les quatre archives de rapports ont été copiées dans le dossier voisin Rapports-17 avec Synthese.md.

Dans le dossier parent, `Archives-rapports/` conserve `Rapports-13/`, `Rapports-14/`, `Soutenance/` et les anciens ZIP. Les supports de la version Cloudflare sont dans `Soutenance-17/`. Les chiffres du pipeline nº 17 se trouvent dans `Rapports-17/Synthese.md`. Le ZIP complet des livrables est `Soutenance-17-complete.zip`.
