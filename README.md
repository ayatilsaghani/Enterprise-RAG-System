# Enterprise RAG System — LLM, RAG & DevOps

Projet académique d'intelligence artificielle et de DevOps réalisé dans
le cadre des études à l'EMSI.

## Présentation

Enterprise RAG System est une application de questions-réponses
sur des documents PDF utilisant la génération augmentée par
récupération (Retrieval-Augmented Generation).

Le système recherche les informations pertinentes dans les documents,
génère une réponse à partir du contexte récupéré et fournit les
références aux fichiers et aux pages sources.

## Fonctionnalités

- Importation et traitement de documents PDF.
- Découpage, vectorisation et indexation des documents.
- Recherche sémantique avec ChromaDB.
- Génération de réponses avec Groq et GPT-OSS-20B.
- Citations des documents sources.
- Interface utilisateur Streamlit.
- API REST avec FastAPI.
- Évaluation de la qualité des réponses RAG.
- Tests automatisés et tests de performance.
- Monitoring et déploiement CI/CD.

## Architecture

```mermaid
flowchart TD
    U[Utilisateur] --> UI[Streamlit]
    UI --> RAG[Pipeline RAG]
    API[FastAPI] --> RAG
    PDF[Documents PDF] --> DP[Document Processor]
    DP --> EMB[Embeddings]
    EMB --> DB[ChromaDB]
    RAG --> DB
    RAG --> LLM[Groq LLM]
    RAG --> RES[Reponse et sources]
    RAG -. Evaluation .-> RAGAS[RAGAS]
    RAGAS --> ML[MLflow]
    API --> PROM[Prometheus]
    PROM --> GRAF[Grafana]
```

## Technologies

| Domaine | Technologies |
|---|---|
| Langage | Python 3.11 |
| Interface | Streamlit |
| API REST | FastAPI |
| Intelligence artificielle | LangChain, Groq, GPT-OSS-20B |
| Embeddings | HuggingFace, Sentence Transformers |
| Base vectorielle | ChromaDB |
| Tests | Pytest, Coverage |
| Qualité du code | Ruff, Black, SonarQube |
| Évaluation RAG | RAGAS, MLflow |
| Conteneurisation | Docker, Docker Compose |
| Performance | Apache JMeter |
| Monitoring | Prometheus, Grafana |
| CI/CD | GitHub Actions |
| Cloud | Microsoft Azure |

## Structure du projet

```text
Enterprise-RAG-System/
|-- app.py
|-- api.py
|-- config.py
|-- document_processor.py
|-- rag_pipeline.py
|-- evaluate_rag.py
|-- requirements.txt
|-- requirements-runtime.txt
|-- requirements-dev.txt
|-- requirements-evaluation.txt
|-- Dockerfile
|-- docker-compose.yml
|-- sonar-project.properties
|-- .env.example
|-- .dockerignore
|-- .gitignore
|-- .github/
|   |-- workflows/
|       |-- ci.yml
|-- tests/
|-- evaluation_data/
|-- performance_tests/
|-- monitoring/
|   |-- prometheus.yml
|   |-- grafana-dashboard.json
|-- README.md
```

## Installation locale

### Cloner le dépôt

```powershell
git clone https://github.com/ayatilsaghani/Enterprise-RAG-System.git
cd Enterprise-RAG-System
```

### Créer un environnement virtuel

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Installer les dépendances

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configurer Groq

Créer un fichier .env à partir de .env.example et renseigner
une clé API Groq personnelle.

```env
GROQ_API_KEY=votre_cle_api
GROQ_MODEL=openai/gpt-oss-20b
```

Les véritables clés API ne doivent jamais être publiées sur GitHub.

## Exécution de l'interface

```powershell
python -m streamlit run app.py
```

Adresse locale : http://localhost:8501

## Exécution de l'API REST

```powershell
python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

| Endpoint | Méthode | Description |
|---|---|---|
| /health | GET | Vérification de la disponibilité |
| /query | POST | Question-réponse RAG |
| /metrics | GET | Métriques de monitoring |

## Tests et qualité

Installer les dépendances de développement :

```powershell
python -m pip install -r requirements-dev.txt -r requirements-evaluation.txt
```

Lancer les vérifications :

```powershell
python -m ruff check .
python -m black --check .
python -m pytest tests -v
```

Le pipeline GitHub Actions exécute également les tests de couverture
avec un seuil minimal de 80 %, ainsi que l'analyse SonarQube.

## Évaluation du système RAG

```powershell
python -m pip install -r requirements-evaluation.txt
python evaluate_rag.py
```

RAGAS permet notamment de mesurer :

- Faithfulness : fidélité des réponses au contexte.
- Answer relevancy : pertinence des réponses aux questions.

MLflow assure le suivi des expériences et des résultats.

Les scores constituent des mesures sur le jeu de données
d'évaluation et ne garantissent pas une absence totale d'erreurs.

## Docker et monitoring

```powershell
docker compose up -d
```

L'environnement Docker Compose permet d'exécuter les services
configurés localement.

Prometheus collecte les métriques et Grafana permet de visualiser
les performances, les requêtes et les erreurs de l'API.

Les scénarios JMeter sont disponibles dans performance_tests/.

## Pipeline CI/CD

```mermaid
flowchart LR
    quality --> sonarqube
    tests --> sonarqube
    sonarqube --> training
    training --> performance
    performance --> deploy
```

Dans VS Code, ouvrir le dossier Enterprise-RAG-System et utiliser **Terminal → Exécuter la tâche → TP - Validation locale**. Cette tâche Windows lance Ruff, Black et Pytest depuis .venv. Les rapports sont coverage.xml et pytest-report.xml.

Le workflow unique `.github/workflows/ci.yml` remplace les anciens workflows indépendants.

- Une pull request vers `main` exécute Ruff, Black, Pytest (couverture minimale de 80 %) et SonarQube éphémère. Son historique est perdu après chaque exécution. En complément du Quality Gate natif, le pipeline vérifie les mesures du projet entier (couverture ≥ 80 %, duplication ≤ 3 %, zéro bug et zéro vulnérabilité). Ce périmètre diffère du nouveau code demandé page 17 du TP. Un serveur persistant avec une analyse de référence est nécessaire pour suivre les différences entre versions dans cette architecture.
- Dans **Actions → Enterprise RAG CI-CD → Run workflow**, choisir `main` et laisser `deploy` décoché pour tester jusqu'à JMeter. Les étapes RAG consomment le quota Groq.
- **Chaque push sur main déploie automatiquement** si tous les contrôles passent. Un lancement manuel sur main avec `deploy` coché produit le même effet.
- Le job `training` évalue le RAG sur le PDF de référence et enregistre les paramètres et scores dans MLflow. Fidélité et pertinence doivent chacune atteindre 0,80. Le LLM externe conserve ses poids.
- JMeter teste /health (500 requêtes) puis POST /query (20 utilisateurs, montée en 5 s, 10 boucles, 200 requêtes sur la même question). Pour chaque rapport, P95 ≤ 500 ms et erreurs ≤ 1 %. Sur /query, 2 erreurs sont tolérées, 3 bloquent le déploiement. Vérifier le quota Groq avant le lancement. Le scénario démarre à froid. Sur le PDF fixe de cette API, les requêtes identiques simultanées partagent une génération. Chaque processus conserve jusqu'à 128 réponses pendant 60 secondes, sans mémoriser les exceptions ni les réponses vides. Ce test mesure le trafic répétitif, pas la capacité à générer 200 réponses indépendantes. Le fichier query-metrics.txt distingue les générations (inference), les attentes partagées (shared) et les réponses réutilisées (hit). RAGAS évalue séparément quatre questions sans ce cache.
- Avant la connexion à Azure, le pipeline compare l'identifiant de l'image Docker reçue avec celui de l'image testée par JMeter. Les contrôles après déploiement vérifient /health, /metrics et /query. Le workflow vérifie aussi le modèle annoncé par /health et la suppression de la règle IP temporaire, même après un échec des tests. Un échec après publication est signalé sans retour automatique à la version précédente.

Dans **Settings → Secrets and variables → Actions**, vérifier `GROQ_API_KEY`, `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `ACR_PUSH_PASSWORD` et `ACR_PULL_PASSWORD`. Vérifier aussi la fédération OIDC sur main, le groupe, le registre et l'application du job deploy. La limite de dépenses et la règle IP student-access doivent rester actives.

Les artefacts contiennent les rapports Pytest, Sonar, RAGAS/MLflow et JMeter (14 jours), ainsi que l'image validée (1 jour). Pour démontrer le blocage, tester une assertion fausse sur une branche en pull request puis la corriger avant fusion.

### Surveillance Azure depuis VS Code

Par défaut, Prometheus surveille l'API locale. Depuis une IP autorisée et une session Azure CLI connectée, lancer dans PowerShell à la racine du dépôt :

```powershell
$fqdn = az containerapp show -g rg-enterprise-rag -n enterprise-rag-api --query properties.configuration.ingress.fqdn -o tsv
if (!$fqdn) { throw "Hôte Azure introuvable" }
ConvertTo-Json -InputObject @(@{targets=@($fqdn)}) -Depth 4 | Set-Content monitoring/azure-targets.json -Encoding ascii
$env:PROMETHEUS_CONFIG = "azure.yml"
docker compose up -d --no-deps prometheus grafana
```

Vérifier [Targets](http://localhost:9090/targets) et [Alerts](http://localhost:9090/alerts). La collecte toutes les 15 secondes peut maintenir une instance Azure active. Les alertes couvrent l'indisponibilité pendant 1 minute, le P95 de /query supérieur à 500 ms et les erreurs 5xx au-dessus de 5 % pendant 2 minutes. Aucun canal de notification externe n'est configuré.

Dans [Grafana](http://localhost:3000), utiliser la source Prometheus `http://prometheus:9090` et importer `monitoring/grafana-dashboard.json` en associant cette source. Pour revenir en local, exécuter `Remove-Item Env:PROMETHEUS_CONFIG` puis `docker compose up -d`.

## Déploiement Azure

L'API est déployée avec les services suivants :

- Azure for Students.
- Azure Container Registry Basic.
- Azure Container Apps, profil Consumption.
- Région Germany West Central.
- Authentification GitHub Actions OIDC.
- Jetons ACR limités au dépôt Docker.
- Accès HTTPS avec restriction par adresse IP.
- Mise à l'échelle de zéro à une instance.

Azure Container Apps a été choisi en remplacement
d'Azure App Service en raison des quotas de l'abonnement étudiant.

L'interface Streamlit et le monitoring restent exécutés localement.

Les jetons ACR doivent être renouvelés avant leur expiration.
La consommation Azure doit être surveillée et la limite de dépenses
de l'abonnement étudiant doit rester activée.

## Résultats historiques avant unification du pipeline

Les archives locales précédentes donnent un P95 de 59 ms sur 500 requêtes /health et de 407 ms sur seulement 5 requêtes /query. Les 4 questions RAGAS ont obtenu une fidélité de 1,00 et une pertinence moyenne de 0,838. Ces résultats ne valident pas le nouveau scénario de 200 requêtes.

| Vérification | Résultat |
|---|---|
| Tests automatisés | Réussis |
| Qualité du code | Validée |
| Évaluation RAG | Exécutée |
| Construction Docker | Réussie |
| Tests JMeter | Réussis |
| GitHub Actions CI/CD | Success - Run #8 |
| Durée du pipeline final | 12 min 36 s |
| Déploiement Azure | Succeeded |
| Endpoint /health | Healthy |
| Endpoint /query | Test fonctionnel réussi |

### Exemple de réponse obtenue sur Azure

Question :

Combien de collaborateurs compte Nova Atlas Technologies ?

Réponse :

Nova Atlas Technologies compte 87 collaborateurs.

Source : Document_Test_RAG.pdf, page 1.

Modèle : openai/gpt-oss-20b.

## Limites et perspectives

- Les réponses dépendent de la qualité des documents sources.
- Les mesures RAG sont réalisées sur un jeu d'évaluation limité.
- Le stockage local du conteneur Azure peut être éphémère.
- Le démarrage à froid peut augmenter le temps de réponse.
- Une authentification utilisateur complète serait nécessaire
  pour une ouverture publique en production.

## Crédits

Ce projet académique est une extension du projet original
Enterprise-RAG-System développé par AntonAzer.

Projet original :
https://github.com/AntonAzer/Enterprise-RAG-System

Les contributions académiques portent notamment sur l'API REST,
les tests automatisés, l'évaluation RAG, la conteneurisation,
le monitoring, l'intégration continue et le déploiement Azure.

Les droits et crédits du projet original sont conservés.
