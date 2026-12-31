# Enterprise RAG System — LLM, RAG & DevOps

Projet académique d'intelligence artificielle et de DevOps réalisé dans
le cadre des études à l'EMSI.

[Pipeline GitHub Actions](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions) · [Installation](#installation-locale) · [Résultats](#résultats-historiques-du-25-décembre-2026)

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
- Génération de réponses avec Cloudflare Workers AI et Llama 3.3 70B.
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
    RAG --> LLM[Cloudflare Workers AI]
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
| Intelligence artificielle | LangChain, Cloudflare Workers AI, Llama 3.3 70B |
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

[Guide des fichiers, tests et résultats MLflow](docs/Guide-projet.md) · [Pipeline validé nº 17](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions/runs/51869909622)

```text
Enterprise-RAG-System/
|-- docs/
|   |-- Guide-projet.md
|   |-- archives/
|-- app.py
|-- api.py
|-- config.py
|-- document_processor.py
|-- rag_pipeline.py
|-- evaluate_rag.py
|-- select_champion.py
|-- registry_report.py
|-- web/index.html
|-- .vscode/tasks.json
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
|-- scripts/experiences_tp.py
|-- scripts/sonar_local.py
|-- scripts/versions.py
|-- tests/
|-- evaluation_data/
|-- performance_tests/
|-- monitoring/
|   |-- prometheus.yml
|   |-- prometheus.windows-local.yml
|   |-- alerts.yml
|   |-- azure.yml
|   |-- grafana/
|   |-- panels/production.json
|   |-- start-azure.ps1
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

### Configurer Cloudflare Workers AI

Créer un fichier .env à partir de .env.example et renseigner
les identifiants Workers AI. Le moteur MiniLM reste local. Les questions et les passages retenus sont transmis à Cloudflare pour générer les réponses et les évaluer. Utiliser uniquement des documents autorisés.

```env
CLOUDFLARE_ACCOUNT_ID=votre_identifiant_de_compte
CLOUDFLARE_API_TOKEN=votre_jeton_workers_ai
CLOUDFLARE_MODEL=@cf/meta/llama-3.3-70b-instruct-fp8-fast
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

Un navigateur demandant du HTML sur `/` reçoit la page de questions-réponses pour le PDF de référence. Les clients JSON conservent les métadonnées FastAPI. Streamlit reste disponible séparément pour importer des documents.

## Tests et qualité

Sous Windows, ouvrir ce dossier dans VS Code et démarrer Docker Desktop. **Ctrl + Maj + B** lance la [validation complète](docs/Guide-projet.md) avec Ruff, Black, Pytest puis SonarQube temporaire.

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
python select_champion.py
```

RAGAS permet notamment de mesurer :

- Faithfulness : fidélité des réponses au contexte.
- Answer relevancy : pertinence des réponses aux questions.

### Sélection du champion dans MLflow

Un seul LLM, Llama 3.3 70B sur Cloudflare Workers AI, est utilisé pour générer et juger les réponses. Deux configurations sont comparées sur les quatre mêmes questions. Elles récupèrent respectivement quatre passages et un passage au maximum. Si le PDF produit un seul passage, les contextes peuvent être identiques.

Chaque candidat doit atteindre 0,80 sur chaque moyenne. Le meilleur total fidélité + pertinence gagne. À égalité, la fidélité départage les candidats, puis le réglage champion précédent est privilégié si le registre le connaît. Sinon le premier réglage admissible gagne. Une erreur technique interrompt le job. Si aucun candidat ne passe, aucune nouvelle version ne reçoit le titre de champion.

La version MLflow référence les rapports de la configuration retenue. Elle ne contient pas les poids du LLM distant. Le registre Enterprise-RAG-Cloudflare-Configuration porte l’alias champion dès la sélection RAGAS, avant les contrôles de performance. La CI utilise sa propre base SQLite par exécution. La sélection compare les deux candidats du run courant, sans historique partagé avec le PC. Docker reçoit le top_k gagnant via le job training.

Depuis VS Code, les tâches **TP - Comparer les configurations RAG** et **TP - MLflow local** lancent respectivement la comparaison et [MLflow](http://127.0.0.1:5000). Le dossier Python ne doit pas porter le nom mlflow, qui masquerait la bibliothèque.

| Élément | Emplacement |
|---|---|
| Expériences locales | `mlflow.db` et dossier `mlruns/` |
| Anciens artefacts du serveur local | `mlartifacts/` |
| Résultats par configuration | `evaluation_results/cloudflare/k4/` et `evaluation_results/cloudflare/k1/` |
| Sélection du run | `evaluation_results/cloudflare/champion.json` |
| Base CI et rapports | Artefact GitHub `ragas-mlflow-reports` |

### Artefacts du pipeline validé

Le [pipeline nº 17](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions/runs/51869909622) du commit 9ff53da a validé les six jobs en 14 min 48 s. Dans Summary, ouvrir Artifacts. GitHub conserve les rapports 14 jours et l’image un jour.

| Artefact | Contenu |
|---|---|
| ci-test-reports | Couverture et résultats Pytest |
| sonar-analysis-reports | Mesures SonarQube et rapports XML |
| ragas-mlflow-reports | Mesures RAGAS, réponses et base MLflow |
| enterprise-rag-performance-reports | Rapports HTML, JTL et compteurs de cache |
| validated-image | Image Docker testée, transférée au job deploy |

GitHub Actions orchestre les jobs. Le projet ne dépend pas de n8n.

Les scores constituent des mesures sur le jeu de données
d'évaluation et ne garantissent pas une absence totale d'erreurs.

## Docker et monitoring

Depuis le dépôt, avec Docker Desktop démarré et le fichier `.env` configuré, choisir un seul des deux modes pour éviter les conflits de ports.

**Application et supervision dans Docker**. Libérer les ports 8000 et 8501 si les serveurs Python locaux les utilisent. Construire l’image Cloudflare avant de démarrer les services pour éviter de réutiliser une ancienne image Groq.

```powershell
Remove-Item Env:PROMETHEUS_CONFIG -ErrorAction SilentlyContinue
docker compose build api
if ($LASTEXITCODE -ne 0) { throw "Échec de la construction Docker" }
docker compose up -d
```

**Application sous Windows et supervision dans Docker**. Lorsque FastAPI est déjà lancé sur le port 8000 de Windows, utiliser la cible `host.docker.internal` sans démarrer une seconde API.

```powershell
$env:PROMETHEUS_CONFIG = "prometheus.windows-local.yml"
docker compose up -d --no-deps prometheus grafana
```

Vérifier [la santé de l’API](http://127.0.0.1:8000/health) et la cible `enterprise-rag-api` dans [Prometheus](http://127.0.0.1:9090/targets).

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
- Dans **Actions → Enterprise RAG CI-CD → Run workflow**, choisir `main` et laisser `deploy` décoché pour tester jusqu'à JMeter. Les étapes RAG consomment le quota Cloudflare.
- **Chaque push sur main déploie automatiquement** si tous les contrôles passent. Un lancement manuel sur main avec `deploy` coché produit le même effet.
- Le job `training` compare deux configurations du RAG sur le PDF de référence et enregistre les paramètres et scores dans MLflow. Fidélité et pertinence doivent chacune atteindre 0,80. Le LLM externe conserve ses poids.
- JMeter teste /health (500 requêtes) puis POST /query (20 utilisateurs, montée en 5 s, 10 boucles, 200 requêtes sur la même question). Pour chaque rapport, P95 ≤ 500 ms et erreurs ≤ 1 %. Sur /query, 2 erreurs sont tolérées, 3 bloquent le déploiement. Vérifier le quota Cloudflare avant le lancement. Le scénario démarre à froid. Sur le PDF fixe de cette API, les requêtes identiques simultanées partagent une génération. Chaque processus conserve jusqu'à 128 réponses pendant 60 secondes, sans mémoriser les exceptions ni les réponses vides. Ce test mesure le trafic répétitif, pas la capacité à générer 200 réponses indépendantes. Le fichier query-metrics.txt distingue les générations (inference), les attentes partagées (shared) et les réponses réutilisées (hit). RAGAS évalue séparément quatre questions sans ce cache.
- Avant la connexion à Azure, le pipeline compare l'identifiant de l'image Docker reçue avec celui de l'image testée par JMeter. Les contrôles après déploiement vérifient /health, /metrics et /query. Le workflow vérifie aussi le modèle annoncé par /health et la suppression de la règle IP temporaire, même après un échec des tests. Un échec après publication est signalé sans retour automatique à la version précédente.

Dans **Settings → Secrets and variables → Actions**, vérifier `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `ACR_PUSH_PASSWORD` et `ACR_PULL_PASSWORD`. Vérifier aussi la fédération OIDC sur main, le groupe, le registre et l'application du job deploy. La limite de dépenses et la règle IP student-access doivent rester actives.

Les artefacts contiennent les rapports Pytest, Sonar, RAGAS/MLflow et JMeter (14 jours), ainsi que l'image validée (1 jour). Pour démontrer le blocage, tester une assertion fausse sur une branche en pull request puis la corriger avant fusion.

### Surveillance Azure depuis VS Code

Avec Docker Desktop et Azure CLI connectés, exécuter depuis la racine du dépôt :

```powershell
.\monitoring\start-azure.ps1
```

Le script récupère le nom de domaine, démarre uniquement Prometheus et Grafana et attend la première collecte HTTPS réussie. Il conserve les restrictions réseau Azure. Une erreur HTTP 403 signifie que la collecte est refusée. Vérifier la règle student-access et l’adresse de sortie de Docker. Une alerte RagUnavailable indique un échec de collecte, qui peut aussi venir du réseau.

Vérifier [Targets](http://localhost:9090/targets) et [Alerts](http://localhost:9090/alerts). La collecte toutes les 15 secondes peut maintenir une instance Azure active. Les alertes couvrent l'indisponibilité pendant 1 minute, le P95 de /query supérieur à 500 ms et les erreurs 5xx au-dessus de 5 % pendant 2 minutes. Aucun canal de notification externe n'est configuré.

Le [tableau de bord Grafana](http://localhost:3000/d/enterprise-rag-live) et sa source Enterprise RAG Metrics sont chargés automatiquement. Les panneaux de latence nécessitent du trafic sur /query. Pour suspendre la collecte, utiliser `docker compose stop prometheus grafana`. Pour revenir en local, lancer `docker compose up -d` sans variable PROMETHEUS_CONFIG.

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

## Résultats des 25 et 26 décembre 2026

| Exécution | Observation | Décision |
|---|---|---|
| [12](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions/runs/51852022439) | 170 erreurs sur 200 requêtes | Déploiement bloqué par JMeter |
| [13](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions/runs/51853990571) | 6 jobs réussis en 16 min 22 s | Image publiée sur Azure |
| [14](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions/runs/51859687022) | Contrôles logiciels réussis, quota Groq épuisé (HTTP 429) | Exécution interrompue avant JMeter |
| 15 | Échec de training | Déploiement bloqué |
| 16 | Première migration Cloudflare, dossier parent manquant | Correction de la création des dossiers |
| [17](https://github.com/ayatilsaghani/Enterprise-RAG-System/actions/runs/51869909622) | Les six jobs passent | Azure sert Llama 3.3 70B et k=4 |

Le nº 17 atteint 96,9 % de couverture SonarQube. Sur quatre questions, k=4 et k=1 obtiennent chacun 100 % de fidélité et 98,36 % de pertinence. JMeter mesure un P95 de 2 ms sur 500 appels de santé et de 4 ms sur 200 questions identiques sans erreur. Sur ces dernières, 196 réponses viennent du cache et trois requêtes partagent la seule inférence.

La copie de travail ajoute registry_report.py aux modules analysés. Pytest valide 76 tests et couvre 495 lignes sur 516 (95,93 %). Dans [MLflow local](http://127.0.0.1:5000/#/models/Enterprise-RAG-Cloudflare-Configuration), la description compare les versions et rappelle le statut historique de Groq. La tâche VS Code **TP - Qualité complète** enchaîne Ruff, Black, Pytest et SonarQube temporaire.

### Reproduire les expériences sans consommer de quota

Depuis VS Code, choisir **Terminal → Exécuter la tâche → TP - Expériences de blocage hors ligne** ou utiliser la commande suivante.

```powershell
python scripts/experiences_tp.py
```

Le script utilise des fichiers temporaires pour tester Ruff, Black et Pytest. Il soumet aussi des rapports synthétiques aux validateurs SonarQube et JMeter. Le code de sortie 1 est attendu pour un cas rejeté. Le script complet réussit uniquement si chaque décision correspond à la règle. Il ne lance aucun déploiement.

Avant une nouvelle évaluation, vérifier le quota Cloudflare. Après livraison, contrôler le modèle et top_k sur /health, puis tester la page HTML depuis une adresse autorisée.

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
