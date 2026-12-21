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
python -m pip install -r requirements-dev.txt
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
flowchart TD
    A[GitHub] --> B[Qualite du code]
    B --> C[Pytest et Coverage]
    C --> D[SonarQube]
    D --> E[RAGAS et MLflow]
    E --> F[Build Docker]
    F --> G[JMeter]
    G --> H[Azure Container Registry]
    H --> I[Azure Container Apps]
    I --> J[Smoke tests]
```

Les vérifications de qualité et la construction Docker sont
déclenchées automatiquement lors des modifications du code.

Les évaluations complètes et le déploiement Azure sont lancés
manuellement depuis GitHub Actions. Le déploiement nécessite
l'activation explicite de l'option Deploy to Azure.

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

## Résultats de validation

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