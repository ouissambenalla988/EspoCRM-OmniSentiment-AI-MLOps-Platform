# OmniSentiment — Aspect-Based Sentiment Analysis Platform

> **ENSAM S9 — Projet Expertis**
> ABSA avec DistilBERT & MLflow
> Fine-tuning sur Colab GPU → MLflow local (Python)

---

## Description

OmniSentiment extrait **tous les aspects** d'un message/review et classifie le sentiment de chaque aspect.

```
Input:  "The battery life is great but the screen is terrible"
Output: [battery life] → positive (0.95)
        [screen]       → negative (0.91)
```

**Pipeline ABSA en 2 etapes :**
1. **ATE** (Aspect Term Extraction) — DistilBERT + token classification BIO
2. **ASC** (Aspect Sentiment Classification) — DistilBERT + sentence-pair → positive/neutral/negative

---

## Architecture

```
┌─────────────────────┐                            ┌────────────────────────────┐
│  Google Colab        │    Cloudflare Tunnel       │  Votre PC (Python local)   │
│  GPU T4 (gratuit)    │ ─────────────────────────▶ │                            │
│                      │  mlflow.log_metrics()      │  Terminal 1:               │
│  1. pip install      │  mlflow.log_model()        │  mlflow server             │
│  2. Load SemEval     │  mlflow.pytorch.log_model()│  → http://localhost:5000   │
│  3. Fine-tune ATE    │                            │                            │
│  4. Fine-tune ASC    │◀── telecharger ZIP ──────  │  Terminal 2:               │
│  5. Test Amazon      │                            │  cloudflared tunnel        │
│  6. Export ZIP       │                            │  → https://xxx.trycloudflare.com │
└─────────────────────┘                            └────────────────────────────┘
```

---

## Structure du Projet

Le depot est separe en deux volets : **`services/`** (la plateforme temps reel, orchestree
par Docker Compose) et **`ml/`** (l'entrainement des modeles et le suivi MLflow).

```
├── docker-compose.yml                # Orchestration des 8 services
├── .env.example                      # Modele de configuration (copier en .env)
│
├── services/                         # ── Plateforme temps reel (Docker) ──
│   ├── producer/                     # Lit les reviews Amazon (CSV) -> Kafka
│   │   ├── producer.py
│   │   └── data/                     # Jeu de reviews envoye dans le topic
│   ├── absa-api/                     # API FastAPI d'inference ABSA
│   │   ├── app/main.py               # Endpoints /analyze, /health, /metrics
│   │   ├── app/absa_service.py       # Chargement ATE+ASC, pipeline d'inference
│   │   ├── ate/  asc/                # Poids DistilBERT fine-tunes (non versionnes)
│   │   └── wheels/                   # Wheels pour un build 100% hors-ligne
│   ├── consumer/                     # Kafka -> API ABSA -> tickets EspoCRM
│   │   └── consumer.py
│   └── monitoring/                   # Prometheus + dashboards Grafana
│       ├── prometheus/prometheus.yml
│       └── grafana/
│
└── ml/                               # ── Entrainement & MLOps ──
    ├── config/config.yaml            # Hyperparametres
    ├── notebooks/
    │   ├── ABSA_DistilBERT_MLflow.ipynb   # Notebook Colab (fine-tuning)
    │   ├── Test_ABSA.ipynb                # Tests du pipeline local
    │   └── test_ABSA_hugging_face.ipynb   # Tests via HuggingFace Hub
    ├── scripts/
    │   ├── start_mlflow_server.bat   # Demarrer MLflow (double-clic)
    │   ├── setup_tunnel.bat          # Tunnel Cloudflare (double-clic)
    │   ├── download_data_local.py    # Verifier les donnees locales
    │   └── register_from_colab.py    # Enregistrer les modeles depuis le ZIP Colab
    ├── data/
    │   ├── semeval2014/              # Donnees d'entrainement (JSON, versionnees)
    │   ├── amazon_reviews/           # Echantillon Amazon
    │   └── colab_export/             # ZIP telecharge depuis Colab
    ├── mlflow/                       # Etat local MLflow (non versionne)
    │   ├── store/                    # Base SQLite (backend store)
    │   └── artifacts/                # Artefacts des modeles
    └── requirements.txt              # Dependances d'entrainement
```

---

## Pipeline Temps Reel (Docker Compose)

```
producer ──▶ Kafka ──▶ consumer ──▶ API ABSA (FastAPI)
                          │              │
                          │              └─▶ aspects + sentiments
                          └─▶ EspoCRM : 1 ticket par review a aspects negatifs
                                   (priorite calculee: Urgent/High/Normal/Low)

Prometheus scrape absa-api:8000 et consumer:8081 ──▶ Grafana
```

### Demarrage

```bash
cp .env.example .env          # puis renseigner les mots de passe et la cle API EspoCRM
docker compose up -d
```

### Services exposes

| Service | URL | Role |
|---------|-----|------|
| EspoCRM | http://localhost:8888 | CRM — tickets generes depuis les avis negatifs |
| API ABSA | http://localhost:8000/docs | Inference ATE + ASC |
| Grafana | http://localhost:3000 | Dashboards de monitoring |
| Prometheus | http://localhost:9090 | Metriques brutes |
| Kafka | localhost:29092 | Broker (acces depuis l'hote) |

> La cle `ESPOCRM_API_KEY` se cree dans EspoCRM : **Administration > API Users**.
> Au premier lancement, `absa-api` construit son venv depuis `services/absa-api/wheels/`
> (plusieurs minutes) — suivre `docker compose logs -f fastapi-absa`.

---

## Guide de Demarrage — Pas a Pas

### Prerequis

| Outil | Pourquoi | Installation |
|-------|----------|-------------|
| **Python 3.10+** | Executer MLflow localement | [python.org/downloads](https://www.python.org/downloads/) — cocher **"Add Python to PATH"** |
| **cloudflared** | Tunnel gratuit pour connecter Colab a votre PC | [Telecharger cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) |
| **Compte Google** | Colab GPU T4 gratuit pour le fine-tuning | [colab.research.google.com](https://colab.research.google.com) |

> **Pourquoi Cloudflare au lieu de ngrok ?** Gratuit sans limite de sessions, pas besoin de compte, URL stable pendant la session.

---

### Etape 1 — Installer MLflow sur votre PC

Ouvrez un **terminal** (PowerShell ou CMD) dans le dossier du projet :

```bash
pip install mlflow
```

Verifier l'installation :

```bash
mlflow --version
```

---

### Etape 2 — Demarrer MLflow Server

#### Option A : Double-clic (recommande)

Double-cliquez sur `ml/scripts/start_mlflow_server.bat`

#### Option B : Ligne de commande

```bash
cd ml
mlflow server --backend-store-uri sqlite:///mlflow/store/mlflow.db --default-artifact-root ./mlflow/artifacts --host 0.0.0.0 --port 5000
```

**Ouvrir l'interface :** → [http://127.0.0.1:5000](http://127.0.0.1:5000)

Vous devez voir la page MLflow UI (vide pour l'instant — les experiences apparaitront apres le fine-tuning).

> **Note :** Gardez ce terminal ouvert ! Si vous le fermez, MLflow s'arrete.

---

### Etape 3 — Exposer MLflow via Cloudflare Tunnel (Colab → PC)

**Pourquoi ?** Google Colab ne peut pas acceder directement a `localhost:5000` de votre PC. Cloudflare cree un tunnel public temporaire gratuit.

#### 3.1 — Installer cloudflared (une seule fois)

Telechargez depuis : [cloudflare-one downloads](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)

Pour Windows : telechargez `cloudflared-windows-amd64.exe`, renommez-le en `cloudflared.exe` et placez-le dans un dossier de votre PATH (ou dans le dossier du projet).

#### 3.2 — Lancer le tunnel

Ouvrez un **2eme terminal** (gardez le 1er pour MLflow) :

```bash
cloudflared tunnel --url http://localhost:5000
```
```
mlflow server ^
    --backend-store-uri sqlite:///mlflow/store/mlflow.db ^
    --default-artifact-root mlflow-artifacts:/ ^
    --artifacts-destination ./mlflow/artifacts ^
    --serve-artifacts ^
    --host 0.0.0.0 ^
    --port 5000 ^
    --allowed-hosts "localhost:5000,127.0.0.1:5000,*.trycloudflare.com" ^
    --cors-allowed-origins "http://localhost:5000,http://127.0.0.1:5000,https://*.trycloudflare.com"
```

> **Ou double-cliquez sur** `ml/scripts/setup_tunnel.bat`

Vous verrez quelque chose comme :

```
INF +----------------------------+
INF |  Your quick Tunnel has been created! Visit it at:
INF |  https://example-word-word.trycloudflare.com
INF +----------------------------+
```

Copiez l'URL `https://example-word-word.trycloudflare.com` — vous en aurez besoin dans Colab.

> **Important :** Gardez ce terminal ouvert ! Si vous le fermez, le tunnel se coupe.

**Verifier le tunnel :** Ouvrez l'URL Cloudflare dans votre navigateur — vous devez voir la page MLflow UI.

---

### Etape 4 — Fine-tuning sur Google Colab

#### 4.1 — Uploader le notebook

1. Allez sur [colab.research.google.com](https://colab.research.google.com)
2. `Fichier → Importer le notebook → Upload`
3. Selectionnez `ml/notebooks/ABSA_DistilBERT_MLflow.ipynb`

#### 4.2 — Activer le GPU

1. `Runtime → Change runtime type`
2. Selectionnez **T4 GPU**
3. `Save`

#### 4.3 — Configurer l'URL MLflow

Dans la **cellule 5** du notebook (section "1 — Configuration"), remplacez :

```python
MLFLOW_TRACKING_URI = "https://VOTRE-URL.trycloudflare.com"  # ← MODIFIER ICI
```

Par l'URL Cloudflare que vous avez copiee a l'etape 3, par exemple :

```python
MLFLOW_TRACKING_URI = "https://example-word-word.trycloudflare.com"
```

#### 4.4 — Executer tout

`Runtime → Run all` (ou `Ctrl+F9`)

**Ce que fait le notebook :**

| Cellule | Action | Duree |
|---------|--------|-------|
| 0-8 | Installation + connexion MLflow | ~2 min |
| 10-12 | Chargement SemEval 2014 complet (~6000 phrases via PyABSA) | ~1 min |
| 13 | Telechargement Amazon Reviews | ~2 min |
| 15-17 | Tokenizer + DataLoaders | ~30 sec |
| 19 | Creation modeles ATE + ASC | ~30 sec |
| 23 | **Fine-tuning ATE** (10 epochs) → metriques envoyees a MLflow local | ~5-10 min |
| 25 | **Fine-tuning ASC** (10 epochs) → metriques envoyees a MLflow local | ~5-10 min |
| 27-28 | Evaluation sur test set | ~1 min |
| 30 | Promotion modeles (Staging/Production) dans MLflow | ~10 sec |
| 32-34 | Test pipeline ABSA sur Amazon Reviews | ~2 min |
| 38-39 | Export ZIP + telechargement | ~30 sec |

**Total : ~25-30 min**

> **Pendant l'entrainement**, vous pouvez voir les metriques apparaitre en temps reel dans MLflow UI sur votre PC ! Rafraichissez http://127.0.0.1:5000

---

### Etape 5 — Voir les resultats dans MLflow UI

Ouvrez [http://127.0.0.1:5000](http://127.0.0.1:5000) dans votre navigateur.

#### Ce que vous verrez :

**Experiments (onglet gauche)**
- `ABSA-DistilBERT` — votre experience
- Cliquez dessus pour voir les runs :
  - `ATE-DistilBERT-v1` — fine-tuning ATE
  - `ASC-DistilBERT-v1` — fine-tuning ASC
  - `Test-Evaluation` — metriques finales

**Dans chaque run, vous trouverez :**
- **Parameters** : backbone, epochs, learning_rate, batch_size...
- **Metrics** : train_loss, val_loss, val_accuracy par epoch
- **Artifacts** : le modele PyTorch sauvegarde

**Models (menu du haut → Models)**
- `absa-ate-distilbert` — modele extraction d'aspects
- `absa-asc-distilbert` — modele classification sentiment
- Chaque modele a des **versions** avec un **stage** :
  - `None` → `Staging` → `Production`

---

### Etape 6 — Recuperer l'export ZIP (optionnel)

Le notebook exporte aussi un ZIP telechargeable avec les modeles, metriques et donnees.

1. A la fin du notebook, le fichier `omnisentiment_export.zip` se telecharge automatiquement
2. Extrayez-le dans `ml/data/colab_export/` sur votre PC
3. Si le tunnel Cloudflare n'a pas marche, enregistrez les modeles manuellement :

```bash
python ml/scripts/register_from_colab.py
```

---

## Commandes utiles

| Commande | Action |
|----------|--------|
| `pip install mlflow` | Installer MLflow |
| `mlflow server --backend-store-uri sqlite:///mlflow/store/mlflow.db --default-artifact-root ./mlflow/artifacts --host 0.0.0.0 --port 5000` | Demarrer MLflow server (**depuis `ml/`**) |
| `cloudflared tunnel --url http://localhost:5000` | Creer tunnel vers MLflow |
| `python ml/scripts/download_data_local.py` | Verifier les donnees locales |
| `python ml/scripts/register_from_colab.py` | Enregistrer modeles depuis ZIP |

---

## Depannage

### MLflow ne demarre pas

```bash
# Verifier que Python est installe
python --version

# Verifier que MLflow est installe
mlflow --version

# Reinstaller MLflow si besoin
pip install --upgrade mlflow
```

### Cloudflare Tunnel ne se connecte pas

```bash
# Verifier que MLflow tourne
curl http://localhost:5000

# Verifier que cloudflared est installe
cloudflared --version

# Relancer le tunnel
cloudflared tunnel --url http://localhost:5000
```

### Colab ne peut pas se connecter a MLflow

- Verifiez que le terminal MLflow est toujours ouvert
- Verifiez que le terminal cloudflared est toujours ouvert
- L'URL Cloudflare change a chaque lancement — copiez la nouvelle URL
- Le notebook a un **mode fallback** automatique : si la connexion echoue, les modeles sont sauves localement et vous les enregistrez apres avec `register_from_colab.py`

### Dataset trop petit

Le notebook charge automatiquement ~6000 phrases SemEval via PyABSA. Si PyABSA echoue, il essaie HuggingFace datasets, puis tombe sur un petit echantillon embarque. Verifiez la sortie de la cellule 10.

---

## Metriques d'Evaluation

| Modele | Tache | Metrique | Seuil Production |
|--------|-------|----------|-----------------|
| **ATE** | Extraction d'aspects | F1-Score (seqeval) | >= 0.40 |
| **ASC** | Classification sentiment | Accuracy | >= 0.65 |

Si les seuils sont atteints, le modele est promu automatiquement a **Production** dans le MLflow Registry.

---

## Stack Technique

| Composant | Technologie |
|-----------|-------------|
| Environnement local | Python + MLflow |
| GPU fine-tuning | Google Colab T4 (gratuit) |
| Backbone NLP | DistilBERT (`distilbert-base-uncased`) |
| MLOps | MLflow (tracking + model registry) |
| Tunnel reseau | Cloudflare Tunnel (gratuit, sans compte) |
| Dataset entrainement | SemEval 2014 Task 4 (~6000 phrases via PyABSA) |
| Dataset test | Amazon Reviews (HuggingFace) |
| Metriques ATE | seqeval (precision, recall, F1) |
| Metriques ASC | sklearn (accuracy, macro-F1) |

---

## Resume Workflow Complet

```
┌─ VOTRE PC ─────────────────────────────────────────────────────────┐
│                                                                     │
│  Terminal 1:                         Terminal 2:                     │
│  mlflow server ...                   cloudflared tunnel             │
│         │                            --url http://localhost:5000    │
│         ▼                                   │                       │
│  MLflow UI → localhost:5000          tunnel public                   │
│                                      https://xxx.trycloudflare.com  │
│  Donnees stockees :                         │                       │
│  ├── ml/mlflow/store/     (SQLite)             │                       │
│  └── ml/mlflow/artifacts/ (modeles)            │                       │
│                    ▲                        │                       │
└────────────────────┼────────────────────────┘                       │
                     │  Cloudflare Tunnel                              │
┌─ GOOGLE COLAB ─────┼───────────────────────────────────────────────┐│
│                    ▼                                                ││
│  MLFLOW_TRACKING_URI = "https://xxx.trycloudflare.com"              │
│                                                                     │
│  1. pip install pyabsa + deps                                       │
│  2. Charger SemEval 2014 (~6000 phrases)                            │
│  3. Fine-tune ATE (DistilBERT) ── mlflow.log_metrics() ──▶ PC     │
│  4. Fine-tune ASC (DistilBERT) ── mlflow.pytorch.log_model() ▶ PC │
│  5. Evaluer sur test set       ── mlflow.log_metrics() ──▶ PC     │
│  6. Promote models (Staging → Production) dans MLflow Registry      │
│  7. Tester sur Amazon Reviews                                       │
│  8. Exporter ZIP (backup) → telecharger sur PC                     │
└─────────────────────────────────────────────────────────────────────┘
```


ATE — Aspect Term Extraction
Quoi : Trouve les aspects (sujets) dans une phrase.


Input:  "The food was delicious but the service was terrible"
Output: [food], [service]
C'est du token classification (comme NER) avec le schema BIO :

B-ASP = debut d'un aspect
I-ASP = suite d'un aspect (ex: "battery life")
O = pas un aspect
ASC — Aspect Sentiment Classification
Quoi : Pour chaque aspect trouve, determine le sentiment.


Input:  ("The food was delicious but the service was terrible", "food")
Output: positive (0.9844)

Input:  ("The food was delicious but the service was terrible", "service")
Output: negative (0.9762)
C'est de la classification de paire (phrase + aspect) → positive / neutral / negative.

Pipeline ABSA complet

Phrase → ATE → [food, service] → ASC → food: positive (0.98)
                                      → service: negative (0.97)
Les deux modeles utilisent DistilBERT comme backbone, mais avec des tetes differentes :

ATE : DistilBERT + Linear (token → B-ASP/I-ASP/O)
ASC : DistilBERT + Pre-classifier + Linear (phrase+aspect → pos/neu/neg)