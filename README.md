# Timeline Estimation for Publishing Workflow Using Random Forest Regression

Machine learning service for MANUSIGHT, a publishing workflow management system. This repository is standalone: it exposes a FastAPI HTTP service that MANUSIGHT's Laravel backend calls for predictions. It does not contain and does not need access to Laravel code.

> Naming note: this README uses the descriptive title above per request. If you want something shorter for day-to-day reference (READMEs, badges, slide decks), consider **"Publishing Timeline Estimator (Random Forest)"** or just the repo name, **`random-forest-publishing-timeline-estimation`**. Pick whichever you'll actually type — this file works with any of them.

## Purpose

The service predicts how long each stage of the editorial/publishing workflow will take, in days, so MANUSIGHT can show authors and editors an estimated timeline:

1. Initial Assessment
2. Peer Review
3. Revision
4. Production
5. Publication

The current approach uses **Random Forest Regression**, trained per stage. As of this writing, **only the Initial Assessment model (RF-1) is trained and wired up**; stages 2–5 do not have models yet — MANUSIGHT's Laravel side is expected to handle "no prediction available" for those gracefully rather than this service fabricating a number.

## Architecture

```text
             MANUSIGHT (Laravel)
                    │
                    │ HTTP POST /predict
                    ▼
          ┌───────────────────────┐
          │   FastAPI ML Service  │
          │  (this repository)    │
          │                       │
          │  RF-1: Initial        │
          │  Assessment model     │
          └───────────────────────┘
                    │
                    ▼
         { predicted_days, model_version }
```

Laravel and this service run as two separate processes, even in local development. They only ever talk over HTTP — there is no shared filesystem or shared code between them, so this repository can be developed, versioned, and deployed independently of the main MANUSIGHT repo.

## Project Structure

```text
.
├── data/
│   ├── synthetic/    # Synthetic training data (safe to commit)
│   └── real/         # Real manuscript/client data (NEVER commit if sensitive)
├── models/
│   ├── rf1_initial_assessment.pkl   # Trained RF-1 model
│   └── rf1_subject_encoder.pkl      # One-hot encoder for subject_area
├── notebooks/        # Exploration / experimentation notebooks
├── src/
│   ├── preprocess.py         # Data cleaning / feature prep
│   ├── train.py               # Generic training entry point
│   ├── train_rf1.py           # RF-1 (Initial Assessment) training script
│   ├── predict.py             # Prediction helper functions
│   ├── evaluate.py            # Model evaluation metrics
│   └── test_rf1_prediction.py # Sanity-check script for RF-1 predictions
├── main.py            # FastAPI app — /health and /predict endpoints
├── requirements.txt
└── README.md
```

## Setup

From the repository root:

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

### Important

The Python virtual environment is **local only** and must **not** be committed to GitHub.

Do not commit:

```text
venv/
.venv/
```

Real client or manuscript data containing sensitive information must also **not** be committed to the repository.

## Running the API Locally

This service runs on **port `8001`** in local development, so it doesn't collide with the Laravel app.

```powershell
uvicorn main:app --reload --port 8001
```

The API will be available at:

```text
http://127.0.0.1:8001
```

Interactive FastAPI docs (Swagger UI):

```text
http://127.0.0.1:8001/docs
```

### Local Port Configuration

| Service    |                Local Port |
| ---------- | -------------------------: |
| Laravel    | Laravel's configured port (typically `8000`) |
| FastAPI ML |                     `8001` |

The Laravel backend should point its ML requests at `http://127.0.0.1:8001`. **Do not run this API on the same port as the Laravel application.**

## API Reference

### `GET /health`

Simple liveness/version check.

**Response:**
```json
{
  "status": "ok",
  "model_version": "rf1_v2"
}
```

### `POST /predict`

Predicts the estimated duration (in days) of the Initial Assessment stage.

**Request body:**

| Field              | Type            | Required | Notes |
| ------------------ | --------------- | -------- | ----- |
| `subject_area`     | string          | yes      | Manuscript's subject area. Unknown/unseen values are handled gracefully (encoded as all-zeros) rather than raising an error. |
| `eic_workload`     | integer (≥ 0)   | yes      | Current workload of the assigned Editor-in-Chief. |
| `avg_eic_duration` | float (≥ 0) or `null` | no | Average historical duration for that EIC. If omitted/`null` (e.g. a new EIC with no closed manuscripts yet), the service substitutes a fallback value derived from the training set mean — see `main.py` for the exact constant. |

**Example request:**
```json
{
  "subject_area": "Education",
  "eic_workload": 4,
  "avg_eic_duration": 3.2
}
```

**Response:**
```json
{
  "predicted_days": 3.6,
  "model_version": "rf1_v2",
  "used_avg_eic_duration_fallback": false
}
```

`used_avg_eic_duration_fallback` tells the caller whether the prediction used the real `avg_eic_duration` it sent or the fallback constant — useful for Laravel to decide whether to show a "low confidence" indicator.

**Only Initial Assessment (RF-1) is implemented.** There is currently no endpoint for Peer Review, Revision, Production, or Publication predictions — those models don't exist yet.

## Development Workflow

```text
Dataset
   ↓
Preprocessing        (src/preprocess.py)
   ↓
Model Training        (src/train_rf1.py, src/train.py)
   ↓
Model Evaluation      (src/evaluate.py)
   ↓
Saved Model           (models/*.pkl)
   ↓
FastAPI               (main.py)
   ↓
MANUSIGHT Laravel     (HTTP client)
```

### 1. Dataset

Datasets live under `data/`. Synthetic data (`data/synthetic/`) may be used freely during development. Real client/manuscript data (`data/real/`) must never be committed if it contains sensitive information — use an approved secure data-sharing method or an anonymized dataset instead.

### 2. Preprocessing

Handled by `src/preprocess.py`.

### 3. Model Training

`src/train_rf1.py` trains the Initial Assessment (RF-1) model specifically; `src/train.py` is the more generic entry point for future stage models. Trained models are saved under `models/` as `.pkl` files (model + any encoders, e.g. `rf1_subject_encoder.pkl`).

> Heads up: `src/train_rf1.py` currently reads its dataset from `ml/data/synthetic/...` — a path left over from when this lived inside the MANUSIGHT repo's `/ml` folder. Now that this is its own repo root, that should be `data/synthetic/...`. Worth fixing before the next retrain.

### 4. Model Evaluation

Handled by `src/evaluate.py`. Typical metrics:

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)
* R² (Coefficient of Determination)

`src/test_rf1_prediction.py` is a quick sanity-check script for confirming RF-1 predictions look reasonable after retraining.

### 5. Prediction

`src/predict.py` holds prediction helper logic used outside the FastAPI request/response cycle (e.g. for notebooks or batch checks).

### 6. FastAPI

`main.py` loads the trained model + encoder once at startup and exposes `/health` and `/predict`. See [API Reference](#api-reference) above.

### Model Versioning

`main.py` defines a `MODEL_VERSION` string (currently `"rf1_v2"`), returned in every response. If RF-1 is ever retrained on a different feature set, bump this string here **and** update the corresponding version constant on the Laravel side (`MlPrediction::RF1_MODEL_VERSION`) so the two stay in sync.

## Laravel–ML Integration

Laravel and this service communicate exclusively over HTTP — never through shared files or a shared repository. A typical request flow:

```text
Laravel
   │
   │ POST /predict  { subject_area, eic_workload, avg_eic_duration }
   ▼
http://127.0.0.1:8001
   │
   ▼
FastAPI → Random Forest model → prediction
   │
   ▼
{ predicted_days, model_version, used_avg_eic_duration_fallback }
   │
   ▼
Laravel
```

Any change to the request/response shape (new fields, renamed fields, a new stage endpoint) must be coordinated with whoever maintains the Laravel side before merging, since Laravel's `MlPrediction`-related code assumes this exact contract.

## Git Workflow

Before working, pull the latest changes:

```bash
git pull
```

Create your own local virtual environment (each developer keeps their own — don't share or commit one):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Files That Must Not Be Committed

```text
venv/
.venv/
__pycache__/
*.pyc
```

Real client/manuscript data containing sensitive information must not be committed either — see [Dataset](#1-dataset) above.

## Requirements

Python dependencies are maintained in `requirements.txt`. When adding or updating a dependency, update this file accordingly (`pip freeze > requirements.txt` or an equivalent targeted edit).

## Local Development Summary

```text
1. git pull
2. Create virtual environment
3. Activate venv
4. pip install -r requirements.txt
5. Start FastAPI on port 8001
6. Test API at /docs
7. Laravel communicates with this service over port 8001
```

```powershell
.\venv\Scripts\Activate.ps1
uvicorn main:app --reload --port 8001
```

* API: `http://127.0.0.1:8001`
* Docs: `http://127.0.0.1:8001/docs`

Port `8001` is the local development port for this service. Production/staging deployment (e.g. Azure) may use a different port or hosting configuration depending on the environment.