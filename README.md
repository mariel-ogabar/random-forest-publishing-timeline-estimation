# MANUSIGHT ML

Machine Learning component of the MANUSIGHT Publishing Workflow Management System.

## Purpose

The ML component predicts the estimated duration of each publishing workflow stage:

1. Initial Assessment
2. Peer Review
3. Revision
4. Production
5. Publication

The current approach uses Random Forest Regression models.

## Project Structure

```text
ml/
├── data/
│   ├── synthetic/
│   └── real/
├── models/
├── notebooks/
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
├── main.py
├── requirements.txt
└── README.md
```

## Setup

From the `ml/` directory:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Running the ML API

From the `ml/` directory:

```powershell
uvicorn main:app --reload
```

The API will run locally at:

```text
http://127.0.0.1:8000
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

## Important

Do not commit virtual environments (`venv/` or `.venv/`) to GitHub.

Do not commit real client/manuscript data containing sensitive information.

The `ml/` directory is part of the main MANUSIGHT repository. The ML service runs separately from the Laravel application but is maintained in the same repository.

## Development Workflow

ML development:

```text
Dataset
   ↓
Preprocessing
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Saved Model
   ↓
FastAPI
   ↓
MANUSIGHT Laravel
```

The input features and API request/response format must be coordinated with the MANUSIGHT backend team before integration.

I added the `ml/` directory to our existing MANUSIGHT repo.

For the ML setup:

* Python virtual environment is local only and is NOT pushed to GitHub.
* ML dependencies are listed in `ml/requirements.txt`.
* ML code will be inside `ml/src/`.
* FastAPI will be in `ml/main.py`.
* The ML service will run separately from Laravel but remain in the same repo.

Please pull the latest branch before working:

```bash
git pull
```

Then go to:

```bash
cd ml
```

Create your own virtual environment and install:

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Do not commit your `venv/`, `.venv/`, or any real sensitive manuscript data.
