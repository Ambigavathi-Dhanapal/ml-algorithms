# Module 6 — Production MLOps Serving (`06-mlops/`)

Serves the California Housing `RidgeCV` pipeline (`03_california_housing_regression.joblib`) as a validated **FastAPI** REST service with **pytest**, **Ruff**, **Docker**, and **GitHub Actions CI**.

## Structure

```text
06-mlops/
├── Dockerfile
├── pyproject.toml
├── README.md
├── src/
│   ├── __init__.py
│   ├── features.py   # Shared domain ratio feature engineering
│   ├── train.py      # Trains & packages RidgeCV pipeline via joblib
│   └── app.py        # FastAPI app (/health, /predict) with Pydantic validation
└── tests/
    └── test_api.py   # Offline unit & API TestClient tests
```

## Quickstart (from repo root `ml-algorithms/`)

### 1. Lint & Run Tests
```bash
python -m ruff check 06-mlops --config 06-mlops/pyproject.toml
python -m pytest -c 06-mlops/pyproject.toml -v
```

### 2. Train & Start the FastAPI Server

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "06-mlops"
python -m src.train          # optional: auto-runs on API startup if missing
python -m uvicorn src.app:app --reload
```

**macOS / Linux:**
```bash
PYTHONPATH=06-mlops python -m src.train
PYTHONPATH=06-mlops uvicorn src.app:app --reload
```

Open **http://127.0.0.1:8000/docs** to test `GET /health` and `POST /predict` interactively.

### 3. Build & Run with Docker
```bash
docker build -f 06-mlops/Dockerfile -t ml-algorithms-api .
docker run -p 8000:8000 ml-algorithms-api
```
