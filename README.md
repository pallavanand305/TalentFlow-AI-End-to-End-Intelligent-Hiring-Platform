# TalentFlow AI - Intelligent Hiring Platform

A backend/ML platform codebase for resume ingestion, candidate-job matching, and hiring workflow APIs, with infrastructure and MLOps components.

## What it does

- FastAPI backend application under `backend/app/` (API routers, core config/middleware, models/schemas/services).
- ML-related code under `ml/` (training/inference/drift-detection related structure per project layout).
- Infrastructure and deployment assets (`docker/`, `docker-compose.yml`, `infra/terraform/`, GitHub workflows).
- Database migrations (`alembic/`) and tests (`tests/`).

## Tech stack

- Python, FastAPI, SQLAlchemy, Pydantic
- PostgreSQL, Redis
- Celery (dependency listed), ML/NLP libraries (scikit-learn, sentence-transformers, spaCy, PyPDF2)
- MLflow, AWS SDK (boto3)
- Docker / Docker Compose, Terraform
- Pytest

## Project layout

- `backend/` – FastAPI app and backend modules
- `ml/` – ML pipeline code
- `infra/terraform/` – infrastructure as code
- `docker/` – Dockerfiles/assets
- `tests/` – test suites
- `alembic/` – DB migrations
- `docker-compose.yml` – local services (Postgres, Redis, MLflow, etc.)

## Setup

### Prerequisites

- Python 3.11+
- Docker and Docker Compose (recommended for local stack)

### Install

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configure

```bash
copy .env.example .env
```

## Run

### Local services with Docker Compose

```bash
docker compose up --build
```

### Backend API (local)

Run the FastAPI app from the backend package (check module path/config in `backend/app/main.py`):

```bash
uvicorn backend.app.main:app --reload
```

## Usage example

Open API docs when the backend is running:

```text
http://localhost:8000/docs
```

## Tests

```bash
pytest
```
