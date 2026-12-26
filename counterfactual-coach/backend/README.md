# Counterfactual Coach - Backend

The backend provides the API and simulation services for Counterfactual Coach.

## Technology
- Python
- FastAPI
- Pydantic
- Uvicorn

## Setup

Create and activate a virtual environment:

python -m venv venv

Install dependencies:

pip install -r requirements.txt

## Run

uvicorn app.main:app --reload

## Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | / | API welcome message |
| GET | /health | Backend health check |
| GET | /docs | Interactive API documentation |