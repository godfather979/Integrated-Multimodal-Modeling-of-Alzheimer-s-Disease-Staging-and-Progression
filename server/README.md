# Alzheimer's Digital Twin — Backend Server

FastAPI backend powering the Alzheimer's Digital Twin staging, longitudinal progression forecasting, counterfactual simulation, and explainability APIs.

## Structure
- `app/` — FastAPI application, Pydantic schemas (`app/models/`), routers (`app/routers/`), and Digital Twin service layer (`app/twin.py`).
- `ml/twin/` — Core Digital Twin ML models (`stager.py`, `progression.py`, `risk_modifier.py`, `explainability.py`, and `weights/`).
- `scripts/` — Utility scripts (e.g., demo replay builder).
- `tests/` — Automated test suite (`pytest`).
- `API_CONTRACT.md` — Full REST API specification.

## Quickstart
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Running Tests
```bash
pytest tests/
```
