# ml/ — Data, ML & Intelligence (Person C)

Owns: historical pattern matching (`POST /api/v1/patterns/search`) and
LLM explanation (`POST /api/v1/explain`).

## Setup

```powershell
cd counterfactual-coach\ml
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name cfc-ml --display-name "Counterfactual Coach (ml)"
Copy-Item .env.example .env
```

Then edit `ml/.env` and point `GRID_DATA_DIR` at your local dataset copy.

## Rules

- The dataset is **never** committed. `ml/data/` is gitignored; only the
  path to it lives in `ml/.env`, which is also gitignored.
- `ml/data/processed/sample_rounds.parquet` is a small derived sample. It is
  gitignored too — regenerate it from the notebook.

## Layout

| Path | What |
|---|---|
| `src/config.py` | Reads `.env`, resolves dataset paths, fails loudly if missing |
| `src/inventory.py` | Walks the dataset dir, catalogues every file |
| `src/loaders.py` | Format-agnostic loaders (csv / json / jsonl / parquet) |
| `notebooks/01_dataset_exploration.ipynb` | Sprint 1 investigation |
| `docs/dataset-schema.md` | Output: field map to the API contract |
