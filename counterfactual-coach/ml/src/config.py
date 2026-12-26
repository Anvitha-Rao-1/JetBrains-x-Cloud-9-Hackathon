"""Configuration: resolves GRID dataset locations from ml/.env.

The dataset is licensed and is never committed, not even derived extracts.
It lives OUTSIDE this repo. Only its path lives in ml/.env, which git ignores.
Import the path helpers from here instead of hardcoding paths anywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ml/src/config.py -> ml/
ML_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ML_ROOT.parent          # counterfactual-coach/
REPO_ROOT = PROJECT_ROOT.parent        # JetBrains-x-Cloud-9-Hackathon/

# Load ml/.env. override=False so a real shell env var always wins.
ENV_PATH = ML_ROOT / ".env"
load_dotenv(ENV_PATH, override=False)

NOTEBOOKS_DIR = ML_ROOT / "notebooks"
DOCS_DIR = ML_ROOT / "docs"
OUTPUTS_DIR = ML_ROOT / "outputs"
PROCESSED_DIR = ML_ROOT / "data" / "processed"

_MISSING_ENV_MSG = f"""
GRID_DATA_DIR is not set.

1. cd {ML_ROOT}
2. Copy-Item .env.example .env
3. Edit .env and set GRID_DATA_DIR to your clone of
   stl-hackathon-2026-grid-starter (keep it OUTSIDE this repo).

Never commit the dataset or anything extracted from it.
""".strip()


def _as_path(value: str | None) -> Path | None:
    if not value:
        return None
    return Path(value.strip().strip('"').strip("'")).expanduser()


def data_dir(required: bool = True) -> Path:
    """Root of the stl-hackathon-2026-grid-starter clone."""
    # STL_DATA_DIR is the variable name the starter README suggests; accept both.
    configured = _as_path(os.getenv("GRID_DATA_DIR") or os.getenv("STL_DATA_DIR"))
    if configured is None:
        if required:
            raise RuntimeError(_MISSING_ENV_MSG)
        return ML_ROOT / "data" / "raw"
    if required and not configured.exists():
        raise FileNotFoundError(
            f"GRID_DATA_DIR points at {configured}, which does not exist."
        )
    return configured


def val_dir() -> Path:
    """VALORANT GRID event feeds: events_{seriesId}_grid.jsonl.zst"""
    return data_dir() / "val"


def supplements_dir() -> Path:
    """VALORANT ability supplement: {seriesId}.jsonl.zst (position + aim)."""
    return data_dir() / "val-ability-supplements"


def meta_dir() -> Path:
    """Plain-CSV lookup tables shared by both titles."""
    return data_dir() / "meta"


def series_index_path() -> Path:
    """val/series.csv - one row per VALORANT series (match)."""
    return val_dir() / "series.csv"


def series_feed_path(series_id: str | int) -> Path:
    return val_dir() / f"events_{series_id}_grid.jsonl.zst"


def supplement_path(series_id: str | int) -> Path:
    return supplements_dir() / f"{series_id}.jsonl.zst"


def summary() -> dict[str, object]:
    """Printable config snapshot. Reports key PRESENCE, never key values."""
    try:
        root = data_dir(required=False)
        exists = root.exists()
    except Exception as exc:  # pragma: no cover - diagnostic path
        root, exists = f"<error: {exc}>", False
    return {
        "ml_root": str(ML_ROOT),
        "env_file_found": ENV_PATH.exists(),
        "data_dir": str(root),
        "data_dir_exists": exists,
        "val_feeds": len(list(val_dir().glob("*.zst"))) if exists else 0,
        "supplements": len(list(supplements_dir().glob("*.zst"))) if exists else 0,
        "meta_tables": sorted(p.name for p in meta_dir().glob("*.csv")) if exists else [],
        "anthropic_api_key_set": bool(os.getenv("ANTHROPIC_API_KEY")),
    }
