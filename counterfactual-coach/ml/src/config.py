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


# ---------------------------------------------------------------------------
# data mode: which corpus the API serves
# ---------------------------------------------------------------------------
# "real"      the GRID corpus. Licensed, local only, never deployed.
# "synthetic" generated rounds built from published aggregates. This is what
#             a PUBLIC instance serves, because returning real rounds - which
#             is what /patterns/search does, naming the match each came from -
#             would redistribute the dataset.
VALID_MODES = ("real", "synthetic")

# Series-id prefixes the synthetic generator produces. Anything else in a
# corpus served in synthetic mode means the wrong file is mounted.
SYNTHETIC_PREFIXES = ("SYN", "TRN", "VAL", "TST")


class UnsafeDeployment(RuntimeError):
    """Raised instead of quietly serving licensed data."""


def require_explicit_mode() -> bool:
    """Deployments set CFC_REQUIRE_EXPLICIT_MODE=1.

    The default of `real` is right for a laptop and wrong for a server: a
    missing env var would silently publish the licensed GRID corpus. With
    this flag set the mode must be named, so the failure is a crash at
    startup rather than a licence breach nobody notices.
    """
    return (os.getenv("CFC_REQUIRE_EXPLICIT_MODE") or "").strip().lower() in (
        "1", "true", "yes", "on")


def data_mode() -> str:
    raw = os.getenv("CFC_DATA_MODE")
    if raw is None or not raw.strip():
        if require_explicit_mode():
            raise UnsafeDeployment(
                "CFC_DATA_MODE is not set and CFC_REQUIRE_EXPLICIT_MODE is on. "
                "Refusing to default to 'real', which would serve licensed "
                "GRID data. Set CFC_DATA_MODE=synthetic for a public "
                "deployment, or real for local work."
            )
        return "real"
    mode = raw.strip().lower()
    if mode not in VALID_MODES:
        # Never fall back: an unrecognised mode is a configuration error,
        # and guessing 'real' here is exactly the accident this prevents.
        raise ValueError(
            f"CFC_DATA_MODE is {mode!r}; expected one of {VALID_MODES}"
        )
    return mode


def assert_corpus_matches_mode(series_ids) -> None:
    """Fail closed if a corpus does not match the declared mode.

    In synthetic mode every series id must carry a synthetic prefix. This
    catches a mislabelled, swapped or stale parquet before any row of it
    reaches a response.
    """
    if data_mode() != "synthetic":
        return
    import pandas as pd

    s = pd.Series(list(series_ids)).astype(str)
    bad = s[~s.str.startswith(SYNTHETIC_PREFIXES)]
    if len(bad):
        raise UnsafeDeployment(
            "synthetic mode is active but the corpus holds "
            f"{bad.nunique()} series whose ids are not synthetic "
            f"(e.g. {sorted(bad.unique())[:3]}). Expected prefixes "
            f"{SYNTHETIC_PREFIXES}. Refusing to serve it."
        )


def is_public() -> bool:
    return data_mode() == "synthetic"


def corpus_path() -> Path:
    """The round corpus the API should load, decided by CFC_DATA_MODE."""
    if data_mode() == "synthetic":
        return PROCESSED_DIR / "rounds_synthetic.parquet"
    name = os.getenv("CFC_CORPUS") or "rounds_857"
    return PROCESSED_DIR / f"{name}.parquet"


def model_path() -> Path:
    if data_mode() == "synthetic":
        return OUTPUTS_DIR / "round_win_model_synthetic.joblib"
    return OUTPUTS_DIR / "round_win_model.joblib"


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
        "data_mode": data_mode(),
        "corpus_path": str(corpus_path()),
        "corpus_built": corpus_path().exists(),
    }
