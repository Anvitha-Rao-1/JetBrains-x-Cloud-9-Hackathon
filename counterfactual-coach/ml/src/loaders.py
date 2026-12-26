"""Loaders for the plain-CSV parts of the dataset, plus profiling helpers.

The compressed event feeds are handled in src/grid.py. Everything here is
cheap: meta/ is six small CSV lookup tables and val/series.csv is an index.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from . import config

META_TABLES = ("tournaments", "teams", "players", "characters", "games", "rosters")


def series_index(title: str = "val") -> pd.DataFrame:
    """One row per series (match). Columns: series_id, event, stage,
    scheduled_start, teams, file, ability_supplement."""
    path = config.val_dir() / "series.csv" if title == "val" else config.data_dir() / title / "series.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        return pd.DataFrame(list(csv.DictReader(fh)))


def load_meta(name: str, title: str | None = "val") -> pd.DataFrame:
    """A meta/ lookup table, filtered to one title by default.

    IDs are unique only within a title, so always join on (title, id).
    """
    if name not in META_TABLES:
        raise ValueError(f"unknown meta table {name!r}; expected one of {META_TABLES}")
    df = pd.read_csv(config.meta_dir() / f"{name}.csv", dtype=str)
    if title is not None and "title" in df.columns:
        df = df[df["title"] == title].reset_index(drop=True)
    return df


def games(title: str = "val") -> pd.DataFrame:
    """meta/games.csv - one row per map played. Already has map, patch,
    winner_team_id, both teams' side and score. Numeric columns coerced."""
    df = load_meta("games", title)
    for col in ("game_number", "team1_score", "team2_score"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("finished", "session_valid"):
        if col in df.columns:
            df[col] = df[col].map({"True": True, "False": False})
    return df


def rosters(title: str = "val") -> pd.DataFrame:
    """meta/rosters.csv - one row per player per game, with the agent played."""
    return load_meta("rosters", title)


def agent_comps(title: str = "val") -> pd.DataFrame:
    """Sorted agent composition per (game_id, team_id), from rosters.csv.

    This is the `tactic_features` comp signature for pattern search.
    """
    r = rosters(title)
    r = r[r["participation_status"] == "active"]
    comp = (
        r.groupby(["series_id", "game_id", "team_id", "side"])["character_name"]
        .apply(lambda s: ",".join(sorted(s.dropna())))
        .reset_index(name="comp_signature")
    )
    return comp


# --------------------------------------------------------------------------
# profiling
# --------------------------------------------------------------------------

def profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per column: dtype, null rate, cardinality and three example values.

    A column that exists but is mostly null is as unusable as a missing one,
    so null_pct is what decides observed vs inferred in the claim labels.
    """
    rows: list[dict[str, object]] = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        try:
            distinct = int(non_null.nunique())
        except TypeError:          # unhashable cell, e.g. a list or dict
            distinct = -1
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null": int(non_null.shape[0]),
                "null_pct": round(100.0 * (n - non_null.shape[0]) / n, 2) if n else 0.0,
                "distinct": distinct,
                "examples": list(non_null.head(3).astype(str).values),
            }
        )
    return pd.DataFrame(rows).sort_values("null_pct").reset_index(drop=True)


def find_columns(df: pd.DataFrame, *keywords: str) -> list[str]:
    """Columns whose name contains any keyword, case-insensitive."""
    low = {c: str(c).lower() for c in df.columns}
    return [c for c, lc in low.items() if any(k.lower() in lc for k in keywords)]
