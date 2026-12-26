"""Walk the dataset folder and catalogue every file.

Answers investigation question 1: "What files are available in the dataset?"
Reads no file contents, so it is safe to run on a multi-GB dump.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TABULAR_SUFFIXES = {".csv", ".tsv", ".parquet", ".feather", ".json", ".jsonl", ".ndjson"}
ARCHIVE_SUFFIXES = {".zip", ".gz", ".7z", ".tar", ".zst", ".bz2"}


def _human(nbytes: int) -> str:
    step = 1024.0
    size = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < step:
            return f"{size:.1f} {unit}"
        size /= step
    return f"{size:.1f} PB"


def catalogue(root: Path, max_files: int | None = None) -> pd.DataFrame:
    """One row per file under `root`."""
    root = Path(root)
    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == ".gitkeep":
            continue
        stat = path.stat()
        rows.append(
            {
                "relpath": str(path.relative_to(root)),
                "name": path.name,
                "suffix": path.suffix.lower(),
                "bytes": stat.st_size,
                "size": _human(stat.st_size),
                "depth": len(path.relative_to(root).parts) - 1,
                "kind": (
                    "tabular"
                    if path.suffix.lower() in TABULAR_SUFFIXES
                    else "archive"
                    if path.suffix.lower() in ARCHIVE_SUFFIXES
                    else "other"
                ),
                "abspath": str(path),
            }
        )
        if max_files and len(rows) >= max_files:
            break
    return pd.DataFrame(rows)


def by_suffix(cat: pd.DataFrame) -> pd.DataFrame:
    """How many files and how many bytes per file type."""
    if cat.empty:
        return cat
    out = (
        cat.groupby("suffix")
        .agg(files=("name", "size"), total_bytes=("bytes", "sum"))
        .sort_values("total_bytes", ascending=False)
        .reset_index()
    )
    out["total_size"] = out["total_bytes"].map(_human)
    return out
