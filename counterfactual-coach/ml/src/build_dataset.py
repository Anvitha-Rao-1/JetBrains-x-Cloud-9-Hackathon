"""Build the round-level corpus from the GRID VALORANT feeds.

Output lands in ml/data/processed/, which is gitignored: it is derived from
licensed data and must never be committed.

Usage (from ml/):
    .venv/Scripts/python.exe -m src.build_dataset --limit 150
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, grid  # noqa: E402


def series_index() -> pd.DataFrame:
    """val/series.csv as a DataFrame: one row per series (match)."""
    with config.series_index_path().open(newline="", encoding="utf-8") as fh:
        return pd.DataFrame(list(csv.DictReader(fh)))


def build(limit: int | None, out_name: str = "rounds") -> pd.DataFrame:
    idx = series_index()
    if limit:
        idx = idx.head(limit)

    frames: list[pd.DataFrame] = []
    failures: list[tuple[str, str]] = []
    t0 = time.time()

    for n, row in enumerate(idx.itertuples(index=False), start=1):
        sid = row.series_id
        feed = config.series_feed_path(sid)
        if not feed.exists():
            failures.append((sid, "feed missing"))
            continue
        try:
            rows = grid.extract_rounds(feed, series_id=sid)
        except Exception as exc:  # a bad feed must not kill the whole build
            failures.append((sid, f"{type(exc).__name__}: {exc}"))
            continue
        if not rows:
            failures.append((sid, "no rounds extracted"))
            continue
        df = pd.DataFrame(rows)
        df["event"] = row.event
        df["stage"] = row.stage
        df["scheduled_start"] = row.scheduled_start
        frames.append(df)
        if n % 10 == 0:
            print(f"  {n}/{len(idx)} series, {sum(len(f) for f in frames)} rows, "
                  f"{time.time() - t0:.0f}s", flush=True)

    if not frames:
        raise RuntimeError("no rounds extracted from any series")

    out = pd.concat(frames, ignore_index=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    target = config.PROCESSED_DIR / f"{out_name}.parquet"
    out.to_parquet(target, index=False)

    print(f"\n{len(out)} rows from {len(frames)} series in {time.time() - t0:.0f}s")
    print(f"wrote {target} ({target.stat().st_size / 1e6:.2f} MB)")
    if failures:
        print(f"{len(failures)} series skipped; first 5: {failures[:5]}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="how many series to read")
    ap.add_argument("--out", default="rounds")
    args = ap.parse_args()
    build(args.limit, args.out)
