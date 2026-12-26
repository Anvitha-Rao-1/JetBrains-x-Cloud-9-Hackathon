"""Historical pattern retrieval - backs POST /api/v1/patterns/search.

Given a round, find the most similar rounds that professionals actually
played, and report what happened in them.

This is deliberately NOT a neural network. With ~7000 rounds, a weighted
nearest-neighbour search over six numeric features plus agent-composition
overlap is both stronger and fully explainable: every match can be shown to
the user with the reason it matched. An embedding model would hide that.

What the result means
---------------------
A neighbour is evidence of CORRELATION. Ten similar rounds that were won
after taking mid control do not show that taking mid control causes a win -
the teams that could take mid may simply have been winning already. Every
claim built on this output is labelled `inferred`, never `observed`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import features
from .features import RoundQuery

# Columns echoed back with each match so the UI can show why it matched.
MATCH_FEATURE_COLUMNS = [
    "map", "side", "round_number", "economy_bucket", "opp_economy_bucket",
    "economy_delta", "score_before", "opp_score_before", "agents", "opp_agents",
    "ult_points_start",
]
MATCH_OUTCOME_COLUMNS = [
    "won", "win_type", "first_kill", "planted", "exploded", "defused",
    "kills", "deaths", "damage_dealt",
]


@dataclass
class PatternMatch:
    similarity_score: float
    features: dict
    outcome: dict
    provenance: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PatternSearchResult:
    matches: list[PatternMatch]
    summary: dict

    def to_dict(self) -> dict:
        return {
            "matches": [m.to_dict() for m in self.matches],
            "summary": self.summary,
        }


class PatternIndex:
    """Weighted nearest-neighbour index over the historical round corpus."""

    def __init__(self, rounds: pd.DataFrame) -> None:
        self.df = features.prepare(rounds).reset_index(drop=True)
        self.scaler = features.Scaler().fit(self.df)
        self.matrix = self.scaler.transform_frame(self.df)
        self.weights = features.weight_vector()
        self.agent_sets = self.df["agent_set"].tolist()

    # -- construction -------------------------------------------------------

    @classmethod
    def from_parquet(cls, path: Path | str) -> "PatternIndex":
        return cls(pd.read_parquet(path))

    def __len__(self) -> int:
        return len(self.df)

    # -- search -------------------------------------------------------------

    def search(
        self,
        query: RoundQuery,
        top_k: int = 10,
        economy_range: tuple[float, float] | None = None,
        exclude_game_id: str | None = None,
        min_candidates: int = 25,
    ) -> PatternSearchResult:
        """Return the top_k most similar historical rounds.

        economy_range filters on economy_delta (net-worth advantage), not on
        an absolute credit band - the absolute band is confounded by round
        number, see docs/dataset-schema.md section 5. If the filter leaves
        fewer than min_candidates rounds it is dropped and reported in the
        summary, because thin evidence is worse than slightly looser evidence.
        """
        mask = pd.Series(True, index=self.df.index)
        relaxed: list[str] = []

        if query.map:
            mask &= self.df["map"].str.lower() == query.map.strip().lower()
        if query.side:
            mask &= self.df["side"].str.lower() == query.side.strip().lower()
        if exclude_game_id:
            mask &= self.df["game_id"] != exclude_game_id

        if economy_range is not None:
            lo, hi = economy_range
            econ_mask = mask & self.df["economy_delta"].between(lo, hi)
            if int(econ_mask.sum()) >= min_candidates:
                mask = econ_mask
            else:
                relaxed.append(
                    f"economy_range [{lo:g}, {hi:g}] left only "
                    f"{int(econ_mask.sum())} rounds, below the minimum of "
                    f"{min_candidates}; the filter was dropped"
                )

        idx = np.flatnonzero(mask.to_numpy())
        if idx.size == 0:
            return PatternSearchResult(
                matches=[],
                summary={
                    "candidates": 0,
                    "returned": 0,
                    "filters_relaxed": relaxed,
                    "warning": (
                        f"No historical rounds for map={query.map!r} "
                        f"side={query.side!r}. Nothing can be claimed."
                    ),
                },
            )

        q_numeric = self.scaler.transform_query(query)
        diff = (self.matrix[idx] - q_numeric) * self.weights
        dist = np.sqrt((diff ** 2).sum(axis=1))

        q_agents = query.agent_set()
        if q_agents:
            comp = features.comp_distance(
                q_agents, (self.agent_sets[i] for i in idx)
            )
            dist = np.sqrt(dist ** 2 + (features.COMP_WEIGHT * comp) ** 2)

        k = int(min(top_k, idx.size))
        order = np.argpartition(dist, k - 1)[:k]
        order = order[np.argsort(dist[order])]

        matches: list[PatternMatch] = []
        for pos in order:
            row = self.df.iloc[idx[pos]]
            matches.append(
                PatternMatch(
                    similarity_score=round(float(1.0 / (1.0 + dist[pos])), 4),
                    features={c: _clean(row.get(c)) for c in MATCH_FEATURE_COLUMNS},
                    outcome={c: _clean(row.get(c)) for c in MATCH_OUTCOME_COLUMNS},
                    provenance={
                        "series_id": _clean(row.get("series_id")),
                        "game_id": _clean(row.get("game_id")),
                        "round_number": _clean(row.get("round_number")),
                        "team_name": _clean(row.get("team_name")),
                        "event": _clean(row.get("event")),
                    },
                )
            )

        won = [m.outcome["won"] for m in matches if m.outcome["won"] is not None]
        summary = {
            "candidates": int(idx.size),
            "returned": len(matches),
            "filters_relaxed": relaxed,
            "neighbour_win_rate": round(float(np.mean(won)), 4) if won else None,
            "mean_similarity": round(float(np.mean([m.similarity_score for m in matches])), 4),
            "evidence_strength": _strength(int(idx.size)),
        }
        return PatternSearchResult(matches=matches, summary=summary)

    # -- base rates ---------------------------------------------------------

    def base_rate(self, map_name: str | None = None, side: str | None = None) -> dict:
        """Observed win rate for a map/side slice - the honest comparison
        point for any neighbour win rate."""
        df = self.df
        if map_name:
            df = df[df["map"].str.lower() == map_name.strip().lower()]
        if side:
            df = df[df["side"].str.lower() == side.strip().lower()]
        if df.empty:
            return {"rounds": 0, "win_rate": None}
        return {"rounds": int(len(df)), "win_rate": round(float(df["won"].mean()), 4)}


def _strength(n: int) -> str:
    """How much the neighbour win rate can be trusted, by sample size."""
    if n < 30:
        return "very weak"
    if n < 100:
        return "weak"
    if n < 400:
        return "moderate"
    return "strong"


def _clean(value):
    """Make numpy / pandas scalars JSON-serialisable."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if pd.isna(value):
        return None
    return value
