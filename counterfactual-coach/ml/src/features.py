"""Turn a round into a feature vector.

Both sides of pattern search use this: the historical corpus is vectorised
once, and the incoming query is vectorised the same way, so distances mean
the same thing on both sides.

Design notes
------------
`map` and `side` are NOT in the vector. They are hard filters, because a
round on Ascent is not a near-miss for a round on Bind - it is a different
question. Filtering first also keeps the distance computation small.

Agent composition is handled separately from the numeric block, with Jaccard
overlap on the set of five agents, because one-hot encoding 29 agents would
swamp the four numeric features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Ordered so the ordinal encoding is meaningful: poorer -> richer.
BUCKET_ORDER = ("unknown", "eco", "force", "half", "full")
BUCKET_TO_INT = {b: i - 1 for i, b in enumerate(BUCKET_ORDER)}  # unknown -> -1

# Numeric features, and how much each counts toward the distance.
# economy_delta dominates because it is the only feature measured to be
# monotonically related to the outcome (see docs/dataset-schema.md section 5).
NUMERIC_WEIGHTS: dict[str, float] = {
    "economy_delta": 2.0,
    "score_diff": 1.0,
    "round_number": 0.5,
    "ult_points_start": 0.5,
    "economy_bucket_ord": 1.5,
    "opp_economy_bucket_ord": 1.0,
}
COMP_WEIGHT = 1.0          # weight of (1 - Jaccard) on agent composition


def _split_agents(value: object) -> frozenset[str]:
    if not isinstance(value, str) or not value:
        return frozenset()
    return frozenset(a.strip() for a in value.split(",") if a.strip())


def prepare(rounds: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns the vectoriser needs. Does not mutate input."""
    df = rounds.copy()
    df["score_diff"] = (
        pd.to_numeric(df.get("score_before"), errors="coerce").fillna(0)
        - pd.to_numeric(df.get("opp_score_before"), errors="coerce").fillna(0)
    )
    df["economy_bucket_ord"] = df["economy_bucket"].map(BUCKET_TO_INT).fillna(-1)
    df["opp_economy_bucket_ord"] = df["opp_economy_bucket"].map(BUCKET_TO_INT).fillna(-1)
    for col in ("economy_delta", "round_number", "ult_points_start"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce").fillna(0)
    df["agent_set"] = df["agents"].map(_split_agents)
    df["opp_agent_set"] = df["opp_agents"].map(_split_agents)
    return df


@dataclass
class RoundQuery:
    """One round to search for, or to predict. Mirrors the API request."""

    map: str
    side: str
    economy_delta: float = 0.0
    economy_bucket: str = "unknown"
    opp_economy_bucket: str = "unknown"
    score_diff: float = 0.0
    round_number: float = 13.0
    ult_points_start: float = 0.0
    agents: Sequence[str] = field(default_factory=tuple)

    def numeric(self) -> dict[str, float]:
        return {
            "economy_delta": float(self.economy_delta),
            "score_diff": float(self.score_diff),
            "round_number": float(self.round_number),
            "ult_points_start": float(self.ult_points_start),
            "economy_bucket_ord": float(BUCKET_TO_INT.get(self.economy_bucket, -1)),
            "opp_economy_bucket_ord": float(BUCKET_TO_INT.get(self.opp_economy_bucket, -1)),
        }

    def agent_set(self) -> frozenset[str]:
        return frozenset(a.strip().lower() for a in self.agents if a and a.strip())


class Scaler:
    """Standardise the numeric block so one feature cannot dominate by unit.

    economy_delta runs to +/-40000 while score_diff runs to +/-12. Without
    scaling, credits would be the only feature that mattered.
    """

    def __init__(self) -> None:
        self.mean_: dict[str, float] = {}
        self.std_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "Scaler":
        for col in NUMERIC_WEIGHTS:
            values = pd.to_numeric(df[col], errors="coerce")
            self.mean_[col] = float(values.mean())
            std = float(values.std(ddof=0))
            self.std_[col] = std if std > 1e-9 else 1.0
        return self

    def transform_frame(self, df: pd.DataFrame) -> np.ndarray:
        cols = list(NUMERIC_WEIGHTS)
        out = np.empty((len(df), len(cols)), dtype=float)
        for j, col in enumerate(cols):
            values = pd.to_numeric(df[col], errors="coerce").fillna(self.mean_[col])
            out[:, j] = (values - self.mean_[col]) / self.std_[col]
        return out

    def transform_query(self, query: RoundQuery) -> np.ndarray:
        raw = query.numeric()
        cols = list(NUMERIC_WEIGHTS)
        return np.array(
            [(raw[c] - self.mean_[c]) / self.std_[c] for c in cols], dtype=float
        )


def weight_vector() -> np.ndarray:
    return np.array([NUMERIC_WEIGHTS[c] for c in NUMERIC_WEIGHTS], dtype=float)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Overlap of two agent compositions, 0.0 to 1.0. Empty sets -> 0.0."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def comp_distance(query_set: frozenset[str], sets: Iterable[frozenset[str]]) -> np.ndarray:
    return np.array([1.0 - jaccard(query_set, s) for s in sets], dtype=float)


MODEL_FEATURES = list(NUMERIC_WEIGHTS) + ["is_attacker"]


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Feature table for the win-probability model.

    Deliberately excludes anything that happens DURING the round - kills,
    damage, plants, first blood. Those leak the outcome. The model answers
    "given the round-start state, who wins?", which is the only question a
    counterfactual can act on.
    """
    out = df[list(NUMERIC_WEIGHTS)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    out["is_attacker"] = (df["side"] == "attacker").astype(int)
    return out
