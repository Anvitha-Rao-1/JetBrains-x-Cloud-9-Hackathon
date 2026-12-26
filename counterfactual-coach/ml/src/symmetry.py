"""Symmetric, single-row representation of a round.

The problem this solves
-----------------------
Every round produces two rows, one per team, and they are logically mirror
images: if A wins with probability p, B must win with 1 - p. Training on
both rows let the model disagree with itself. Measured on the v1 model,
p_A + p_B averaged 0.9982 but with a standard deviation of 0.045, and 259
of 7065 rounds disagreed by more than 0.10.

The fix, in two parts
---------------------
1. Train on ONE canonical row per round, with features that are signed and
   team-relative: every feature is either shared by both teams (map, round
   number) or antisymmetric (own minus opponent).

2. Antisymmetrise the prediction. Negating the signed block and leaving the
   shared block alone gives the opponent's view of the same round, so

       p(round) = 0.5 * ( f(x) + 1 - f(negate(x)) )

   is exactly antisymmetric no matter what f learned. The opponent's
   probability is then 1 - p by construction, not by hope.

Choosing the canonical team
---------------------------
The obvious rule - take the smaller team_id - turned out to be biased. GRID
issues lower ids to teams it has covered longer, which are the established
VCT sides; the newer Game Changers teams have higher ids. Measured over
7057 rounds, the team with the lower id wins 57.6% of them. So that rule
quietly selects the stronger team and pushes the training target to 0.579
instead of 0.500, letting team identity in through the back door.

Instead the canonical team is picked by one bit of a BLAKE2b hash of
(game_id, round_number). That is deterministic, reproducible across runs
and machines, independent of row order, and independent of who the teams
are. Measured win rate: 0.4972.

Either way the antisymmetrised prediction is unchanged by the choice: had
the other team been canonical, every signed feature would negate and the
label would flip, and p(negate(x)) == 1 - p(x) holds regardless. The hash
matters for the TRAINING target, not for the output.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# agent roles
# ---------------------------------------------------------------------------
# Riot's four published roles. `miks` and `veto` are agents newer than this
# mapping; they are deliberately left as "unknown" rather than guessed, and
# counted separately so the gap is visible instead of silently miscounted.
AGENT_ROLES: dict[str, str] = {
    "jett": "duelist", "raze": "duelist", "phoenix": "duelist",
    "reyna": "duelist", "yoru": "duelist", "neon": "duelist",
    "iso": "duelist", "waylay": "duelist",
    "sova": "initiator", "breach": "initiator", "skye": "initiator",
    "kay/o": "initiator", "fade": "initiator", "gekko": "initiator",
    "tejo": "initiator",
    "brimstone": "controller", "omen": "controller", "viper": "controller",
    "astra": "controller", "harbor": "controller", "clove": "controller",
    "killjoy": "sentinel", "cypher": "sentinel", "sage": "sentinel",
    "chamber": "sentinel", "deadlock": "sentinel", "vyse": "sentinel",
}
ROLES = ("duelist", "initiator", "controller", "sentinel", "unknown")


def role_counts(agents: str | None) -> dict[str, int]:
    """How many of each role in a comma-separated agent list."""
    out = {r: 0 for r in ROLES}
    if not isinstance(agents, str) or not agents:
        return out
    for a in agents.split(","):
        a = a.strip().lower()
        if a:
            out[AGENT_ROLES.get(a, "unknown")] += 1
    return out


# ---------------------------------------------------------------------------
# canonical row selection
# ---------------------------------------------------------------------------

ROUND_KEY = ["game_id", "round_number"]


def _round_bit(game_id: str, round_number) -> int:
    """One stable bit from the round key. Same answer on every machine."""
    key = f"{game_id}|{round_number}".encode("utf-8")
    return int(hashlib.blake2b(key, digest_size=8).hexdigest(), 16) & 1


def pick_canonical(rounds: pd.DataFrame, rule: str = "hash") -> pd.DataFrame:
    """One row per round, chosen deterministically.

    rule="hash" (default): a BLAKE2b bit of (game_id, round_number) picks
    which of the two teams, sorted by team_id, is canonical. Independent of
    team identity, so the target stays near 0.500.

    rule="team_id": the smaller team_id. Kept for comparison only - it is
    biased to 0.579 because GRID's lower ids belong to stronger teams.
    """
    df = rounds.copy()
    df["team_id"] = df["team_id"].astype(str)
    df["opponent_team_id"] = df["opponent_team_id"].astype(str)
    df = df.sort_values(ROUND_KEY + ["team_id"], kind="mergesort")

    if rule == "team_id":
        return df.groupby(ROUND_KEY, as_index=False, sort=False).head(1).reset_index(drop=True)
    if rule != "hash":
        raise ValueError(f"unknown rule {rule!r}; expected 'hash' or 'team_id'")

    rank = df.groupby(ROUND_KEY, sort=False).cumcount()
    bit = [
        _round_bit(g, r)
        for g, r in zip(df["game_id"].astype(str), df["round_number"])
    ]
    return df[rank.to_numpy() == np.asarray(bit)].reset_index(drop=True)


def drop_invalid_rounds(rounds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off rounds where the two rows do not record exactly one winner.

    These are feed gaps: both teams show won=False. Training on them teaches
    the model a contradiction. Returned separately so they are reported, not
    silently dropped.
    """
    winners = rounds.groupby(ROUND_KEY)["won"].transform("sum")
    bad = rounds[winners != 1]
    good = rounds[winners == 1]
    return good.reset_index(drop=True), bad.reset_index(drop=True)


# ---------------------------------------------------------------------------
# feature construction
# ---------------------------------------------------------------------------

# Signed features negate when the canonical team swaps.
SIGNED_FEATURES = [
    "networth_delta",
    "networth_log_ratio",
    "loadout_delta",
    "score_diff",
    "ult_delta",
    "side_sign",
    "duelist_delta",
    "initiator_delta",
    "controller_delta",
    "sentinel_delta",
    "match_point_delta",
]
# Shared features are identical for both teams of a round.
SHARED_FEATURES = [
    "round_number",
    "is_pistol",
    "round_phase",
    "total_networth",
    "snapshot_missing",
]
BASE_FEATURES = SIGNED_FEATURES + SHARED_FEATURES


def _safe_log_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    """log(a / b), guarded. Antisymmetric: swapping a and b negates it."""
    a = pd.to_numeric(a, errors="coerce").clip(lower=1.0)
    b = pd.to_numeric(b, errors="coerce").clip(lower=1.0)
    return np.log(a) - np.log(b)


def _phase(round_number: pd.Series) -> pd.Series:
    """0 pistol, 1 early, 2 mid, 3 late, 4 overtime. Shared by both teams."""
    r = pd.to_numeric(round_number, errors="coerce").fillna(0)
    return pd.Series(
        np.select(
            [r.isin([1, 13]), r <= 6, r <= 18, r <= 24],
            [0, 1, 2, 3],
            default=4,
        ),
        index=round_number.index,
        dtype=float,
    )


def build_features(canonical: pd.DataFrame) -> pd.DataFrame:
    """Signed + shared features for canonical rows. All round-start only."""
    df = canonical
    n = pd.to_numeric(df["networth_start"], errors="coerce")
    on = pd.to_numeric(df["opp_networth_start"], errors="coerce")
    ld = pd.to_numeric(df.get("loadout_start"), errors="coerce")
    old = pd.to_numeric(df.get("opp_loadout_start"), errors="coerce")
    sc = pd.to_numeric(df.get("score_before"), errors="coerce").fillna(0)
    osc = pd.to_numeric(df.get("opp_score_before"), errors="coerce").fillna(0)
    ult = pd.to_numeric(df.get("ult_points_start"), errors="coerce").fillna(0)
    oult = pd.to_numeric(df.get("opp_ult_points_start"), errors="coerce").fillna(0)

    own_roles = pd.DataFrame(list(df["agents"].map(role_counts)), index=df.index)
    opp_roles = pd.DataFrame(list(df["opp_agents"].map(role_counts)), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["networth_delta"] = (n - on).fillna(0)
    out["networth_log_ratio"] = _safe_log_ratio(n, on).fillna(0)
    out["loadout_delta"] = (ld - old).fillna(0)
    out["score_diff"] = sc - osc
    out["ult_delta"] = ult - oult
    out["side_sign"] = np.where(df["side"].str.lower() == "attacker", 1.0, -1.0)
    for role in ("duelist", "initiator", "controller", "sentinel"):
        out[f"{role}_delta"] = (own_roles[role] - opp_roles[role]).astype(float)
    # A team on 12 rounds is one from winning the map; both sides play
    # differently. Antisymmetric by construction.
    out["match_point_delta"] = (sc >= 12).astype(float) - (osc >= 12).astype(float)

    out["round_number"] = pd.to_numeric(df["round_number"], errors="coerce").fillna(0)
    out["is_pistol"] = out["round_number"].isin([1, 13]).astype(float)
    out["round_phase"] = _phase(df["round_number"]).to_numpy()
    out["total_networth"] = (n + on).fillna(0)
    out["snapshot_missing"] = (
        df["snapshot_missing"].astype(float) if "snapshot_missing" in df else 0.0
    )
    return out[BASE_FEATURES]


SIGNED_PREFIX = "sx_"   # map-by-side interaction columns, which also flip


def signed_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c in SIGNED_FEATURES or c.startswith(SIGNED_PREFIX)]


def negate(X: pd.DataFrame) -> pd.DataFrame:
    """The opponent's view of the same round.

    Signed columns flip, shared columns are untouched. Map one-hot columns
    are shared (the map does not change when you swap teams); the map-by-side
    interaction columns carry the SIGNED_PREFIX and do flip, because side
    flips.
    """
    out = X.copy()
    for col in signed_columns(out):
        out[col] = -out[col]
    return out


def add_map_features(X: pd.DataFrame, maps: pd.Series,
                     vocabulary: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One-hot the map, plus a map-by-side interaction.

    The map alone is shared by both teams. The interaction is the map times
    side_sign, which captures that attacker advantage differs per map - on
    some maps it is worth several percent, on others nothing. It flips with
    side, so it is signed.

    `vocabulary` is fixed from the TRAINING split so validation and test get
    the same columns in the same order, including maps they never saw.
    """
    m = maps.fillna("unknown").astype(str).str.lower()
    vocab = sorted(m.unique()) if vocabulary is None else list(vocabulary)
    out = X.copy()
    for name in vocab:
        hit = (m == name).astype(float).to_numpy()
        out[f"map_{name}"] = hit
        out[f"{SIGNED_PREFIX}map_{name}"] = hit * out["side_sign"].to_numpy()
    return out, vocab


def target(canonical: pd.DataFrame) -> np.ndarray:
    return canonical["won"].astype(int).to_numpy()


# ---------------------------------------------------------------------------
# antisymmetric prediction
# ---------------------------------------------------------------------------

class SymmetricModel:
    """Wraps a fitted estimator so predictions are exactly antisymmetric.

    p(x) = 0.5 * ( f(x) + 1 - f(negate(x)) )

    Then p(negate(x)) == 1 - p(x) exactly, for any f. Keeps the sklearn
    predict_proba signature, so nothing downstream has to change.
    """

    def __init__(self, estimator, feature_names: list[str]) -> None:
        self.estimator = estimator
        self.feature_names = list(feature_names)

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X[self.feature_names])[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = 0.5 * (self._raw(X) + 1.0 - self._raw(negate(X)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
