"""Candidate feature groups for the v3 experiment. AUDIT MODULE.

Nothing here is wired into the production model. Every feature is either
shared by both teams or antisymmetric (own minus opponent), so the canonical
symmetry guarantee survives.

Three groups are buildable from the corpus as it stands:

  A  team strength   Elo and map-specific Elo, strictly past-only
  C  composition     agent roles, ultimate readiness, comp shape
  D  match context   half, overtime, bonus round, previous-round state

Group B (weapon value, rifle count, armour, utility capacity) is NOT
buildable: src/grid.py stores only team aggregates. The raw feed does carry
player.inventory.items, player.currentArmor and per-ability charges at the
round-start snapshot, so it is extractable, but only by re-running the full
857-series build.

Temporal discipline for Elo
---------------------------
Ratings are built by walking games in chronological order and recording each
team's rating BEFORE that game, then updating with the result. A round in
game G therefore sees only games that finished before G started. This is
strictly past-only, which is stronger than fold-local: it holds no matter
how the folds fall.

Cold start is real and is not hidden. 24 of 160 teams appear in fewer than
three series, and every team's first game has the default rating. A
`elo_games_played_min` feature exposes how much history the rating rests on,
so a model can learn to discount a thin one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .symmetry import ROLES, role_counts

ELO_START = 1500.0
ELO_K = 24.0


# ---------------------------------------------------------------------------
# A. team strength
# ---------------------------------------------------------------------------

def build_elo(rounds: pd.DataFrame, k: float = ELO_K) -> pd.DataFrame:
    """Pre-game Elo per (game_id, team_id), overall and per map.

    One update per GAME (map), not per round: a round is not an independent
    contest, and updating per round would let a 13-0 scoreline move a rating
    thirteen times.
    """
    games = (rounds.groupby(["series_id", "game_id", "map", "team_id"], as_index=False)
                   .agg(scheduled_start=("scheduled_start", "first"),
                        game_number=("game_number", "first"),
                        rounds_won=("won", "sum")))
    games["scheduled_start"] = pd.to_datetime(games["scheduled_start"], errors="coerce", utc=True)
    games = games.sort_values(["scheduled_start", "series_id", "game_number", "team_id"],
                              kind="mergesort")

    overall: dict[str, float] = {}
    per_map: dict[tuple[str, str], float] = {}
    played: dict[str, int] = {}
    out = []

    for (sid, gid, mp), grp in games.groupby(["series_id", "game_id", "map"], sort=False):
        if len(grp) != 2:
            continue
        a, b = grp.iloc[0], grp.iloc[1]
        ta, tb = str(a.team_id), str(b.team_id)
        ra, rb = overall.get(ta, ELO_START), overall.get(tb, ELO_START)
        ma = per_map.get((ta, mp), ELO_START)
        mb = per_map.get((tb, mp), ELO_START)

        for t, r_, m_ in ((ta, ra, ma), (tb, rb, mb)):
            out.append({"game_id": gid, "team_id": t, "elo": r_, "map_elo": m_,
                        "elo_games": played.get(t, 0)})

        # result of this map, from rounds won
        if a.rounds_won == b.rounds_won:
            sa = 0.5
        else:
            sa = 1.0 if a.rounds_won > b.rounds_won else 0.0
        ea = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
        overall[ta] = ra + k * (sa - ea)
        overall[tb] = rb + k * ((1 - sa) - (1 - ea))
        ema = 1.0 / (1.0 + 10 ** ((mb - ma) / 400.0))
        per_map[(ta, mp)] = ma + k * (sa - ema)
        per_map[(tb, mp)] = mb + k * ((1 - sa) - (1 - ema))
        played[ta] = played.get(ta, 0) + 1
        played[tb] = played.get(tb, 0) + 1

    return pd.DataFrame(out)


def group_a(canonical: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    """Elo deltas. Antisymmetric by construction."""
    e = elo.set_index(["game_id", "team_id"])
    own = e.reindex(list(zip(canonical["game_id"], canonical["team_id"].astype(str))))
    opp = e.reindex(list(zip(canonical["game_id"], canonical["opponent_team_id"].astype(str))))
    out = pd.DataFrame(index=canonical.index)
    out["elo_delta"] = (own["elo"].to_numpy() - opp["elo"].to_numpy())
    out["map_elo_delta"] = (own["map_elo"].to_numpy() - opp["map_elo"].to_numpy())
    out["elo_games_min"] = np.minimum(own["elo_games"].to_numpy(),
                                      opp["elo_games"].to_numpy())   # shared
    return out.fillna(0.0)


# ---------------------------------------------------------------------------
# C. composition
# ---------------------------------------------------------------------------

def group_c(canonical: pd.DataFrame) -> pd.DataFrame:
    own = pd.DataFrame(list(canonical["agents"].map(role_counts)), index=canonical.index)
    opp = pd.DataFrame(list(canonical["opp_agents"].map(role_counts)), index=canonical.index)
    out = pd.DataFrame(index=canonical.index)
    for role in ("duelist", "initiator", "controller", "sentinel"):
        out[f"{role}_delta"] = (own[role] - opp[role]).astype(float)
    # Ultimate readiness: VALORANT ultimates cost 6-8 points, so this is a
    # coarse "how many ults are probably up" rather than an exact count.
    own_ult = pd.to_numeric(canonical["ult_points_start"], errors="coerce").fillna(0)
    opp_ult = pd.to_numeric(canonical["opp_ult_points_start"], errors="coerce").fillna(0)
    out["ult_ready_delta"] = (own_ult // 7) - (opp_ult // 7)
    out["ult_total"] = own_ult + opp_ult                       # shared
    out["comp_overlap"] = [
        len(set(str(a).split(",")) & set(str(b).split(","))) if isinstance(a, str) and isinstance(b, str) else 0
        for a, b in zip(canonical["agents"], canonical["opp_agents"])
    ]                                                          # shared
    return out


# ---------------------------------------------------------------------------
# D. match and round context
# ---------------------------------------------------------------------------

def group_d(rounds: pd.DataFrame, canonical: pd.DataFrame) -> pd.DataFrame:
    """Lagged, strictly pre-round context.

    Every lagged value is shifted within (game_id, team_id) before use, so
    the current round's outcome never reaches its own features.
    """
    g = rounds.sort_values(["game_id", "team_id", "round_number"]).copy()
    grp = g.groupby(["game_id", "team_id"], sort=False)
    g["prev_won"] = grp["won"].shift(1).astype("float")
    g["prev2_won"] = grp["won"].shift(2).astype("float")
    # streak of wins immediately before this round
    g["win_streak"] = (grp["won"].apply(lambda s: s.shift(1, fill_value=False)
                                          .groupby((~s.shift(1, fill_value=False)).cumsum())
                                          .cumsum()).to_numpy())
    # bonus round: the round right after winning a pistol round
    g["won_pistol"] = np.where(g["round_number"].isin([1, 13]), g["won"].astype(float), np.nan)
    g["last_pistol_won"] = grp["won_pistol"].ffill().shift(1)

    keep = ["game_id", "team_id", "round_number", "prev_won", "prev2_won",
            "win_streak", "last_pistol_won"]
    lag = g[keep]
    key = ["game_id", "round_number"]
    own = lag.merge(canonical[key + ["team_id"]].assign(team_id=lambda d: d.team_id.astype(str)),
                    on=key + ["team_id"], how="right")
    opp = lag.rename(columns={"team_id": "opponent_team_id"}).merge(
        canonical[key + ["opponent_team_id"]].assign(
            opponent_team_id=lambda d: d.opponent_team_id.astype(str)),
        on=key + ["opponent_team_id"], how="right")

    rn = pd.to_numeric(canonical["round_number"], errors="coerce").fillna(0)
    out = pd.DataFrame(index=canonical.index)
    out["prev_won_delta"] = (own["prev_won"].fillna(0.5).to_numpy()
                             - opp["prev_won"].fillna(0.5).to_numpy())
    out["prev2_won_delta"] = (own["prev2_won"].fillna(0.5).to_numpy()
                              - opp["prev2_won"].fillna(0.5).to_numpy())
    out["streak_delta"] = (own["win_streak"].fillna(0).to_numpy()
                           - opp["win_streak"].fillna(0).to_numpy())
    out["pistol_won_delta"] = (own["last_pistol_won"].fillna(0.5).to_numpy()
                               - opp["last_pistol_won"].fillna(0.5).to_numpy())
    out["is_second_half"] = ((rn > 12) & (rn <= 24)).astype(float).to_numpy()   # shared
    out["is_overtime"] = (rn > 24).astype(float).to_numpy()                      # shared
    out["is_bonus_round"] = rn.isin([2, 14]).astype(float).to_numpy()            # shared
    return out


SIGNED_V3 = [
    "elo_delta", "map_elo_delta",
    "duelist_delta", "initiator_delta", "controller_delta", "sentinel_delta",
    "ult_ready_delta",
    "prev_won_delta", "prev2_won_delta", "streak_delta", "pistol_won_delta",
]
SHARED_V3 = ["elo_games_min", "ult_total", "comp_overlap",
             "is_second_half", "is_overtime", "is_bonus_round"]
