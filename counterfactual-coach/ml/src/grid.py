"""Reader for the GRID VALORANT event feeds.

One file is one series (a best-of-N match). Each line is a JSON envelope
holding one or more events. Feeds are zstd-compressed JSON Lines and are
50-150x larger uncompressed, so everything here STREAMS. Nothing is ever
decompressed to disk - that would also breach the data license.

Structure that matters for Counterfactual Coach:

- An event with includesFullState == True carries a complete seriesState.
  Full states arrive at structural moments: series / map / round start and
  end, freeze time, and bomb plants.
- seriesState.games[].segments[] with type == "round" holds the OUTCOME of
  each round: per team `won`, `winType`, `objectives`, `firstKill`, kills,
  deaths, damageDealt.
- Economy, inventory, abilities and positions live on the GAME-level team
  and player objects and describe the state at that moment, not per round.
  So round-START economy is read from the full state attached to the
  `game-started-round` event for that round.

Put together: stream once, snapshot economy at every round start, then read
outcomes from the final full state, and join the two on round number.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

try:  # Python 3.14+ has zstd in the standard library
    from compression import zstd as _zstd
except ImportError:  # pragma: no cover - older interpreters
    import zstandard as _zstd  # type: ignore[no-redef]

ROUND_START_TYPES = {"game-started-round", "round-started-freezetime"}


# --------------------------------------------------------------------------
# streaming primitives
# --------------------------------------------------------------------------

def read_envelopes(path: Path | str, limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Yield each envelope of a .jsonl.zst feed, in order."""
    with _zstd.open(str(path), "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                return
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_events(path: Path | str, limit: int | None = None) -> Iterator[tuple[dict, dict]]:
    """Yield (envelope, event) pairs, flattening the envelopes."""
    for env in read_envelopes(path, limit=limit):
        for event in env.get("events", []):
            yield env, event


def count_event_types(path: Path | str) -> Counter:
    """Histogram of event types in one feed."""
    return Counter(e["type"] for _, e in iter_events(path))


def final_state(path: Path | str) -> dict[str, Any] | None:
    """The last complete seriesState in the feed: the final box score."""
    last = None
    for _, event in iter_events(path):
        if event.get("includesFullState") and event.get("seriesState"):
            last = event["seriesState"]
    return last


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _rounds_of(game: dict) -> list[dict]:
    return [s for s in (game.get("segments") or []) if s.get("type") == "round"]


def _objective_types(team_segment: dict) -> set[str]:
    return {o.get("type") for o in (team_segment.get("objectives") or [])}


def economy_bucket(team_net_worth: float | None) -> str:
    """Coarse buy classification from a team's netWorth (money + kit, 5 players).

    Use netWorth, NOT loadoutValue. The round-start full state is emitted
    before the buy phase finishes, so loadoutValue there is what the team is
    still holding from last round, not what it is about to buy: its median
    across 14130 team-rounds is only 2250 for a whole team of five. netWorth
    is money-in-hand plus kit, so it is what the team can actually afford.

    A full buy is roughly a rifle (2900) plus heavy shields (1000) per player,
    so about 19500 for five. Thresholds below are a documented heuristic
    calibrated against the observed netWorth distribution (10th pct 9835,
    median 24900, 90th pct 45750). Any claim resting on them is `inferred`,
    never `observed`.
    """
    if team_net_worth is None:
        return "unknown"
    v = float(team_net_worth)
    if v < 10000:
        return "eco"
    if v < 19500:
        return "force"
    if v < 29000:
        return "half"
    return "full"


# --------------------------------------------------------------------------
# round extraction - the Sprint 1 deliverable
# --------------------------------------------------------------------------

def extract_rounds(path: Path | str, series_id: str | None = None) -> list[dict[str, Any]]:
    """One row per (game, round, team) for a single series feed.

    Round-start economy comes from the full state at the round's start.
    Round outcome comes from the final full state's round segments.
    Rolled back games (`series-!started-game`) are dropped.
    """
    path = Path(path)
    if series_id is None:
        # events_{seriesId}_grid.jsonl.zst
        series_id = path.name.split("_")[1] if "_" in path.name else path.stem

    # game_id -> round_number -> {team_id: economy snapshot}
    starts: dict[str, dict[int, dict[str, dict[str, Any]]]] = {}
    rolled_back: set[str] = set()
    last_full: dict[str, Any] | None = None

    for _, event in iter_events(path):
        etype = event.get("type", "")

        if etype == "series-!started-game":
            gid = (event.get("target") or {}).get("id")
            if gid:
                rolled_back.add(str(gid))
            continue

        state = event.get("seriesState")
        if not (event.get("includesFullState") and state):
            continue
        last_full = state

        if etype not in ROUND_START_TYPES:
            continue

        for game in state.get("games") or []:
            rounds = _rounds_of(game)
            if not rounds:
                continue
            rnd = rounds[-1]                      # the round just starting
            rno = rnd.get("sequenceNumber")
            if rno is None:
                continue
            gid = str(game.get("id"))
            bucket = starts.setdefault(gid, {})
            if rno in bucket:
                continue                          # keep the FIRST snapshot
            snap: dict[str, dict[str, Any]] = {}
            for team in game.get("teams") or []:
                players = team.get("players") or []
                snap[str(team.get("id"))] = {
                    "money_start": team.get("money"),
                    "loadout_start": team.get("loadoutValue"),
                    "networth_start": team.get("netWorth"),
                    "score_before": team.get("score"),
                    "agents": ",".join(
                        sorted(
                            (p.get("character") or {}).get("name") or "?"
                            for p in players
                        )
                    ),
                    "ult_points": sum(
                        (p.get("ultimatePoints") or 0) for p in players
                    ),
                    "players_alive": sum(1 for p in players if p.get("alive")),
                }
            bucket[rno] = snap

    if last_full is None:
        return []

    rows: list[dict[str, Any]] = []
    for game in last_full.get("games") or []:
        gid = str(game.get("id"))
        if gid in rolled_back:
            continue
        gmap = ((game.get("map") or {}).get("name"))
        for rnd in _rounds_of(game):
            rno = rnd.get("sequenceNumber")
            teams = rnd.get("teams") or []
            if len(teams) != 2:
                continue
            econ = starts.get(gid, {}).get(rno, {})
            # No round-start full state was emitted for this round, so its
            # economy is genuinely unknown. Flag it rather than imputing a
            # zero, which would silently assert "even economy".
            snapshot_missing = not econ
            for own, opp in ((teams[0], teams[1]), (teams[1], teams[0])):
                tid, oid = str(own.get("id")), str(opp.get("id"))
                e_own, e_opp = econ.get(tid, {}), econ.get(oid, {})
                objs = _objective_types(own)
                rows.append(
                    {
                        "series_id": series_id,
                        "game_id": gid,
                        "game_number": game.get("sequenceNumber"),
                        "map": gmap,
                        "round_number": rno,
                        "round_finished": rnd.get("finished"),
                        "team_id": tid,
                        "team_name": own.get("name"),
                        "side": own.get("side"),
                        "opponent_team_id": oid,
                        "opponent_name": opp.get("name"),
                        # economy at round start
                        "money_start": e_own.get("money_start"),
                        "loadout_start": e_own.get("loadout_start"),
                        "networth_start": e_own.get("networth_start"),
                        "opp_loadout_start": e_opp.get("loadout_start"),
                        "opp_networth_start": e_opp.get("networth_start"),
                        "economy_bucket": economy_bucket(e_own.get("networth_start")),
                        "opp_economy_bucket": economy_bucket(e_opp.get("networth_start")),
                        "economy_delta": (
                            None
                            if e_own.get("networth_start") is None
                            or e_opp.get("networth_start") is None
                            else e_own["networth_start"] - e_opp["networth_start"]
                        ),
                        "score_before": e_own.get("score_before"),
                        "opp_score_before": e_opp.get("score_before"),
                        "agents": e_own.get("agents"),
                        "opp_agents": e_opp.get("agents"),
                        "ult_points_start": e_own.get("ult_points"),
                        "opp_ult_points_start": e_opp.get("ult_points"),
                        "snapshot_missing": snapshot_missing,
                        # outcome
                        "won": own.get("won"),
                        "win_type": own.get("winType") or None,
                        "first_kill": own.get("firstKill"),
                        "planted": "plantBomb" in objs,
                        "exploded": "explodeBomb" in objs,
                        "defused": "defuseBomb" in objs,
                        "orb_captured": "captureUltimateOrb" in objs,
                        "kills": own.get("kills"),
                        "deaths": own.get("deaths"),
                        "damage_dealt": own.get("damageDealt"),
                        "damage_taken": own.get("damageTaken"),
                        "headshots": own.get("headshots"),
                    }
                )
    return rows
