"""FastAPI router for the two Person C endpoints.

Person A mounts this on the backend app:

    from ml.src.api import router as intelligence_router
    app.include_router(intelligence_router, prefix="/api/v1")

The corpus and model load once, lazily, on first request. Both live in
gitignored folders, so a fresh clone must build them first:

    python -m src.build_dataset --limit 150
    python -m src.model
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import (config, explain as explain_mod, final_model as fm,
               model as model_mod, retrieval, simulate)
from .features import RoundQuery

router = APIRouter(tags=["intelligence"])


# --------------------------------------------------------------------------
# lazy singletons
# --------------------------------------------------------------------------

def startup_check() -> dict:
    """Validate configuration and corpus BEFORE the first request.

    Mount-time call for the serving app:

        from ml.src.api import router, startup_check
        startup_check()
        app.include_router(router, prefix="/api/v1")

    It raises rather than returning a degraded state, so a misconfigured
    public deployment fails to start instead of quietly serving licensed
    data on its first request.
    """
    mode = config.data_mode()            # raises if unset-and-required, or invalid
    corpus, model = config.corpus_path(), config.model_path()
    missing = [p.name for p in (corpus, model) if not p.exists()]
    if missing:
        raise config.UnsafeDeployment(
            f"mode={mode} but these are missing: {missing}. "
            "Build them before starting the service."
        )
    rounds = get_rounds()                # this also runs the prefix guard
    return {"data_mode": mode, "rounds": int(len(rounds)),
            "series": int(rounds["series_id"].nunique()),
            "corpus": corpus.name, "model": model.name}


@lru_cache(maxsize=1)
def get_rounds() -> "pd.DataFrame":
    """The corpus CFC_DATA_MODE selects: the licensed GRID rounds locally,
    or the synthetic corpus on a public instance."""
    import pandas as pd

    path = config.corpus_path()
    if not path.exists():
        hint = ("python -m src.synthetic" if config.is_public()
                else "python -m src.build_dataset")
        raise HTTPException(
            status_code=503,
            detail=f"Corpus {path.name} not built. Run: {hint}",
        )
    df = pd.read_parquet(path)
    # Fail closed: in synthetic mode every series id must be synthetic.
    config.assert_corpus_matches_mode(df["series_id"])
    return df


@lru_cache(maxsize=1)
def get_index() -> retrieval.PatternIndex:
    return retrieval.PatternIndex(get_rounds())


@lru_cache(maxsize=1)
def get_model():
    import joblib

    config.data_mode()          # raises on unset-and-required, or invalid
    path = config.model_path()
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model {path.name} not trained. Run: python -m src.model",
        )
    return joblib.load(path)


# --------------------------------------------------------------------------
# schemas
# --------------------------------------------------------------------------

Side = Literal["attacker", "defender"]
Bucket = Literal["eco", "force", "half", "full", "unknown"]


class RoundState(BaseModel):
    """Round-start state. Mirrors one row of the extracted round corpus."""

    map: str = Field(..., examples=["ascent"])
    side: Side = "attacker"
    economy_delta: float = Field(
        0.0, description="Own net worth minus opponent's, at round start"
    )
    economy_bucket: Bucket = "unknown"
    opp_economy_bucket: Bucket = "unknown"
    score_diff: float = 0.0
    round_number: float = 13.0
    ult_points_start: float = 0.0
    agents: list[str] = Field(default_factory=list, max_length=5)

    # Context the frozen 22-feature model needs. The browse endpoints fill
    # these from the round, so editing economy does not silently reset a
    # team's Elo or momentum to neutral. Hand-built states leave them at 0,
    # which reads as "no advantage either way".
    total_networth: float | None = Field(
        None, description="Both teams' net worth summed, at round start")
    opp_ult_points_start: float = 0.0
    elo_delta: float = 0.0
    map_elo_delta: float = 0.0
    elo_games_min: float = 0.0
    prev_won_delta: float = 0.0
    prev2_won_delta: float = 0.0
    streak_delta: float = 0.0
    pistol_won_delta: float = 0.0
    match_point_delta: float = 0.0

    def to_query(self) -> RoundQuery:
        q = RoundQuery(
            map=self.map, side=self.side, economy_delta=self.economy_delta,
            economy_bucket=self.economy_bucket,
            opp_economy_bucket=self.opp_economy_bucket,
            score_diff=self.score_diff, round_number=self.round_number,
            ult_points_start=self.ult_points_start, agents=tuple(self.agents),
        )
        # RoundQuery is the retrieval vector and has no slot for these, so
        # they ride along for the frozen model's row builder to pick up.
        for extra in ("total_networth", "opp_ult_points_start", "elo_delta",
                      "map_elo_delta", "elo_games_min", "prev_won_delta",
                      "prev2_won_delta", "streak_delta", "pistol_won_delta",
                      "match_point_delta"):
            setattr(q, extra, getattr(self, extra))
        return q


class PatternSearchRequest(BaseModel):
    map: str
    side: Side = "attacker"
    economy_range: tuple[float, float] | None = Field(
        None,
        description=("Filter on economy DELTA, not an absolute credit band. "
                     "Absolute bands are confounded by round number."),
    )
    tactic_features: RoundState | None = None
    top_k: int = Field(10, ge=1, le=100)
    exclude_game_id: str | None = None


class SimulateRequest(BaseModel):
    original_state: RoundState
    counterfactual_state: RoundState
    runs: int = Field(1000, ge=10, le=20000)


class ExplainRequest(BaseModel):
    original_state: dict[str, Any]
    counterfactual_state: dict[str, Any]
    simulation_results: dict[str, Any]
    historical_evidence: dict[str, Any]
    use_llm: bool = True


class AnalyseRequest(BaseModel):
    """One call that runs retrieval, simulation and explanation together."""

    original_state: RoundState
    counterfactual_state: RoundState
    runs: int = Field(1000, ge=10, le=20000)
    top_k: int = Field(10, ge=1, le=50)
    use_llm: bool = True


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------

@router.get("/intelligence/health")
def intelligence_health() -> dict:
    corpus, mdl = config.corpus_path(), config.model_path()
    return {
        "status": "healthy" if corpus.exists() and mdl.exists() else "degraded",
        "data_mode": config.data_mode(),
        "synthetic": config.is_public(),
        "data_notice": (
            "This instance serves SYNTHETIC rounds generated from published "
            "aggregate statistics. No professional match data is served. "
            "Model scores quoted in the write-up were measured on the real "
            "GRID corpus, not on this one."
            if config.is_public() else
            "Serving the licensed GRID corpus. Local use only; do not deploy."
        ),
        "corpus_built": corpus.exists(),
        "model_trained": mdl.exists(),
        "llm_configured": bool(__import__("os").getenv("ANTHROPIC_API_KEY")),
    }


# --------------------------------------------------------------------------
# browse: what the frontend needs to let a user pick a round
# --------------------------------------------------------------------------
# These are reads over the loaded corpus, not analysis. Which corpus they
# read is decided by CFC_DATA_MODE, so a public instance exposes only
# synthetic rounds through them.

@router.get("/matches")
def list_matches(event: str | None = None, team: str | None = None,
                 limit: int = 50, offset: int = 0) -> dict:
    """Series (matches), newest first. The top level of the picker."""
    df = get_rounds()
    g = (df.groupby("series_id")
           .agg(event=("event", "first"), stage=("stage", "first"),
                scheduled_start=("scheduled_start", "first"),
                maps=("game_id", "nunique"), rounds=("round_number", "size"))
           .reset_index())
    teams = (df.groupby("series_id")["team_name"]
               .apply(lambda s: sorted(set(s))).rename("teams").reset_index())
    g = g.merge(teams, on="series_id")
    g["rounds"] = (g["rounds"] // 2).astype(int)

    if event:
        g = g[g["event"].str.contains(event, case=False, na=False)]
    if team:
        g = g[g["teams"].apply(lambda ts: any(team.lower() in t.lower() for t in ts))]

    g = g.sort_values("scheduled_start", ascending=False)
    total = len(g)
    page = g.iloc[offset:offset + min(limit, 200)]
    return {"total": int(total), "offset": offset, "count": len(page),
            "data_mode": config.data_mode(),
            "matches": page.to_dict("records")}


@router.get("/matches/{series_id}/games")
def list_games(series_id: str) -> dict:
    """Maps played in one series."""
    df = get_rounds()
    sub = df[df["series_id"].astype(str) == str(series_id)]
    if sub.empty:
        raise HTTPException(404, f"No series {series_id}")
    out = []
    for gid, g in sub.groupby("game_id"):
        last = g[g["round_number"] == g["round_number"].max()]
        scores = {r.team_name: int(r.score_before) + int(bool(r.won))
                  for r in last.itertuples()}
        out.append({
            "game_id": gid,
            "game_number": int(g["game_number"].iloc[0]),
            "map": g["map"].iloc[0],
            "rounds": int(g["round_number"].max()),
            "score": scores,
            "winner": max(scores, key=scores.get) if scores else None,
        })
    return {"series_id": series_id, "data_mode": config.data_mode(),
            "games": sorted(out, key=lambda d: d["game_number"])}


@router.get("/games/{game_id}/rounds")
def list_rounds(game_id: str) -> dict:
    """Every round of one map, as a timeline for the round picker."""
    df = get_rounds()
    sub = df[df["game_id"].astype(str) == str(game_id)]
    if sub.empty:
        raise HTTPException(404, f"No game {game_id}")
    out = []
    for rno, r in sub.groupby("round_number"):
        win = r[r["won"]]
        out.append({
            "round_number": int(rno),
            "map": r["map"].iloc[0],
            "winner": (win["team_name"].iloc[0] if len(win) else None),
            "winning_side": (win["side"].iloc[0] if len(win) else None),
            "win_type": (win["win_type"].iloc[0] if len(win) else None),
            "planted": bool(r["planted"].any()),
            "score_before": {x.team_name: int(x.score_before) for x in r.itertuples()},
            "economy": {x.team_name: int(x.networth_start) for x in r.itertuples()},
        })
    return {"game_id": game_id, "data_mode": config.data_mode(),
            "rounds": sorted(out, key=lambda d: d["round_number"])}


@router.get("/rounds/{game_id}/{round_number}")
def get_round(game_id: str, round_number: int) -> dict:
    """One round as two ready-to-edit RoundState objects, one per team.

    This is what prefills the scenario editor, so a user changes real values
    instead of typing them from nothing.
    """
    df = get_rounds()
    sub = df[(df["game_id"].astype(str) == str(game_id))
             & (df["round_number"] == round_number)]
    if sub.empty:
        raise HTTPException(404, f"No round {round_number} in game {game_id}")
    teams = []
    for r in sub.itertuples():
        teams.append({
            "team_id": str(r.team_id), "team_name": r.team_name,
            "opponent_name": r.opponent_name,
            "state": {
                "map": r.map, "side": r.side,
                "economy_delta": float(r.economy_delta),
                "economy_bucket": r.economy_bucket,
                "opp_economy_bucket": r.opp_economy_bucket,
                "score_diff": float(r.score_before) - float(r.opp_score_before),
                "round_number": float(r.round_number),
                "ult_points_start": float(r.ult_points_start),
                "opp_ult_points_start": float(getattr(r, "opp_ult_points_start", 0) or 0),
                "total_networth": float(r.networth_start) + float(r.opp_networth_start),
                "match_point_delta": float(r.score_before >= 12) - float(r.opp_score_before >= 12),
                "agents": [a for a in str(r.agents).split(",") if a],
            },
            "actual_outcome": {
                "won": bool(r.won), "win_type": r.win_type,
                "first_kill": bool(r.first_kill), "planted": bool(r.planted),
            },
        })
    return {"game_id": game_id, "round_number": round_number,
            "data_mode": config.data_mode(), "teams": teams}


@router.post("/patterns/search")
def patterns_search(req: PatternSearchRequest) -> dict:
    index = get_index()
    state = req.tactic_features or RoundState(map=req.map, side=req.side)
    query = state.to_query()
    query.map, query.side = req.map, req.side

    result = index.search(
        query,
        top_k=req.top_k,
        economy_range=req.economy_range,
        exclude_game_id=req.exclude_game_id,
    )
    payload = result.to_dict()
    payload["base_rate"] = index.base_rate(req.map, req.side)
    payload["data_mode"] = config.data_mode()
    return payload


def _predictor(model):
    """How a RoundQuery becomes a probability for the loaded model.

    The frozen candidate takes the 22 base+A+D columns, which RoundQuery
    alone does not describe, so it gets its own row builder. A v1-era
    pipeline keeps the old seven-feature path.
    """
    if isinstance(model, (fm.__dict__.get("CalibratedSymmetric", ()),)) or \
            hasattr(model, "feature_names"):
        return lambda q: fm.predict_proba(model, q)
    return None


@router.post("/simulate/compare")
def simulate_compare(req: SimulateRequest) -> dict:
    model = get_model()
    out = simulate.compare(
        model,
        req.original_state.to_query(),
        req.counterfactual_state.to_query(),
        runs=req.runs,
        predictor=_predictor(model),
    )
    out["data_mode"] = config.data_mode()
    return out


@router.post("/explain")
def post_explain(req: ExplainRequest) -> dict:
    # This endpoint transforms inputs the caller supplies and reads neither
    # the corpus nor the model, so it has no data of its own to label. It
    # reports data_mode anyway, so a client can treat every response in the
    # contract the same way rather than special-casing this one.
    out = explain_mod.explain(
        req.original_state, req.counterfactual_state,
        req.simulation_results, req.historical_evidence,
        use_llm=req.use_llm,
    ).to_dict()
    out["data_mode"] = config.data_mode()
    return out


@router.post("/analyse")
def analyse(req: AnalyseRequest) -> dict:
    """Retrieval + simulation + explanation in one call.

    This is the endpoint the frontend actually wants: one round in, one
    fully-labelled counterfactual out.
    """
    index, pipe = get_index(), get_model()

    evidence = index.search(req.counterfactual_state.to_query(), top_k=req.top_k)
    evidence_payload = evidence.to_dict()
    evidence_payload["base_rate"] = index.base_rate(
        req.counterfactual_state.map, req.counterfactual_state.side
    )

    sim = simulate.compare(
        pipe, req.original_state.to_query(),
        req.counterfactual_state.to_query(), runs=req.runs,
        predictor=_predictor(pipe),
    )

    explanation = explain_mod.explain(
        req.original_state.model_dump(),
        req.counterfactual_state.model_dump(),
        sim, evidence_payload, use_llm=req.use_llm,
    )
    return {
        "data_mode": config.data_mode(),
        "simulation": sim,
        "historical_evidence": evidence_payload,
        "explanation": explanation.to_dict(),
    }
