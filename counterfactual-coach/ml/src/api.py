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

from . import config, explain as explain_mod, model as model_mod, retrieval, simulate
from .features import RoundQuery

router = APIRouter(tags=["intelligence"])


# --------------------------------------------------------------------------
# lazy singletons
# --------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_index() -> retrieval.PatternIndex:
    path = config.PROCESSED_DIR / "rounds.parquet"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=("Round corpus not built. Run: "
                    "python -m src.build_dataset --limit 150"),
        )
    return retrieval.PatternIndex.from_parquet(path)


@lru_cache(maxsize=1)
def get_model():
    path = config.OUTPUTS_DIR / "round_win_model.joblib"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="Win-probability model not trained. Run: python -m src.model",
        )
    return model_mod.load()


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

    def to_query(self) -> RoundQuery:
        return RoundQuery(
            map=self.map, side=self.side, economy_delta=self.economy_delta,
            economy_bucket=self.economy_bucket,
            opp_economy_bucket=self.opp_economy_bucket,
            score_diff=self.score_diff, round_number=self.round_number,
            ult_points_start=self.ult_points_start, agents=tuple(self.agents),
        )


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
    corpus = config.PROCESSED_DIR / "rounds.parquet"
    mdl = config.OUTPUTS_DIR / "round_win_model.joblib"
    return {
        "status": "healthy" if corpus.exists() and mdl.exists() else "degraded",
        "corpus_built": corpus.exists(),
        "model_trained": mdl.exists(),
        "llm_configured": bool(__import__("os").getenv("ANTHROPIC_API_KEY")),
    }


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
    return payload


@router.post("/simulate/compare")
def simulate_compare(req: SimulateRequest) -> dict:
    return simulate.compare(
        get_model(),
        req.original_state.to_query(),
        req.counterfactual_state.to_query(),
        runs=req.runs,
    )


@router.post("/explain")
def post_explain(req: ExplainRequest) -> dict:
    return explain_mod.explain(
        req.original_state, req.counterfactual_state,
        req.simulation_results, req.historical_evidence,
        use_llm=req.use_llm,
    ).to_dict()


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
    )

    explanation = explain_mod.explain(
        req.original_state.model_dump(),
        req.counterfactual_state.model_dump(),
        sim, evidence_payload, use_llm=req.use_llm,
    )
    return {
        "simulation": sim,
        "historical_evidence": evidence_payload,
        "explanation": explanation.to_dict(),
    }
