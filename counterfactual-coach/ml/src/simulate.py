"""Monte Carlo over the round-win model - Person C's half of Layer 4.

Person A owns the simulation orchestrator. This module owns the part that
makes its numbers mean something: turning one round-start state into a
distribution of outcomes, with the uncertainty made explicit.

Two sources of uncertainty are modelled, and they are different things:

1. Outcome randomness. Even at a fixed 62% win probability the round is a
   coin weighted 62/38. Sampling Bernoulli draws gives the spread of results
   a team would actually see over many repeats.

2. Model uncertainty. The 62% is itself an estimate from ~10 000 training
   rows. Jittering the input state slightly and re-predicting shows how
   sensitive the answer is to inputs we only know approximately - economy
   captured pre-buy, interpolated positions, bucket thresholds.

Reporting only (1) would overstate confidence. A coach reading "62%, plus or
minus 1%" would trust it far more than the data supports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import features, model as model_mod
from .features import RoundQuery

# How much to jitter each input when probing model sensitivity. Scaled to
# what we genuinely do not know: economy is captured pre-buy, so treat it as
# uncertain to a few thousand credits.
JITTER_SD = {
    "economy_delta": 2500.0,
    "score_diff": 0.0,          # the scoreline is exact
    "round_number": 0.0,        # so is the round number
    "ult_points_start": 1.0,
}


@dataclass
class SimulationResult:
    win_probability: float
    ci_low: float
    ci_high: float
    runs: int
    sampled_win_rate: float
    model_sd: float

    def to_dict(self) -> dict:
        return asdict(self)


def _jittered(query: RoundQuery, rng: np.random.Generator) -> RoundQuery:
    return RoundQuery(
        map=query.map,
        side=query.side,
        economy_delta=query.economy_delta + rng.normal(0, JITTER_SD["economy_delta"]),
        economy_bucket=query.economy_bucket,
        opp_economy_bucket=query.opp_economy_bucket,
        score_diff=query.score_diff,
        round_number=query.round_number,
        ult_points_start=max(0.0, query.ult_points_start
                             + rng.normal(0, JITTER_SD["ult_points_start"])),
        agents=query.agents,
    )


def simulate(
    pipe,
    query: RoundQuery,
    runs: int = 1000,
    seed: int = 42,
    model_draws: int = 200,
    predictor=None,
) -> SimulationResult:
    """Run the round `runs` times and report the distribution.

    Returns the point estimate, a plausible range that includes model
    uncertainty, and the raw sampled win rate.
    """
    rng = np.random.default_rng(seed)
    # predictor turns a RoundQuery into a probability. The default is the v1
    # seven-feature builder; the frozen v3 model passes its own, because its
    # 22 columns are not the ones RoundQuery alone describes.
    predict = predictor or (lambda q: model_mod.predict_proba(pipe, q))

    point = predict(query)

    probs = np.array([predict(_jittered(query, rng)) for _ in range(model_draws)])
    model_sd = float(probs.std())

    # Outcome sampling: draw a probability from the model's own spread, then
    # flip the weighted coin.
    drawn = rng.choice(probs, size=runs, replace=True)
    wins = rng.random(runs) < drawn
    sampled = float(wins.mean())

    lo, hi = np.percentile(probs, [5, 95])
    return SimulationResult(
        win_probability=round(point, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        runs=int(runs),
        sampled_win_rate=round(sampled, 4),
        model_sd=round(model_sd, 4),
    )


def compare(pipe, original: RoundQuery, counterfactual: RoundQuery,
            runs: int = 1000, seed: int = 42, predictor=None) -> dict:
    """Simulate both branches and report whether they are distinguishable.

    `separable` is the honest headline. If the original probability sits
    inside the counterfactual's range, the simulation cannot tell the two
    decisions apart, however different the point estimates look.
    """
    a = simulate(pipe, original, runs=runs, seed=seed, predictor=predictor)
    b = simulate(pipe, counterfactual, runs=runs, seed=seed + 1, predictor=predictor)
    separable = not (b.ci_low <= a.win_probability <= b.ci_high)
    return {
        "original_win_probability": a.win_probability,
        "counterfactual_win_probability": b.win_probability,
        "delta": round(b.win_probability - a.win_probability, 4),
        "original_ci": [a.ci_low, a.ci_high],
        "counterfactual_ci": [b.ci_low, b.ci_high],
        "runs": runs,
        "separable": bool(separable),
        "confidence": round(1.0 - min(1.0, (a.model_sd + b.model_sd)), 4),
        "original_detail": a.to_dict(),
        "counterfactual_detail": b.to_dict(),
    }
