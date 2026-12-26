"""Evidence-grounded explanation - backs POST /api/v1/explain.

Takes the original round, the counterfactual round, the simulation results
and the retrieved historical evidence, and produces a summary plus a list of
claims, each labelled with how much it can be trusted.

The label vocabulary, and why it exists
---------------------------------------
observed  - read directly from the GRID feed. "This round was played on
            Ascent" is observed. It cannot be wrong unless the feed is wrong.
inferred  - computed, modelled or derived. A win probability, an economy
            bucket, a neighbour win rate. Defensible, but it rests on
            assumptions that are listed.
unknown   - not in the data at all. Why a team chose a tactic, what they
            would have done under pressure, whether a player was tilted.

The entire point of the tool is that a coach can see which is which. A
counterfactual that presents a model's guess with the same confidence as a
recorded fact is worse than no tool, because it is persuasive and wrong.

Correlation is not causation, and this module never claims otherwise.
Historical neighbours show what happened in similar rounds, not what would
have happened had this team chosen differently.

The LLM is optional. With no ANTHROPIC_API_KEY the module produces the same
claims and assumptions deterministically, only with a plainer summary. The
claims are built from the numbers in Python, never invented by the model -
the LLM only phrases the summary.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ClaimLabel = Literal["observed", "inferred", "unknown"]


@dataclass
class Claim:
    text: str
    label: ClaimLabel
    evidence: str
    confidence: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Explanation:
    summary: str
    claims: list[Claim] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)
    generated_by: str = "deterministic"

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "claims": [c.to_dict() for c in self.claims],
            "assumptions": self.assumptions,
            "unknowns": self.unknowns,
            "generated_by": self.generated_by,
        }


# Assumptions that always apply, because they come from the data itself.
# Sourced from docs/dataset-schema.md.
STANDING_ASSUMPTIONS = [
    "Economy buckets (eco / force / half / full) are thresholds on net worth, "
    "not labels recorded by the game.",
    "Round-start economy is captured at the round-start snapshot; a team's "
    "loadout value at that instant is pre-buy.",
    "Player positions are sampled about five times a second, and only once a "
    "second in VCT Americas 2025, so positions between samples are interpolated.",
    "Historical neighbours show correlation. They do not establish that "
    "changing this decision causes the different outcome.",
    "The win-probability model sees only round-start state. It cannot know "
    "how the round would actually have been executed.",
]

STANDING_UNKNOWNS = [
    "Why the team chose its original tactic - intent is not recorded anywhere.",
    "How the opponent would have adapted to the alternative decision.",
    "Individual player form, communication and pressure on the day.",
]


def _pct(x: float | None) -> str:
    return "unknown" if x is None else f"{100 * x:.0f}%"


def build_claims(
    original_state: dict,
    counterfactual_state: dict,
    simulation_results: dict,
    historical_evidence: dict,
) -> tuple[list[Claim], list[str]]:
    """Derive the claim list from the numbers. No language model involved."""
    claims: list[Claim] = []
    notes: list[str] = []

    # --- observed: what the feed says about the round ---------------------
    map_name = original_state.get("map")
    side = original_state.get("side")
    if map_name and side:
        claims.append(Claim(
            text=f"The round was played on {map_name} with the team on {side}.",
            label="observed",
            evidence="GRID feed: game.map.name and team.side",
        ))

    for key, phrase in (
        ("economy_delta", "net-worth advantage at round start"),
        ("score_before", "rounds won before this one"),
    ):
        if original_state.get(key) is not None:
            claims.append(Claim(
                text=f"The team's {phrase} was {original_state[key]:g}.",
                label="observed",
                evidence=f"GRID feed: round-start snapshot, {key}",
            ))

    if original_state.get("outcome") is not None:
        won = bool(original_state["outcome"])
        claims.append(Claim(
            text=f"The team actually {'won' if won else 'lost'} this round.",
            label="observed",
            evidence="GRID feed: round segment team.won",
        ))

    # --- inferred: what the simulation says -------------------------------
    p0 = simulation_results.get("original_win_probability")
    p1 = simulation_results.get("counterfactual_win_probability")
    if p0 is not None and p1 is not None:
        delta = p1 - p0
        direction = "higher" if delta > 0 else "lower" if delta < 0 else "unchanged"
        claims.append(Claim(
            text=(
                f"Modelled win probability moves from {_pct(p0)} to {_pct(p1)}, "
                f"{abs(delta) * 100:.0f} points {direction}."
                if direction != "unchanged" else
                f"Modelled win probability is unchanged at {_pct(p0)}."
            ),
            label="inferred",
            evidence=(
                f"{simulation_results.get('runs', 'n/a')} Monte Carlo runs over a "
                "round-start win-probability model"
            ),
            confidence=simulation_results.get("confidence"),
        ))
        ci = simulation_results.get("counterfactual_ci")
        if ci and len(ci) == 2:
            if ci[0] <= p0 <= ci[1]:
                notes.append(
                    f"The original probability {_pct(p0)} lies inside the "
                    f"counterfactual's {_pct(ci[0])}-{_pct(ci[1])} interval, so the "
                    "simulation does not separate the two decisions."
                )
            claims.append(Claim(
                text=(
                    f"The counterfactual win probability ranges "
                    f"{_pct(ci[0])} to {_pct(ci[1])} across simulation runs."
                ),
                label="inferred",
                evidence="spread of Monte Carlo runs, not a statistical confidence interval",
            ))

    # --- inferred: what history says --------------------------------------
    matches = historical_evidence.get("matches") or []
    summary = historical_evidence.get("summary") or {}
    n = summary.get("candidates", len(matches))
    nb_rate = summary.get("neighbour_win_rate")
    strength = summary.get("evidence_strength", "unknown")

    if matches:
        claims.append(Claim(
            text=(
                f"In {len(matches)} of the most similar historical rounds "
                f"(drawn from {n} comparable rounds), teams won {_pct(nb_rate)} "
                f"of the time. Evidence strength: {strength}."
            ),
            label="inferred",
            evidence="weighted nearest-neighbour search over the GRID round corpus",
            confidence=summary.get("mean_similarity"),
        ))
        base = historical_evidence.get("base_rate") or {}
        if nb_rate is not None and base.get("win_rate") is not None:
            diff = nb_rate - base["win_rate"]
            claims.append(Claim(
                text=(
                    f"That is {abs(diff) * 100:.0f} points "
                    f"{'above' if diff > 0 else 'below'} the {_pct(base['win_rate'])} "
                    f"base rate for this map and side."
                ),
                label="inferred",
                evidence=f"base rate over {base.get('rounds', 'n/a')} rounds in the corpus",
            ))
        if strength in ("very weak", "weak"):
            notes.append(
                f"Only {n} comparable rounds exist, so the historical win rate "
                "is a weak signal and could easily shift with more data."
            )
    else:
        claims.append(Claim(
            text="No comparable historical rounds were found, so history says nothing here.",
            label="unknown",
            evidence="pattern search returned no matches after filtering",
        ))

    # --- unknown: the decision itself -------------------------------------
    change = counterfactual_state.get("changed_decision") or counterfactual_state.get("alternative_action")
    if change:
        claims.append(Claim(
            text=(
                f"Whether the team could have executed '{change}' in this round "
                "cannot be determined from the data."
            ),
            label="unknown",
            evidence="tactical intent and execution capability are not recorded in the feed",
        ))

    return claims, notes


PROMPT_TEMPLATE = """You are explaining a VALORANT tactical counterfactual to a coach.

You are given CLAIMS that were computed in Python. Each carries a label:
- observed: read from the match data, a fact
- inferred: modelled or derived, defensible but uncertain
- unknown: not in the data at all

Write a summary of at most 120 words. Rules you must follow:
1. Never state an inferred claim as if it were observed.
2. Never say the alternative decision WOULD have won. Say the model estimates,
   or history suggests.
3. Do not introduce any number that is not in the claims below.
4. If the evidence is weak, say so plainly in the summary.
5. Plain language, no marketing tone, no bullet points.

ORIGINAL: {original}
COUNTERFACTUAL: {counterfactual}

CLAIMS:
{claims}

CAVEATS THAT MUST BE REFLECTED:
{notes}
"""


def _deterministic_summary(claims: list[Claim], notes: list[str]) -> str:
    observed = [c for c in claims if c.label == "observed"]
    inferred = [c for c in claims if c.label == "inferred"]
    unknown = [c for c in claims if c.label == "unknown"]
    parts: list[str] = []
    if observed:
        parts.append("What the data records: " + " ".join(c.text for c in observed[:3]))
    if inferred:
        parts.append("What the analysis estimates: " + " ".join(c.text for c in inferred[:3]))
    if notes:
        parts.append("Caveats: " + " ".join(notes))
    if unknown:
        parts.append("Not knowable from this data: " + " ".join(c.text for c in unknown[:2]))
    return "\n\n".join(parts)


def _llm_summary(prompt: str) -> str | None:
    """Ask Claude for the summary. Returns None if unavailable, so the
    endpoint degrades to the deterministic summary rather than failing."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
    except ImportError:
        return None
    try:
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model="claude-sonnet-5-6",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    except Exception:
        return None


def explain(
    original_state: dict,
    counterfactual_state: dict,
    simulation_results: dict,
    historical_evidence: dict,
    use_llm: bool = True,
) -> Explanation:
    """Build the full /api/v1/explain response."""
    claims, notes = build_claims(
        original_state, counterfactual_state, simulation_results, historical_evidence
    )

    summary, source = None, "deterministic"
    if use_llm:
        prompt = PROMPT_TEMPLATE.format(
            original=original_state,
            counterfactual=counterfactual_state,
            claims="\n".join(f"- [{c.label}] {c.text} (evidence: {c.evidence})" for c in claims),
            notes="\n".join(f"- {n}" for n in notes) or "- none",
        )
        summary = _llm_summary(prompt)
        if summary:
            source = "claude-sonnet-5-6"

    if not summary:
        summary = _deterministic_summary(claims, notes)

    assumptions = list(STANDING_ASSUMPTIONS) + notes
    relaxed = (historical_evidence.get("summary") or {}).get("filters_relaxed") or []
    assumptions.extend(relaxed)

    return Explanation(
        summary=summary,
        claims=claims,
        assumptions=assumptions,
        unknowns=list(STANDING_UNKNOWNS),
        generated_by=source,
    )
