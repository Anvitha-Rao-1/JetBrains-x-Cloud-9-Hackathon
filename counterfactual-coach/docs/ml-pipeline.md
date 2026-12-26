# ML & Intelligence Pipeline

**Owner:** Person C · **Jira:** CFC-17, CFC-18, CFC-19 · **Status:** working end to end

Layers 3, 4 (half) and 5 of the technical sequence. Person A owns the
deterministic engine and the simulation orchestrator; this document covers
everything that gives those numbers meaning.

| Module | Layer | Jira |
|---|---|---|
| `ml/src/features.py` | shared vectoriser | — |
| `ml/src/retrieval.py` | 3 · historical pattern retrieval | CFC-17 |
| `ml/src/model.py` | 4 · round win probability | CFC-18 |
| `ml/src/simulate.py` | 4 · Monte Carlo + uncertainty | CFC-13 |
| `ml/src/explain.py` | 5 · labelled explanation | CFC-19 |
| `ml/src/api.py` | FastAPI router for Person A to mount | CFC-26 |

---

## 1. Quick start

```powershell
cd counterfactual-coach\ml
.\.venv\Scripts\Activate.ps1
python -m src.build_dataset --limit 150   # ~10 min, writes data/processed/rounds.parquet
python -m src.model                       # ~1 min, writes outputs/round_win_model.joblib
```

Then `notebooks/02_model_and_retrieval.ipynb` runs the whole pipeline.

Neither artefact is committed. `rounds.parquet` is derived from licensed
data; the `.joblib` is trained on it and can embed it. Both are regenerated
from the two commands above.

---

## 2. The feature vector

`features.py` defines one vectoriser used by both retrieval and the model,
so a distance means the same thing on both sides.

| Feature | Weight (retrieval) | Why |
|---|---:|---|
| `economy_delta` | 2.0 | the only feature measured to be monotonic with the outcome |
| `economy_bucket_ord` | 1.5 | own buying power, ordinal eco → full |
| `opp_economy_bucket_ord` | 1.0 | opponent buying power |
| `score_diff` | 1.0 | scoreline pressure |
| `round_number` | 0.5 | early vs late round economy regimes |
| `ult_points_start` | 0.5 | ultimate economy |
| agent composition | 1.0 | Jaccard overlap on the five agents |

`map` and `side` are **not** in the vector. They are hard filters — a round
on Ascent is not a near-miss for a round on Bind, it is a different question.

Numeric features are standardised. Without that, `economy_delta` (±40 000)
would drown `score_diff` (±12) purely through its unit.

---

## 3. Retrieval — `POST /api/v1/patterns/search`

Weighted nearest neighbours over ~7000 rounds. Not a neural network, on
purpose: at this corpus size a weighted k-NN is both stronger and fully
explainable. Every match can be shown with the reason it matched.

**`economy_range` filters on the delta, not an absolute credit band.**
Absolute bands are confounded by round number — pistol rounds put every team
under 10 000 net worth, so "eco" is largely a pistol-round detector. See
`dataset-schema.md` §5.

**Filter relaxation.** If `economy_range` leaves fewer than 25 candidates the
filter is dropped and the fact is reported in `summary.filters_relaxed`,
which flows into the explanation's `assumptions`. Thin evidence is worse than
slightly looser evidence, but silently loosening it would be dishonest.

**`evidence_strength`** is set from the candidate pool *before* the top-k cut:

| candidates | strength |
|---|---|
| < 30 | very weak |
| < 100 | weak |
| < 400 | moderate |
| ≥ 400 | strong |

Ten neighbours from a pool of twelve is not ten from a pool of four hundred.

---

## 4. Model — `python -m src.model`

Predicts: **given the round-start state, does this team win the round?**

### What it may see

Only round-start state. Kills, damage, first blood and the plant are excluded
because they happen *during* the round. Including them would leak the outcome
and make the model useless for counterfactuals, which change a decision
before any of that occurs.

### Splitting

`GroupShuffleSplit` on `game_id`. Every round yields two mirror-image rows;
a random row split would put both halves on opposite sides and leak the
answer directly.

### Measured results (14 130 team-rounds, 351 games, 25% held out)

| model | accuracy | ROC AUC | Brier | Brier skill |
|---|---:|---:|---:|---:|
| baseline (always base rate) | 0.500 | 0.500 | 0.250 | 0.000 |
| logistic regression | 0.641 | 0.677 | 0.227 | 0.091 |
| **gradient boosting (isotonic)** | 0.631 | **0.699** | **0.219** | **0.123** |

Gradient boosting wins on AUC and Brier despite slightly lower accuracy.
That is the right trade: accuracy thresholds at 0.5 and throws away the
probability, which is the only thing the simulation can use.

### Calibration

| predicted | actual |
|---:|---:|
| 0.19 | 0.19 |
| 0.35 | 0.27 |
| 0.44 | 0.42 |
| 0.48 | 0.53 |
| 0.53 | 0.51 |
| 0.67 | 0.77 |
| 0.81 | 0.79 |

Close to the diagonal. This matters more than accuracy: a coach reads these
numbers, so 70% must mean 70%.

### What it learned

| feature | coefficient |
|---|---:|
| `opp_economy_bucket_ord` | −0.350 |
| `economy_bucket_ord` | +0.288 |
| `score_diff` | +0.131 |
| `economy_delta` | +0.121 |
| `ult_points_start` | +0.073 |
| `round_number` | −0.006 |
| `is_attacker` | +0.002 |

Opponent economy negative, own economy positive, similar magnitude — the
model independently rediscovered that the *difference* in buying power is
what predicts a round, which is also what the raw matrix in
`dataset-schema.md` §5 shows. Side barely registers once economy is known.

---

## 5. Simulation — `POST /api/v1/simulate/compare`

Two distinct uncertainties, reported separately:

1. **Outcome randomness** — at a true 62% the round is still a weighted coin.
2. **Model uncertainty** — the 62% is itself an estimate. Inputs are jittered
   by how much we genuinely do not know them (`economy_delta` ±2500, because
   it is captured pre-buy) and the model re-predicted 200 times.

Reporting only the first would overstate confidence badly.

**`separable`** is the field to trust. If the original probability falls
inside the counterfactual's range, the simulation cannot tell the two
decisions apart, however different the point estimates look.

---

## 6. Explanation — `POST /api/v1/explain`

| Label | Means | Source |
|---|---|---|
| `observed` | read straight from the GRID feed | map, side, economy, outcome |
| `inferred` | modelled, derived or computed | win probabilities, neighbour rates, buckets |
| `unknown` | not in the data at all | tactical intent, execution, opponent adaptation |

**The claims are built in Python from the numbers.** The language model only
phrases the summary — it never invents a claim or a figure, and the prompt
forbids introducing any number not already in the claim list. Without
`ANTHROPIC_API_KEY` the endpoint returns identical claims with a plainer
summary, so it degrades instead of failing.

Five standing assumptions are attached to every response (bucket thresholds,
pre-buy economy capture, position sampling rate, correlation ≠ causation,
round-start-only model), plus any caveat raised during this particular
analysis — a relaxed filter, weak evidence, or overlapping intervals.

---

## 7. Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/intelligence/health` | is the corpus built, model trained, LLM configured |
| POST | `/api/v1/patterns/search` | historical neighbours + base rate |
| POST | `/api/v1/simulate/compare` | both branches with uncertainty |
| POST | `/api/v1/explain` | labelled claims from supplied inputs |
| POST | `/api/v1/analyse` | all three in one call — what the frontend wants |

Person A mounts it:

```python
from ml.src.api import router as intelligence_router
app.include_router(intelligence_router, prefix="/api/v1")
```

---

## 8. Known limits

State these before the demo. Being able to name them is the difference
between a tool a coach trusts and one they do not.

1. **Correlation, not causation.** Neighbours show what happened in similar
   rounds, never what would have happened here.
2. **AUC ≈ 0.70.** Real signal, not a crystal ball; roughly a third of rounds
   go against the model.
3. **Round-start only.** Execution, aim and mid-round adaptation are invisible.
4. **150 of 857 series.** `breeze`, `corrode`, `sunset` and `summit` are
   absent from the current corpus.
5. **Economy captured pre-buy.** Net worth is sound; loadout value at the
   snapshot is not the post-buy loadout.
6. **Positions sampled**, ~5/sec and 1/sec in VCT Americas 2025.
