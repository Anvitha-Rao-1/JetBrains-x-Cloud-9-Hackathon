# Deploying the public demo

The public instance serves **synthetic data only**. The GRID dataset is
licensed for the hackathon and may not be redistributed; an endpoint that
returns real rounds — which `/patterns/search` does, naming the match each
one came from — would redistribute it.

This file is the checklist. It names no hosting platform, because none has
been chosen.

## 1. Environment variables

Both are required on a public host:

```
CFC_DATA_MODE=synthetic
CFC_REQUIRE_EXPLICIT_MODE=1
```

`CFC_DATA_MODE` selects the corpus and the model together.

`CFC_REQUIRE_EXPLICIT_MODE=1` makes a missing mode an error instead of a
default. Without it `CFC_DATA_MODE` defaults to `real`, which is correct on
a laptop and a licence breach on a server. Set it so that forgetting the
first variable crashes the service rather than quietly publishing licensed
data.

Leave both unset for local development.

## 2. Call `startup_check()` before accepting requests

```python
from ml.src.api import router as intelligence_router, startup_check

startup_check()                       # raises if anything is wrong
app.include_router(intelligence_router, prefix="/api/v1")
```

It validates the mode, confirms the corpus and model files exist, loads the
corpus and runs the synthetic-prefix guard. It returns a summary dict on
success.

**Let the exception propagate.** Catching it leaves the service answering
500s indefinitely, which reads as a transient outage rather than a
misconfiguration.

## 3. Corpus and model must match the mode

| Mode | Corpus | Model |
|---|---|---|
| `synthetic` | `data/processed/rounds_synthetic.parquet` | `outputs/round_win_model_synthetic.joblib` |
| `real` | `data/processed/rounds_857.parquet` | `outputs/round_win_model.joblib` |

`config.corpus_path()` and `config.model_path()` derive both from the mode,
so they cannot be mixed by configuration.

In synthetic mode every series id must begin `SYN`, `TRN`, `VAL` or `TST`.
`assert_corpus_matches_mode()` enforces this when the corpus loads and
refuses a mislabelled, swapped or stale file.

Build them with:

```
python -m src.synthetic --series 200      # synthetic corpus
python train_synthetic.py                 # synthetic model
```

## 4. Fail startup on any configuration or validation error

Three conditions must stop the service starting, never degrade it:

- `CFC_DATA_MODE` unset while `CFC_REQUIRE_EXPLICIT_MODE=1` → `UnsafeDeployment`
- `CFC_DATA_MODE` set to anything but `real` or `synthetic` → `ValueError`
- synthetic mode with a corpus holding non-synthetic series ids → `UnsafeDeployment`

None of these falls back to another mode. A configuration error that keeps
the service running is the failure this design exists to prevent.

## 5. What must never reach a public deployment

- the GRID clone (`stl-hackathon-2026-grid-starter`) or any part of it
- `rounds_857.parquet`, `rounds_150*.parquet`, or any processed copy of
  real match data
- `round_win_model.joblib` and `round_win_model_v1.joblib`, which are
  trained on licensed data
- anything under `data/` or `outputs/` other than the two synthetic
  artefacts named above

Check before every push:

```powershell
git ls-files | Select-String -Pattern '\.(zst|jsonl|parquet|sqlite|duckdb|joblib)$|stl-hackathon'
```

It must print nothing.

## 6. Real data in public requires written permission

Serving the real corpus publicly is **not** a configuration decision. It
needs explicit permission from the hackathon organisers, in writing, and
until that exists `CFC_DATA_MODE=real` is for local use only.

If permission is ever granted, add rate limiting first: `/matches`
paginates over 856 series and would otherwise be a dataset-export endpoint.

## 7. Figures to quote

The public model is trained on synthetic data and its scores are circular —
it recovers relationships that were built into the generator. Quote only
the sealed-test figures measured on real data:

```
accuracy 0.6371 | ROC-AUC 0.7099 | Brier 0.2151
```

The synthetic instance must say on screen that its rounds are synthetic.
Every endpoint returns `data_mode` for that purpose.
