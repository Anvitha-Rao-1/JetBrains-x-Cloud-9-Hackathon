# Dataset Schema

**Owner:** Person C (Data, ML & Intelligence) · **Sprint 1, CFC-EP04** · **Status:** measured
**Source notebook:** `ml/notebooks/01_dataset_exploration.ipynb`
**Extraction code:** `ml/src/grid.py` · **Corpus builder:** `ml/src/build_dataset.py`
**Machine-readable companion:** `ml/docs/field_map.json`

> **The dataset is not in this repo and must never be.** The GRID hackathon
> licence is proprietary: committing the data, or any extract containing it,
> is redistribution — including to a private repo, because git history keeps
> every file forever. Clone it *next to* the project and set `GRID_DATA_DIR`
> in `ml/.env` (gitignored). See `ml/.env.example`.
>
> Check before every push. This must print nothing:
> `git ls-files | Select-String -Pattern '\.(zst|jsonl|parquet|sqlite|duckdb)$|stl-hackathon'`

---

## 1. Source

| | |
|---|---|
| Provider | GRID eSports, via `cloud9esports/stl-hackathon-2026-grid-starter` |
| Title used | VALORANT only (`lol/` deleted locally) |
| Coverage | VCT Americas, VALORANT Masters, VCT Game Changers; 2025 and 2026 seasons |
| Series (matches) | 857 |
| Games (maps played) | 2081 |
| Event feeds | `val/events_{seriesId}_grid.jsonl.zst`, ~1–3 MB compressed each |
| Ability supplements | 856 files, position + aim per ability cast |
| Lookup tables | `meta/` — tournaments, teams, players, characters, games, rosters (plain CSV) |
| Compression | Zstandard; **50–150× larger uncompressed** (~160 GB for VALORANT) — always stream |

## 2. Grain

The dataset ships **no round-level table**. Four native grains exist:

| Source | One row / record is | Count |
|---|---|---|
| `val/series.csv` | a **series** (Bo1/Bo3/Bo5 match) | 857 |
| `meta/games.csv` | a **game** (one map in a series) | 2081 |
| `meta/rosters.csv` | a **player in a game**, with their agent | 20 878 |
| feed line | an **envelope** — events sharing one timestamp | thousands per series |
| `envelope.events[]` | one **event**, `{actor}-{action}-{target}` | ~4100 per series |

**We derive the round grain.** `grid.extract_rounds()` returns
**one row per (game_id, round_number, team_id)** — two rows per round, each
team's own view with its opponent's state attached.

Corpus built for Sprint 1: **14 130 rows = 7065 rounds, 351 games, 150 series**
(150 of 857 series, ~9m39s). Rebuild or extend with:

```powershell
cd counterfactual-coach\ml; .\.venv\Scripts\python.exe -m src.build_dataset --limit 150
```

### How a round is reconstructed

Two facts live in different places, so the feed is streamed once and joined:

1. **Economy** is on the *game-level* team object and means "right now". It is
   snapshotted from the full state attached to each `game-started-round` event.
2. **Outcome** is in `seriesState.games[].segments[]` where `type == "round"`,
   and is only complete in the **final** full state of the feed.
3. Join on `(game_id, round_number)`; drop games rolled back by
   `series-!started-game`.

## 3. Field map to the API contract

| Contract field | Status | Source | Claim label |
|---|---|---|---|
| `map` | present | `game.map.name` (also `meta/games.csv`) | `observed` |
| `round_number` | present | round segment `sequenceNumber` | `observed` |
| `team` | present | team `id` + `name`, stable across a series | `observed` |
| `players` | present | `meta/rosters.csv`, agent per player per game | `observed` |
| `side` | present | `team.side` = `attacker` / `defender` | `observed` |
| `economy` | present | team `money`, `loadoutValue`, `netWorth` at round start | `observed` |
| `economy_bucket` | **derived** | thresholds on `netWorth` (see §5) | `inferred` |
| `positions` | **present** | `player.position {x, y}`, centimetres; `game.map.bounds` | `observed` (at sample times) |
| `utility_usage` | **present** | `player-used-ability` events; `player.abilities[].charges/ready` | `observed` |
| `outcome` | present | round segment `team.won` + `winType` | `observed` |
| tactical intent | **absent** | nowhere in the feed | `unknown` |

**Correction to the Sprint 1 assumption.** `positions` and `utility_usage`
were expected to be missing. Both are present. The ability supplement adds 3D
position, aim direction and velocity for every cast, joined on `grid_event_id`.

## 4. What is missing

| Gap | Impact | Workaround | Assumption in `/explain`? |
|---|---|---|---|
| Per-round economy snapshot | not shipped | captured at the round-start full state | no, but note the capture moment |
| `loadoutValue` at round start | reflects **pre-buy** kit, team median only 2250 | use `netWorth` instead | yes, if loadout is cited |
| Continuous positions | sampled ~5/sec, **1/sec in VCT Americas 2025** | interpolate between samples | yes — interpolated positions are `inferred` |
| `winType` on the losing team | always `''` (50.06% null overall) | read the win condition from the winner row | no |
| Buy intent (eco/force/full) | not recorded | bucketed from `netWorth` heuristically | yes |
| Why a team chose a tactic | not recorded at all | none | always `unknown` |
| 58 series flagged `valid: false` | incomplete or broken feeds | check `session_valid` in `meta/games.csv` | no — exclude them |
| 3 files hold two feed sessions | `sequenceNumber` restarts at 1 | treat each session separately | no — known caveat |

All other columns are **0.00% null**.

## 5. Economy: use the delta, not the bucket

Measured over 14 130 team-rounds.

`netWorth` at round start: 10th pct 9835 · median 24 900 · 90th pct 45 750.
Buckets: `eco` < 10 000 · `force` < 19 500 · `half` < 29 000 · `full` ≥ 29 000.

**The absolute bucket is confounded by round number.** Pistol rounds (1 and 13)
start both teams at ~4000–4550 netWorth, so they are all `eco` by construction.
Excluding pistols leaves only **22** `eco` team-rounds out of 13 428 — the
bucket is essentially a pistol-round detector.

What works is the **pair** (own bucket, opponent bucket), win rate excluding pistols:

| own \ opp | force | half | full |
|---|---|---|---|
| **force** | 0.499 (890) | 0.196 (414) | 0.233 (1333) |
| **half** | 0.804 (414) | 0.499 (1180) | 0.436 (3077) |
| **full** | 0.764 (1333) | 0.564 (3077) | 0.499 (982) |

The diagonal is 0.499 in every cell — equal economies give a coin flip, which
is the correctness check that the extraction is sound.

Continuous `economy_delta` (own `netWorth` − opponent's) is monotonic:

| delta | win rate | team-rounds |
|---|---:|---:|
| ≤ −15 000 | 0.341 | 2941 |
| −15 000 … −7500 | 0.351 | 1863 |
| −7500 … −2500 | 0.388 | 1084 |
| −2500 … +2500 | 0.498 | 2365 |
| +2500 … +7500 | 0.615 | 1089 |
| +7500 … +15 000 | 0.648 | 1861 |
| ≥ +15 000 | 0.659 | 2927 |

**Consequence for the API contract:** `economy_range` in
`POST /api/v1/patterns/search` should filter on **economy delta**, not on an
absolute credit band.

## 6. What is predictable

Overall round win rate **0.4994** across 14 130 team-rounds — every round has
exactly one winner, so this confirms the extraction is not double-counting.

| Target | Grain | Base rate | Usable? | Note |
|---|---|---|---|---|
| Round win/loss | round × team | 0.4994 | **yes** | the headline output |
| First blood → round win | round × team | 0.714 with / 0.286 without | **yes** | strongest single lever |
| Post-plant conversion | attacker round | 0.708 planted / 0.074 not | **yes** | plant rate 0.692 |
| Side advantage | round × team | attacker 0.513 / defender 0.486 | weak | small, map-dependent |
| Eco upset (eco vs full) | round | 0 occurrences | **no** | the matchup does not occur |

Win conditions (winner rows): `opponentEliminated` 0.686 · `bombDefused` 0.201
· `bombExploded` 0.092 · `timeExpired` 0.021.

Rounds per game: min 13, median 20, max 40 — consistent with first-to-13 plus
overtime, a second correctness check.

### Map coverage (150-series corpus)

| map | rounds | | map | rounds |
|---|---:|---|---|---:|
| haven | 1494 | | icebox | 544 |
| lotus | 1345 | | ascent | 369 |
| split | 968 | | bind | 365 |
| pearl | 925 | | abyss | 281 |
| fracture | 774 | | | |

No map is under 200 rounds, so every map has usable evidence. Maps absent from
this sample (`breeze`, `corrode`, `sunset`, `summit`) appear in the full 857
series — extend the corpus before relying on them.

## 7. Feature vector for `POST /api/v1/patterns/search`

| Feature | Type | Encoding | Column |
|---|---|---|---|
| map | categorical | hard filter | `map` |
| side | binary | hard filter | `side` |
| economy delta | numeric | standardised | `economy_delta` |
| own economy bucket | ordinal | eco 0 … full 3 | `economy_bucket` |
| opponent bucket | ordinal | as above | `opp_economy_bucket` |
| comp signature | set | Jaccard over 5 agents | `agents`, `opp_agents` |
| score state | numeric | own − opponent rounds won | `score_before`, `opp_score_before` |
| ult economy | numeric | team ult points at round start | `ult_points_start` |

Filter hard on `map` and `side`, then rank by distance over the rest.
Report `similarity_score = 1 / (1 + distance)`, normalised to `[0, 1]`.

**Honesty rule for `POST /api/v1/explain`.** A neighbour is evidence of
correlation only. Rounds won after taking mid control do not establish that
taking mid control *causes* a win. Every such claim is `inferred`. Only values
read directly from the feed are `observed`. Anything resting on the economy
buckets, on interpolated positions, or on tactical intent is `inferred` or
`unknown`.

## 8. Derived artefacts

**Gitignored — these contain licensed data. Never commit them; regenerate instead.**

| Path | What | Regenerate with |
|---|---|---|
| `ml/data/processed/rounds.parquet` | 14 130 rows, 150 series, 0.30 MB | `python -m src.build_dataset --limit 150` |
| `ml/data/processed/sample_rounds.parquet` | first 2000 rows | notebook §7 |

**Committed — aggregate metadata only, no match data, which the licence permits.**

| Path | What |
|---|---|
| `ml/docs/field_map.json` | column list, grain, row/series counts, claim labels — for Person A's backend |
