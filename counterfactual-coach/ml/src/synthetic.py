"""Synthetic round corpus for the PUBLIC demo.

Why this exists
---------------
The GRID dataset is licensed for the hackathon and must not be
redistributed. A public server that returns real rounds - which is exactly
what /patterns/search does, down to the match each one came from - would be
redistributing it. So the public instance runs on rounds generated here.

What this is built from
-----------------------
Only aggregate statistics, which the licence does permit publishing: win
rates by economy band, side and map, plant and first-blood rates, win-type
shares, rounds-per-game and net-worth distributions. Every number below was
measured on the real corpus and is already written up in
docs/dataset-schema.md. No real round, team, player or match is copied.

Agent names are Riot's published VALORANT roster, not GRID data. Team names
are invented and deliberately unlike any real organisation.

What it is NOT
--------------
Not a substitute for the real evaluation. Models trained on this corpus
learn the relationships that were put into it, so a score measured here is
circular and means nothing. The honest figures come from the sealed test on
real data: accuracy 0.6371, ROC-AUC 0.7099, Brier 0.2151. Those stay in the
write-up; this corpus exists so the product can be shown, not scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- measured on the real corpus (docs/dataset-schema.md) -----------------
MAP_ROUND_SHARE = {           # rounds per map, 857-series corpus
    "haven": 8592, "lotus": 6997, "split": 4780, "ascent": 3797,
    "pearl": 3727, "bind": 2851, "sunset": 2820, "icebox": 2486,
    "fracture": 1853, "corrode": 1787, "breeze": 1591, "abyss": 1144,
    "summit": 65,
}
ATTACKER_WIN_RATE = 0.5127
PLANT_RATE = 0.6917           # attacker rounds
WIN_GIVEN_PLANT = 0.7082
WIN_GIVEN_NO_PLANT = 0.0739
WIN_GIVEN_FIRST_BLOOD = 0.7139
WIN_TYPE_SHARE = {            # winners only
    "opponentEliminated": 0.6858, "bombDefused": 0.2014,
    "bombExploded": 0.0915, "timeExpired": 0.0213,
}
# net worth at round start: 10th pct 9835, median 24900, 90th pct 45750
NETWORTH_MEDIAN, NETWORTH_SPREAD = 24900.0, 14000.0
# economy_delta -> win rate ladder, used to calibrate the outcome model
ECONOMY_LADDER = [(-15000, 0.341), (-7500, 0.351), (-2500, 0.388),
                  (2500, 0.498), (7500, 0.615), (15000, 0.648), (1e9, 0.659)]
ROUNDS_PER_GAME = (13, 20, 40)   # min, median, max

# Bayes inversion of the plant statistics above. Check:
#   0.6917*0.7082 + 0.3083*0.0739 = 0.5127 = the attacker win rate. Consistent.
P_PLANT_GIVEN_ATK_WIN = PLANT_RATE * WIN_GIVEN_PLANT / ATTACKER_WIN_RATE
P_PLANT_GIVEN_ATK_LOSS = PLANT_RATE * (1 - WIN_GIVEN_PLANT) / (1 - ATTACKER_WIN_RATE)

AGENTS = [  # Riot's published roster, public knowledge
    "astra", "breach", "brimstone", "chamber", "clove", "cypher", "deadlock",
    "fade", "gekko", "harbor", "iso", "jett", "kay/o", "killjoy", "neon",
    "omen", "phoenix", "raze", "reyna", "sage", "skye", "sova", "tejo",
    "viper", "vyse", "waylay", "yoru",
]
# Invented organisations. Any resemblance to a real team is unintended.
TEAMS = [
    "Aurora Drift", "Basalt Nine", "Cobalt Verge", "Dune Collective",
    "Ember Union", "Fathom Esports", "Glasshouse", "Halcyon Dive",
    "Ionward", "Juniper Rift", "Kestrel Line", "Lumen Pact",
    "Meridian Fold", "Northgate", "Obsidian Hour", "Pallas Gaming",
    "Quartz Signal", "Ridgeback", "Solstice Arc", "Tidewall",
]
EVENTS = ["Open Circuit - Kickoff", "Open Circuit - Stage 1",
          "Open Circuit - Stage 2", "Invitational - Playoffs"]
STAGES = ["Regular Season", "Playoffs", "Knockouts"]

# --- persistent team strength -------------------------------------------
# EVIDENCE (permitted aggregate, measured on the real corpus): across teams
# with at least 100 rounds, the standard deviation of team win rate is
# 0.0711, and elo_delta has sd 94.7 with an AUC of 0.5804.
#
# ASSUMPTION (invented for simulation): the functional form. A team's latent
# rating is standard normal and enters the round probability linearly as
# TEAM_STRENGTH_K * (own rating - opponent rating). The real data gives the
# spread of team strength, not its shape.
#
# Before, `strength` was redrawn per SERIES, so no team had a stable
# quality and Elo had nothing to learn: elo_delta AUC was 0.4988.
TEAM_RATING_SEED = 20261227      # frozen: the team universe never changes
# FROZEN 2026-12-27, calibrated against the two permitted aggregates above
# and nothing else. No AUC was consulted. At this value a 300-series corpus
# reproduces: across-team win-rate sd 0.0708 (target 0.0711) and elo_delta
# sd 106.5 (target 94.7). The elo overshoot is structural, not tunable by
# k: 20 teams play ~60 games each against a real team's ~26, so Elo
# converges further from its 1500 start.
TEAM_STRENGTH_K = 0.045

def team_ratings() -> dict[str, float]:
    """Latent rating per team. Identical in every split and every run."""
    rng = np.random.default_rng(TEAM_RATING_SEED)
    r = rng.normal(0.0, 1.0, size=len(TEAMS))
    r = (r - r.mean()) / r.std()          # exactly mean 0, sd 1
    return {name: float(v) for name, v in zip(TEAMS, r)}


TEAM_RATINGS = team_ratings()


def _win_prob(delta: float) -> float:
    """Interpolate the measured economy-delta ladder, then soften it.

    The ladder is a step function over bins; a logistic through its
    midpoints gives the same shape without visible cliffs.
    """
    xs = np.array([-20000, -11000, -5000, 0, 5000, 11000, 20000], dtype=float)
    ys = np.array([0.341, 0.351, 0.388, 0.498, 0.615, 0.648, 0.659], dtype=float)
    return float(np.interp(delta, xs, ys))


def _economy_bucket(net_worth: float) -> str:
    if net_worth < 10000:
        return "eco"
    if net_worth < 19500:
        return "force"
    if net_worth < 29000:
        return "half"
    return "full"


def _comp(rng: np.random.Generator) -> str:
    return ",".join(sorted(rng.choice(AGENTS, size=5, replace=False)))


def generate(n_series: int = 120, seed: int = 7,
             split: str | None = None) -> pd.DataFrame:
    """Build a synthetic corpus with the same schema as rounds.parquet.

    `split` tags the series ids ("TRN", "VAL", "TST") and shifts the RNG
    stream, so train, validation and test are generated independently and
    no series id can collide across them. The team universe and its latent
    ratings are shared, because the same teams play in all three.
    """
    tag = {"train": "TRN", "val": "VAL", "test": "TST"}.get(split or "", "SYN")
    offset = {"SYN": 0, "TRN": 0, "VAL": 1_000_000, "TST": 2_000_000}[tag]
    rng = np.random.default_rng(seed + offset)
    maps = list(MAP_ROUND_SHARE)
    weights = np.array([MAP_ROUND_SHARE[m] for m in maps], dtype=float)
    weights /= weights.sum()

    rows: list[dict] = []
    start = pd.Timestamp("2026-01-10T18:00:00Z")

    for s in range(n_series):
        sid = f"{tag}{9000 + s}"
        a, b = rng.choice(len(TEAMS), size=2, replace=False)
        names = (TEAMS[a], TEAMS[b])
        ids = (f"S{100 + a}", f"S{100 + b}")
        event = str(rng.choice(EVENTS))
        stage = str(rng.choice(STAGES))
        when = (start + pd.Timedelta(days=int(s * 1.5))).isoformat().replace("+00:00", "Z")
        # Persistent: looked up, not redrawn. Team a's edge over team b is
        # the same in every series they play.
        strength = TEAM_STRENGTH_K * (TEAM_RATINGS[names[0]] - TEAM_RATINGS[names[1]])

        for g in range(int(rng.integers(1, 4))):           # 1-3 maps
            gid = f"{sid}-G{g + 1}"
            gmap = str(rng.choice(maps, p=weights))
            comps = (_comp(rng), _comp(rng))
            sides = ["attacker", "defender"]
            if rng.random() < 0.5:
                sides.reverse()
            score = [0, 0]
            nw = [float(rng.normal(4200, 150)), float(rng.normal(4200, 150))]
            ult = [0, 0]
            max_rounds = int(np.clip(rng.normal(ROUNDS_PER_GAME[1], 3.5),
                                     ROUNDS_PER_GAME[0], ROUNDS_PER_GAME[2]))

            for rno in range(1, max_rounds + 1):
                if rno == 13:                                # sides switch
                    sides.reverse()
                    nw = [float(rng.normal(4200, 150)), float(rng.normal(4200, 150))]
                delta = nw[0] - nw[1]
                p = _win_prob(delta) + strength
                if sides[0] == "attacker":
                    p += (ATTACKER_WIN_RATE - 0.5)
                else:
                    p -= (ATTACKER_WIN_RATE - 0.5)
                p = float(np.clip(p, 0.04, 0.96))
                oracle_p = p          # the generator's own probability
                a_wins = rng.random() < p
                winner, loser = (0, 1) if a_wins else (1, 0)

                # Plant is derived from the outcome by Bayes, so the marginal
                # plant rate, P(win|plant) and P(win|no plant) all land on the
                # measured values at once:
                #   P(plant|attacker won)  = P(plant) * P(win|plant) / P(win)
                #   P(plant|attacker lost) = P(plant) * (1-P(win|plant)) / (1-P(win))
                atk = 0 if sides[0] == "attacker" else 1
                attacker_won = (winner == atk)
                planted = bool(rng.random() < (P_PLANT_GIVEN_ATK_WIN if attacker_won
                                               else P_PLANT_GIVEN_ATK_LOSS))
                # first blood lands on the winner at the measured rate
                fb_winner = rng.random() < WIN_GIVEN_FIRST_BLOOD
                wtype = str(rng.choice(list(WIN_TYPE_SHARE),
                                       p=list(WIN_TYPE_SHARE.values())))
                exploded = wtype == "bombExploded"
                defused = wtype == "bombDefused"

                for i in (0, 1):
                    j = 1 - i
                    won = i == winner
                    rows.append({
                        "series_id": sid, "game_id": gid, "game_number": g + 1,
                        "map": gmap, "round_number": rno, "round_finished": True,
                        "team_id": ids[i], "team_name": names[i], "side": sides[i],
                        "opponent_team_id": ids[j], "opponent_name": names[j],
                        "money_start": round(nw[i] * 0.55),
                        "loadout_start": round(nw[i] * 0.25),
                        "networth_start": round(nw[i]),
                        "opp_loadout_start": round(nw[j] * 0.25),
                        "opp_networth_start": round(nw[j]),
                        "economy_bucket": _economy_bucket(nw[i]),
                        "opp_economy_bucket": _economy_bucket(nw[j]),
                        "economy_delta": round(nw[i] - nw[j]),
                        "score_before": score[i], "opp_score_before": score[j],
                        "agents": comps[i], "opp_agents": comps[j],
                        "ult_points_start": ult[i], "opp_ult_points_start": ult[j],
                        "snapshot_missing": False,
                        "won": won,
                        "win_type": wtype if won else None,
                        "first_kill": (fb_winner if won else not fb_winner),
                        "planted": planted if sides[i] == "attacker" else False,
                        "exploded": exploded if (sides[i] == "attacker" and won) else False,
                        "defused": defused if (sides[i] == "defender" and won) else False,
                        "orb_captured": bool(rng.random() < 0.25),
                        "kills": int(rng.integers(0, 6)),
                        "deaths": int(rng.integers(0, 6)),
                        "damage_dealt": int(rng.normal(420, 140)),
                        "damage_taken": int(rng.normal(420, 140)),
                        "headshots": int(rng.integers(0, 3)),
                        "event": event, "stage": stage, "scheduled_start": when,
                        # The true probability this round was drawn from, for
                        # measuring the generator's oracle AUC. It is NEVER a
                        # model feature; train_synthetic.py asserts that.
                        "oracle_p": oracle_p if i == 0 else 1.0 - oracle_p,
                    })

                score[winner] += 1
                # Economy: winners bank, losers take the loss bonus. The
                # retention coefficients are tuned so the resulting
                # economy_delta spread matches the real corpus (sd ~18300,
                # median net worth ~25000). Too little persistence and
                # streaks never compound, which collapses the spread and
                # leaves the model nothing to separate.
                nw[winner] = float(np.clip(nw[winner] * 0.74 + rng.normal(13500, 3000),
                                           1000, 72000))
                nw[loser] = float(np.clip(nw[loser] * 0.46 + rng.normal(6800, 2200),
                                          1000, 72000))
                ult[winner] = int(np.clip(ult[winner] + rng.integers(2, 7), 0, 40))
                ult[loser] = int(np.clip(ult[loser] + rng.integers(1, 5), 0, 40))
                if score[winner] >= 13 and abs(score[0] - score[1]) >= 2:
                    break

    return pd.DataFrame(rows)


def build(path=None, n_series: int = 120, seed: int = 7) -> pd.DataFrame:
    from . import config
    df = generate(n_series=n_series, seed=seed)
    target = path or (config.PROCESSED_DIR / "rounds_synthetic.parquet")
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False)
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    d = build(n_series=args.series, seed=args.seed)
    print(f"{len(d)} rows | {len(d)//2} rounds | {d.game_id.nunique()} games | "
          f"{d.series_id.nunique()} series | {d['map'].nunique()} maps")
    print("win rate          %.4f  (target 0.5000)" % d.won.mean())
    print("attacker win rate %.4f  (target %.4f)"
          % (d[d.side == "attacker"].won.mean(), ATTACKER_WIN_RATE))
    atk = d[d.side == "attacker"]
    print("plant rate        %.4f  (target %.4f)" % (atk.planted.mean(), PLANT_RATE))
    print("win | first blood %.4f  (target %.4f)"
          % (d[d.first_kill].won.mean(), WIN_GIVEN_FIRST_BLOOD))
