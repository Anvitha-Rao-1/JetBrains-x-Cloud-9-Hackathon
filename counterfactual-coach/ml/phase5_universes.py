"""Phase 5: does the Elo feature family transfer to unseen team universes?

Isolated audit. Production files, the real-data model, the public API and
the frozen 22-column schema are untouched; the model variants below subset
FROZEN_COLUMNS for this experiment only and nothing is deployed.

Universes are produced by rebinding synthetic.TEAMS and TEAM_RATINGS, which
generate() reads as module globals. The generator mechanism, TEAM_STRENGTH_K
and all sizes are identical across A, B and C, so a difference in results
cannot come from a different outcome process.

Discipline
----------
Fitting uses A's 700 TRAIN series only. Calibration uses an inner 20%
series split of those. A's 200 held-out series, B and C are each scored
once and never used to fit anything.
"""
import json, os, time
os.environ["CFC_DATA_MODE"] = "synthetic"
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src import (config, evaluate, experiment_v3 as ex, final_model as fm,
                 symmetry as sym, synthetic as sy, train)

OUT = config.OUTPUTS_DIR / "phase5"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
COLS = fm.FROZEN_COLUMNS
ELO_FAMILY = ["elo_delta", "map_elo_delta", "elo_games_min"]
ECONOMY = ["networth_delta", "networth_log_ratio", "loadout_delta", "total_networth"]

NAMES_B = ["Alder Pact","Bramble Co","Cinder Loop","Dovetail","Everlight",
           "Foxglove","Gantry Hill","Hollowmere","Ironsea","Jackdaw Rise",
           "Kelpline","Lanternfall","Marrowgate","Nettlewick","Orchard Nine",
           "Pinecrest","Quarry Bell","Rookfield","Saltmarch","Thornbury"]
NAMES_C = ["Ashvault","Birchrow","Coppergate","Draycott","Elmshade",
           "Fernhollow","Grimsby Arc","Harrowden","Inkwell","Juniper Gate",
           "Kingfisher","Larkspur","Mistford","Northwell","Oakenshield",
           "Petrichor","Quillon","Ravensbourne","Stonecrop","Tanglewood"]
UNIVERSES = {
    "A": dict(names=sy.TEAMS[:], rating_seed=sy.TEAM_RATING_SEED),
    "B": dict(names=NAMES_B, rating_seed=20261228),
    "C": dict(names=NAMES_C, rating_seed=20261229),
}
DATA_SEEDS = {"A_train": 101, "A_heldout": 202, "B": 404, "C": 505}
assert not (set(NAMES_B) & set(NAMES_C) | set(NAMES_B) & set(sy.TEAMS)
            | set(NAMES_C) & set(sy.TEAMS)), "universes must not share names"


def ratings_for(names, seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 1.0, size=len(names))
    r = (r - r.mean()) / r.std()
    return {n: float(v) for n, v in zip(names, r)}


def make(universe, n_series, data_seed, split):
    """Generate a corpus in a given universe by rebinding the globals."""
    u = UNIVERSES[universe]
    old_t, old_r = sy.TEAMS, sy.TEAM_RATINGS
    try:
        sy.TEAMS = u["names"]
        sy.TEAM_RATINGS = ratings_for(u["names"], u["rating_seed"])
        return sy.generate(n_series=n_series, seed=data_seed, split=split)
    finally:
        sy.TEAMS, sy.TEAM_RATINGS = old_t, old_r


def featurise(df):
    good, can, X, y, bad, base = ex.assemble(df.drop(columns=["oracle_p"]))
    can = can.reset_index(drop=True)
    key = ["game_id", "round_number", "team_id"]
    o = (df[key + ["oracle_p"]].astype({"team_id": str})
         .merge(can[key].astype({"team_id": str}), on=key, how="right"))
    return can, X[COLS].reset_index(drop=True), y, o.oracle_p.to_numpy()


ex.register_signed()
print("generating universes (generator mechanism identical in all three)")
corpora = {
    "A_train":   make("A", 700, DATA_SEEDS["A_train"],   "train"),
    "A_heldout": make("A", 200, DATA_SEEDS["A_heldout"], "val"),
    "B":         make("B", 200, DATA_SEEDS["B"],         "test"),
    "C":         make("C", 200, DATA_SEEDS["C"],         "test"),
}
data = {k: featurise(v) for k, v in corpora.items()}
for k, (can, X, y, o) in data.items():
    print("  %-10s %5d rounds | %3d series | %2d teams"
          % (k, len(X), can.series_id.nunique(), can.team_name.nunique()))

print("\n=== DISTRIBUTION COMPARISON (before any interpretation) ===")
drows = []
for k, (can, X, y, o) in data.items():
    uni = "A" if k.startswith("A") else k
    rat = ratings_for(UNIVERSES[uni]["names"], UNIVERSES[uni]["rating_seed"])
    w = can.groupby("team_name").won.agg(["mean", "size"]); w = w[w["size"] >= 100]
    drows.append({"corpus": k, "universe": uni,
        "series": can.series_id.nunique(), "rounds": len(X), "teams": can.team_name.nunique(),
        "rating_sd": np.std(list(rat.values())),
        "rating_min": min(rat.values()), "rating_max": max(rat.values()),
        "team_winrate_sd": w["mean"].std(),
        "elo_delta_sd": X.elo_delta.std(),
        "econ_delta_sd": X.networth_delta.std(),
        "win_rate": y.mean(), "oracle_auc": roc_auc_score(y, o)})
D = pd.DataFrame(drows)
print(D.round(4).to_string(index=False))
D.to_parquet(OUT / "distributions.parquet", index=False)

MODELS = {
    "full_22":      COLS,
    "economy_only": ECONOMY,
    "no_elo_family": [c for c in COLS if c not in ELO_FAMILY],
    "elo_only":     ELO_FAMILY,
}
def pipe():
    return Pipeline([("s", StandardScaler()),
                     ("c", LogisticRegression(alpha=1.0, l1_ratio=0.0,
                                              solver="saga", max_iter=4000))])

# fit on A_train only; calibrate on an inner 20% series split of it
can_a, Xa, ya, _ = data["A_train"]
g = can_a.series_id
uniq = np.array(sorted(g.unique()))
rng = np.random.default_rng(SEED)
cal_series = set(rng.choice(uniq, int(round(len(uniq) * 0.2)), replace=False))
cal_mask = g.isin(cal_series).to_numpy()
fit_i, cal_i = np.flatnonzero(~cal_mask), np.flatnonzero(cal_mask)
print("\nfit on %d rounds / %d series | calibrate on %d rounds / %d series"
      % (len(fit_i), len(uniq) - len(cal_series), len(cal_i), len(cal_series)))

fitted = {}
for name, cols in MODELS.items():
    m = clone(pipe()).fit(Xa.iloc[fit_i][cols], ya[fit_i])
    cal = train.fit_calibrators(m, Xa.iloc[cal_i], ya[cal_i], cols)
    fitted[name] = (train.CalibratedSymmetric(m, cols, cal["calibrator"]), cols, cal["best"])
    print("  trained %-15s %2d features | calibrator %s" % (name, len(cols), cal["best"]))

def metrics(y_, p_):
    pr = (p_ >= 0.5).astype(int)
    return dict(auc=roc_auc_score(y_, p_), brier=brier_score_loss(y_, p_),
                log_loss=log_loss(y_, np.clip(p_, 1e-6, 1-1e-6)),
                ece=evaluate.expected_calibration_error(y_, p_),
                acc=accuracy_score(y_, pr),
                precision=precision_score(y_, pr, zero_division=0),
                recall=recall_score(y_, pr, zero_division=0),
                f1=f1_score(y_, pr, zero_division=0))

def boot_ci(y_, p_, series, n=2000, seed=5):
    r = np.random.default_rng(seed); u = np.unique(series)
    by = {s: np.flatnonzero(series == s) for s in u}
    a = []
    for _ in range(n):
        ii = np.concatenate([by[s] for s in r.choice(u, len(u), replace=True)])
        if y_[ii].min() != y_[ii].max(): a.append(roc_auc_score(y_[ii], p_[ii]))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

def paired_diff(y_, pA, pB, series, n=2000, seed=9):
    """AUC(pA) - AUC(pB) on the SAME resampled series each draw."""
    r = np.random.default_rng(seed); u = np.unique(series)
    by = {s: np.flatnonzero(series == s) for s in u}
    d = []
    for _ in range(n):
        ii = np.concatenate([by[s] for s in r.choice(u, len(u), replace=True)])
        if y_[ii].min() == y_[ii].max(): continue
        d.append(roc_auc_score(y_[ii], pA[ii]) - roc_auc_score(y_[ii], pB[ii]))
    d = np.asarray(d)
    return dict(mean=float(d.mean()),
                lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                p_pos=float((d > 0).mean()))

EVAL = ["A_heldout", "B", "C"]
rows, preds = [], []
for ev in EVAL:
    can_e, Xe, ye, oe = data[ev]
    ser = can_e.series_id.to_numpy()
    for name, (model, cols, calname) in fitted.items():
        p = model.predict_proba(Xe)[:, 1]
        lo, hi = boot_ci(ye, p, ser)
        rows.append({"eval": ev, "model": name, **metrics(ye, p),
                     "auc_lo": lo, "auc_hi": hi, "oracle_auc": roc_auc_score(ye, oe)})
        preds.append(pd.DataFrame({"eval": ev, "model": name,
                                   "series_id": ser, "game_id": can_e.game_id,
                                   "round_number": can_e.round_number,
                                   "y": ye, "p": p, "oracle_p": oe}))
R = pd.DataFrame(rows)
pd.concat(preds, ignore_index=True).to_parquet(OUT / "predictions.parquet", index=False)
R.to_parquet(OUT / "results.parquet", index=False)

print("\n=== RESULTS ===")
cols_show = ["eval","model","auc","auc_lo","auc_hi","brier","log_loss","ece",
             "acc","precision","recall","f1","oracle_auc"]
print(R[cols_show].round(4).to_string(index=False))

print("\n=== PAIRED BOOTSTRAP: Elo FAMILY contribution (full - no_elo_family) ===")
print("    family = elo_delta, map_elo_delta, elo_games_min\n")
contrib = []
for ev in EVAL:
    can_e, Xe, ye, _ = data[ev]; ser = can_e.series_id.to_numpy()
    pf = fitted["full_22"][0].predict_proba(Xe)[:, 1]
    pn = fitted["no_elo_family"][0].predict_proba(Xe)[:, 1]
    pe = fitted["economy_only"][0].predict_proba(Xe)[:, 1]
    d1 = paired_diff(ye, pf, pn, ser); d2 = paired_diff(ye, pf, pe, ser)
    contrib.append({"eval": ev,
        "elo_family_gain": d1["mean"], "ci_lo": d1["lo"], "ci_hi": d1["hi"],
        "p_gain_positive": d1["p_pos"],
        "vs_economy_only": d2["mean"], "econ_ci_lo": d2["lo"], "econ_ci_hi": d2["hi"]})
Cc = pd.DataFrame(contrib)
print(Cc.round(4).to_string(index=False))
Cc.to_parquet(OUT / "elo_contribution.parquet", index=False)

print("\n=== INVARIANTS ===")
mdl = fitted["full_22"][0]
can_b, Xb, yb, _ = data["B"]
p = mdl.predict_proba(Xb)[:, 1]; q = mdl.predict_proba(sym.negate(Xb))[:, 1]
print("  symmetry on universe B: max |p+q-1| = %.2e" % np.abs(p + q - 1).max())
base = dict(map="lotus", side="attacker", round_number=9.0, total_networth=44000.0)
ps = [fm.predict_proba(mdl, dict(base, economy_delta=float(d))) for d in range(-30000, 30001, 5000)]
print("  economy monotone (full model): %s | range %.3f-%.3f"
      % (all(b >= a - 1e-9 for a, b in zip(ps, ps[1:])), min(ps), max(ps)))

json.dump({"universes": {k: {"rating_seed": v["rating_seed"], "n_teams": len(v["names"])}
                         for k, v in UNIVERSES.items()},
           "data_seeds": DATA_SEEDS, "model_seed": SEED,
           "elo_family": ELO_FAMILY, "economy_cols": ECONOMY},
          open(OUT / "config.json", "w"), indent=2)
print("\nsaved predictions, results and config to", OUT)
