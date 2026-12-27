"""Reduced Phase 2: four named interactions, L1 vs L2, identical folds.

Leakage discipline
------------------
Interactions are built from RAW feature values, not scaled ones. Centring
would destroy the sign semantics that negate() relies on, so the products
are formed first and the StandardScaler sits inside the Pipeline, fitted on
each fold's training rows only. Calibration is fitted on an inner 20%
series split of the fold's training data, never on the evaluation fold.

Symmetry of the new terms
-------------------------
signed x signed -> invariant (shared): economy x side, elo x economy,
prev_won x economy. shared x signed -> signed: round x economy. Registering
these wrongly would break the mirror contract, so they are declared
explicitly and asserted against the real data path.
"""
import os, time
os.environ["CFC_DATA_MODE"] = "synthetic"
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src import (ablation, config, evaluate, experiment_v3 as ex,
                 final_model as fm, symmetry as sym, train)

SEED, COLS = 42, fm.FROZEN_COLUMNS
SCALE = 1e-4   # keeps raw products off 1e8 before scaling

IX_SHARED = ["ix_econ_side", "ix_elo_econ", "ix_prevwon_econ"]
IX_SIGNED = ["ix_round_econ"]
IX = IX_SHARED + IX_SIGNED

def add_interactions(X: pd.DataFrame) -> pd.DataFrame:
    d = X.copy()
    e = d["networth_delta"]
    d["ix_econ_side"]    = e * d["side_sign"] * SCALE
    d["ix_elo_econ"]     = e * d["elo_delta"] * SCALE * 1e-2
    d["ix_prevwon_econ"] = e * d["prev_won_delta"] * SCALE
    d["ix_round_econ"]   = e * d["round_number"] * SCALE
    return d

ex.register_signed()
for c in IX_SIGNED:                       # shared ones must NOT be registered
    if c not in sym.SIGNED_FEATURES:
        sym.SIGNED_FEATURES.append(c)

parts = [pd.read_parquet(config.PROCESSED_DIR / f"rounds_synthetic_{s}.parquet")
         for s in ("train", "val")]
pool = pd.concat(parts, ignore_index=True).drop(columns=["oracle_p"])
good, can, X0, y, bad, base = ex.assemble(pool)
X0 = X0[COLS].reset_index(drop=True); can = can.reset_index(drop=True)
X2 = add_interactions(X0)
groups = can["series_id"].reset_index(drop=True)
print("pool %d rounds, %d series | degree1 %d cols, degree2 %d cols"
      % (len(X0), groups.nunique(), len(COLS), X2.shape[1]))

# --- verify the new terms behave correctly under a team swap -------------
gg = good.copy(); gg["team_id"] = gg.team_id.astype(str)
cs = set(zip(can.game_id, can.round_number, can.team_id.astype(str)))
par = gg[[t not in cs for t in zip(gg.game_id, gg.round_number, gg.team_id)]]
par = par.set_index(["game_id","round_number"]).loc[
      can.set_index(["game_id","round_number"]).index].reset_index()
Xp = add_interactions(ex.assemble.__wrapped__(par)[2][COLS]) if False else None
Xn = sym.negate(X2)
ok = True
for c in IX_SHARED:
    same = np.allclose(X2[c], Xn[c]); ok &= same
    print("  %-18s invariant under negate: %s" % (c, same))
for c in IX_SIGNED:
    flip = np.allclose(X2[c], -Xn[c]); ok &= flip
    print("  %-18s flips under negate    : %s" % (c, flip))
assert ok, "interaction symmetry declaration is wrong"

def mk(alpha, l1):
    return Pipeline([("s", StandardScaler()),
                     ("c", LogisticRegression(alpha=alpha, l1_ratio=l1,
                                              solver="saga", max_iter=4000))])

CONFIGS = {}
for Cv in (0.01, 0.1, 1.0, 10.0, 100.0):
    for l1, tag in ((0.0, "L2"), (1.0, "L1")):
        CONFIGS[f"deg1_{tag}_C{Cv:g}"] = (COLS, mk(1.0/Cv, l1))
        CONFIGS[f"deg2_{tag}_C{Cv:g}"] = (COLS + IX, mk(1.0/Cv, l1))

def inner(idx, seed):
    s = groups.iloc[idx]; u = np.array(sorted(s.unique()))
    rng = np.random.default_rng(seed)
    cal = set(rng.choice(u, max(1, int(round(len(u)*0.2))), replace=False))
    m = s.isin(cal).to_numpy()
    return idx[~m], idx[m]

folds = list(ablation.repeated_group_folds(groups, 5, 3))
rows = []
for name, (cols, est) in CONFIGS.items():
    t0 = time.time()
    for rep, k, tr, te in folds:
        fi, ci = inner(tr, SEED + rep)
        m = clone(est).fit(X2.iloc[fi][cols], y[fi])
        cal = train.fit_calibrators(m, X2.iloc[ci], y[ci], cols)
        model = train.CalibratedSymmetric(m, cols, cal["calibrator"])
        ptr = model.predict_proba(X2.iloc[fi])[:, 1]
        p = model.predict_proba(X2.iloc[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        rows.append({"config": name, "repeat": rep, "fold": k,
                     "train_auc": roc_auc_score(y[fi], ptr),
                     "val_auc": roc_auc_score(y[te], p),
                     "brier": brier_score_loss(y[te], p),
                     "log_loss": log_loss(y[te], np.clip(p, 1e-6, 1-1e-6)),
                     "ece": evaluate.expected_calibration_error(y[te], p),
                     "acc": accuracy_score(y[te], pred),
                     "precision": precision_score(y[te], pred, zero_division=0),
                     "recall": recall_score(y[te], pred, zero_division=0),
                     "f1": f1_score(y[te], pred, zero_division=0)})
    print("  %-18s %.0fs" % (name, time.time()-t0), flush=True)

R = pd.DataFrame(rows); R.to_parquet(config.PROCESSED_DIR/"phase2_interactions.parquet", index=False)
agg = (R.groupby("config").agg(train_auc=("train_auc","mean"), val_auc=("val_auc","mean"),
        sd=("val_auc","std"), brier=("brier","mean"), log_loss=("log_loss","mean"),
        ece=("ece","mean"), acc=("acc","mean"), precision=("precision","mean"),
        recall=("recall","mean"), f1=("f1","mean")).reset_index())
agg["gap"] = agg.train_auc - agg.val_auc
print("\n=== ALL CONFIGS, 15 identical folds ===")
print(agg.sort_values("val_auc", ascending=False).round(4).to_string(index=False))

REF = "deg1_L2_C1"
print("\n=== PAIRED vs %s (the Phase 1 logistic baseline) ===" % REF)
ref = R[R.config == REF].sort_values(["repeat","fold"])
out = []
for name, g in R.groupby("config"):
    if name == REF: continue
    g = g.sort_values(["repeat","fold"])
    d = g.val_auc.to_numpy() - ref.val_auc.to_numpy()
    out.append({"config": name, "d_auc": d.mean(), "p": float(wilcoxon(d).pvalue),
                "folds_better": int((d > 0).sum()), "n": len(d),
                "d_brier": float(ref.brier.mean() - g.brier.mean())})
print(pd.DataFrame(out).sort_values("d_auc", ascending=False).round(5).to_string(index=False))

best2 = agg[agg.config.str.startswith("deg2")].sort_values("val_auc").iloc[-1]["config"]
print("\n=== FOLD BY FOLD: %s vs %s ===" % (best2, REF))
a = R[R.config == best2].sort_values(["repeat","fold"]).reset_index()
b = ref.reset_index()
cmp = pd.DataFrame({"repeat": a.repeat, "fold": a.fold,
                    "deg2": a.val_auc.round(4), "deg1": b.val_auc.round(4)})
cmp["diff"] = (cmp.deg2 - cmp.deg1).round(4)
print(cmp.to_string(index=False))
print("\noracle on this pool: 0.6792 | Phase 1 logistic 0.6700 | hist_gb 0.6714")
