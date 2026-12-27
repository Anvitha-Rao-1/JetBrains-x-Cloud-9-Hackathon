"""Phase 1: bias-variance diagnosis on the synthetic corpus.

Protocol
--------
Pool = synthetic TRAIN + VAL (900 series). The synthetic TEST set is not
opened. Folds come from repeated_group_folds, grouped on series_id, so no
series and no mirrored pair crosses a fold boundary.

Inside every fold the fold's TRAINING series are split again by series,
80/20. The estimator fits on the inner-fit part and the calibrator on the
inner-cal part. The evaluation fold is seen by neither, which fixes the
leak in the existing single-split baseline, where the calibrator was fitted
on the same validation rows the models were then scored on.
"""
import os, time
os.environ["CFC_DATA_MODE"] = "synthetic"
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src import (ablation, config, evaluate, experiment_v3 as ex,
                 final_model as fm, splits, symmetry as sym, train)

SEED, COLS = 42, fm.FROZEN_COLUMNS
RISING = {"networth_delta", "networth_log_ratio", "loadout_delta"}
MONO = [1 if c in RISING else 0 for c in COLS]

ex.register_signed()
parts = [pd.read_parquet(config.PROCESSED_DIR / f"rounds_synthetic_{s}.parquet")
         for s in ("train", "val")]
pool = pd.concat(parts, ignore_index=True).drop(columns=["oracle_p"])
good, can, X, y, bad, base = ex.assemble(pool)
X = X[COLS].reset_index(drop=True); can = can.reset_index(drop=True)
groups = can["series_id"].reset_index(drop=True)
print("pool: %d rounds, %d series (synthetic TEST not opened)" % (len(X), groups.nunique()))

MODELS = {
 "hist_gb (served)": HistGradientBoostingClassifier(
     max_depth=4, max_iter=300, learning_rate=0.05, l2_regularization=1.0,
     early_stopping=False, monotonic_cst=MONO, random_state=SEED),
 "logistic_regression": Pipeline([("s", StandardScaler()),
                                  ("c", LogisticRegression(max_iter=3000))]),
}

def inner_split(idx, seed):
    s = groups.iloc[idx]
    uniq = np.array(sorted(s.unique()))
    rng = np.random.default_rng(seed)
    cal = set(rng.choice(uniq, max(1, int(round(len(uniq) * 0.2))), replace=False))
    mask = s.isin(cal).to_numpy()
    return idx[~mask], idx[mask]

def metrics(y_, p_):
    pred = (p_ >= 0.5).astype(int)
    return dict(auc=roc_auc_score(y_, p_), brier=brier_score_loss(y_, p_),
                log_loss=log_loss(y_, np.clip(p_, 1e-6, 1-1e-6)),
                ece=evaluate.expected_calibration_error(y_, p_),
                acc=accuracy_score(y_, pred),
                precision=precision_score(y_, pred, zero_division=0),
                recall=recall_score(y_, pred, zero_division=0),
                f1=f1_score(y_, pred, zero_division=0))

def run_fold(est, tr, te, seed, frac=1.0):
    fit_i, cal_i = inner_split(tr, seed)
    if frac < 1.0:                      # learning curve: shrink by SERIES
        s = groups.iloc[fit_i]; uniq = np.array(sorted(s.unique()))
        rng = np.random.default_rng(seed + 7)
        keep = set(rng.choice(uniq, max(2, int(round(len(uniq) * frac))), replace=False))
        fit_i = fit_i[s.isin(keep).to_numpy()]
    m = clone(est).fit(X.iloc[fit_i], y[fit_i])
    cal = train.fit_calibrators(m, X.iloc[cal_i], y[cal_i], COLS)
    model = train.CalibratedSymmetric(m, COLS, cal["calibrator"])
    return (metrics(y[fit_i], model.predict_proba(X.iloc[fit_i])[:, 1]),
            metrics(y[te], model.predict_proba(X.iloc[te])[:, 1]),
            len(fit_i), cal["best"])

print("\n=== BASELINE: 5 folds x 3 repeats, series-grouped ===")
folds = list(ablation.repeated_group_folds(groups, 5, 3))
rows = []
for name, est in MODELS.items():
    t0 = time.time()
    for rep, k, tr, te in folds:
        mt, mv, n, cal = run_fold(est, tr, te, SEED + rep)
        rows.append({"model": name, "repeat": rep, "fold": k, "n_fit": n, "cal": cal,
                     **{f"train_{a}": b for a, b in mt.items()},
                     **{f"val_{a}": b for a, b in mv.items()}})
    print("  %-20s %.0fs" % (name, time.time() - t0))
R = pd.DataFrame(rows)
R.to_parquet(config.PROCESSED_DIR / "phase1_cv.parquet", index=False)

agg = R.groupby("model").agg(
    train_auc=("train_auc","mean"), val_auc=("val_auc","mean"),
    val_auc_sd=("val_auc","std"), gap_auc=("train_auc","mean"),
    train_brier=("train_brier","mean"), val_brier=("val_brier","mean"),
    val_logloss=("val_log_loss","mean"), val_ece=("val_ece","mean"),
    val_acc=("val_acc","mean"), val_prec=("val_precision","mean"),
    val_rec=("val_recall","mean"), val_f1=("val_f1","mean")).reset_index()
agg["gap_auc"] = agg.train_auc - agg.val_auc
print("\n", agg.round(4).to_string(index=False))

print("\n=== PER-REPEAT val AUC ===")
print(R.pivot_table(index="model", columns="repeat", values="val_auc").round(4).to_string())
print("\n=== FOLD-LEVEL val AUC spread ===")
for n, g in R.groupby("model"):
    print("  %-20s min %.4f  max %.4f  sd %.4f" % (n, g.val_auc.min(), g.val_auc.max(), g.val_auc.std()))

print("\n=== LEARNING CURVES (5 folds, 1 repeat) ===")
lc_folds = list(ablation.repeated_group_folds(groups, 5, 1))
lc = []
for name, est in MODELS.items():
    for frac in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        for rep, k, tr, te in lc_folds:
            mt, mv, n, _ = run_fold(est, tr, te, SEED + rep, frac=frac)
            lc.append({"model": name, "frac": frac, "n_fit": n,
                       "train_auc": mt["auc"], "val_auc": mv["auc"],
                       "val_brier": mv["brier"]})
L = pd.DataFrame(lc)
L.to_parquet(config.PROCESSED_DIR / "phase1_learning_curve.parquet", index=False)
print(L.groupby(["model","frac"]).agg(n_fit=("n_fit","mean"), train_auc=("train_auc","mean"),
      val_auc=("val_auc","mean"), gap=("train_auc","mean"), val_brier=("val_brier","mean")
      ).assign(gap=lambda d: d.train_auc-d.val_auc).round(4).to_string())

print("\n=== snapshot_missing ===")
c = X["snapshot_missing"]
print("  distinct values: %s | sd %.1e | share of rows at 0: %.4f"
      % (sorted(c.unique()), c.std(), (c == 0).mean()))
print("  constant => contributes nothing; split finders skip it, and a")
print("  linear model gives it a coefficient of 0. Harmless but dead.")
print("  In REAL mode it is not constant, so removing it would break the")
print("  shared feature contract between the two modes.")
