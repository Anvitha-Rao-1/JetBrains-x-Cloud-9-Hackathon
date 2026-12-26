"""FROZEN candidate configuration and the single sealed-test evaluation.

This is a separate audit module. It does not alter src/model.py (v1),
src/train.py (v2 pipeline), src/api.py or src/simulate.py. The API contract
is untouched: the frozen model exposes predict_proba(DataFrame) exactly as
SymmetricModel does.

FROZEN, decided on development data only, before the test set was opened:

  estimator   XGBClassifier, n_estimators=400, max_depth=4,
              learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              reg_lambda=2.0, tree_method="hist", random_state=42
  features    base + group A (Elo) + group D (context) = 22 columns
  symmetry    SymmetricModel antisymmetrisation, p(negate(x)) == 1 - p(x)
  calibration chosen from {none, Platt, isotonic} by VALIDATION Brier
  threshold   chosen by VALIDATION accuracy

Why XGBoost and not random forest: on 10 paired folds the top four tree
models were statistically tied on AUC (all p > 0.2). XGBoost was selected on
expected calibration error, 0.01347 against random forest's 0.0183, because
the probability feeds a simulation and a coach-facing explanation.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from . import (ablation, config, evaluate, experiment_v3 as ex, features as f1mod,
               splits, symmetry as sym, train)

SEED = 42


def frozen_estimator():
    import xgboost as xgb
    return xgb.XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        eval_metric="logloss", tree_method="hist",
        random_state=SEED, n_jobs=-1)


def frozen_features(X: pd.DataFrame, base_cols: list[str]) -> list[str]:
    return ex.configs(X, base_cols)["base+A+D"]


# ---------------------------------------------------------------------------
# (3) train-versus-validation reporting. Never touches the test set.
# ---------------------------------------------------------------------------

def train_val_gap(model, Xtr, ytr, Xva, yva, threshold: float = 0.5) -> pd.DataFrame:
    """Same metrics on train and validation, and the gap between them.

    A large positive gap means the model has memorised its training rows.
    Reported for every candidate so overfitting is visible rather than
    inferred from a single held-out number.
    """
    rows = []
    for name, X_, y_ in (("train", Xtr, ytr), ("validation", Xva, yva)):
        p = model.predict_proba(X_)[:, 1]
        m = evaluate.core_metrics(y_, p, threshold)
        m["split"] = name
        m["ece"] = evaluate.expected_calibration_error(y_, p)
        rows.append(m)
    df = pd.DataFrame(rows).set_index("split")
    gap = {c: round(float(df.loc["train", c] - df.loc["validation", c]), 5)
           for c in ("accuracy", "roc_auc", "brier", "log_loss", "ece")}
    gap["split"] = "gap (train - validation)"
    return pd.concat([df.reset_index(), pd.DataFrame([gap])], ignore_index=True)[
        ["split", "n", "accuracy", "roc_auc", "brier", "log_loss", "ece"]]


# ---------------------------------------------------------------------------
# full metric block for the sealed test
# ---------------------------------------------------------------------------

def full_metrics(y, p, threshold: float, label: str, series: np.ndarray,
                 n_boot: int = 2000, seed: int = 5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    m = evaluate.core_metrics(y, p, threshold)
    m["model"] = label
    m["f1"] = round(float(f1_score(y, (p >= threshold).astype(int), zero_division=0)), 4)
    m["ece"] = evaluate.expected_calibration_error(y, p)

    # series-level bootstrap: rounds inside a series are correlated, so
    # resampling rounds would give intervals that are far too narrow.
    from sklearn.metrics import brier_score_loss, roc_auc_score
    rng = np.random.default_rng(seed)
    uniq = np.unique(series)
    by = {s: np.flatnonzero(series == s) for s in uniq}
    aucs, briers = [], []
    for _ in range(n_boot):
        ii = np.concatenate([by[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        yy = y[ii]
        if yy.min() == yy.max():
            continue
        aucs.append(roc_auc_score(yy, p[ii]))
        briers.append(brier_score_loss(yy, p[ii]))
    if aucs:
        m["auc_ci95"] = [round(float(np.percentile(aucs, 2.5)), 4),
                         round(float(np.percentile(aucs, 97.5)), 4)]
        m["brier_ci95"] = [round(float(np.percentile(briers, 2.5)), 5),
                           round(float(np.percentile(briers, 97.5)), 5)]
    return m


def paired_auc_gap(y, p_a, p_b, series, n_boot: int = 2000, seed: int = 9) -> dict:
    """Bootstrap of AUC(a) - AUC(b) on the SAME resampled series each draw."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    uniq = np.unique(series)
    by = {s: np.flatnonzero(series == s) for s in uniq}
    d = []
    for _ in range(n_boot):
        ii = np.concatenate([by[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        yy = y[ii]
        if yy.min() == yy.max():
            continue
        d.append(roc_auc_score(yy, np.asarray(p_a)[ii]) - roc_auc_score(yy, np.asarray(p_b)[ii]))
    d = np.asarray(d)
    return {"mean": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(d, 2.5)), 4),
                     round(float(np.percentile(d, 97.5)), 4)],
            "p_positive": round(float((d > 0).mean()), 4)}
