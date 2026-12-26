"""Stage A/B/C hyperparameter search for the XGBoost candidate.

DEVELOPMENT EVIDENCE ONLY. The sealed test set is spent and permanently
closed. No subset of the development pool is an independent confirmation
set: all 684 development series already informed feature selection and
algorithm choice, so any result here is optimistic to an unknown degree.

Calibration discipline inside cross-validation
----------------------------------------------
For every fold, the fold's TRAINING series are split again by series into
an inner-fit part and an inner-calibration part. The estimator sees only
inner-fit; the calibrator sees only inner-calibration; the evaluation fold
is touched by neither. Calibration therefore never sees the rows it is
scored on.

This costs about 20% of the training rows relative to fitting on everything,
so absolute numbers here run slightly below the earlier Phase 4 figures.
Every configuration pays the same cost, including the baseline, so the
paired comparisons remain valid.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score,
                             roc_auc_score)

from . import ablation, evaluate, symmetry as sym, train

SEED = 42

BASELINE = dict(n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0)

SPACE = {
    "max_depth": [2, 3, 4, 5, 6],
    "min_child_weight": [1, 5, 10, 25, 50],
    "gamma": [0.0, 0.1, 0.5, 1.0],
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "n_estimators": [300, 500, 800, 1200],
    "reg_lambda": [1.0, 2.0, 5.0, 10.0],
    "reg_alpha": [0.0, 0.1, 1.0],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
}


def make(params: dict):
    import xgboost as xgb
    kw = dict(eval_metric="logloss", tree_method="hist",
              random_state=SEED, n_jobs=-1)
    kw.update(params)
    return xgb.XGBClassifier(**kw)


def sample_space(n: int, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        c = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
        key = tuple(sorted(c.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _inner_split(series: pd.Series, idx: np.ndarray, frac: float = 0.2,
                 seed: int = SEED):
    """Split fold-train by SERIES into fit / calibration parts."""
    s = series.iloc[idx]
    uniq = np.array(sorted(s.unique()))
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(uniq, max(1, int(round(len(uniq) * frac))), replace=False))
    is_cal = s.isin(pick).to_numpy()
    return idx[~is_cal], idx[is_cal]


def score_config(params: dict, X: pd.DataFrame, y: np.ndarray,
                 series: pd.Series, cols: list[str], folds,
                 label: str) -> list[dict]:
    rows = []
    for rep, k, tr, te in folds:
        fit_idx, cal_idx = _inner_split(series, tr, seed=SEED + rep)
        est = clone(make(params)).fit(X.iloc[fit_idx][cols], y[fit_idx])
        cal = train.fit_calibrators(est, X.iloc[cal_idx], y[cal_idx], cols)
        model = train.CalibratedSymmetric(est, cols, cal["calibrator"])

        p = model.predict_proba(X.iloc[te])[:, 1]
        yt = y[te]
        pred = (p >= 0.5).astype(int)
        ptr = model.predict_proba(X.iloc[fit_idx])[:, 1]
        rows.append({
            "config": label, **params,
            "repeat": rep, "fold": k, "n": len(te),
            "calibrator": cal["best"],
            "accuracy_50": accuracy_score(yt, pred),
            "auc": roc_auc_score(yt, p),
            "brier": brier_score_loss(yt, p),
            "log_loss": log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6)),
            "ece": evaluate.expected_calibration_error(yt, p),
            "precision": precision_score(yt, pred, zero_division=0),
            "recall": recall_score(yt, pred, zero_division=0),
            "f1": f1_score(yt, pred, zero_division=0),
            "train_auc": roc_auc_score(y[fit_idx], ptr),
            "train_acc": accuracy_score(y[fit_idx], (ptr >= 0.5).astype(int)),
        })
    return rows


def run_stage(configs: list[dict], X, y, series, cols, folds,
              labels: list[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for i, params in enumerate(configs):
        label = labels[i] if labels else f"cfg{i:02d}"
        t0 = time.time()
        rows += score_config(params, X, y, series, cols, folds, label)
        if verbose:
            sub = pd.DataFrame(rows)
            m = sub[sub.config == label]
            print("  %-10s auc %.5f  acc %.5f  brier %.5f  (%.0fs)"
                  % (label, m.auc.mean(), m.accuracy_50.mean(),
                     m.brier.mean(), time.time() - t0), flush=True)
    return pd.DataFrame(rows)


def summarise(folds_df: pd.DataFrame) -> pd.DataFrame:
    g = folds_df.groupby("config")
    out = g.agg(auc=("auc", "mean"), auc_sd=("auc", "std"),
                acc50=("accuracy_50", "mean"), acc_sd=("accuracy_50", "std"),
                brier=("brier", "mean"), ece=("ece", "mean"),
                log_loss=("log_loss", "mean"),
                train_auc=("train_auc", "mean"),
                train_acc=("train_acc", "mean")).reset_index()
    out["gap_auc"] = (out.train_auc - out.auc).round(5)
    out["gap_acc"] = (out.train_acc - out.acc50).round(5)
    params = folds_df.groupby("config")[list(SPACE)].first().reset_index()
    return out.merge(params, on="config").sort_values("auc", ascending=False).round(5)


def paired(folds_df: pd.DataFrame, reference: str = "baseline") -> pd.DataFrame:
    from scipy.stats import wilcoxon
    ref = folds_df[folds_df.config == reference].sort_values(["repeat", "fold"])
    rows = []
    for name, g in folds_df.groupby("config"):
        if name == reference:
            continue
        g = g.sort_values(["repeat", "fold"])
        d_auc = g.auc.to_numpy() - ref.auc.to_numpy()
        d_acc = g.accuracy_50.to_numpy() - ref.accuracy_50.to_numpy()
        d_bri = ref.brier.to_numpy() - g.brier.to_numpy()
        try:
            p = float(wilcoxon(d_auc).pvalue)
        except ValueError:
            p = float("nan")
        rows.append({"config": name,
                     "d_auc": round(float(d_auc.mean()), 5), "auc_p": round(p, 4),
                     "d_acc50": round(float(d_acc.mean()), 5),
                     "d_brier": round(float(d_bri.mean()), 5),
                     "folds_better": int((d_auc > 0).sum()), "n_folds": len(d_auc)})
    return pd.DataFrame(rows).sort_values("d_auc", ascending=False)
