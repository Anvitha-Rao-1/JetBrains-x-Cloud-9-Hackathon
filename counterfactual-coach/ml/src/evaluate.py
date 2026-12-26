"""Evaluation for the round win-probability model.

Two principles run through this file.

Calibration is not negotiable. The output feeds a Monte Carlo simulation and
then an explanation a coach reads. A model that says 70% must be right about
70% of the time or every number downstream is false. So the threshold is
tuned separately from the probability, and a threshold change can never be
allowed to "improve" the model by damaging its calibration.

Averages hide failures. An overall AUC says nothing about whether the model
works on Abyss or on eco rounds. Per-map and per-economy breakdowns are
reported alongside, and a thin slice is labelled thin rather than quietly
averaged in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

MIN_SLICE = 150          # below this a slice is reported but marked thin


def core_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5,
                 base_rate: float | None = None) -> dict:
    """Every headline number for one set of predictions."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)

    base = float(y.mean()) if base_rate is None else float(base_rate)
    base_brier = float(brier_score_loss(y, np.full_like(p, base)))
    brier = float(brier_score_loss(y, p))

    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "base_rate": round(base, 4),
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "roc_auc": round(auc, 4),
        "brier": round(brier, 4),
        "brier_skill": round(1.0 - brier / base_brier, 4) if base_brier else 0.0,
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted probability against what actually happened, by decile."""
    frac, mean_pred = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    counts, _ = np.histogram(p, bins=np.quantile(p, np.linspace(0, 1, bins + 1)))
    out = pd.DataFrame({"predicted": np.round(mean_pred, 4),
                        "actual": np.round(frac, 4)})
    out["gap"] = (out["actual"] - out["predicted"]).round(4)
    if len(counts) == len(out):
        out["n"] = counts
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Average gap between promise and reality, weighted by bin size.

    One number for "how much can I trust the percentage". Lower is better;
    under about 0.03 is good for a model like this.
    """
    y = np.asarray(y).astype(float)
    p = np.asarray(p, dtype=float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    total, n = 0.0, len(y)
    for b in np.unique(idx):
        m = idx == b
        total += m.sum() / n * abs(y[m].mean() - p[m].mean())
    return float(round(total, 4))


def tune_threshold(y: np.ndarray, p: np.ndarray, metric: str = "accuracy") -> dict:
    """Pick the decision cut on VALIDATION data only.

    The threshold is a separate decision from the probability. Moving it
    changes accuracy, precision and recall and leaves Brier and AUC
    untouched, which is exactly why the two are tuned apart: there is no way
    to trade calibration for accuracy here, even by accident.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    rows = []
    for t in np.round(np.arange(0.30, 0.71, 0.01), 2):
        pred = (p >= t).astype(int)
        rows.append({
            "threshold": float(t),
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
        })
    table = pd.DataFrame(rows)
    best = table.loc[table[metric].idxmax()]
    return {"best_threshold": float(best["threshold"]),
            f"best_{metric}": round(float(best[metric]), 4),
            "table": table}


def by_slice(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, column: str,
             threshold: float = 0.5) -> pd.DataFrame:
    """Metrics broken down by a column, with thin slices flagged."""
    work = df.copy()
    work["_y"], work["_p"] = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    rows = []
    for value, grp in work.groupby(column, dropna=False):
        if len(grp) < 10:
            continue
        m = core_metrics(grp["_y"].to_numpy(), grp["_p"].to_numpy(), threshold)
        rows.append({
            column: value,
            "n": m["n"],
            "thin": m["n"] < MIN_SLICE,
            "accuracy": m["accuracy"],
            "roc_auc": m["roc_auc"],
            "brier": m["brier"],
            "ece": expected_calibration_error(grp["_y"].to_numpy(), grp["_p"].to_numpy(), bins=5),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def economy_slice(df: pd.DataFrame) -> pd.Series:
    """Buckets the economy gap, for a per-situation breakdown."""
    d = pd.to_numeric(df["networth_delta"], errors="coerce")
    return pd.cut(
        d,
        bins=[-np.inf, -15000, -5000, 5000, 15000, np.inf],
        labels=["much poorer", "poorer", "even", "richer", "much richer"],
    )


def symmetry_check(model, X: pd.DataFrame) -> dict:
    """Does p(team A) + p(team B) equal 1?

    For SymmetricModel this is exact by construction, so it should come back
    at 1.0 with zero spread. It is checked anyway: it is the cheapest way to
    catch a feature that was added to the signed list but not negated, or
    negated when it should have been shared.
    """
    from . import symmetry as sym

    p = model.predict_proba(X)[:, 1]
    q = model.predict_proba(sym.negate(X))[:, 1]
    s = p + q
    return {
        "mean_sum": round(float(s.mean()), 6),
        "std_sum": round(float(s.std()), 6),
        "max_abs_error": round(float(np.abs(s - 1.0).max()), 6),
        "rounds_off_by_gt_0.01": int((np.abs(s - 1.0) > 0.01).sum()),
        "exact": bool(np.abs(s - 1.0).max() < 1e-9),
    }
