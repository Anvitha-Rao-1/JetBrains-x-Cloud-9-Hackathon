"""Shrinkage toward 0.50 as an optional confidence mechanism.

The problem
-----------
On rounds where the two economies are level, the model has no usable signal:
measured AUC 0.5069, and every permutation importance inside that subset is
<= 0. Yet it still emits probabilities spread from 0.235 to 0.805. It is
confidently wrong, which for a tool a coach reads is worse than being
visibly unsure.

Shrinkage pulls a prediction toward 0.50:

    p' = 0.5 + k * (p - 0.5)

k = 1 leaves it alone, k = 0 collapses it to a coin.

What shrinkage can and cannot do
--------------------------------
A single global k is a strictly monotone transform of p, so it CANNOT
change ROC AUC - ranking is untouched. It can only change Brier, log loss
and calibration. Any apparent AUC change under global shrinkage is a bug or
a tie-breaking artefact, not an improvement.

Economy-conditioned shrinkage applies different k to different rounds. That
is NOT globally monotone, so it CAN move AUC, in either direction. The two
effects are therefore reported separately, never as one number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .evaluate import expected_calibration_error

# |networth_delta| bands used for conditioned shrinkage
ECONOMY_BANDS = [(0, 5000), (5000, 15000), (15000, np.inf)]
BAND_NAMES = ["even", "moderate gap", "large gap"]


def shrink(p: np.ndarray, k: float) -> np.ndarray:
    return np.clip(0.5 + k * (np.asarray(p, dtype=float) - 0.5), 1e-6, 1 - 1e-6)


def band_index(networth_delta: np.ndarray) -> np.ndarray:
    d = np.abs(np.asarray(networth_delta, dtype=float))
    out = np.full(len(d), len(ECONOMY_BANDS) - 1, dtype=int)
    for i, (lo, hi) in enumerate(ECONOMY_BANDS):
        out[(d >= lo) & (d < hi)] = i
    return out


def shrink_conditioned(p: np.ndarray, networth_delta: np.ndarray,
                       ks: list[float]) -> np.ndarray:
    idx = band_index(networth_delta)
    out = np.asarray(p, dtype=float).copy()
    for i, k in enumerate(ks):
        m = idx == i
        if m.any():
            out[m] = shrink(out[m], k)
    return out


def score(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")
    return {
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece": expected_calibration_error(y, p),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 5),
        "roc_auc": round(auc, 5),
        "pred_sd": round(float(p.std()), 4),
    }


def sweep_global(y: np.ndarray, p: np.ndarray,
                 ks=(1.0, 0.75, 0.5, 0.25, 0.0)) -> pd.DataFrame:
    rows = []
    for k in ks:
        s = score(y, shrink(p, k))
        s["k"] = k
        rows.append(s)
    return pd.DataFrame(rows)[["k", "brier", "ece", "log_loss", "roc_auc", "pred_sd"]]


def select_global(y: np.ndarray, p: np.ndarray, metric: str = "brier",
                  grid=None) -> dict:
    """Pick one k on held-out predictions. Lower is better for brier/ece."""
    grid = np.round(np.arange(0.0, 1.01, 0.05), 2) if grid is None else grid
    table = sweep_global(y, p, ks=grid)
    best = table.loc[table[metric].idxmin()]
    return {"best_k": float(best["k"]), "table": table,
            f"best_{metric}": float(best[metric])}


def select_conditioned(y: np.ndarray, p: np.ndarray, networth_delta: np.ndarray,
                       metric: str = "brier", grid=None) -> dict:
    """Pick a k per economy band, each on its own rounds.

    Fitting each band separately is legitimate because the bands partition
    the data: no round contributes to two choices.
    """
    grid = np.round(np.arange(0.0, 1.01, 0.05), 2) if grid is None else grid
    idx = band_index(networth_delta)
    ks, detail = [], []
    for i, name in enumerate(BAND_NAMES):
        m = idx == i
        if m.sum() < 50:
            ks.append(1.0)
            detail.append({"band": name, "n": int(m.sum()), "k": 1.0,
                           "note": "too few rounds to fit, left unshrunk"})
            continue
        sel = select_global(y[m], p[m], metric=metric, grid=grid)
        ks.append(sel["best_k"])
        detail.append({"band": name, "n": int(m.sum()), "k": sel["best_k"],
                       f"band_{metric}": round(sel[f"best_{metric}"], 5)})
    return {"ks": ks, "detail": pd.DataFrame(detail)}
