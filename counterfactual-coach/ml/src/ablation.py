"""Ablation and significance testing for the v2 feature set.

Two questions this answers:

  Which feature groups actually earn their place?
  Is the gain real, or an artefact of one lucky fold split?

Method
------
Repeated grouped K-fold: series are assigned to K bins, repeated with
several seeds. Every configuration sees the IDENTICAL folds, so the
per-fold differences are paired and can be tested directly. Five folds is
too few to test on; 5 folds x 3 repeats gives 15 paired observations, which
is still small but usable with a signed-rank test.

A single split cannot answer the second question at all: the v1 model's AUC
ranged 0.670-0.706 across eight seeds, which is wider than most of the
differences being measured here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import symmetry as sym

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# feature groups
# ---------------------------------------------------------------------------

ROLE_FEATURES = ["duelist_delta", "initiator_delta", "controller_delta", "sentinel_delta"]
ECONOMY_FEATURES = ["networth_delta", "networth_log_ratio", "loadout_delta", "total_networth"]
# v1's seven, expressed on canonical rows. economy_bucket_ord pairs are not
# rebuilt here; networth_delta and score_diff are v1's only signed features.
V1_EQUIVALENT = ["networth_delta", "score_diff", "round_number", "ult_delta", "side_sign"]


def map_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c.startswith("map_") or c.startswith("sx_map_")]


def configurations(X: pd.DataFrame) -> dict[str, list[str]]:
    maps = map_columns(X)
    full = list(X.columns)
    return {
        "v1_equivalent": [c for c in V1_EQUIVALENT if c in X.columns],
        "v2_full": full,
        "v2_minus_roles": [c for c in full if c not in ROLE_FEATURES],
        "v2_minus_mapside": [c for c in full if c not in maps],
        "v2_minus_economy": [c for c in full if c not in ECONOMY_FEATURES],
        # Lean: drop both groups that the ablation showed earn nothing.
        "v2_lean": [c for c in full if c not in maps and c not in ROLE_FEATURES],
    }


# ---------------------------------------------------------------------------
# repeated grouped folds
# ---------------------------------------------------------------------------

def repeated_group_folds(groups: pd.Series, n_splits: int = 5,
                         n_repeats: int = 3, seed: int = RANDOM_STATE):
    """Assign each series to a fold, repeated with different seeds.

    Yields (repeat, fold, train_idx, test_idx). Identical across every
    configuration, so differences are paired.
    """
    g = pd.Series(groups).reset_index(drop=True)
    uniq = np.array(sorted(g.unique()))
    pos = np.arange(len(g))
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        bins = dict(zip(uniq, rng.integers(0, n_splits, size=len(uniq))))
        assigned = g.map(bins).to_numpy()
        for k in range(n_splits):
            te = pos[assigned == k]
            tr = pos[assigned != k]
            if len(te) and len(tr):
                yield rep, k, tr, te


def _estimator():
    return HistGradientBoostingClassifier(
        max_depth=4, max_iter=300, learning_rate=0.05,
        l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE)


def run_ablation(X: pd.DataFrame, y: np.ndarray, groups: pd.Series,
                 n_splits: int = 5, n_repeats: int = 3) -> pd.DataFrame:
    """Per-fold AUC and Brier for every configuration, on identical folds."""
    folds = list(repeated_group_folds(groups, n_splits, n_repeats))
    configs = configurations(X)
    rows = []
    for name, cols in configs.items():
        Xc = X[cols]
        for rep, k, tr, te in folds:
            m = clone(_estimator()).fit(Xc.iloc[tr], y[tr])
            wrapped = sym.SymmetricModel(m, cols)
            p = wrapped.predict_proba(Xc.iloc[te])[:, 1]
            try:
                auc = roc_auc_score(y[te], p)
            except ValueError:
                auc = np.nan
            rows.append({"config": name, "repeat": rep, "fold": k,
                         "n_features": len(cols), "n_test": len(te),
                         "auc": auc, "brier": brier_score_loss(y[te], p)})
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    return (folds.groupby(["config", "n_features"])
                 .agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                      brier_mean=("brier", "mean"), brier_sd=("brier", "std"),
                      folds=("auc", "size"))
                 .round(4).reset_index().sort_values("brier_mean"))


def paired_tests(folds: pd.DataFrame, reference: str = "v2_full") -> pd.DataFrame:
    """Signed-rank test of each configuration against the reference.

    Paired, because every configuration saw the same folds. Wilcoxon rather
    than a t-test: 15 observations is too few to lean on normality.

    With 15 pairs the smallest reachable p-value is about 0.0001, and the
    test is underpowered for differences near the fold-to-fold spread. A
    non-significant result here means "not demonstrated", not "no effect".
    """
    from scipy.stats import wilcoxon

    ref = folds[folds.config == reference].sort_values(["repeat", "fold"])
    rows = []
    for name, grp in folds.groupby("config"):
        if name == reference:
            continue
        g = grp.sort_values(["repeat", "fold"])
        d_auc = (ref["auc"].to_numpy() - g["auc"].to_numpy())
        d_bri = (g["brier"].to_numpy() - ref["brier"].to_numpy())  # positive = ref better
        try:
            p_auc = float(wilcoxon(d_auc).pvalue)
            p_bri = float(wilcoxon(d_bri).pvalue)
        except ValueError:
            p_auc = p_bri = float("nan")
        rows.append({
            "config": name,
            "auc_loss_vs_ref": round(float(d_auc.mean()), 4),
            "auc_p": round(p_auc, 4),
            "brier_loss_vs_ref": round(float(d_bri.mean()), 5),
            "brier_p": round(p_bri, 4),
            "folds_ref_better_auc": int((d_auc > 0).sum()),
            "n_folds": len(d_auc),
        })
    return pd.DataFrame(rows).sort_values("auc_loss_vs_ref", ascending=False)
