"""Phase 3 feature ablation for v3 candidates. AUDIT MODULE, not production."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from . import ablation, config, evaluate, features_v3 as v3, splits, symmetry as sym


def assemble(rounds: pd.DataFrame):
    good, bad = sym.drop_invalid_rounds(rounds)
    can = sym.pick_canonical(good).reset_index(drop=True)
    base = sym.build_features(can)
    base, _ = sym.add_map_features(base, can["map"])
    elo = v3.build_elo(good)
    A, C, D = v3.group_a(can, elo), v3.group_c(can), v3.group_d(good, can)
    # The base matrix already carries the four role deltas, so drop them
    # from group C before concatenating rather than shadowing them.
    frames, seen = [base], set(base.columns)
    for part in (A, C, D):
        keep = [c for c in part.columns if c not in seen]
        seen.update(keep)
        frames.append(part[keep])
    X = pd.concat(frames, axis=1)
    assert X.columns.is_unique, "duplicate feature columns"
    return good, can, X, sym.target(can), bad, list(base.columns)


def register_signed() -> list[str]:
    """Teach negate() about the v3 signed columns. Returns the saved list."""
    saved = sym.SIGNED_FEATURES[:]
    for c in v3.SIGNED_V3:
        if c not in sym.SIGNED_FEATURES:
            sym.SIGNED_FEATURES.append(c)
    return saved


def configs(X: pd.DataFrame, base_cols: list[str] | None = None) -> dict[str, list[str]]:
    # v2_lean must be derived from the BASE matrix only. Deriving it from the
    # extended matrix would sweep the v3 groups into "lean" and then add them
    # a second time, producing duplicate columns.
    source = X[base_cols] if base_cols is not None else X
    lean = ablation.configurations(source)["v2_lean"]
    A = ["elo_delta", "map_elo_delta", "elo_games_min"]
    C = ["duelist_delta", "initiator_delta", "controller_delta", "sentinel_delta",
         "ult_ready_delta", "ult_total", "comp_overlap"]
    D = ["prev_won_delta", "prev2_won_delta", "streak_delta", "pistol_won_delta",
         "is_second_half", "is_overtime", "is_bonus_round"]
    return {
        "base_v2_lean": lean,
        "base+A_teamstrength": lean + A,
        "base+C_composition": lean + C,
        "base+D_context": lean + D,
        "base+A+D": lean + A + D,
        "base+A+C+D": lean + A + C + D,
    }


def run(X, y, groups, cfgs, n_splits=5, n_repeats=3, estimator=None) -> pd.DataFrame:
    folds = list(ablation.repeated_group_folds(groups, n_splits, n_repeats))
    est = estimator if estimator is not None else ablation._estimator()
    rows = []
    for name, cols in cfgs.items():
        for rep, k, tr, te in folds:
            m = clone(est).fit(X.iloc[tr][cols], y[tr])
            p = sym.SymmetricModel(m, cols).predict_proba(X.iloc[te])[:, 1]
            rows.append({"config": name, "repeat": rep, "fold": k,
                         "n_features": len(cols),
                         "accuracy": accuracy_score(y[te], (p >= .5).astype(int)),
                         "auc": roc_auc_score(y[te], p),
                         "brier": brier_score_loss(y[te], p),
                         "log_loss": log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6)),
                         "ece": evaluate.expected_calibration_error(y[te], p)})
    return pd.DataFrame(rows)


def compare(folds: pd.DataFrame, reference: str = "base_v2_lean") -> pd.DataFrame:
    from scipy.stats import wilcoxon
    ref = folds[folds.config == reference].sort_values(["repeat", "fold"])
    rows = []
    for name, g in folds.groupby("config"):
        if name == reference:
            continue
        g = g.sort_values(["repeat", "fold"])
        d_auc = g.auc.to_numpy() - ref.auc.to_numpy()
        d_acc = g.accuracy.to_numpy() - ref.accuracy.to_numpy()
        d_bri = ref.brier.to_numpy() - g.brier.to_numpy()   # positive = config better
        rows.append({
            "config": name, "n_features": int(g.n_features.iloc[0]),
            "d_auc": round(float(d_auc.mean()), 4),
            "auc_p": round(float(wilcoxon(d_auc).pvalue), 4),
            "d_accuracy": round(float(d_acc.mean()), 4),
            "d_brier": round(float(d_bri.mean()), 5),
            "brier_p": round(float(wilcoxon(d_bri).pvalue), 4),
            "folds_better_auc": int((d_auc > 0).sum()), "n_folds": len(d_auc),
            "auc_sd_across_repeats": round(float(
                g.groupby("repeat").auc.mean().std()), 4),
        })
    return pd.DataFrame(rows).sort_values("d_auc", ascending=False)
