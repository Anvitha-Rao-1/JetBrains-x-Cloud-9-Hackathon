"""Baseline round win-probability model - CFC-18.

Answers one question: given the state at ROUND START, what is the
probability this team wins the round?

Why that question and no other
------------------------------
A counterfactual changes a decision *before* the round plays out. So the
model may only see what is known at round start: economy, score, side, ult
points, round number. Anything that happens during the round - kills, damage,
first blood, the plant - would leak the outcome and make the model useless
for simulation, however good its accuracy looked.

Why the split is by game, not by row
------------------------------------
Every round produces two rows, one per team, and they are mirror images: if
one team won, the other lost. A random row split would put a round's two
halves on both sides of the split and leak the answer. Rounds from the same
game are correlated too (same teams, same economy trajectory). So the split
groups by game_id.

Calibration matters more than accuracy
--------------------------------------
This model feeds a simulation and then an explanation shown to a coach. A
model that says 70% must be right about 70% of the time, or every downstream
number lies. Brier score and the calibration curve are therefore the metrics
that count, not accuracy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config, features

TARGET = "won"
GROUP = "game_id"


@dataclass
class Evaluation:
    name: str
    n_train: int
    n_test: int
    accuracy: float
    roc_auc: float
    brier: float
    log_loss: float
    brier_skill_vs_base: float

    def to_dict(self) -> dict:
        return asdict(self)


def split(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42):
    """Group-aware train/test split: no game appears on both sides."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[GROUP]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def build_models() -> dict[str, Pipeline]:
    """Three models, simplest first. The baseline is not decoration: if a
    real model cannot beat 'always predict the base rate', it has no signal."""
    return {
        "baseline_majority": Pipeline(
            [("clf", DummyClassifier(strategy="prior"))]
        ),
        "logistic_regression": Pipeline(
            [("scale", StandardScaler()),
             ("clf", LogisticRegression(max_iter=2000))]
        ),
        "gradient_boosting": Pipeline(
            [("clf", CalibratedClassifierCV(
                HistGradientBoostingClassifier(
                    max_depth=4, max_iter=250, learning_rate=0.06,
                    l2_regularization=1.0, random_state=42),
                method="isotonic", cv=3))]
        ),
    }


def evaluate(name: str, pipe: Pipeline, Xtr, ytr, Xte, yte, base_brier: float) -> Evaluation:
    proba = pipe.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    brier = float(brier_score_loss(yte, proba))
    try:
        auc = float(roc_auc_score(yte, proba))
    except ValueError:
        auc = float("nan")
    return Evaluation(
        name=name,
        n_train=int(len(Xtr)),
        n_test=int(len(Xte)),
        accuracy=round(float(accuracy_score(yte, pred)), 4),
        roc_auc=round(auc, 4),
        brier=round(brier, 4),
        log_loss=round(float(log_loss(yte, np.clip(proba, 1e-6, 1 - 1e-6))), 4),
        # Brier skill score: how much better than always predicting the base
        # rate. 0 means no better; 1 would be perfect.
        brier_skill_vs_base=round(float(1.0 - brier / base_brier), 4) if base_brier else 0.0,
    )


def train(rounds: pd.DataFrame, seed: int = 42) -> dict:
    """Train all models, evaluate them, and return a report."""
    df = features.prepare(rounds)
    df = df[df[TARGET].notna()].copy()
    df[TARGET] = df[TARGET].astype(int)

    train_df, test_df = split(df, seed=seed)
    Xtr, ytr = features.model_matrix(train_df), train_df[TARGET].to_numpy()
    Xte, yte = features.model_matrix(test_df), test_df[TARGET].to_numpy()

    base_rate = float(ytr.mean())
    base_brier = float(brier_score_loss(yte, np.full_like(yte, base_rate, dtype=float)))

    results, fitted = [], {}
    for name, pipe in build_models().items():
        pipe.fit(Xtr, ytr)
        fitted[name] = pipe
        results.append(evaluate(name, pipe, Xtr, ytr, Xte, yte, base_brier))

    best = max(results, key=lambda e: (e.roc_auc if e.roc_auc == e.roc_auc else 0))
    best_pipe = fitted[best.name]

    proba = best_pipe.predict_proba(Xte)[:, 1]
    frac_pos, mean_pred = calibration_curve(yte, proba, n_bins=10, strategy="quantile")

    coefs = None
    if "logistic_regression" in fitted:
        lr = fitted["logistic_regression"].named_steps["clf"]
        coefs = dict(
            sorted(
                zip(features.MODEL_FEATURES, (round(float(c), 4) for c in lr.coef_[0])),
                key=lambda kv: abs(kv[1]), reverse=True,
            )
        )

    return {
        "rows": int(len(df)),
        "games": int(df[GROUP].nunique()),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_base_rate": round(base_rate, 4),
        "test_base_rate": round(float(yte.mean()), 4),
        "base_brier": round(base_brier, 4),
        "features": features.MODEL_FEATURES,
        "results": [r.to_dict() for r in results],
        "best_model": best.name,
        "logistic_coefficients": coefs,
        "calibration": {
            "mean_predicted": [round(float(v), 4) for v in mean_pred],
            "fraction_positive": [round(float(v), 4) for v in frac_pos],
        },
        "models": fitted,
        "test_frame": test_df,
    }


def save(report: dict, name: str = "round_win_model") -> Path:
    """Persist the fitted model plus its evaluation report.

    Model artefacts go to ml/outputs/, which is gitignored: a pickle trained
    on licensed data can embed that data. The JSON report holds aggregate
    metrics only and is safe to commit.
    """
    import joblib

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)

    pkl = config.OUTPUTS_DIR / f"{name}.joblib"
    joblib.dump(report["models"][report["best_model"]], pkl)

    serialisable = {k: v for k, v in report.items() if k not in ("models", "test_frame")}
    rpt = config.DOCS_DIR / f"{name}_report.json"
    rpt.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")
    return pkl


def load(name: str = "round_win_model"):
    import joblib

    return joblib.load(config.OUTPUTS_DIR / f"{name}.joblib")


def predict_proba(pipe, query: features.RoundQuery) -> float:
    """Win probability for a single round query."""
    row = query.numeric()
    row["is_attacker"] = 1 if query.side.strip().lower() == "attacker" else 0
    X = pd.DataFrame([[row[c] for c in features.MODEL_FEATURES]],
                     columns=features.MODEL_FEATURES)
    return float(pipe.predict_proba(X)[0, 1])


if __name__ == "__main__":
    rounds = pd.read_parquet(config.PROCESSED_DIR / "rounds.parquet")
    report = train(rounds)
    path = save(report)
    print(json.dumps({k: v for k, v in report.items()
                      if k in ("rows", "games", "train_rows", "test_rows",
                               "test_base_rate", "best_model")}, indent=2))
    print("\nmodel comparison")
    print(pd.DataFrame(report["results"]).to_string(index=False))
    print("\nlogistic coefficients (signed, standardised)")
    for k, v in (report["logistic_coefficients"] or {}).items():
        print(f"  {k:26} {v:+.4f}")
    print("\ncalibration (predicted -> actual)")
    for p, a in zip(report["calibration"]["mean_predicted"],
                    report["calibration"]["fraction_positive"]):
        print(f"  {p:.3f} -> {a:.3f}")
    print("\nsaved", path)
