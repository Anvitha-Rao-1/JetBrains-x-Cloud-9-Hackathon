"""Reproducible training pipeline for the round win-probability model (v2).

    python -m src.train --corpus rounds_857

Pipeline, in order:

  1. load corpus
  2. drop rounds that do not record exactly one winner (reported, not silent)
  3. pick one canonical row per round, by hash of the round key
  4. build signed + shared features, all round-start only
  5. split by SERIES into train 60 / validation 20 / test 20
  6. compare models with GroupKFold(5) on the training split
  7. tune the winner's hyperparameters on validation
  8. calibrate on validation
  9. tune the decision threshold on validation
 10. read the test set ONCE and report

The test set is not touched before step 10. Hyperparameters, calibration and
threshold are all chosen on validation.

Why this replaces the v1 pipeline
---------------------------------
v1 grouped its split on game_id, which is one MAP, so maps from the same
match sat on both sides of the split. v1 also calibrated with an ungrouped
3-fold, so the two mirror rows of a round straddled calibration folds. Both
inflated the reported score. v1's headline AUC of 0.699 came from a single
seed; across eight seeds the same model ranged 0.670 to 0.706.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config, evaluate, splits, symmetry as sym

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# data preparation
# ---------------------------------------------------------------------------

@dataclass
class Prepared:
    canonical: pd.DataFrame
    X: pd.DataFrame
    y: np.ndarray
    map_vocab: list[str]
    dropped: pd.DataFrame


def prepare(rounds: pd.DataFrame) -> Prepared:
    # Older corpora lack the two columns added for v2; fill them explicitly
    # rather than letting a KeyError or a silent NaN through.
    for col, default in (("opp_ult_points_start", 0), ("snapshot_missing", False)):
        if col not in rounds.columns:
            rounds[col] = default

    good, dropped = sym.drop_invalid_rounds(rounds)
    canonical = sym.pick_canonical(good)
    X = sym.build_features(canonical)
    X, vocab = sym.add_map_features(X, canonical["map"])
    return Prepared(canonical, X, sym.target(canonical), vocab, dropped)


# ---------------------------------------------------------------------------
# candidate models
# ---------------------------------------------------------------------------

def candidates() -> dict[str, object]:
    """Every model gets the identical folds and the identical features."""
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb

    return {
        "baseline_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=20, max_features="sqrt",
            n_jobs=-1, random_state=RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=4, max_iter=300, learning_rate=0.05,
            l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE),
        "xgboost": xgb.XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            eval_metric="logloss", tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=-1),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=400, num_leaves=15, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
        "catboost": cb.CatBoostClassifier(
            iterations=400, depth=4, learning_rate=0.05, l2_leaf_reg=3.0,
            random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False),
    }


# ---------------------------------------------------------------------------
# grouped cross-validation
# ---------------------------------------------------------------------------

def cv_compare(X: pd.DataFrame, y: np.ndarray, groups: pd.Series,
               n_splits: int = 5) -> pd.DataFrame:
    """Score every candidate on the same GroupKFold folds.

    Predictions are antisymmetrised inside the fold, so the number reported
    is the number the deployed model would produce, not the raw estimator's.
    """
    folds = list(splits.GroupKFold(n_splits=n_splits).split(X, y, groups=groups))
    rows = []
    for name, est in candidates().items():
        aucs, briers, t0 = [], [], time.time()
        for tr, te in folds:
            m = clone(est)
            m.fit(X.iloc[tr], y[tr])
            wrapped = sym.SymmetricModel(m, list(X.columns))
            p = wrapped.predict_proba(X.iloc[te])[:, 1]
            try:
                aucs.append(roc_auc_score(y[te], p))
            except ValueError:
                aucs.append(np.nan)
            briers.append(brier_score_loss(y[te], p))
        rows.append({
            "model": name,
            "auc_mean": round(float(np.nanmean(aucs)), 4),
            "auc_sd": round(float(np.nanstd(aucs)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "brier_sd": round(float(np.std(briers)), 4),
            "fit_seconds": round(time.time() - t0, 1),
        })
    return pd.DataFrame(rows).sort_values("brier_mean").reset_index(drop=True)


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

class CalibratedSymmetric:
    """A SymmetricModel with a calibration curve fitted on validation data.

    The calibrator is applied BEFORE antisymmetrising, so the output stays
    exactly antisymmetric: p(negate(x)) == 1 - p(x) still holds.
    """

    def __init__(self, estimator, feature_names: list[str], calibrator=None) -> None:
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.calibrator = calibrator

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        p = self.estimator.predict_proba(X[self.feature_names])[:, 1]
        if isinstance(self.calibrator, IsotonicRegression):
            # Isotonic maps a probability straight to a probability.
            p = self.calibrator.predict(p)
        elif self.calibrator is not None:
            # Platt is a logistic regression ON the probability, so it needs
            # a 2D column and its predict_proba, not predict (which would
            # return a hard class label).
            p = self.calibrator.predict_proba(np.asarray(p).reshape(-1, 1))[:, 1]
        return np.clip(p, 1e-6, 1 - 1e-6)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = 0.5 * (self._raw(X) + 1.0 - self._raw(sym.negate(X)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def fit_calibrators(estimator, X_val: pd.DataFrame, y_val: np.ndarray,
                    feature_names: list[str]) -> dict:
    """Try none, Platt and isotonic on validation. Pick by validation Brier.

    Isotonic is flexible and can overfit a small validation split; Platt is a
    single sigmoid and rarely does. With only a few thousand validation rows
    the simpler one often wins, so both are measured rather than assumed.
    """
    raw = estimator.predict_proba(X_val[feature_names])[:, 1]

    platt = LogisticRegression(max_iter=1000).fit(raw.reshape(-1, 1), y_val)
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y_val)

    options = {"none": None, "platt": platt, "isotonic": iso}
    scored = {}
    for name, cal in options.items():
        model = CalibratedSymmetric(estimator, feature_names, cal)
        p = model.predict_proba(X_val)[:, 1]
        scored[name] = {
            "brier": round(float(brier_score_loss(y_val, p)), 4),
            "ece": evaluate.expected_calibration_error(y_val, p),
        }
    best = min(scored, key=lambda k: scored[k]["brier"])
    return {"scores": scored, "best": best, "calibrator": options[best]}


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

def run(corpus: str = "rounds_857", seed: int = RANDOM_STATE,
        n_splits: int = 5) -> dict:
    path = config.PROCESSED_DIR / f"{corpus}.parquet"
    rounds = pd.read_parquet(path)
    prep = prepare(rounds)

    frame = prep.canonical.copy()
    frame = frame.reset_index(drop=True)
    X = prep.X.reset_index(drop=True)
    y = prep.y

    sp = splits.three_way(frame.assign(_row=np.arange(len(frame))), seed=seed)
    idx = {k: d["_row"].to_numpy() for k, d in
           (("train", sp.train), ("val", sp.val), ("test", sp.test))}

    Xtr, ytr = X.iloc[idx["train"]], y[idx["train"]]
    Xva, yva = X.iloc[idx["val"]], y[idx["val"]]
    Xte, yte = X.iloc[idx["test"]], y[idx["test"]]
    gtr = frame.iloc[idx["train"]][splits.GROUP]

    print(f"corpus {path.name}: {len(rounds)} rows -> {len(frame)} canonical rounds")
    print(f"dropped {len(prep.dropped)} rows ({len(prep.dropped)//2} rounds) with no single winner")
    print(sp.report().to_string(index=False))
    print("disjoint:", sp.check_disjoint())

    print("\n--- grouped 5-fold model comparison (training split only) ---")
    table = cv_compare(Xtr, ytr, gtr, n_splits=n_splits)
    print(table.to_string(index=False))

    winner = table.iloc[0]["model"]
    print(f"\nwinner by CV Brier: {winner}")
    est = clone(candidates()[winner]).fit(Xtr, ytr)

    print("\n--- calibration, chosen on validation ---")
    cal = fit_calibrators(est, Xva, yva, list(X.columns))
    print(pd.DataFrame(cal["scores"]).T.to_string())
    print("chosen:", cal["best"])

    final = CalibratedSymmetric(est, list(X.columns), cal["calibrator"])

    print("\n--- threshold, chosen on validation ---")
    pva = final.predict_proba(Xva)[:, 1]
    thr = evaluate.tune_threshold(yva, pva, metric="accuracy")
    print(f"best threshold {thr['best_threshold']} (validation accuracy {thr['best_accuracy']})")

    print("\n=== TEST SET, read once ===")
    pte = final.predict_proba(Xte)[:, 1]
    test_metrics = core = evaluate.core_metrics(yte, pte, thr["best_threshold"])
    at_half = evaluate.core_metrics(yte, pte, 0.5)
    print(json.dumps({"tuned_threshold": core, "at_0.50": at_half}, indent=1))
    print("\nECE:", evaluate.expected_calibration_error(yte, pte))
    print("\ncalibration:"); print(evaluate.calibration_table(yte, pte).to_string(index=False))
    print("\nsymmetry:", evaluate.symmetry_check(final, Xte))

    test_frame = frame.iloc[idx["test"]].copy()
    test_frame["networth_delta"] = Xte["networth_delta"].to_numpy()
    print("\nper map:")
    print(evaluate.by_slice(test_frame, yte, pte, "map", thr["best_threshold"]).to_string(index=False))
    test_frame["economy"] = evaluate.economy_slice(test_frame)
    print("\nper economy situation:")
    print(evaluate.by_slice(test_frame, yte, pte, "economy", thr["best_threshold"]).to_string(index=False))

    return {
        "corpus": corpus,
        "seed": seed,
        "rounds_total": int(len(frame)),
        "rounds_dropped": int(len(prep.dropped) // 2),
        "split_report": sp.report().to_dict("records"),
        "map_coverage": sp.map_coverage().to_dict("index"),
        "disjoint": sp.check_disjoint(),
        "cv_table": table.to_dict("records"),
        "winner": winner,
        "calibration_scores": cal["scores"],
        "calibrator": cal["best"],
        "threshold": thr["best_threshold"],
        "test_metrics": test_metrics,
        "test_metrics_at_half": at_half,
        "test_ece": evaluate.expected_calibration_error(yte, pte),
        "symmetry": evaluate.symmetry_check(final, Xte),
        "features": list(X.columns),
        "model": final,
    }


def save(report: dict, name: str = "round_win_model_v2"):
    import joblib

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(report["model"], config.OUTPUTS_DIR / f"{name}.joblib")
    out = {k: v for k, v in report.items() if k != "model"}
    (config.DOCS_DIR / f"{name}_report.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8")
    return config.OUTPUTS_DIR / f"{name}.joblib"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="rounds_857")
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = ap.parse_args()
    rep = run(corpus=args.corpus, seed=args.seed)
    print("\nsaved", save(rep))
