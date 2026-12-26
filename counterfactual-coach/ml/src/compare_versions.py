"""Fair before/after: v1 and v2 on the identical series-level test set.

v1's own reported score cannot be compared with v2's directly, because v1
was measured on a map-level split (which leaked) and on a single seed. The
only honest comparison puts both through the same protocol:

  same corpus, same series-level three-way split, same test rows,
  same metric code, calibration and threshold chosen on validation only.

Four configurations are measured, so each change can be attributed:

  v1_features_two_row   v1 exactly: 7 features, both mirror rows, 0.5 cut
  v1_features_symmetric v1's features, canonical rows + antisymmetrised
  v2_features_two_row   v2's features, but trained on both rows
  v2_full               v2 as shipped
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config, evaluate, features as f1, splits, symmetry as sym, train

V1_SIGNED = {"economy_delta", "score_diff"}   # of v1's 7, only these flip


def _v1_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return f1.model_matrix(f1.prepare(df))


def _fit_eval(X, y, idx, frame, label, antisym: bool):
    est = clone(HistGradientBoostingClassifier(
        max_depth=4, max_iter=300, learning_rate=0.05,
        l2_regularization=1.0, random_state=train.RANDOM_STATE))
    est.fit(X.iloc[idx["train"]], y[idx["train"]])

    cols = list(X.columns)
    if antisym:
        model = train.CalibratedSymmetric(est, cols, None)
        cal = train.fit_calibrators(est, X.iloc[idx["val"]], y[idx["val"]], cols)
        model = train.CalibratedSymmetric(est, cols, cal["calibrator"])
        chosen = cal["best"]
    else:
        class Plain:
            def predict_proba(self, Z): return est.predict_proba(Z[cols])
        model, chosen = Plain(), "none"

    pva = model.predict_proba(X.iloc[idx["val"]])[:, 1]
    thr = evaluate.tune_threshold(y[idx["val"]], pva)["best_threshold"]
    pte = model.predict_proba(X.iloc[idx["test"]])[:, 1]
    yte = y[idx["test"]]

    m = evaluate.core_metrics(yte, pte, thr)
    m["config"] = label
    m["calibrator"] = chosen
    m["ece"] = evaluate.expected_calibration_error(yte, pte)
    m["n_features"] = X.shape[1]
    return m


def run(corpus: str = "rounds_857", seed: int = train.RANDOM_STATE) -> pd.DataFrame:
    rounds = pd.read_parquet(config.PROCESSED_DIR / f"{corpus}.parquet")
    for col, default in (("opp_ult_points_start", 0), ("snapshot_missing", False)):
        if col not in rounds.columns:
            rounds[col] = default
    good, _ = sym.drop_invalid_rounds(rounds)

    results = []

    # ---- two-row configurations: split on series, keep both mirror rows ---
    tw = good.reset_index(drop=True).assign(_row=np.arange(len(good)))
    sp = splits.three_way(tw, seed=seed)
    idx2 = {k: d["_row"].to_numpy() for k, d in
            (("train", sp.train), ("val", sp.val), ("test", sp.test))}
    y2 = tw["won"].astype(int).to_numpy()

    results.append(_fit_eval(_v1_matrix(tw), y2, idx2, tw,
                             "v1_features_two_row", antisym=False))

    Xv2_two = sym.build_features(tw)
    Xv2_two, _ = sym.add_map_features(Xv2_two, tw["map"])
    results.append(_fit_eval(Xv2_two, y2, idx2, tw,
                             "v2_features_two_row", antisym=False))

    # ---- canonical configurations: one row per round, antisymmetrised -----
    can = sym.pick_canonical(good).reset_index(drop=True)
    can = can.assign(_row=np.arange(len(can)))
    spc = splits.three_way(can, seed=seed)
    idxc = {k: d["_row"].to_numpy() for k, d in
            (("train", spc.train), ("val", spc.val), ("test", spc.test))}
    yc = can["won"].astype(int).to_numpy()

    # v1's features, but only the two genuinely signed ones flip under negate
    Xv1_can = _v1_matrix(can)
    saved = sym.SIGNED_FEATURES[:]
    sym.SIGNED_FEATURES[:] = [c for c in Xv1_can.columns if c in V1_SIGNED]
    results.append(_fit_eval(Xv1_can, yc, idxc, can,
                             "v1_features_symmetric", antisym=True))
    sym.SIGNED_FEATURES[:] = saved

    Xv2 = sym.build_features(can)
    Xv2, _ = sym.add_map_features(Xv2, can["map"])
    results.append(_fit_eval(Xv2, yc, idxc, can, "v2_full", antisym=True))

    cols = ["config", "n_features", "n", "accuracy", "roc_auc", "brier",
            "brier_skill", "ece", "precision", "recall", "threshold", "calibrator"]
    return pd.DataFrame(results)[cols]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="rounds_857")
    args = ap.parse_args()
    table = run(args.corpus)
    print(table.to_string(index=False))
    out = config.DOCS_DIR / "version_comparison.json"
    out.write_text(json.dumps(table.to_dict("records"), indent=2), encoding="utf-8")
    print("\nwrote", out)
