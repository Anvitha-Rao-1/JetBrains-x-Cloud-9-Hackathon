"""Phase 4: four models on the identical independent synthetic splits."""
import os
os.environ["CFC_DATA_MODE"] = "synthetic"
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from src import config, evaluate, experiment_v3 as ex, final_model as fm, symmetry as sym, train

SEED = 42
COLS = fm.FROZEN_COLUMNS
RISING = {"networth_delta", "networth_log_ratio", "loadout_delta"}
assert "oracle_p" not in COLS, "oracle probability must never be a feature"

def prep(split):
    d = pd.read_parquet(config.PROCESSED_DIR / f"rounds_synthetic_{split}.parquet")
    oracle = d.copy()
    good, can, X, y, bad, base = ex.assemble(d.drop(columns=["oracle_p"]))
    # oracle for the canonical rows only
    key = ["game_id", "round_number", "team_id"]
    o = (oracle[key + ["oracle_p"]].astype({"team_id": str})
         .merge(can[key].astype({"team_id": str}), on=key, how="right"))
    return can, X, y, o["oracle_p"].to_numpy(), base

ex.register_signed()
tr_can, Xtr, ytr, otr, base = prep("train")
va_can, Xva, yva, ova, _ = prep("val")
te_can, Xte, yte, ote, _ = prep("test")
print("train %d | val %d | test %d canonical rounds" % (len(Xtr), len(Xva), len(Xte)))

print("\n=== ORACLE AUC (the generator's own probability) ===")
for nm, y_, o_ in (("train", ytr, otr), ("val", yva, ova), ("test", yte, ote)):
    print("  %-5s %.4f" % (nm, roc_auc_score(y_, o_)))
print("  Phase 1 baseline oracle (old generator): 0.6605")

mono = tuple(1 if c in RISING else 0 for c in COLS)
MODELS = {
 "xgboost": xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
     subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss",
     tree_method="hist", monotone_constraints=mono, random_state=SEED, n_jobs=-1),
 "hist_gradient_boosting": HistGradientBoostingClassifier(max_depth=4, max_iter=300,
     learning_rate=0.05, l2_regularization=1.0, early_stopping=False,
     monotonic_cst=[1 if c in RISING else 0 for c in COLS], random_state=SEED),
 "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=20,
     max_features="sqrt", n_jobs=-1, random_state=SEED),
 "logistic_regression": Pipeline([("s", StandardScaler()),
                                  ("c", LogisticRegression(max_iter=3000))]),
}

rows, fitted = [], {}
for name, est in MODELS.items():
    m = clone(est).fit(Xtr[COLS], ytr)
    cal = train.fit_calibrators(m, Xva, yva, COLS)
    model = train.CalibratedSymmetric(m, COLS, cal["calibrator"])
    fitted[name] = (model, cal["best"])
    ptr = model.predict_proba(Xtr)[:, 1]
    pva = model.predict_proba(Xva)[:, 1]
    pred = (pva >= 0.5).astype(int)
    rows.append({
        "model": name, "calibrator": cal["best"],
        "val_auc": roc_auc_score(yva, pva),
        "val_acc50": accuracy_score(yva, pred),
        "precision": precision_score(yva, pred, zero_division=0),
        "recall": recall_score(yva, pred, zero_division=0),
        "f1": f1_score(yva, pred, zero_division=0),
        "brier": brier_score_loss(yva, pva),
        "log_loss": log_loss(yva, np.clip(pva, 1e-6, 1 - 1e-6)),
        "ece": evaluate.expected_calibration_error(yva, pva),
        "train_auc": roc_auc_score(ytr, ptr),
        "gap_auc": roc_auc_score(ytr, ptr) - roc_auc_score(yva, pva),
    })
R = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
print("\n=== VALIDATION (model selection happens here, never on test) ===")
print(R.round(4).to_string(index=False))

best = R.iloc[0]["model"]
model, calname = fitted[best]
print("\nselected on validation AUC: %s (calibrator %s)" % (best, calname))

print("\n=== INDEPENDENT SYNTHETIC TEST SET, read once ===")
pte = model.predict_proba(Xte)[:, 1]
pred = (pte >= 0.5).astype(int)
print("  AUC %.4f | acc@0.50 %.4f | precision %.4f | recall %.4f | F1 %.4f"
      % (roc_auc_score(yte, pte), accuracy_score(yte, pred),
         precision_score(yte, pred, zero_division=0),
         recall_score(yte, pred, zero_division=0), f1_score(yte, pred, zero_division=0)))
print("  Brier %.4f | log loss %.4f | ECE %.4f"
      % (brier_score_loss(yte, pte), log_loss(yte, np.clip(pte, 1e-6, 1-1e-6)),
         evaluate.expected_calibration_error(yte, pte)))
print("  oracle AUC on the same rows: %.4f" % roc_auc_score(yte, ote))

print("\n=== INVARIANTS ===")
p = model.predict_proba(Xte)[:, 1]; q = model.predict_proba(sym.negate(Xte))[:, 1]
print("  symmetry  max |p+q-1| = %.3e  (float32 tolerance 1e-6)" % np.abs(p+q-1).max())
tn = float((te_can.networth_start + te_can.opp_networth_start).median())
b = dict(map="lotus", side="attacker", round_number=9.0, total_networth=tn)
ps = [fm.predict_proba(model, dict(b, economy_delta=float(d))) for d in range(-30000, 30001, 5000)]
print("  monotone in economy:", all(y2 >= y1 - 1e-6 for y1, y2 in zip(ps, ps[1:])),
      "| range %.3f-%.3f" % (min(ps), max(ps)))
print("  leakage: oracle_p in features?", "oracle_p" in COLS)

joblib.dump(model, config.model_path())
print("\nsaved", config.model_path().name)
