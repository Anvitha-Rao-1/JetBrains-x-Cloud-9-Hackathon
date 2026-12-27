"""Train the PUBLIC-demo model on the synthetic corpus.

Separate from the frozen real-data candidate, which is never retrained and
never deployed. A monotone constraint is placed on networth_delta so the
demo cannot show a richer team becoming less likely to win - an artifact at
the edge of the synthetic distribution, not something a viewer should see.
"""
import os
os.environ["CFC_DATA_MODE"] = "synthetic"
import numpy as np, pandas as pd, joblib
import xgboost as xgb
from src import config, splits, experiment_v3 as ex, final_model as fm, train, evaluate

SEED = 42
r = pd.read_parquet(config.corpus_path())
good, can, X, y, bad, base_cols = ex.assemble(r); ex.register_signed()
COLS = fm.FROZEN_COLUMNS
assert list(fm.frozen_features(X, base_cols)) == COLS, "column drift vs frozen set"

# Every feature that rises with economy must be constrained, not just
# networth_delta: feature_row derives networth_log_ratio and loadout_delta
# from it, and leaving those free lets the model reverse the relationship.
RISING = {"networth_delta", "networth_log_ratio", "loadout_delta"}
mono = tuple(1 if c in RISING else 0 for c in COLS)
est = xgb.XGBClassifier(
    n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss",
    tree_method="hist", monotone_constraints=mono,
    random_state=SEED, n_jobs=-1)

fr = can.assign(_row=np.arange(len(can))); sp = splits.three_way(fr, seed=SEED)
idx = {k: d["_row"].to_numpy() for k, d in (("train", sp.train), ("val", sp.val), ("test", sp.test))}
est.fit(X.iloc[idx["train"]][COLS], y[idx["train"]])
cal = train.fit_calibrators(est, X.iloc[idx["val"]], y[idx["val"]], COLS)
model = train.CalibratedSymmetric(est, COLS, cal["calibrator"])

config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, config.model_path())
p = model.predict_proba(X.iloc[idx["test"]])[:, 1]
m = evaluate.core_metrics(y[idx["test"]], p, 0.5)
print("saved", config.model_path().name)
print("  rounds %d | acc %.4f | AUC %.4f | Brier %.4f | ECE %.4f"
      % (len(can), m["accuracy"], m["roc_auc"], m["brier"],
         evaluate.expected_calibration_error(y[idx["test"]], p)))
print("  calibrator:", cal["best"])
print("  DEMO DATA. Real sealed-test figures are acc 0.6371 / AUC 0.7099.")

tn = float((r.networth_start + r.opp_networth_start).median())
base = dict(map="lotus", side="attacker", round_number=9.0, total_networth=tn)
prev, ok = None, True
print("\n  monotonicity check (total_networth = corpus median %.0f):" % tn)
for d in range(-30000, 30001, 10000):
    pr = fm.predict_proba(model, dict(base, economy_delta=float(d)))
    flag = ""
    if prev is not None and pr < prev - 1e-9:
        flag, ok = "  <-- DECREASE", False
    print("    delta %+7d -> %.4f%s" % (d, pr, flag)); prev = pr
print("  monotone:", ok)
