"""THE SINGLE SEALED-TEST EVALUATION. Run exactly once."""
import json, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from src import (config, evaluate, experiment_v3 as ex, features as f1mod,
                 final_model as fm, splits, symmetry as sym, train)

SEED = fm.SEED
r = pd.read_parquet(config.PROCESSED_DIR/"rounds_857.parquet")
good, can, X, y, bad, base_cols = ex.assemble(r)
ex.register_signed()

fr = can.assign(_row=np.arange(len(can)))
sp = splits.three_way(fr, seed=SEED)
idx = {k: d["_row"].to_numpy() for k,d in (("train",sp.train),("val",sp.val),("test",sp.test))}
print("=== SPLIT ==="); print(sp.report().to_string(index=False))
print("disjoint:", sp.check_disjoint())
test_series = fr.iloc[idx["test"]][splits.GROUP].to_numpy()
ytr, yva, yte = y[idx["train"]], y[idx["val"]], y[idx["test"]]

CAND = fm.frozen_features(X, base_cols)
V2   = ex.configs(X, base_cols)["base_v2_lean"]
# v1's seven features, rebuilt on canonical rows
X_v1 = f1mod.model_matrix(f1mod.prepare(can)).reset_index(drop=True)
V1   = list(X_v1.columns)

def hgb():  # v1/v2 estimator family, early stopping off
    return HistGradientBoostingClassifier(max_depth=4, max_iter=300, learning_rate=0.05,
        l2_regularization=1.0, early_stopping=False, random_state=SEED)

SPECS = {
 "v1_features_hgb":      (X_v1, V1,   hgb()),
 "v2_lean_hgb":          (X,    V2,   hgb()),
 "candidate_xgb_A+D":    (X,    CAND, fm.frozen_estimator()),
}
# v1's signed set is only these two of its seven
V1_SIGNED = {"economy_delta","score_diff"}

results, preds, gaps = [], {}, []
for name,(Xsrc, cols, est) in SPECS.items():
    saved = sym.SIGNED_FEATURES[:]
    if name == "v1_features_hgb":
        sym.SIGNED_FEATURES[:] = [c for c in cols if c in V1_SIGNED]
    Xtr, Xva, Xte = Xsrc.iloc[idx["train"]], Xsrc.iloc[idx["val"]], Xsrc.iloc[idx["test"]]
    m = clone(est).fit(Xtr[cols], ytr)
    cal = train.fit_calibrators(m, Xva, yva, cols)          # VALIDATION only
    model = train.CalibratedSymmetric(m, cols, cal["calibrator"])
    pva = model.predict_proba(Xva)[:,1]
    thr = evaluate.tune_threshold(yva, pva)["best_threshold"]  # VALIDATION only

    g = fm.train_val_gap(model, Xtr, ytr, Xva, yva, thr); g.insert(0,"model",name)
    gaps.append(g)

    pte = model.predict_proba(Xte)[:,1]; preds[name] = pte
    res = fm.full_metrics(yte, pte, thr, name, test_series)
    res["calibrator"] = cal["best"]; res["n_features"] = len(cols)
    res["symmetry_exact"] = evaluate.symmetry_check(model, Xte)["exact"]
    results.append(res)
    sym.SIGNED_FEATURES[:] = saved

print("\n=== TRAIN vs VALIDATION (test never used here) ===")
print(pd.concat(gaps, ignore_index=True).to_string(index=False))

cols_out = ["model","n_features","calibrator","threshold","n","base_rate","accuracy",
            "roc_auc","auc_ci95","precision","recall","f1","brier","brier_ci95",
            "log_loss","ece","tn","fp","fn","tp","symmetry_exact"]
R = pd.DataFrame(results)[cols_out]
print("\n=== SEALED TEST RESULTS ===")
print(R.to_string(index=False))

print("\n=== CONFUSION MATRICES (threshold tuned on validation) ===")
for row in results:
    print(f"{row['model']:22} TN {row['tn']:5}  FP {row['fp']:5}  FN {row['fn']:5}  TP {row['tp']:5}")

print("\n=== PAIRED SERIES BOOTSTRAP, AUC DIFFERENCES ===")
for a,b in (("candidate_xgb_A+D","v2_lean_hgb"),("candidate_xgb_A+D","v1_features_hgb"),
            ("v2_lean_hgb","v1_features_hgb")):
    print(f"{a} - {b}: {fm.paired_auc_gap(yte, preds[a], preds[b], test_series)}")

print("\n=== CALIBRATION, candidate ===")
print(evaluate.calibration_table(yte, preds['candidate_xgb_A+D']).to_string(index=False))

out = config.DOCS_DIR/"sealed_test_report.json"
out.write_text(json.dumps({"results":results,
    "train_val_gap":pd.concat(gaps,ignore_index=True).to_dict("records"),
    "split":sp.report().to_dict("records")}, indent=2, default=str), encoding="utf-8")
print("\nwrote", out)
