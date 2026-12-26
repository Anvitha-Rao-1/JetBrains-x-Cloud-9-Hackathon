import numpy as np, pandas as pd, time, json
from src import config, splits, ablation, experiment_v3 as ex, final_model as fm, hpo

SPACE_B = {
    "max_depth":        [2, 3],
    "learning_rate":    [0.02, 0.03],
    "n_estimators":     [500, 800, 1200],
    "min_child_weight": [1, 5, 10, 25, 50],
    "gamma":            [0.0, 0.5],
    "reg_lambda":       [1.0, 2.0, 5.0, 10.0],
    "reg_alpha":        [0.0, 1.0],
    "subsample":        [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
}
def sample_b(n, seed=hpo.SEED):
    rng = np.random.default_rng(seed + 1000); out, seen = [], set()
    while len(out) < n:
        c = {k: v[int(rng.integers(len(v)))] for k, v in SPACE_B.items()}
        key = tuple(sorted(c.items()))
        if key in seen: continue
        seen.add(key); out.append(c)
    return out

A = pd.read_parquet(config.PROCESSED_DIR/"hpo_stageA.parquet")
sA = hpo.summarise(A)
carry = sA[sA.config != "baseline"].nlargest(5, "auc")["config"].tolist()
carry_cfg = [ {k: (int(v) if k in ("max_depth","n_estimators") else float(v))
               for k, v in sA[sA.config==c][list(hpo.SPACE)].iloc[0].items()} for c in carry ]

newc = sample_b(20)
cfgs   = [hpo.BASELINE] + carry_cfg + newc
labels = ["baseline"] + [f"carry_{c}" for c in carry] + [f"B{i:02d}" for i in range(20)]

show = pd.DataFrame(cfgs); show.insert(0, "config", labels)
print("=== STAGE B CONFIGURATIONS (%d total: baseline + 5 carried + 20 new) ===" % len(cfgs), flush=True)
print(show.to_string(index=False), flush=True)
print("\ncarried from Stage A by validation AUC:", carry, flush=True)

r = pd.read_parquet(config.PROCESSED_DIR/"rounds_857.parquet")
good, can, X, y, bad, base_cols = ex.assemble(r); ex.register_signed()
fr = can.assign(_row=np.arange(len(can)))
sp = splits.three_way(fr, seed=hpo.SEED)
dev = np.concatenate([sp.train["_row"].to_numpy(), sp.val["_row"].to_numpy()])
Xd = X.iloc[dev].reset_index(drop=True); yd = y[dev]
sd = fr.iloc[dev][splits.GROUP].reset_index(drop=True)
COLS = fm.frozen_features(X, base_cols)
folds = list(ablation.repeated_group_folds(sd, 5, 2))

print("\n=== PROTOCOL CONFIRMATION ===", flush=True)
print("dev pool            : %d rounds, %d series (sealed test NOT touched)" % (len(Xd), sd.nunique()), flush=True)
print("features            : %d (frozen base+A+D)" % len(COLS), flush=True)
print("folds               : %d (5 splits x 2 repeats), series-grouped" % len(folds), flush=True)
print("fold identity       : one list built once, reused for EVERY config", flush=True)
print("fold fingerprint    : %s" % [int(len(te)) for _,_,_,te in folds], flush=True)
print("calibration         : per fold, inner 80/20 series split of fold-train;", flush=True)
print("                      estimator on inner-fit, calibrator on inner-cal,", flush=True)
print("                      evaluation fold seen by neither", flush=True)
print("calibrator choice   : none/Platt/isotonic by inner-cal Brier", flush=True)
print("seeds               : estimator %d, folds %d, inner split %d+repeat" % (hpo.SEED, hpo.SEED, hpo.SEED), flush=True)
print("", flush=True)

t0 = time.time()
res = hpo.run_stage(cfgs, Xd, yd, sd, COLS, folds, labels)
res.to_parquet(config.PROCESSED_DIR/"hpo_stageB.parquet", index=False)
print("\ntotal %.0fs" % (time.time()-t0), flush=True)

s = hpo.summarise(res)
cols = ["config","auc","auc_sd","train_auc","gap_auc","acc50","acc_sd","brier","log_loss","ece",
        "max_depth","min_child_weight","learning_rate","n_estimators","reg_lambda","reg_alpha",
        "gamma","subsample","colsample_bytree"]
print("\n=== STAGE B: ALL CONFIGS BY VALIDATION AUC ===", flush=True)
print(s[cols].to_string(index=False), flush=True)
print("\n=== PAIRED vs BASELINE (10 folds) ===", flush=True)
print(hpo.paired(res).to_string(index=False), flush=True)
