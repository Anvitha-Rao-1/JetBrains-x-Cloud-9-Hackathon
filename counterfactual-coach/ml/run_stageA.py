import numpy as np, pandas as pd, time
from src import config, splits, ablation, experiment_v3 as ex, final_model as fm, hpo
r = pd.read_parquet(config.PROCESSED_DIR/"rounds_857.parquet")
good, can, X, y, bad, base_cols = ex.assemble(r); ex.register_signed()
fr = can.assign(_row=np.arange(len(can)))
sp = splits.three_way(fr, seed=hpo.SEED)
dev = np.concatenate([sp.train["_row"].to_numpy(), sp.val["_row"].to_numpy()])
Xd = X.iloc[dev].reset_index(drop=True); yd = y[dev]
sd = fr.iloc[dev][splits.GROUP].reset_index(drop=True)
COLS = fm.frozen_features(X, base_cols)
folds = list(ablation.repeated_group_folds(sd, 5, 1))
print("STAGE A | dev %d rounds, %d series | %d features | %d folds"
      % (len(Xd), sd.nunique(), len(COLS), len(folds)), flush=True)
print("SEALED TEST NOT USED. Development evidence only.\n", flush=True)
cfgs  = [hpo.BASELINE] + hpo.sample_space(40, seed=hpo.SEED)
labels= ["baseline"] + [f"A{i:02d}" for i in range(40)]
t0=time.time()
res = hpo.run_stage(cfgs, Xd, yd, sd, COLS, folds, labels)
res.to_parquet(config.PROCESSED_DIR/"hpo_stageA.parquet", index=False)
print("\ntotal %.0fs" % (time.time()-t0), flush=True)
s = hpo.summarise(res)
print("\n=== STAGE A: TOP 12 BY CV AUC ===", flush=True)
print(s.head(12).to_string(index=False), flush=True)
print("\n=== BASELINE ROW ===", flush=True)
print(s[s.config=="baseline"].to_string(index=False), flush=True)
print("\n=== PAIRED vs BASELINE (top 12) ===", flush=True)
p = hpo.paired(res)
print(p.head(12).to_string(index=False), flush=True)
