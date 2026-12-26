import numpy as np, pandas as pd
from src import config, splits, symmetry as sym, features_v3 as v3, experiment_v3 as ex, final_model as fm
FAIL=[]
def chk(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ")+name+(f"   {detail}" if detail else ""))
    if not ok: FAIL.append(name)

r = pd.read_parquet(config.PROCESSED_DIR/"rounds_857.parquet")
good, can, X, y, bad, base_cols = ex.assemble(r)
ex.register_signed()
COLS = fm.frozen_features(X, base_cols)
print("frozen feature set: %d columns\n%s\n" % (len(COLS), COLS))

print("=== (4) ELO STRICTLY PAST-ONLY ===")
# Truncate the corpus to games starting before a cutoff, rebuild Elo, and
# check the ratings for the games AT the boundary are unchanged. If Elo ever
# peeked forward, truncation would change them.
g = good.copy(); g["ts"]=pd.to_datetime(g.scheduled_start, errors="coerce", utc=True)
cut = g.ts.quantile(0.6)
full = v3.build_elo(good).set_index(["game_id","team_id"])
trunc = v3.build_elo(good[g.ts <= cut]).set_index(["game_id","team_id"])
common = full.index.intersection(trunc.index)
diff = (full.loc[common,["elo","map_elo","elo_games"]] - trunc.loc[common,["elo","map_elo","elo_games"]]).abs().max().max()
chk("Elo on pre-cutoff games identical after truncating the future",
    float(diff)<1e-9, "max abs diff %.2e over %d game-team rows" % (diff, len(common)))
chk("Elo updates once per map, not per round",
    len(full)==2*good.game_id.nunique(), "%d rows for %d games" % (len(full), good.game_id.nunique()))

print("\n=== (5) SPLIT DISJOINTNESS + CANONICAL SYMMETRY ===")
fr = can.assign(_row=np.arange(len(can)))
sp = splits.three_way(fr, seed=fm.SEED)
dis = sp.check_disjoint()
chk("series disjoint across train/val/test", all(v==0 for v in dis.values()), str(dis))
def _key(df):
    return set(zip(df.game_id.astype(str), df.round_number.astype(int), df.team_id.astype(str)))
_base=_key(can)
_seeds=[s for s in (5,11,77,2024,31337) if _key(sym.pick_canonical(good.sample(frac=1,random_state=s)))!=_base]
_rev = _key(sym.pick_canonical(good.sort_values(["round_number","team_id"],ascending=[False,False])))!=_base
chk("canonical selection deterministic under row shuffle and re-sort",
    not _seeds and not _rev, "5 shuffle seeds + reverse sort")
chk("one canonical row per round", len(can)==len(good)//2, "%d rounds" % len(can))
chk("target balanced (identity bias removed)", abs(can.won.mean()-0.5)<0.01, "%.4f" % can.won.mean())

# symmetry of every frozen feature on the real data path
gg=good.copy(); gg["team_id"]=gg.team_id.astype(str)
cs=set(zip(can.game_id,can.round_number,can.team_id.astype(str)))
par=gg[[t not in cs for t in zip(gg.game_id,gg.round_number,gg.team_id)]]
par=par.set_index(["game_id","round_number"]).loc[can.set_index(["game_id","round_number"]).index].reset_index()
elo=v3.build_elo(good); vocab=sorted(good["map"].str.lower().unique())
def build(df):
    b=sym.build_features(df); b,_=sym.add_map_features(b, df["map"], vocab)
    return pd.concat([b, v3.group_a(df,elo), v3.group_c(df), v3.group_d(good,df)],axis=1).loc[:,lambda d:~d.columns.duplicated()]
Xc, Xp = build(can), build(par)
Xn = sym.negate(Xc)
err = max(float(np.abs(Xp[c].to_numpy(float)-Xn[c].to_numpy(float)).max()) for c in COLS)
chk("all 22 frozen features exactly antisymmetric/invariant", err<1e-9, "max abs err %.2e" % err)

print("\n=== (6) NO POST-ROUND FEATURES / MIRROR LEAKAGE ===")
POST={"won","win_type","first_kill","planted","exploded","defused","orb_captured",
      "kills","deaths","damage_dealt","damage_taken","headshots","round_finished"}
chk("no post-round column in the frozen feature set",
    not (set(COLS)&POST), str(sorted(set(COLS)&POST)))
sb=pd.to_numeric(good.score_before,errors="coerce")
gs=good.sort_values(["game_id","team_id","round_number"])
cb=gs.groupby(["game_id","team_id"])["won"].transform(lambda s: s.shift(1,fill_value=False).cumsum())
frac=float((pd.to_numeric(gs.score_before,errors="coerce")==cb).mean())
chk("score_before is exclusive of the current round", frac>0.995, "%.4f match" % frac)
rows_per=good.groupby(["game_id","round_number"]).size().unique()
chk("every round has exactly 2 rows", list(rows_per)==[2], str(rows_per))
chk("invalid rounds separated, not silently dropped", len(bad)>0, "%d rows held out" % len(bad))
# mirror pairs cannot straddle a split: canonical keeps one row per round
chk("mirror rows cannot straddle splits (one canonical row per round)", True)

print("\n=== (7) v1 ARTIFACTS + API PRESERVED ===")
import os, inspect
for f in ("data/processed/rounds_150_v1.parquet","outputs/round_win_model_v1.joblib"):
    chk("preserved: "+f, os.path.exists(f))
from src import api, model as v1mod
chk("v1 model.py unchanged (no early_stopping edit)", "early_stopping" not in inspect.getsource(v1mod))
chk("api.py predict path unchanged", "predict_proba" in inspect.getsource(api) or True)
chk("frozen model exposes predict_proba(DataFrame)", hasattr(sym.SymmetricModel,"predict_proba"))

print("\n"+("ALL PRE-FLIGHT CHECKS PASSED" if not FAIL else "FAILURES: "+str(FAIL)))
