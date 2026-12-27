"""Generate the three independent synthetic datasets. Generator is FROZEN."""
import pandas as pd
from src import config, synthetic as sy

print("TEAM_STRENGTH_K = %.3f (frozen) | %d teams, shared universe"
      % (sy.TEAM_STRENGTH_K, len(sy.TEAMS)))
SPECS = [("train", 700, 101), ("val", 200, 202), ("test", 200, 303)]
frames = {}
for split, n, seed in SPECS:
    d = sy.generate(n_series=n, seed=seed, split=split)
    path = config.PROCESSED_DIR / f"rounds_synthetic_{split}.parquet"
    d.to_parquet(path, index=False)
    frames[split] = d
    print("  %-5s %6d rows | %5d rounds | %4d series | seed %d -> %s"
          % (split, len(d), len(d)//2, d.series_id.nunique(), seed, path.name))

print("\nisolation checks")
ids = {k: set(v.series_id) for k, v in frames.items()}
for a in ids:
    for b in ids:
        if a < b:
            assert not (ids[a] & ids[b]), f"{a}/{b} share series"
    print("  %-5s series ids all prefixed %-4s ok" % (a, sorted(ids[a])[0][:3]))
print("  no series id shared between any pair: ok")
gids = {k: set(v.game_id) for k, v in frames.items()}
assert not (gids["train"] & gids["val"] & gids["test"])
print("  no game id shared: ok")
teams = [set(v.team_name) for v in frames.values()]
assert teams[0] == teams[1] == teams[2], "team universe must be shared"
print("  team universe identical across splits: %d teams" % len(teams[0]))

# the serving corpus is train+val, so the public demo never shows test rounds
serve = pd.concat([frames["train"], frames["val"]], ignore_index=True)
serve.to_parquet(config.PROCESSED_DIR / "rounds_synthetic.parquet", index=False)
print("\nserving corpus (train+val) -> rounds_synthetic.parquet: %d rows" % len(serve))
