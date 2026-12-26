"""Train / validation / test separation, grouped by series.

Why series_id and not game_id
-----------------------------
A `game_id` is one MAP. A `series_id` is one MATCH, which averages 2.34
maps. Grouping on game_id let map 1 of a series train while map 3 of the
same series tested: the same two teams, same rosters, same day, same
economic momentum. That inflated every score. The v1 model did exactly
this, and it is corrected here.

Why three ways and not two
--------------------------
Hyperparameters, the calibration curve and the decision threshold all have
to be chosen somewhere. Choosing them on the test set makes the test score
meaningless. They are chosen on validation; the test set is read once, at
the very end, and never again.

Proportions: 60 / 20 / 20 by SERIES, not by row. Series differ in length,
so the row counts land near but not exactly on those fractions. That is
expected and is reported rather than forced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

__all__ = ["GROUP", "Split", "three_way", "grouped_folds", "summarise", "GroupKFold"]

GROUP = "series_id"


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    seed: int

    def report(self) -> pd.DataFrame:
        rows = []
        for name, df in (("train", self.train), ("validation", self.val), ("test", self.test)):
            rows.append({
                "split": name,
                "series": int(df[GROUP].nunique()),
                "games": int(df["game_id"].nunique()),
                "rounds": int(len(df)),
                "maps": int(df["map"].nunique()),
                "win_rate": round(float(df["won"].mean()), 4),
            })
        return pd.DataFrame(rows)

    def map_coverage(self) -> pd.DataFrame:
        """Rounds per map in each split. A map missing from training cannot
        be learned; a map missing from test cannot be evaluated."""
        tab = pd.concat([
            self.train["map"].value_counts().rename("train"),
            self.val["map"].value_counts().rename("validation"),
            self.test["map"].value_counts().rename("test"),
        ], axis=1).fillna(0).astype(int)
        tab["total"] = tab.sum(axis=1)
        return tab.sort_values("total", ascending=False)

    def check_disjoint(self) -> dict[str, int]:
        """Must be all zeros. The guard against the v1 defect returning."""
        tr, va, te = (set(d[GROUP]) for d in (self.train, self.val, self.test))
        return {
            "series_in_train_and_val": len(tr & va),
            "series_in_train_and_test": len(tr & te),
            "series_in_val_and_test": len(va & te),
        }


def three_way(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.20,
    seed: int = 42,
) -> Split:
    """Split by series: hold out test first, then carve validation off the rest."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    rest_idx, test_idx = next(gss.split(df, groups=df[GROUP]))
    rest, test = df.iloc[rest_idx].copy(), df.iloc[test_idx].copy()

    # val_size is a fraction of the WHOLE set, so rescale against what's left.
    inner = val_size / (1.0 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=inner, random_state=seed + 1)
    train_idx, val_idx = next(gss2.split(rest, groups=rest[GROUP]))
    return Split(
        train=rest.iloc[train_idx].copy(),
        val=rest.iloc[val_idx].copy(),
        test=test,
        seed=seed,
    )


def grouped_folds(df: pd.DataFrame, n_splits: int = 5):
    """GroupKFold on series, for cross-validated model comparison.

    Use this rather than a single split: across 8 seeds the v1 model's AUC
    ranged 0.670 to 0.706, so one draw is not an estimate, it is a sample.
    """
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(df, groups=df[GROUP]))


def summarise(df: pd.DataFrame, name: str = "corpus") -> dict:
    return {
        "name": name,
        "rounds": int(len(df)),
        "series": int(df[GROUP].nunique()),
        "games": int(df["game_id"].nunique()),
        "maps": sorted(df["map"].dropna().unique().tolist()),
        "win_rate": round(float(df["won"].mean()), 4),
    }
