"""Confidence-label audit: do evidence signals separate reliable predictions?

This is an AUDIT module. It does not change the model, the API or the
explanation layer, and nothing here is wired into production.

The question
------------
A probability near 0.50 means the ROUND is close to a coin flip. Model
uncertainty means we do not know whether that number can be trusted. They
are different things: 0.78 on a map with sixty rounds of history deserves
less trust than 0.52 on Haven with fifteen hundred. So every signal here is
computed from EVIDENCE, never from how close p is to 0.50.

Leakage discipline
------------------
Evidence signals are computed fold-locally. For each cross-validation fold,
the retrieval index is built only from that fold's training series, so a
round can never count itself or its own series as supporting evidence.
Rounds appear exactly once in the out-of-fold set, so no round is counted
as several independent observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import ablation, retrieval, symmetry as sym
from .evaluate import expected_calibration_error
from .features import RoundQuery

ECON_BANDS = [(0, 5000, "even"), (5000, 15000, "moderate"), (15000, np.inf, "large")]
TOP_K = 10


def econ_band(delta: float) -> str:
    d = abs(float(delta))
    for lo, hi, name in ECON_BANDS:
        if lo <= d < hi:
            return name
    return "large"


def _query(row: pd.Series) -> RoundQuery:
    agents = row.get("agents") or ""
    return RoundQuery(
        map=str(row["map"]), side=str(row["side"]),
        economy_delta=float(row.get("economy_delta") or 0),
        economy_bucket=str(row.get("economy_bucket") or "unknown"),
        opp_economy_bucket=str(row.get("opp_economy_bucket") or "unknown"),
        score_diff=float((row.get("score_before") or 0) - (row.get("opp_score_before") or 0)),
        round_number=float(row.get("round_number") or 13),
        ult_points_start=float(row.get("ult_points_start") or 0),
        agents=tuple(a.strip() for a in str(agents).split(",") if a.strip()),
    )


def collect(canonical: pd.DataFrame, X: pd.DataFrame, y: np.ndarray,
            groups: pd.Series, features: list[str],
            n_splits: int = 5, top_k: int = TOP_K) -> pd.DataFrame:
    """Out-of-fold predictions plus fold-local evidence signals.

    One row per round. Returns everything needed to test whether evidence
    predicts reliability.
    """
    canonical = canonical.reset_index(drop=True)
    X = X.reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)

    out = np.full(len(y), np.nan)
    sig = {k: np.full(len(y), np.nan) for k in
           ("n_comparable", "n_series_topk", "mean_similarity", "map_in_train")}

    for _, _, tr, te in ablation.repeated_group_folds(groups, n_splits, 1):
        model = sym.SymmetricModel(
            clone(ablation._estimator()).fit(X.iloc[tr][features], y[tr]), features)
        out[te] = model.predict_proba(X.iloc[te])[:, 1]

        train_rounds = canonical.iloc[tr]
        index = retrieval.PatternIndex(train_rounds)
        train_maps = set(train_rounds["map"].str.lower().unique())
        # candidates after the hard map+side filter, counted once per group
        pool = (train_rounds.assign(_m=train_rounds["map"].str.lower(),
                                    _s=train_rounds["side"].str.lower())
                            .groupby(["_m", "_s"]).size().to_dict())

        for pos in te:
            row = canonical.iloc[pos]
            m, s = str(row["map"]).lower(), str(row["side"]).lower()
            sig["n_comparable"][pos] = pool.get((m, s), 0)
            sig["map_in_train"][pos] = float(m in train_maps)
            res = index.search(_query(row), top_k=top_k)
            if res.matches:
                sig["n_series_topk"][pos] = len({mm.provenance["series_id"] for mm in res.matches})
                sig["mean_similarity"][pos] = res.summary["mean_similarity"]
            else:
                sig["n_series_topk"][pos] = 0.0
                sig["mean_similarity"][pos] = 0.0

    df = pd.DataFrame({
        "series_id": canonical["series_id"].to_numpy(),
        "game_id": canonical["game_id"].to_numpy(),
        "round_number": canonical["round_number"].to_numpy(),
        "map": canonical["map"].to_numpy(),
        "y": y,
        "p": out,
        "networth_delta": X["networth_delta"].to_numpy(),
        "snapshot_ok": (~canonical.get("snapshot_missing",
                                       pd.Series(False, index=canonical.index)).astype(bool)).to_numpy(),
        **{k: v for k, v in sig.items()},
    })
    df["econ_band"] = df["networth_delta"].map(econ_band)
    return df


# ---------------------------------------------------------------------------
# measuring whether a signal predicts reliability
# ---------------------------------------------------------------------------

def slice_metrics(d: pd.DataFrame, n_boot: int = 600, seed: int = 11) -> dict:
    """AUC / Brier / ECE for one slice, with a series-level bootstrap CI.

    Resampling SERIES, not rounds: rounds within a series are correlated,
    so resampling rounds would give intervals that are far too narrow.
    """
    y, p = d["y"].to_numpy().astype(int), d["p"].to_numpy()
    res = {"n": int(len(d)), "series": int(d["series_id"].nunique()),
           "win_rate": round(float(y.mean()), 4),
           "brier": round(float(brier_score_loss(y, p)), 5),
           "ece": expected_calibration_error(y, p, bins=min(10, max(3, len(d) // 60)))}
    try:
        res["auc"] = round(float(roc_auc_score(y, p)), 4)
    except ValueError:
        res["auc"] = float("nan")

    rng = np.random.default_rng(seed)
    uniq = d["series_id"].unique()
    by = {s: np.flatnonzero(d["series_id"].to_numpy() == s) for s in uniq}
    aucs = []
    for _ in range(n_boot):
        ii = np.concatenate([by[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        yy = y[ii]
        if yy.min() == yy.max():
            continue
        aucs.append(roc_auc_score(yy, p[ii]))
    if aucs:
        res["auc_lo"] = round(float(np.percentile(aucs, 2.5)), 4)
        res["auc_hi"] = round(float(np.percentile(aucs, 97.5)), 4)
    return res


def signal_sweep(df: pd.DataFrame, column: str, bins) -> pd.DataFrame:
    """Reliability by band of one evidence signal."""
    work = df.copy()
    work["_band"] = pd.cut(work[column], bins=bins) if not isinstance(bins, str) else work[column]
    rows = []
    for value, grp in work.groupby("_band", observed=True):
        if len(grp) < 60:
            continue
        rows.append({"signal": column, "band": str(value), **slice_metrics(grp)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# candidate rules
# ---------------------------------------------------------------------------

def rule_unknown(df: pd.DataFrame, min_comparable: int = 60) -> np.ndarray:
    """No usable evidence at all: no snapshot, unseen map, or almost no
    comparable history. These get no probability."""
    return (~df["snapshot_ok"].to_numpy()
            | (df["map_in_train"].to_numpy() < 0.5)
            | (df["n_comparable"].to_numpy() < min_comparable))


def candidate_rules() -> dict:
    """Each returns a boolean mask for `low_confidence` among known rounds.

    None of them look at p. All are evidence-based.
    """
    return {
        "R1_economy_only":
            lambda d: d["econ_band"].to_numpy() == "even",
        "R2_evidence_only":
            lambda d: d["n_comparable"].to_numpy() < 250,
        "R3_economy_or_thin_evidence":
            lambda d: (d["econ_band"].to_numpy() == "even")
                      | (d["n_comparable"].to_numpy() < 250),
        "R4_economy_or_thin_series":
            lambda d: (d["econ_band"].to_numpy() == "even")
                      | (d["n_series_topk"].to_numpy() < 7),
    }


def evaluate_rule(df: pd.DataFrame, low_mask: np.ndarray,
                  unknown_mask: np.ndarray, n_boot: int = 600) -> pd.DataFrame:
    """Per-label metrics plus coverage."""
    labels = np.where(unknown_mask, "unknown",
                      np.where(low_mask, "low_confidence", "predictive"))
    rows = []
    for name in ("predictive", "low_confidence", "unknown"):
        grp = df[labels == name]
        if len(grp) < 30:
            rows.append({"label": name, "n": int(len(grp)),
                         "series": int(grp["series_id"].nunique()) if len(grp) else 0,
                         "coverage": round(len(grp) / len(df), 4), "note": "too small to score"})
            continue
        m = slice_metrics(grp, n_boot=n_boot)
        m["label"] = name
        m["coverage"] = round(len(grp) / len(df), 4)
        rows.append(m)
    cols = ["label", "n", "series", "coverage", "win_rate", "auc", "auc_lo", "auc_hi", "brier", "ece"]
    return pd.DataFrame(rows).reindex(columns=cols)


def paired_gap(df: pd.DataFrame, low_mask: np.ndarray, unknown_mask: np.ndarray,
               n_boot: int = 2000, seed: int = 23) -> dict:
    """Series-level bootstrap of AUC(predictive) - AUC(low_confidence).

    Paired: each draw resamples series once and recomputes BOTH segments
    from the same draw, so the comparison is not inflated by independent
    resampling noise.
    """
    keep = ~unknown_mask
    d = df[keep].reset_index(drop=True)
    low = low_mask[keep]
    y, p = d["y"].to_numpy().astype(int), d["p"].to_numpy()
    series = d["series_id"].to_numpy()
    uniq = np.unique(series)
    by = {s: np.flatnonzero(series == s) for s in uniq}

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        ii = np.concatenate([by[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        hi, lo = ii[~low[ii]], ii[low[ii]]
        if len(hi) < 50 or len(lo) < 50:
            continue
        if y[hi].min() == y[hi].max() or y[lo].min() == y[lo].max():
            continue
        diffs.append(roc_auc_score(y[hi], p[hi]) - roc_auc_score(y[lo], p[lo]))
    diffs = np.asarray(diffs)
    if diffs.size == 0:
        return {"draws": 0}
    return {
        "draws": int(diffs.size),
        "mean_auc_gap": round(float(diffs.mean()), 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                 round(float(np.percentile(diffs, 97.5)), 4)],
        "p_gap_positive": round(float((diffs > 0).mean()), 4),
    }
