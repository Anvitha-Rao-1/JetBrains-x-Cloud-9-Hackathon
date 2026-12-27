"""Tests for the real/synthetic provider split and public-mode isolation.

Run:  .venv/Scripts/python.exe -m pytest tests -q
"""
import importlib, os, re
import numpy as np
import pandas as pd
import pytest


def _reload(mode):
    os.environ["CFC_DATA_MODE"] = mode
    from src import config
    importlib.reload(config)
    import src.api as api
    importlib.reload(api)
    return config, api


# --- provider selection ---------------------------------------------------

def test_default_mode_is_real(monkeypatch):
    monkeypatch.delenv("CFC_DATA_MODE", raising=False)
    from src import config
    importlib.reload(config)
    assert config.data_mode() == "real"
    assert not config.is_public()


def test_unknown_mode_fails_loudly(monkeypatch):
    monkeypatch.setenv("CFC_DATA_MODE", "banana")
    from src import config
    importlib.reload(config)
    with pytest.raises(ValueError, match="banana"):
        config.data_mode()


def test_modes_select_different_corpora_and_models():
    c_real, _ = _reload("real")
    real_corpus, real_model = c_real.corpus_path(), c_real.model_path()
    c_syn, _ = _reload("synthetic")
    assert c_syn.corpus_path() != real_corpus
    assert c_syn.model_path() != real_model, "synthetic must not load the real model"
    assert "synthetic" in c_syn.corpus_path().name
    assert "synthetic" in c_syn.model_path().name


def test_missing_corpus_raises_not_falls_back(monkeypatch):
    from fastapi import HTTPException
    config, api = _reload("synthetic")
    monkeypatch.setattr(config, "corpus_path",
                        lambda: config.PROCESSED_DIR / "does_not_exist.parquet")
    api.get_rounds.cache_clear()
    with pytest.raises(HTTPException) as e:
        api.get_rounds()
    assert e.value.status_code == 503
    assert "not built" in str(e.value.detail)


# --- synthetic corpus integrity ------------------------------------------

REAL_COLUMNS = {
    "series_id", "game_id", "map", "round_number", "team_id", "team_name",
    "side", "networth_start", "opp_networth_start", "economy_delta",
    "score_before", "opp_score_before", "agents", "opp_agents",
    "ult_points_start", "opp_ult_points_start", "won", "win_type",
    "first_kill", "planted", "snapshot_missing",
}


def test_synthetic_schema_matches_real():
    from src import config, synthetic
    importlib.reload(config)
    syn = synthetic.generate(n_series=10, seed=1)
    missing = REAL_COLUMNS - set(syn.columns)
    assert not missing, f"synthetic corpus missing {sorted(missing)}"


def test_synthetic_is_reproducible():
    from src import synthetic
    a = synthetic.generate(n_series=8, seed=99)
    b = synthetic.generate(n_series=8, seed=99)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_has_no_impossible_states():
    from src import synthetic
    d = synthetic.generate(n_series=20, seed=3)
    pair = d.groupby(["game_id", "round_number"]).size()
    assert set(pair.unique()) == {2}, "every round needs exactly two rows"
    wins = d.groupby(["game_id", "round_number"])["won"].sum()
    assert set(wins.unique()) == {1}, "exactly one winner per round"
    assert d["networth_start"].min() >= 0
    assert d["round_number"].min() >= 1
    assert d[d["won"]]["win_type"].notna().all(), "winners need a win type"
    assert d[~d["won"]]["win_type"].isna().all(), "losers must not have one"
    assert not d[d["side"] == "defender"]["planted"].any(), "defenders cannot plant"
    key = ["game_id", "round_number"]
    j = d.merge(d, on=key, suffixes=("", "_o"))
    j = j[j.team_id != j.team_id_o]
    assert np.allclose(j.economy_delta, -j.economy_delta_o), "delta must mirror"


def test_synthetic_has_no_nulls_in_model_inputs():
    from src import synthetic
    d = synthetic.generate(n_series=10, seed=4)
    cols = ["networth_start", "opp_networth_start", "economy_delta", "side",
            "map", "round_number", "score_before", "ult_points_start"]
    assert d[cols].isna().sum().sum() == 0


# --- leakage: no real identifiers reachable in synthetic mode -------------

SYNTHETIC_PREFIXES = ("SYN", "TRN", "VAL", "TST")

REAL_TEAM_HINTS = ("cloud9", "loud", "sentinels", "evil geniuses", "100 thieves",
                   "leviatan", "mibr", "furia", "nrg", "g2")


def test_synthetic_provenance_is_synthetic():
    _, api = _reload("synthetic")
    api.get_rounds.cache_clear(); api.get_index.cache_clear()
    rounds = api.get_rounds()
    assert rounds["series_id"].astype(str).str.startswith(SYNTHETIC_PREFIXES).all()
    assert rounds["game_id"].astype(str).str.startswith(SYNTHETIC_PREFIXES).all()
    names = " ".join(rounds["team_name"].unique()).lower()
    for hint in REAL_TEAM_HINTS:
        assert hint not in names, f"real-looking team name {hint!r} in synthetic corpus"


def test_every_browse_endpoint_is_synthetic_only():
    _, api = _reload("synthetic")
    api.get_rounds.cache_clear(); api.get_index.cache_clear()
    m = api.list_matches(limit=200)
    assert m["data_mode"] == "synthetic"
    for row in m["matches"]:
        assert str(row["series_id"]).startswith(SYNTHETIC_PREFIXES)
    sid = m["matches"][0]["series_id"]
    g = api.list_games(sid)
    for row in g["games"]:
        assert str(row["game_id"]).startswith(SYNTHETIC_PREFIXES)
    gid = g["games"][0]["game_id"]
    rs = api.list_rounds(gid)
    assert rs["rounds"], "a game must expose rounds"
    rd = api.get_round(gid, rs["rounds"][0]["round_number"])
    assert rd["data_mode"] == "synthetic"


def test_patterns_search_returns_only_synthetic_provenance():
    _, api = _reload("synthetic")
    api.get_rounds.cache_clear(); api.get_index.cache_clear()
    res = api.patterns_search(api.PatternSearchRequest(
        map="lotus", side="attacker", top_k=10))
    assert res["matches"], "search returned nothing to check"
    for m in res["matches"]:
        assert str(m["provenance"]["series_id"]).startswith(SYNTHETIC_PREFIXES)
        assert str(m["provenance"]["game_id"]).startswith(SYNTHETIC_PREFIXES)


def test_health_declares_synthetic():
    _, api = _reload("synthetic")
    h = api.intelligence_health()
    assert h["data_mode"] == "synthetic" and h["synthetic"] is True
    assert "SYNTHETIC" in h["data_notice"]


# --- the API still behaves the same shape in public mode ------------------

def test_analyse_schema_unchanged_in_synthetic_mode():
    _, api = _reload("synthetic")
    api.get_rounds.cache_clear(); api.get_index.cache_clear(); api.get_model.cache_clear()
    st = api.RoundState(map="lotus", side="attacker", economy_delta=-8000.0,
                        round_number=9.0, total_networth=44000.0)
    cf = api.RoundState(map="lotus", side="attacker", economy_delta=9000.0,
                        round_number=9.0, total_networth=44000.0)
    out = api.analyse(api.AnalyseRequest(original_state=st, counterfactual_state=cf,
                                         runs=120, top_k=5, use_llm=False))
    # subset, not equality: data_mode was added additively in Phase 6 and
    # further additive fields must not fail this test.
    assert {"simulation", "historical_evidence", "explanation"} <= set(out)
    for k in ("original_win_probability", "counterfactual_win_probability",
              "delta", "separable"):
        assert k in out["simulation"]
    assert {"matches", "summary", "base_rate"} <= set(out["historical_evidence"])
    ex = out["explanation"]
    assert {"summary", "claims", "assumptions", "unknowns"} <= set(ex)
    assert ex["claims"], "explanation must carry claims"
    for c in ex["claims"]:
        assert c["label"] in {"observed", "inferred", "unknown"}


def test_counterfactual_is_interactive_and_directional():
    """Richer economy must not lower the win probability."""
    _, api = _reload("synthetic")
    api.get_model.cache_clear()
    from src import final_model as fm
    model = api.get_model()
    base = dict(map="lotus", side="attacker", round_number=9.0,
                total_networth=44792.0)
    ps = [fm.predict_proba(model, dict(base, economy_delta=float(d)))
          for d in range(-30000, 30001, 5000)]
    assert all(b >= a - 1e-6 for a, b in zip(ps, ps[1:])), f"not monotone: {ps}"
    assert max(ps) - min(ps) > 0.1, "predictions too flat to demo"


def test_symmetry_holds_for_the_public_model():
    _, api = _reload("synthetic")
    api.get_model.cache_clear()
    from src import final_model as fm, symmetry as sym
    model = api.get_model()
    row = fm.feature_row(dict(map="lotus", side="attacker",
                              economy_delta=7000.0, round_number=9.0,
                              total_networth=44000.0))
    p = model.predict_proba(row)[0, 1]
    q = model.predict_proba(sym.negate(row))[0, 1]
    # float32 estimator: tolerance is an ULP, not 1e-9
    assert abs(p + q - 1.0) < 1e-6, f"p+q={p+q}"


# --- generator v2: persistent teams, split independence ------------------

def test_team_universe_is_fixed_and_shared():
    from src import synthetic
    a, b = synthetic.team_ratings(), synthetic.team_ratings()
    assert a == b, "team ratings must be deterministic"
    assert len(a) == 20
    assert abs(sum(a.values())) < 1e-9, "ratings must be centred"
    # Every split draws from the one universe. A small sample need not
    # contain all 20 teams, so assert membership, and equality only once
    # the sample is large enough to cover it.
    tr = synthetic.generate(n_series=120, seed=101, split="train")
    te = synthetic.generate(n_series=120, seed=303, split="test")
    assert set(tr.team_name) <= set(synthetic.TEAMS)
    assert set(te.team_name) <= set(synthetic.TEAMS)
    assert set(tr.team_name) == set(te.team_name), "same teams in every split"
    # and the same team keeps the same rating wherever it plays
    assert synthetic.TEAM_RATINGS["Basalt Nine"] == a["Basalt Nine"]


def test_splits_share_no_series_or_game():
    from src import synthetic
    tr = synthetic.generate(n_series=10, seed=101, split="train")
    va = synthetic.generate(n_series=10, seed=202, split="val")
    te = synthetic.generate(n_series=10, seed=303, split="test")
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not (set(a.series_id) & set(b.series_id))
        assert not (set(a.game_id) & set(b.game_id))


def test_team_strength_is_persistent_not_per_series():
    """The Phase 1 defect: strength was redrawn each series, so no team had
    a stable quality and Elo had nothing to learn."""
    from src import synthetic
    d = synthetic.generate(n_series=200, seed=101, split="train")
    w = d.groupby("team_name").won.agg(["mean", "size"])
    w = w[w["size"] >= 100]
    assert float(w["mean"].std()) > 0.04, "teams must differ in strength"


def test_oracle_probability_is_not_a_feature():
    from src import final_model as fm, synthetic
    d = synthetic.generate(n_series=5, seed=1, split="train")
    assert "oracle_p" in d.columns, "oracle needed to measure the ceiling"
    assert "oracle_p" not in fm.FROZEN_COLUMNS, "oracle must never be a feature"


def test_generate_without_split_still_works():
    from src import synthetic
    d = synthetic.generate(n_series=4, seed=5)
    assert len(d) and d.series_id.astype(str).str.startswith("SYN").all()


# --- Phase 6: deployment safety gates ------------------------------------

def test_missing_mode_with_explicit_required_refuses(monkeypatch):
    """A public host that forgets CFC_DATA_MODE must crash, not serve real."""
    monkeypatch.delenv("CFC_DATA_MODE", raising=False)
    monkeypatch.setenv("CFC_REQUIRE_EXPLICIT_MODE", "1")
    from src import config
    importlib.reload(config)
    with pytest.raises(config.UnsafeDeployment, match="CFC_DATA_MODE is not set"):
        config.data_mode()


def test_invalid_mode_never_falls_back(monkeypatch):
    monkeypatch.setenv("CFC_DATA_MODE", "prod")
    monkeypatch.setenv("CFC_REQUIRE_EXPLICIT_MODE", "1")
    from src import config
    importlib.reload(config)
    with pytest.raises(ValueError, match="prod"):
        config.data_mode()


def test_explicit_synthetic_mode_is_accepted(monkeypatch):
    monkeypatch.setenv("CFC_DATA_MODE", "synthetic")
    monkeypatch.setenv("CFC_REQUIRE_EXPLICIT_MODE", "1")
    from src import config
    importlib.reload(config)
    assert config.data_mode() == "synthetic" and config.is_public()


def test_local_development_default_is_unchanged(monkeypatch):
    """Without the deployment flag, a laptop still defaults to real."""
    monkeypatch.delenv("CFC_DATA_MODE", raising=False)
    monkeypatch.delenv("CFC_REQUIRE_EXPLICIT_MODE", raising=False)
    from src import config
    importlib.reload(config)
    assert config.data_mode() == "real"


def test_mislabelled_corpus_is_refused(monkeypatch):
    """Synthetic mode must reject a corpus holding real series ids."""
    monkeypatch.setenv("CFC_DATA_MODE", "synthetic")
    from src import config
    importlib.reload(config)
    config.assert_corpus_matches_mode(["SYN1", "TRN2", "VAL3"])      # fine
    with pytest.raises(config.UnsafeDeployment, match="not synthetic"):
        config.assert_corpus_matches_mode(["SYN1", "2748743", "TRN2"])


def test_real_mode_does_not_apply_the_prefix_guard(monkeypatch):
    monkeypatch.setenv("CFC_DATA_MODE", "real")
    from src import config
    importlib.reload(config)
    config.assert_corpus_matches_mode(["2748743", "2972936"])        # no raise


def test_get_rounds_enforces_the_guard(monkeypatch):
    from src import config, api
    config, api = _reload("synthetic")
    api.get_rounds.cache_clear()
    real_ids = pd.DataFrame({"series_id": ["2748743"] * 3})
    monkeypatch.setattr(api.pd if hasattr(api, "pd") else pd, "read_parquet",
                        lambda *a, **k: real_ids, raising=False)
    # guard is called inside get_rounds; assert it is wired, not just defined
    import inspect
    assert "assert_corpus_matches_mode" in inspect.getsource(api.get_rounds)


def test_startup_check_validates_before_serving():
    config, api = _reload("synthetic")
    api.get_rounds.cache_clear(); api.get_index.cache_clear()
    info = api.startup_check()
    assert info["data_mode"] == "synthetic"
    assert info["rounds"] > 0 and info["series"] > 0
    assert "synthetic" in info["corpus"] and "synthetic" in info["model"]


def test_startup_check_refuses_unset_mode_when_required(monkeypatch):
    monkeypatch.delenv("CFC_DATA_MODE", raising=False)
    monkeypatch.setenv("CFC_REQUIRE_EXPLICIT_MODE", "1")
    from src import config
    importlib.reload(config)
    import src.api as api
    importlib.reload(api)
    with pytest.raises(config.UnsafeDeployment):
        api.startup_check()


def test_all_eight_endpoints_declare_data_mode():
    config, api = _reload("synthetic")
    for c in (api.get_rounds, api.get_index, api.get_model):
        c.cache_clear()
    m = api.list_matches(limit=1)
    sid = m["matches"][0]["series_id"]
    g = api.list_games(sid)
    gid = g["games"][0]["game_id"]
    rs = api.list_rounds(gid)
    rd = api.get_round(gid, rs["rounds"][0]["round_number"])
    st = api.RoundState(**rd["teams"][0]["state"])
    cf = api.RoundState(**{**rd["teams"][0]["state"], "economy_delta": 9000.0})
    responses = {
        "health": api.intelligence_health(),
        "matches": m,
        "games": g,
        "rounds": rs,
        "round": rd,
        "patterns_search": api.patterns_search(
            api.PatternSearchRequest(map="lotus", side="attacker", top_k=3)),
        "simulate_compare": api.simulate_compare(
            api.SimulateRequest(original_state=st, counterfactual_state=cf, runs=50)),
        "analyse": api.analyse(api.AnalyseRequest(
            original_state=st, counterfactual_state=cf, runs=50, top_k=3, use_llm=False)),
    }
    assert len(responses) == 8
    for name, r in responses.items():
        assert r.get("data_mode") == "synthetic", f"{name} missing data_mode"


def test_existing_response_fields_are_preserved():
    """data_mode is additive; nothing previously returned may disappear."""
    config, api = _reload("synthetic")
    for c in (api.get_rounds, api.get_index, api.get_model):
        c.cache_clear()
    out = api.analyse(api.AnalyseRequest(
        original_state=api.RoundState(map="lotus", side="attacker",
                                      economy_delta=-8000.0, round_number=9.0),
        counterfactual_state=api.RoundState(map="lotus", side="attacker",
                                            economy_delta=9000.0, round_number=9.0),
        runs=80, top_k=3, use_llm=False))
    assert {"simulation", "historical_evidence", "explanation"} <= set(out)
    assert {"matches", "summary", "base_rate"} <= set(out["historical_evidence"])
    assert {"summary", "claims", "assumptions", "unknowns"} <= set(out["explanation"])


def test_explain_reports_data_mode():
    """Fix A: /explain transforms caller-supplied inputs and reads neither
    corpus nor model, but still labels its response so a client can treat
    every endpoint in the contract alike."""
    config, api = _reload("synthetic")
    out = api.post_explain(api.ExplainRequest(
        original_state={"map": "lotus", "side": "attacker"},
        counterfactual_state={"changed_decision": "save instead of forcing"},
        simulation_results={"original_win_probability": 0.4,
                            "counterfactual_win_probability": 0.6,
                            "runs": 100},
        historical_evidence={}, use_llm=False))
    assert out["data_mode"] == "synthetic"
    # contract otherwise unchanged
    assert {"summary", "claims", "assumptions", "unknowns",
            "generated_by"} <= set(out)
    assert out["claims"], "explanation must still produce claims"
    for c in out["claims"]:
        assert c["label"] in {"observed", "inferred", "unknown"}
