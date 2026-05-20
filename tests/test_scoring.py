from __future__ import annotations

import pandas as pd

from career_fit_lab.data_loader import create_duckdb, load_seed_bundle, query_duckdb
from career_fit_lab.scoring import (
    build_profile,
    map_job_title,
    score_careers,
    sensitivity_analysis,
    state_scores_for_career,
)


def test_seed_bundle_schema_and_duckdb_roundtrip():
    bundle = load_seed_bundle()
    assert len(bundle.careers) >= 30
    assert len(bundle.state_context) >= 10

    con = create_duckdb(bundle)
    try:
        result = query_duckdb(con, "select count(*) as count from careers")
        assert int(result.loc[0, "count"]) == len(bundle.careers)
    finally:
        con.close()


def test_scoring_returns_ranked_explainable_results():
    bundle = load_seed_bundle()
    profile = build_profile()
    result = score_careers(bundle.careers, bundle.state_context, profile=profile)
    scored = result.careers

    assert not scored.empty
    assert scored["total_score"].between(0, 100).all()
    assert scored.iloc[0]["rank"] == 1
    assert {"personal_fit", "compensation_score", "outlook_score", "fit_tags"}.issubset(scored.columns)
    assert scored["pareto_optimal"].any()


def test_hard_constraints_filter_out_expensive_training():
    bundle = load_seed_bundle()
    result = score_careers(
        bundle.careers,
        bundle.state_context,
        constraints={"max_training_cost": 30_000, "max_education_years": 3},
    )

    assert not result.filtered_out.empty
    assert (result.careers["training_cost"] <= 30_000).all()
    assert (result.careers["education_years"] <= 3).all()
    assert "filtered_reason" in result.filtered_out.columns


def test_selected_locations_change_adjusted_wages():
    bundle = load_seed_bundle()
    national = score_careers(bundle.careers, bundle.state_context).careers
    california = score_careers(bundle.careers, bundle.state_context, selected_states=["CA"]).careers

    joined = national[["soc_code", "location_adjusted_median_wage"]].merge(
        california[["soc_code", "location_adjusted_median_wage"]],
        on="soc_code",
        suffixes=("_national", "_ca"),
    )
    assert (joined["location_adjusted_median_wage_national"] != joined["location_adjusted_median_wage_ca"]).any()


def test_title_mapping_finds_relevant_careers():
    bundle = load_seed_bundle()
    matches = map_job_title("machine learning data analyst", bundle.careers, limit=3)

    assert not matches.empty
    assert matches.iloc[0]["match_score"] > 0
    assert any("Data" in title or "Operations Research" in title for title in matches["title"])


def test_state_scores_and_sensitivity_are_well_formed():
    bundle = load_seed_bundle()
    result = score_careers(bundle.careers, bundle.state_context)
    selected_soc = result.careers.iloc[0]["soc_code"]

    state_scores = state_scores_for_career(bundle.careers, bundle.state_context, selected_soc)
    assert len(state_scores) == len(bundle.state_context)
    assert state_scores["location_opportunity_score"].between(0, 100).all()

    sensitivity = sensitivity_analysis(
        bundle.careers,
        bundle.state_context,
        build_profile(),
        {},
        [],
        selected_soc,
    )
    assert isinstance(sensitivity, pd.DataFrame)
    assert {"component", "direction", "score_delta", "rank_delta"}.issubset(sensitivity.columns)

