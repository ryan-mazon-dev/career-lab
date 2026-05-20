from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


PERSONAL_FACTORS: list[tuple[str, str]] = [
    ("autonomy", "Autonomy"),
    ("creativity", "Creativity"),
    ("analytical_depth", "Analytical depth"),
    ("social_intensity", "Social intensity"),
    ("stress", "Stress level"),
    ("work_life_balance", "Work-life balance"),
    ("learning_appetite", "Learning appetite"),
    ("physical_demands", "Physical demands"),
    ("environment_office", "Office or desk environment"),
    ("mission_alignment", "Mission alignment"),
]

DEFAULT_TARGETS: dict[str, int] = {
    "autonomy": 78,
    "creativity": 70,
    "analytical_depth": 86,
    "social_intensity": 46,
    "stress": 38,
    "work_life_balance": 74,
    "learning_appetite": 88,
    "physical_demands": 20,
    "environment_office": 78,
    "mission_alignment": 70,
}

DEFAULT_IMPORTANCE: dict[str, int] = {
    "autonomy": 75,
    "creativity": 68,
    "analytical_depth": 92,
    "social_intensity": 58,
    "stress": 82,
    "work_life_balance": 88,
    "learning_appetite": 76,
    "physical_demands": 64,
    "environment_office": 48,
    "mission_alignment": 62,
}

DEFAULT_COMPONENT_WEIGHTS: dict[str, float] = {
    "personal_fit": 0.35,
    "compensation": 0.25,
    "outlook": 0.15,
    "education_roi": 0.10,
    "location_fit": 0.10,
    "live_demand": 0.05,
}

DEFAULT_CONSTRAINTS: dict[str, float] = {
    "min_salary": 0,
    "max_education_years": 8,
    "max_training_cost": 250_000,
    "max_stress": 100,
    "max_physical_demands": 100,
    "min_remote_score": 0,
}

EDUCATION_RANK: dict[str, int] = {
    "None": 0,
    "Certificate": 1,
    "Apprenticeship": 2,
    "Associate": 3,
    "Bachelor": 4,
    "Master": 5,
    "Doctorate": 6,
}


@dataclass(frozen=True)
class ScoreResult:
    careers: pd.DataFrame
    filtered_out: pd.DataFrame


def build_profile(
    targets: dict[str, float] | None = None,
    importance: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Return a complete personal profile dict with defaults filled in."""
    merged_targets = DEFAULT_TARGETS | (targets or {})
    merged_importance = DEFAULT_IMPORTANCE | (importance or {})
    return {"targets": merged_targets, "importance": merged_importance}


def normalize_component_weights(weights: dict[str, float] | None = None) -> dict[str, float]:
    incoming = DEFAULT_COMPONENT_WEIGHTS | (weights or {})
    cleaned = {key: max(0.0, float(incoming.get(key, 0.0))) for key in DEFAULT_COMPONENT_WEIGHTS}
    total = sum(cleaned.values())
    if total == 0:
        return DEFAULT_COMPONENT_WEIGHTS.copy()
    return {key: value / total for key, value in cleaned.items()}


def _numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().all():
        return pd.Series(0, index=series.index, dtype=float)
    return values.fillna(values.median()).astype(float)


def scale_0_100(series: pd.Series, invert: bool = False) -> pd.Series:
    values = _numeric(series)
    minimum = values.min()
    maximum = values.max()
    if np.isclose(minimum, maximum):
        scaled = pd.Series(50.0, index=values.index)
    else:
        scaled = ((values - minimum) / (maximum - minimum)) * 100.0
    if invert:
        scaled = 100.0 - scaled
    return scaled.clip(0, 100)


def expand_career_locations(careers: pd.DataFrame, state_context: pd.DataFrame) -> pd.DataFrame:
    careers = careers.copy()
    states = state_context.copy()
    careers["_join_key"] = 1
    states["_join_key"] = 1
    expanded = careers.merge(states, on="_join_key").drop(columns="_join_key")

    def family_bonus(row: pd.Series) -> float:
        strengths = str(row.get("family_strengths", "")).split("|")
        return 12.0 if row.get("family") in strengths else 0.0

    expanded["family_location_bonus"] = expanded.apply(family_bonus, axis=1)
    expanded["adjusted_median_wage"] = (
        _numeric(expanded["median_wage"])
        * _numeric(expanded["wage_index"])
        / (_numeric(expanded["regional_price_parity"]) / 100.0)
    )
    expanded["state_availability"] = (
        _numeric(expanded["opportunity_index"]) * 0.64
        + _numeric(expanded["remote_market"]) * 0.14
        + _numeric(expanded["remote_score"]) * 0.10
        + expanded["family_location_bonus"]
        - _numeric(expanded["physical_demands"]) * 0.04
    ).clip(0, 100)
    expanded["affordability_score"] = (145.0 - _numeric(expanded["regional_price_parity"])).clip(0, 100)
    expanded["adjusted_wage_score"] = scale_0_100(expanded["adjusted_median_wage"])
    expanded["location_opportunity_score"] = (
        expanded["state_availability"] * 0.45
        + expanded["adjusted_wage_score"] * 0.35
        + expanded["affordability_score"] * 0.20
    ).clip(0, 100)
    return expanded


def aggregate_location_metrics(
    careers: pd.DataFrame,
    state_context: pd.DataFrame,
    selected_states: list[str] | None = None,
) -> pd.DataFrame:
    expanded = expand_career_locations(careers, state_context)
    if selected_states:
        expanded = expanded[expanded["state_code"].isin(selected_states)].copy()
    if expanded.empty:
        fallback = careers[["soc_code", "median_wage"]].copy()
        fallback["location_fit"] = 50.0
        fallback["location_adjusted_median_wage"] = fallback["median_wage"]
        fallback["matched_locations"] = 0
        fallback["best_state"] = "N/A"
        return fallback.drop(columns=["median_wage"])

    best_rows = expanded.loc[
        expanded.groupby("soc_code")["location_opportunity_score"].idxmax(),
        ["soc_code", "state_code"],
    ].rename(columns={"state_code": "best_state"})
    grouped = (
        expanded.groupby("soc_code", as_index=False)
        .agg(
            location_fit=("location_opportunity_score", "mean"),
            location_adjusted_median_wage=("adjusted_median_wage", "mean"),
            matched_locations=("state_code", "nunique"),
        )
        .merge(best_rows, on="soc_code", how="left")
    )
    return grouped


def compute_personal_fit(careers: pd.DataFrame, profile: dict[str, dict[str, float]]) -> pd.Series:
    targets = profile.get("targets", DEFAULT_TARGETS)
    importance = profile.get("importance", DEFAULT_IMPORTANCE)
    weighted_scores = []
    weights = []

    for factor, _label in PERSONAL_FACTORS:
        target = float(targets.get(factor, DEFAULT_TARGETS[factor]))
        weight = max(0.0, float(importance.get(factor, DEFAULT_IMPORTANCE[factor])))
        match_score = 100.0 - (_numeric(careers[factor]) - target).abs()
        weighted_scores.append(match_score.clip(0, 100) * weight)
        weights.append(weight)

    total_weight = sum(weights)
    if total_weight == 0:
        return pd.Series(50.0, index=careers.index)
    return sum(weighted_scores) / total_weight


def apply_constraints(
    careers: pd.DataFrame,
    constraints: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    active = DEFAULT_CONSTRAINTS | (constraints or {})
    df = careers.copy()
    salary_column = "location_adjusted_median_wage"
    if salary_column not in df.columns:
        salary_column = "median_wage"

    checks = {
        "below minimum salary": _numeric(df[salary_column]) < float(active["min_salary"]),
        "education too long": _numeric(df["education_years"]) > float(active["max_education_years"]),
        "training too expensive": _numeric(df["training_cost"]) > float(active["max_training_cost"]),
        "stress above dealbreaker": _numeric(df["stress"]) > float(active["max_stress"]),
        "physical demands above dealbreaker": _numeric(df["physical_demands"]) > float(active["max_physical_demands"]),
        "remote score too low": _numeric(df["remote_score"]) < float(active["min_remote_score"]),
    }

    failed_reason = pd.Series("", index=df.index, dtype=object)
    keep_mask = pd.Series(True, index=df.index)
    for reason, mask in checks.items():
        failed_reason = failed_reason.mask((failed_reason == "") & mask, reason)
        keep_mask &= ~mask

    filtered_out = df.loc[~keep_mask].copy()
    if not filtered_out.empty:
        filtered_out["filtered_reason"] = failed_reason.loc[~keep_mask]
    return df.loc[keep_mask].copy(), filtered_out


def score_careers(
    careers: pd.DataFrame,
    state_context: pd.DataFrame,
    profile: dict[str, dict[str, float]] | None = None,
    constraints: dict[str, float] | None = None,
    selected_states: list[str] | None = None,
    component_weights: dict[str, float] | None = None,
) -> ScoreResult:
    profile = profile or build_profile()
    weights = normalize_component_weights(component_weights)
    df = careers.copy()
    location_metrics = aggregate_location_metrics(df, state_context, selected_states)
    df = df.merge(location_metrics, on="soc_code", how="left")
    df["location_fit"] = _numeric(df["location_fit"]).fillna(50)
    df["location_adjusted_median_wage"] = _numeric(df["location_adjusted_median_wage"]).fillna(df["median_wage"])
    df["matched_locations"] = _numeric(df["matched_locations"]).fillna(0)
    df["best_state"] = df["best_state"].fillna("N/A")

    df, filtered_out = apply_constraints(df, constraints)
    if df.empty:
        return ScoreResult(careers=df, filtered_out=filtered_out)

    df["personal_fit"] = compute_personal_fit(df, profile)
    df["compensation_score"] = (
        scale_0_100(df["location_adjusted_median_wage"]) * 0.72
        + scale_0_100(df["p90_wage"]) * 0.28
    )
    df["outlook_score"] = (
        scale_0_100(df["projected_growth"]) * 0.43
        + scale_0_100(np.log1p(_numeric(df["annual_openings"]))) * 0.35
        + scale_0_100(np.log1p(_numeric(df["employment"]))) * 0.22
    )
    roi_signal = _numeric(df["location_adjusted_median_wage"]) / (_numeric(df["training_cost"]) + 15_000.0)
    df["education_roi_score"] = (
        scale_0_100(roi_signal) * 0.38
        + scale_0_100(df["education_years"], invert=True) * 0.28
        + scale_0_100(df["training_cost"], invert=True) * 0.22
        + scale_0_100(df["credential_risk"], invert=True) * 0.12
    )
    df["live_demand_score"] = _numeric(df["live_demand"]).clip(0, 100)
    df["confidence_score"] = (_numeric(df["confidence"]) * 0.70 + _numeric(df["source_coverage"]) * 0.30).clip(0, 100)
    df["uncertainty_penalty"] = ((100.0 - df["confidence_score"]) * 0.12).clip(0, 15)

    df["weighted_personal_fit"] = df["personal_fit"] * weights["personal_fit"]
    df["weighted_compensation"] = df["compensation_score"] * weights["compensation"]
    df["weighted_outlook"] = df["outlook_score"] * weights["outlook"]
    df["weighted_education_roi"] = df["education_roi_score"] * weights["education_roi"]
    df["weighted_location_fit"] = df["location_fit"] * weights["location_fit"]
    df["weighted_live_demand"] = df["live_demand_score"] * weights["live_demand"]
    df["total_score"] = (
        df["weighted_personal_fit"]
        + df["weighted_compensation"]
        + df["weighted_outlook"]
        + df["weighted_education_roi"]
        + df["weighted_location_fit"]
        + df["weighted_live_demand"]
        - df["uncertainty_penalty"]
    ).clip(0, 100)
    df["rank"] = df["total_score"].rank(method="dense", ascending=False).astype(int)
    df["fit_tags"] = df.apply(_make_tags, axis=1)
    df["pareto_optimal"] = pareto_frontier(df)
    return ScoreResult(careers=df.sort_values(["total_score", "personal_fit"], ascending=False), filtered_out=filtered_out)


def _make_tags(row: pd.Series) -> str:
    tags: list[str] = []
    if row["personal_fit"] >= 78:
        tags.append("personal fit")
    if row["compensation_score"] >= 72:
        tags.append("pay upside")
    if row["outlook_score"] >= 70:
        tags.append("growth")
    if row["education_roi_score"] >= 72:
        tags.append("efficient path")
    if row["location_fit"] >= 72:
        tags.append("location leverage")
    if row["stress"] >= 80:
        tags.append("stress watch")
    if row["confidence_score"] < 80:
        tags.append("data watch")
    return ", ".join(tags[:4]) if tags else "balanced tradeoff"


def score_decomposition(scored: pd.DataFrame, soc_code: str) -> pd.DataFrame:
    row = scored.loc[scored["soc_code"] == soc_code].iloc[0]
    return pd.DataFrame(
        [
            ("Personal fit", row["weighted_personal_fit"]),
            ("Compensation", row["weighted_compensation"]),
            ("Outlook", row["weighted_outlook"]),
            ("Education ROI", row["weighted_education_roi"]),
            ("Location fit", row["weighted_location_fit"]),
            ("Live demand", row["weighted_live_demand"]),
            ("Uncertainty penalty", -row["uncertainty_penalty"]),
        ],
        columns=["component", "points"],
    )


def state_scores_for_career(
    careers: pd.DataFrame,
    state_context: pd.DataFrame,
    soc_code: str,
) -> pd.DataFrame:
    career = careers[careers["soc_code"] == soc_code]
    if career.empty:
        return pd.DataFrame()
    expanded = expand_career_locations(career, state_context)
    return expanded[
        [
            "state_code",
            "state_name",
            "metro_anchor",
            "adjusted_median_wage",
            "state_availability",
            "affordability_score",
            "location_opportunity_score",
        ]
    ].sort_values("location_opportunity_score", ascending=False)


def career_embedding(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return scored.copy()
    features = [
        factor for factor, _ in PERSONAL_FACTORS
    ] + [
        "median_wage",
        "p90_wage",
        "projected_growth",
        "annual_openings",
        "education_years",
        "training_cost",
        "remote_score",
    ]
    matrix = scored[features].apply(pd.to_numeric, errors="coerce").fillna(0)
    if len(scored) < 3:
        result = scored.copy()
        result["map_x"] = np.arange(len(result))
        result["map_y"] = 0
        return result
    scaled = StandardScaler().fit_transform(matrix)
    coords = PCA(n_components=2, random_state=42).fit_transform(scaled)
    result = scored.copy()
    result["map_x"] = coords[:, 0]
    result["map_y"] = coords[:, 1]
    return result


def map_job_title(query: str, careers: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    query = query.strip()
    if not query:
        return pd.DataFrame()
    documents = (
        careers["title"].fillna("")
        + " "
        + careers["family"].fillna("")
        + " "
        + careers["description"].fillna("")
    )
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(documents.tolist() + [query])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    matches = careers.copy()
    matches["match_score"] = similarities
    return matches.sort_values("match_score", ascending=False).head(limit)


def similar_careers(scored: pd.DataFrame, soc_code: str, limit: int = 6) -> pd.DataFrame:
    embedded = career_embedding(scored)
    selected = embedded[embedded["soc_code"] == soc_code]
    if selected.empty:
        return pd.DataFrame()
    x = float(selected.iloc[0]["map_x"])
    y = float(selected.iloc[0]["map_y"])
    nearby = embedded[embedded["soc_code"] != soc_code].copy()
    nearby["distance"] = np.sqrt((nearby["map_x"] - x) ** 2 + (nearby["map_y"] - y) ** 2)
    return nearby.sort_values("distance").head(limit)


def pareto_frontier(
    scored: pd.DataFrame,
    dimensions: tuple[str, ...] = (
        "personal_fit",
        "compensation_score",
        "outlook_score",
        "education_roi_score",
    ),
) -> pd.Series:
    if scored.empty:
        return pd.Series(dtype=bool)
    values = scored.loc[:, dimensions].to_numpy(dtype=float)
    efficient = np.ones(values.shape[0], dtype=bool)
    for idx, candidate in enumerate(values):
        if not efficient[idx]:
            continue
        dominated = (values >= candidate).all(axis=1) & (values > candidate).any(axis=1)
        dominated[idx] = False
        if dominated.any():
            efficient[idx] = False
    return pd.Series(efficient, index=scored.index)


def sensitivity_analysis(
    careers: pd.DataFrame,
    state_context: pd.DataFrame,
    profile: dict[str, dict[str, float]],
    constraints: dict[str, float],
    selected_states: list[str],
    selected_soc_code: str,
    component_weights: dict[str, float] | None = None,
    shift: float = 0.12,
) -> pd.DataFrame:
    base_weights = normalize_component_weights(component_weights)
    base = score_careers(careers, state_context, profile, constraints, selected_states, base_weights).careers
    if base.empty or selected_soc_code not in set(base["soc_code"]):
        return pd.DataFrame()
    base_row = base.loc[base["soc_code"] == selected_soc_code].iloc[0]
    rows: list[dict[str, Any]] = []
    for component in DEFAULT_COMPONENT_WEIGHTS:
        for direction, delta in [("+", shift), ("-", -shift)]:
            changed = base_weights.copy()
            changed[component] = max(0.0, changed[component] + delta)
            changed = normalize_component_weights(changed)
            scored = score_careers(careers, state_context, profile, constraints, selected_states, changed).careers
            if selected_soc_code not in set(scored["soc_code"]):
                continue
            row = scored.loc[scored["soc_code"] == selected_soc_code].iloc[0]
            rows.append(
                {
                    "component": component.replace("_", " ").title(),
                    "direction": direction,
                    "score_delta": float(row["total_score"] - base_row["total_score"]),
                    "rank_delta": int(base_row["rank"] - row["rank"]),
                }
            )
    return pd.DataFrame(rows)

