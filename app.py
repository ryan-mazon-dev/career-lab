from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from career_fit_lab.adapters import source_status_rows
from career_fit_lab.data_loader import (
    create_duckdb,
    dataset_cache_report,
    dataset_quality_report,
    load_dataset_bundle,
    query_duckdb,
)
from career_fit_lab.scoring import (
    DEFAULT_COMPONENT_WEIGHTS,
    DEFAULT_CONSTRAINTS,
    DEFAULT_IMPORTANCE,
    DEFAULT_TARGETS,
    PERSONAL_FACTORS,
    build_profile,
    career_embedding,
    map_job_title,
    score_careers,
    score_decomposition,
    sensitivity_analysis,
    similar_careers,
    state_scores_for_career,
)
from career_fit_lab.settings import ApiSettings


ROOT = Path(__file__).resolve().parent
PLOT_TEMPLATE = "plotly_white"


st.set_page_config(
    page_title="Career Fit Lab",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1480px; }
    h1, h2, h3 { letter-spacing: 0; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dfe4ee;
        border-radius: 8px;
        padding: 0.65rem 0.75rem;
    }
    div[data-testid="stMetricLabel"] p { color: #526071; font-size: 0.82rem; }
    .kpi-card {
        min-height: 98px;
        background: #ffffff;
        border: 1px solid #dfe4ee;
        border-radius: 8px;
        padding: 0.75rem 0.85rem;
    }
    .kpi-label {
        color: #526071;
        font-size: 0.82rem;
        line-height: 1.2;
        margin-bottom: 0.45rem;
    }
    .kpi-value {
        color: #17202a;
        font-size: 1.45rem;
        line-height: 1.15;
        font-weight: 650;
        overflow-wrap: anywhere;
    }
    .source-note {
        border: 1px solid #dfe4ee;
        border-radius: 8px;
        padding: 0.75rem;
        background: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data():
    return load_dataset_bundle(enrich=True)


def format_money(value: float) -> str:
    return f"${value:,.0f}"


def kpi_card(label: str, value: str | int | float) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{escape(str(label))}</div>
          <div class="kpi-value">{escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_defaults() -> None:
    for factor, _label in PERSONAL_FACTORS:
        st.session_state.setdefault(f"target_{factor}", DEFAULT_TARGETS[factor])
        st.session_state.setdefault(f"importance_{factor}", DEFAULT_IMPORTANCE[factor])
    for key, value in DEFAULT_COMPONENT_WEIGHTS.items():
        st.session_state.setdefault(f"weight_{key}", int(value * 100))
    for key, value in DEFAULT_CONSTRAINTS.items():
        st.session_state.setdefault(f"constraint_{key}", value)


def apply_uploaded_scenario(raw: bytes) -> None:
    scenario = json.loads(raw.decode("utf-8"))
    for factor, value in scenario.get("targets", {}).items():
        if factor in DEFAULT_TARGETS:
            st.session_state[f"target_{factor}"] = int(value)
    for factor, value in scenario.get("importance", {}).items():
        if factor in DEFAULT_IMPORTANCE:
            st.session_state[f"importance_{factor}"] = int(value)
    for key, value in scenario.get("component_weights", {}).items():
        if key in DEFAULT_COMPONENT_WEIGHTS:
            st.session_state[f"weight_{key}"] = int(float(value) * 100)
    for key, value in scenario.get("constraints", {}).items():
        if key in DEFAULT_CONSTRAINTS:
            st.session_state[f"constraint_{key}"] = value


def opportunity_frontier(scored: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        scored,
        x="location_adjusted_median_wage",
        y="projected_growth",
        size="annual_openings",
        color="personal_fit",
        hover_name="title",
        hover_data={
            "family": True,
            "total_score": ":.1f",
            "location_adjusted_median_wage": ":$,.0f",
            "projected_growth": ":.1f",
            "annual_openings": ":,.0f",
            "personal_fit": ":.1f",
        },
        color_continuous_scale=["#335c67", "#2a9d8f", "#f4a261", "#d62828"],
        template=PLOT_TEMPLATE,
        labels={
            "location_adjusted_median_wage": "Adjusted median wage",
            "projected_growth": "Projected growth",
            "personal_fit": "Personal fit",
            "annual_openings": "Annual openings",
        },
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def similarity_map(scored: pd.DataFrame) -> go.Figure:
    embedded = career_embedding(scored)
    fig = px.scatter(
        embedded,
        x="map_x",
        y="map_y",
        color="total_score",
        size="compensation_score",
        hover_name="title",
        hover_data={"family": True, "total_score": ":.1f", "personal_fit": ":.1f"},
        color_continuous_scale=["#6d6875", "#457b9d", "#2a9d8f", "#e9c46a"],
        template=PLOT_TEMPLATE,
        labels={"map_x": "Similarity dimension 1", "map_y": "Similarity dimension 2"},
    )
    fig.update_traces(marker=dict(line=dict(width=0.7, color="#ffffff")))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def education_roi_chart(scored: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        scored,
        x="training_cost",
        y="location_adjusted_median_wage",
        size="annual_openings",
        color="education_roi_score",
        hover_name="title",
        hover_data={"education": True, "education_years": True, "total_score": ":.1f"},
        color_continuous_scale=["#8d99ae", "#2a9d8f", "#f4a261"],
        template=PLOT_TEMPLATE,
        labels={
            "training_cost": "Approximate education/training cost",
            "location_adjusted_median_wage": "Adjusted median wage",
            "education_roi_score": "Education ROI",
        },
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def pareto_chart(scored: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        scored,
        x="personal_fit",
        y="compensation_score",
        size="outlook_score",
        color="pareto_optimal",
        hover_name="title",
        hover_data={"education_roi_score": ":.1f", "total_score": ":.1f"},
        color_discrete_map={True: "#2a9d8f", False: "#8d99ae"},
        template=PLOT_TEMPLATE,
        labels={
            "personal_fit": "Personal fit",
            "compensation_score": "Compensation",
            "pareto_optimal": "Pareto frontier",
        },
    )
    fig.update_layout(height=500, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def decomposition_chart(decomp: pd.DataFrame) -> go.Figure:
    colors = ["#2a9d8f" if value >= 0 else "#c44536" for value in decomp["points"]]
    fig = go.Figure(go.Bar(x=decomp["component"], y=decomp["points"], marker_color=colors))
    fig.add_hline(y=0, line_width=1, line_color="#6c757d")
    fig.update_layout(
        height=360,
        template=PLOT_TEMPLATE,
        yaxis_title="Score points",
        xaxis_title="",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    return fig


def location_heatmap(careers: pd.DataFrame, state_context: pd.DataFrame, soc_code: str) -> go.Figure:
    state_scores = state_scores_for_career(careers, state_context, soc_code)
    fig = px.choropleth(
        state_scores,
        locations="state_code",
        locationmode="USA-states",
        color="location_opportunity_score",
        scope="usa",
        hover_name="state_name",
        hover_data={
            "metro_anchor": True,
            "adjusted_median_wage": ":$,.0f",
            "state_availability": ":.1f",
            "affordability_score": ":.1f",
        },
        color_continuous_scale=["#e5e5e5", "#7fb069", "#2a9d8f", "#1d3557"],
        template=PLOT_TEMPLATE,
        labels={"location_opportunity_score": "Location score"},
    )
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def sensitivity_chart(sensitivity: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        sensitivity,
        x="score_delta",
        y="component",
        color="direction",
        orientation="h",
        barmode="group",
        color_discrete_map={"+": "#2a9d8f", "-": "#c44536"},
        template=PLOT_TEMPLATE,
        labels={"score_delta": "Selected career score change", "component": ""},
    )
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10))
    return fig


bundle = load_data()
api_settings = ApiSettings.from_env()
init_session_defaults()

st.sidebar.title("Career Fit Lab")

uploaded_scenario = st.sidebar.file_uploader("Scenario JSON", type=["json"])
if uploaded_scenario is not None:
    try:
        apply_uploaded_scenario(uploaded_scenario.getvalue())
        st.sidebar.success("Scenario loaded")
    except Exception as exc:
        st.sidebar.error(f"Scenario could not be loaded: {exc}")

with st.sidebar.expander("Personal Profile", expanded=True):
    targets: dict[str, int] = {}
    importance: dict[str, int] = {}
    for factor, label in PERSONAL_FACTORS:
        targets[factor] = st.slider(
            f"{label} target",
            min_value=0,
            max_value=100,
            key=f"target_{factor}",
        )
        importance[factor] = st.slider(
            f"{label} importance",
            min_value=0,
            max_value=100,
            key=f"importance_{factor}",
        )

with st.sidebar.expander("Score Weights", expanded=False):
    component_weight_inputs = {
        "personal_fit": st.slider("Personal fit", 0, 100, key="weight_personal_fit"),
        "compensation": st.slider("Compensation", 0, 100, key="weight_compensation"),
        "outlook": st.slider("Outlook", 0, 100, key="weight_outlook"),
        "education_roi": st.slider("Education ROI", 0, 100, key="weight_education_roi"),
        "location_fit": st.slider("Location fit", 0, 100, key="weight_location_fit"),
        "live_demand": st.slider("Live demand", 0, 100, key="weight_live_demand"),
    }

with st.sidebar.expander("Hard Constraints", expanded=True):
    constraints = {
        "min_salary": st.slider(
            "Minimum adjusted salary",
            0,
            250_000,
            step=5_000,
            key="constraint_min_salary",
        ),
        "max_education_years": st.slider(
            "Max education/training years",
            0,
            8,
            key="constraint_max_education_years",
        ),
        "max_training_cost": st.slider(
            "Max training cost",
            0,
            250_000,
            step=5_000,
            key="constraint_max_training_cost",
        ),
        "max_stress": st.slider("Max stress", 0, 100, key="constraint_max_stress"),
        "max_physical_demands": st.slider(
            "Max physical demands",
            0,
            100,
            key="constraint_max_physical_demands",
        ),
        "min_remote_score": st.slider("Minimum remote fit", 0, 100, key="constraint_min_remote_score"),
    }

with st.sidebar.expander("Location", expanded=True):
    location_mode = st.radio("Scope", ["National comparison", "Selected states"], horizontal=False)
    state_name_to_code = dict(zip(bundle.state_context["state_name"], bundle.state_context["state_code"]))
    selected_state_names = []
    if location_mode == "Selected states":
        selected_state_names = st.multiselect(
            "States",
            options=list(state_name_to_code),
            default=["New York", "California", "Texas", "North Carolina"],
        )
    selected_states = [state_name_to_code[name] for name in selected_state_names]

profile = build_profile(targets, importance)
result = score_careers(
    bundle.careers,
    bundle.state_context,
    profile=profile,
    constraints=constraints,
    selected_states=selected_states or None,
    component_weights=component_weight_inputs,
)
scored = result.careers

scenario_payload = {
    "targets": targets,
    "importance": importance,
    "component_weights": {
        key: value / 100 for key, value in component_weight_inputs.items()
    },
    "constraints": constraints,
    "selected_states": selected_states,
}
st.sidebar.download_button(
    "Download scenario",
    data=json.dumps(scenario_payload, indent=2),
    file_name="career_fit_scenario.json",
    mime="application/json",
)

st.title("Career Fit Lab")

if scored.empty:
    st.warning("No careers match the active hard constraints.")
    if not result.filtered_out.empty:
        st.dataframe(
            result.filtered_out[["title", "median_wage", "education", "filtered_reason"]],
            hide_index=True,
            width="stretch",
        )
    st.stop()

top = scored.iloc[0]
kpi_a, kpi_b, kpi_c, kpi_d, kpi_e = st.columns(5)
with kpi_a:
    kpi_card("Matching careers", len(scored))
with kpi_b:
    kpi_card("Top match", top["title"])
with kpi_c:
    kpi_card("Top score", f"{top['total_score']:.1f}")
with kpi_d:
    kpi_card("Adj. median wage", format_money(top["location_adjusted_median_wage"]))
with kpi_e:
    kpi_card("Filtered out", len(result.filtered_out))

search_query = st.text_input("Map a custom job title", placeholder="Example: AI product strategist")
if search_query:
    matches = map_job_title(search_query, bundle.careers)
    st.dataframe(
        matches[["title", "family", "description", "match_score"]].assign(
            match_score=lambda frame: frame["match_score"].round(3)
        ),
        hide_index=True,
        width="stretch",
    )

selected_title = st.selectbox("Career detail", scored["title"].tolist())
selected_row = scored[scored["title"] == selected_title].iloc[0]
selected_soc_code = selected_row["soc_code"]

rankings_tab, visuals_tab, detail_tab, sensitivity_tab, data_tab = st.tabs(
    ["Rankings", "Visual Lab", "Career Detail", "Sensitivity", "Data Sources"]
)

with rankings_tab:
    ranked_view = scored[
        [
            "rank",
            "title",
            "family",
            "total_score",
            "personal_fit",
            "location_adjusted_median_wage",
            "projected_growth",
            "annual_openings",
            "education",
            "education_years",
            "best_state",
            "fit_tags",
        ]
    ].copy()
    ranked_view["total_score"] = ranked_view["total_score"].round(1)
    ranked_view["personal_fit"] = ranked_view["personal_fit"].round(1)
    ranked_view["location_adjusted_median_wage"] = ranked_view["location_adjusted_median_wage"].map(format_money)
    ranked_view["annual_openings"] = ranked_view["annual_openings"].map(lambda value: f"{value:,.0f}")
    ranked_view = ranked_view.rename(
        columns={
            "rank": "Rank",
            "title": "Career",
            "family": "Family",
            "total_score": "Score",
            "personal_fit": "Personal Fit",
            "location_adjusted_median_wage": "Adjusted Wage",
            "projected_growth": "Growth %",
            "annual_openings": "Annual Openings",
            "education": "Education",
            "education_years": "Years",
            "best_state": "Best State",
            "fit_tags": "Explanation",
        }
    )
    st.dataframe(
        ranked_view,
        hide_index=True,
        width="stretch",
        column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
            "Personal Fit": st.column_config.ProgressColumn("Personal Fit", min_value=0, max_value=100, format="%.1f"),
        },
    )
    st.plotly_chart(opportunity_frontier(scored), width="stretch")

with visuals_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("Career Similarity Map")
        st.plotly_chart(similarity_map(scored), width="stretch")
    with right:
        st.subheader("Education ROI")
        st.plotly_chart(education_roi_chart(scored), width="stretch")
    st.subheader("Pareto Explorer")
    st.plotly_chart(pareto_chart(scored), width="stretch")

with detail_tab:
    detail_a, detail_b, detail_c, detail_d = st.columns(4)
    detail_a.metric("Rank", int(selected_row["rank"]))
    detail_b.metric("Score", f"{selected_row['total_score']:.1f}")
    detail_c.metric("Personal fit", f"{selected_row['personal_fit']:.1f}")
    detail_d.metric("Confidence", f"{selected_row['confidence_score']:.1f}")

    st.markdown(f"**{selected_row['title']}**")
    st.write(selected_row["description"])
    info_a, info_b, info_c = st.columns(3)
    info_a.metric("Median wage", format_money(selected_row["median_wage"]))
    info_b.metric("P90 wage", format_money(selected_row["p90_wage"]))
    info_c.metric("Education path", f"{selected_row['education']} / {selected_row['education_years']} yrs")

    chart_a, chart_b = st.columns([1, 1])
    with chart_a:
        st.subheader("Score Decomposition")
        st.plotly_chart(decomposition_chart(score_decomposition(scored, selected_soc_code)), width="stretch")
    with chart_b:
        st.subheader("Location Heatmap")
        st.plotly_chart(location_heatmap(bundle.careers, bundle.state_context, selected_soc_code), width="stretch")

    st.subheader("Similar Careers")
    similar = similar_careers(scored, selected_soc_code)
    if not similar.empty:
        similar_view = similar[
            [
                "title",
                "family",
                "total_score",
                "personal_fit",
                "location_adjusted_median_wage",
                "projected_growth",
            ]
        ].copy()
        similar_view["total_score"] = similar_view["total_score"].round(1)
        similar_view["personal_fit"] = similar_view["personal_fit"].round(1)
        similar_view["location_adjusted_median_wage"] = similar_view["location_adjusted_median_wage"].map(format_money)
        st.dataframe(
            similar_view.rename(
                columns={
                    "title": "Career",
                    "family": "Family",
                    "total_score": "Score",
                    "personal_fit": "Personal Fit",
                    "location_adjusted_median_wage": "Adjusted Wage",
                    "projected_growth": "Growth %",
                }
            ),
            hide_index=True,
            width="stretch",
        )

with sensitivity_tab:
    sensitivity = sensitivity_analysis(
        bundle.careers,
        bundle.state_context,
        profile,
        constraints,
        selected_states,
        selected_soc_code,
        component_weight_inputs,
    )
    if sensitivity.empty:
        st.info("Sensitivity analysis is unavailable for the selected career under current constraints.")
    else:
        st.plotly_chart(sensitivity_chart(sensitivity), width="stretch")
        st.dataframe(
            sensitivity.assign(score_delta=lambda frame: frame["score_delta"].round(2)),
            hide_index=True,
            width="stretch",
        )

with data_tab:
    con = create_duckdb(bundle)
    family_counts = query_duckdb(
        con,
        "select family, count(*) as careers, avg(median_wage) as avg_wage from careers group by family order by careers desc",
    )
    con.close()

    source_df = pd.DataFrame(source_status_rows(api_settings))
    quality = dataset_quality_report(bundle)
    cache_report = dataset_cache_report(bundle)
    credential_report = pd.DataFrame(api_settings.status_rows())
    data_a, data_b = st.columns([1, 1])
    with data_a:
        st.subheader("Dataset Quality")
        st.dataframe(quality, hide_index=True, width="stretch")
    with data_b:
        st.subheader("Seed Coverage by Family")
        fig = px.bar(
            family_counts,
            x="careers",
            y="family",
            color="avg_wage",
            orientation="h",
            template=PLOT_TEMPLATE,
            color_continuous_scale=["#8d99ae", "#2a9d8f", "#f4a261"],
            labels={"careers": "Careers", "family": "", "avg_wage": "Average wage"},
        )
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, width="stretch")

    data_c, data_d = st.columns([1, 1])
    with data_c:
        st.subheader("Credential Status")
        st.dataframe(credential_report, hide_index=True, width="stretch")
    with data_d:
        st.subheader("Cache Status")
        st.dataframe(cache_report, hide_index=True, width="stretch")

    st.subheader("Source Adapters")
    st.dataframe(source_df, hide_index=True, width="stretch")
    st.markdown(
        f"""
        <div class="source-note">
        Seed cache: <code>{ROOT / "data" / "seed_careers.csv"}</code><br>
        Optional live keys: <code>{ROOT / ".env.example"}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )
