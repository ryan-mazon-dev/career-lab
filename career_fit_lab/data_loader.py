from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from career_fit_lab.enrichment import apply_cached_enrichment, cache_status_rows


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CAREERS_CSV = DATA_DIR / "seed_careers.csv"
STATE_CONTEXT_CSV = DATA_DIR / "state_context.csv"

CAREER_REQUIRED_COLUMNS = {
    "soc_code",
    "title",
    "family",
    "description",
    "median_wage",
    "p90_wage",
    "employment",
    "projected_growth",
    "annual_openings",
    "education",
    "education_years",
    "training_cost",
    "credential_risk",
    "remote_score",
    "live_demand",
    "autonomy",
    "creativity",
    "analytical_depth",
    "social_intensity",
    "stress",
    "work_life_balance",
    "learning_appetite",
    "physical_demands",
    "environment_office",
    "mission_alignment",
    "confidence",
    "source_coverage",
    "source_year",
}

STATE_REQUIRED_COLUMNS = {
    "state_code",
    "state_name",
    "metro_anchor",
    "regional_price_parity",
    "wage_index",
    "opportunity_index",
    "remote_market",
    "family_strengths",
}


@dataclass(frozen=True)
class DatasetBundle:
    careers: pd.DataFrame
    state_context: pd.DataFrame
    metadata: dict[str, str | int | float]


def validate_schema(frame: pd.DataFrame, required_columns: set[str], name: str) -> None:
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{name} is missing required columns: {joined}")


def _coerce_career_types(careers: pd.DataFrame) -> pd.DataFrame:
    careers = careers.copy()
    numeric_columns = [
        "median_wage",
        "p90_wage",
        "employment",
        "projected_growth",
        "annual_openings",
        "education_years",
        "training_cost",
        "credential_risk",
        "remote_score",
        "live_demand",
        "autonomy",
        "creativity",
        "analytical_depth",
        "social_intensity",
        "stress",
        "work_life_balance",
        "learning_appetite",
        "physical_demands",
        "environment_office",
        "mission_alignment",
        "confidence",
        "source_coverage",
        "source_year",
    ]
    for column in numeric_columns:
        careers[column] = pd.to_numeric(careers[column], errors="coerce")
    return careers


def _coerce_state_types(state_context: pd.DataFrame) -> pd.DataFrame:
    state_context = state_context.copy()
    for column in ["regional_price_parity", "wage_index", "opportunity_index", "remote_market"]:
        state_context[column] = pd.to_numeric(state_context[column], errors="coerce")
    return state_context


def load_seed_bundle(
    careers_path: Path = CAREERS_CSV,
    state_context_path: Path = STATE_CONTEXT_CSV,
) -> DatasetBundle:
    careers = pd.read_csv(careers_path)
    state_context = pd.read_csv(state_context_path)
    validate_schema(careers, CAREER_REQUIRED_COLUMNS, "career seed data")
    validate_schema(state_context, STATE_REQUIRED_COLUMNS, "state context data")
    careers = _coerce_career_types(careers)
    state_context = _coerce_state_types(state_context)
    metadata = {
        "career_count": int(len(careers)),
        "state_count": int(len(state_context)),
        "min_source_year": int(careers["source_year"].min()),
        "max_source_year": int(careers["source_year"].max()),
        "career_source": str(careers_path),
        "state_source": str(state_context_path),
    }
    return DatasetBundle(careers=careers, state_context=state_context, metadata=metadata)


def load_dataset_bundle(
    careers_path: Path = CAREERS_CSV,
    state_context_path: Path = STATE_CONTEXT_CSV,
    enrich: bool = True,
) -> DatasetBundle:
    bundle = load_seed_bundle(careers_path, state_context_path)
    if not enrich:
        return bundle
    enrichment = apply_cached_enrichment(bundle.careers, bundle.state_context)
    metadata = bundle.metadata | enrichment.metadata
    metadata["career_count"] = int(len(enrichment.careers))
    metadata["state_count"] = int(len(enrichment.state_context))
    return DatasetBundle(
        careers=enrichment.careers,
        state_context=enrichment.state_context,
        metadata=metadata,
    )


def create_duckdb(
    bundle: DatasetBundle,
    db_path: str | Path = ":memory:",
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path))
    con.register("careers_df", bundle.careers)
    con.register("state_context_df", bundle.state_context)
    con.execute("create or replace table careers as select * from careers_df")
    con.execute("create or replace table state_context as select * from state_context_df")
    con.unregister("careers_df")
    con.unregister("state_context_df")
    return con


def query_duckdb(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: tuple | None = None,
) -> pd.DataFrame:
    if params:
        return con.execute(sql, params).fetchdf()
    return con.execute(sql).fetchdf()


def dataset_quality_report(bundle: DatasetBundle) -> pd.DataFrame:
    careers = bundle.careers
    rows = [
        {
            "check": "SOC code coverage",
            "value": f"{careers['soc_code'].notna().mean() * 100:.0f}%",
            "status": "ok" if careers["soc_code"].notna().all() else "review",
        },
        {
            "check": "Median wage coverage",
            "value": f"{careers['median_wage'].notna().mean() * 100:.0f}%",
            "status": "ok" if careers["median_wage"].notna().all() else "review",
        },
        {
            "check": "Personal factor coverage",
            "value": f"{careers[['autonomy', 'creativity', 'analytical_depth', 'stress']].notna().mean().mean() * 100:.0f}%",
            "status": "ok",
        },
        {
            "check": "Location states",
            "value": str(bundle.metadata["state_count"]),
            "status": "ok",
        },
        {
            "check": "Source year range",
            "value": f"{bundle.metadata['min_source_year']}-{bundle.metadata['max_source_year']}",
            "status": "seed",
        },
        {
            "check": "Enrichment cache",
            "value": "applied" if bundle.metadata.get("enrichment_applied") else "seed fallback",
            "status": "ok" if bundle.metadata.get("enrichment_applied") else "seed",
        },
    ]
    return pd.DataFrame(rows)


def dataset_cache_report(bundle: DatasetBundle) -> pd.DataFrame:
    rows = bundle.metadata.get("cache_status")
    if not rows:
        rows = cache_status_rows()
    return pd.DataFrame(rows)
