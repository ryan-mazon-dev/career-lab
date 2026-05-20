from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from career_fit_lab.adapters import flatten_college_scorecard_programs


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
SOC_TO_CIP_CSV = DATA_DIR / "soc_to_cip.csv"
REFRESH_LOG = CACHE_DIR / "refresh_log.json"

CACHE_FILES = {
    "onet": CACHE_DIR / "onet_features.csv",
    "scorecard": CACHE_DIR / "scorecard_programs.csv",
    "census": CACHE_DIR / "census_state_context.csv",
    "bea": CACHE_DIR / "bea_rpp.csv",
    "bls": CACHE_DIR / "bls_timeseries.csv",
}

CAREER_OVERLAY_COLUMNS = {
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
}

STATE_OVERLAY_COLUMNS = {
    "regional_price_parity",
    "wage_index",
    "opportunity_index",
    "remote_market",
}


@dataclass(frozen=True)
class EnrichmentResult:
    careers: pd.DataFrame
    state_context: pd.DataFrame
    metadata: dict[str, Any]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_cache_dir() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_refresh_log() -> dict[str, Any]:
    if not REFRESH_LOG.exists():
        return {}
    return json.loads(REFRESH_LOG.read_text())


def update_refresh_log(source: str, rows: int, status: str = "ok", detail: str = "") -> None:
    ensure_cache_dir()
    log = load_refresh_log()
    log[source] = {
        "source": source,
        "rows": rows,
        "status": status,
        "detail": detail,
        "refreshed_at": now_utc(),
    }
    REFRESH_LOG.write_text(json.dumps(log, indent=2, sort_keys=True))


def read_cache(source: str, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    path = cache_dir / CACHE_FILES[source].name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def write_cache(source: str, frame: pd.DataFrame, cache_dir: Path = CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / CACHE_FILES[source].name
    frame.to_csv(path, index=False)
    if cache_dir == CACHE_DIR:
        update_refresh_log(source, len(frame), "ok", str(path))
    return path


def cache_status_rows(cache_dir: Path = CACHE_DIR) -> list[dict[str, Any]]:
    log = load_refresh_log() if cache_dir == CACHE_DIR else {}
    rows = []
    for source, default_path in CACHE_FILES.items():
        path = cache_dir / default_path.name
        exists = path.exists()
        row_count = 0
        if exists:
            try:
                row_count = len(pd.read_csv(path))
            except Exception:
                row_count = -1
        logged = log.get(source, {})
        rows.append(
            {
                "source": source,
                "cache_file": str(path),
                "cached": "yes" if exists else "no",
                "rows": row_count,
                "refreshed_at": logged.get("refreshed_at", ""),
                "status": logged.get("status", "not cached"),
            }
        )
    return rows


def load_soc_to_cip(path: Path = SOC_TO_CIP_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def _as_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _overlay_by_key(
    base: pd.DataFrame,
    overlay: pd.DataFrame,
    key: str,
    columns: set[str],
    source_name: str,
) -> tuple[pd.DataFrame, int]:
    if overlay.empty or key not in overlay.columns:
        return base, 0
    usable_columns = [column for column in columns if column in overlay.columns and column in base.columns]
    if not usable_columns:
        return base, 0
    result = base.copy()
    overlay = overlay[[key, *usable_columns]].drop_duplicates(key)
    overlay = _as_numeric(overlay, usable_columns)
    result = result.merge(overlay, on=key, how="left", suffixes=("", f"_{source_name}"))
    matched = result[f"{usable_columns[0]}_{source_name}"].notna().sum()
    for column in usable_columns:
        enriched_column = f"{column}_{source_name}"
        result[column] = result[enriched_column].combine_first(result[column])
        result = result.drop(columns=[enriched_column])
    return result, int(matched)


def normalize_scorecard_programs(payload: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(flatten_college_scorecard_programs(payload))


def aggregate_scorecard_by_soc(scorecard_programs: pd.DataFrame, soc_to_cip: pd.DataFrame) -> pd.DataFrame:
    if scorecard_programs.empty:
        return pd.DataFrame()
    programs = scorecard_programs.copy()
    programs["cip_code"] = programs["cip_code"].astype(str).str.strip()
    crosswalk = soc_to_cip.copy()
    crosswalk["cip_code"] = crosswalk["cip_code"].astype(str).str.strip()
    merged = programs.merge(crosswalk[["soc_code", "cip_code", "fit_weight"]], on="cip_code", how="inner")
    if merged.empty:
        return pd.DataFrame()
    for column in ["tuition_in_state", "tuition_out_of_state", "median_debt", "completion_rate", "program_earnings"]:
        if column in merged.columns:
            merged[column] = pd.to_numeric(merged[column], errors="coerce")
    grouped = (
        merged.groupby("soc_code", as_index=False)
        .agg(
            tuition_in_state=("tuition_in_state", "median"),
            median_debt=("median_debt", "median"),
            completion_rate=("completion_rate", "median"),
            matched_programs=("cip_code", "nunique"),
        )
        .fillna({"matched_programs": 0})
    )
    grouped["training_cost"] = (
        grouped["tuition_in_state"].fillna(0) * 4 + grouped["median_debt"].fillna(0) * 0.25
    ).round(0)
    completion_rate = grouped["completion_rate"].fillna(grouped["completion_rate"].median())
    if completion_rate.max(skipna=True) <= 1:
        completion_rate = completion_rate * 100
    grouped["credential_risk"] = (100 - completion_rate).clip(0, 100).round(1)
    return grouped[["soc_code", "training_cost", "credential_risk", "matched_programs"]]


def normalize_census_state_context(payload: list[list[str]]) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    header, *rows = payload
    frame = pd.DataFrame(rows, columns=header)
    rename_map = {
        "NAME": "state_name",
        "state": "state_fips",
        "DP03_0062E": "median_household_income",
        "DP04_0134E": "median_gross_rent",
        "DP03_0002PE": "labor_force_participation",
        "DP02_0068PE": "bachelors_or_higher",
    }
    frame = frame.rename(columns={key: value for key, value in rename_map.items() if key in frame.columns})
    for column in ["median_household_income", "median_gross_rent", "labor_force_participation", "bachelors_or_higher"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def normalize_bea_rpp(payload: dict[str, Any]) -> pd.DataFrame:
    data = payload.get("BEAAPI", {}).get("Results", {}).get("Data", [])
    frame = pd.DataFrame(data)
    if frame.empty:
        return frame
    rename_map = {
        "GeoName": "state_name",
        "GeoFips": "state_fips",
        "TimePeriod": "year",
        "DataValue": "regional_price_parity",
    }
    frame = frame.rename(columns={key: value for key, value in rename_map.items() if key in frame.columns})
    if "regional_price_parity" in frame.columns:
        frame["regional_price_parity"] = (
            frame["regional_price_parity"].astype(str).str.replace(",", "", regex=False)
        )
        frame["regional_price_parity"] = pd.to_numeric(frame["regional_price_parity"], errors="coerce")
    return frame


def apply_cached_enrichment(
    careers: pd.DataFrame,
    state_context: pd.DataFrame,
    cache_dir: Path = CACHE_DIR,
) -> EnrichmentResult:
    enriched_careers = careers.copy()
    enriched_states = state_context.copy()
    applied: dict[str, int] = {}

    onet = read_cache("onet", cache_dir)
    enriched_careers, applied["onet_rows_matched"] = _overlay_by_key(
        enriched_careers, onet, "soc_code", CAREER_OVERLAY_COLUMNS, "onet"
    )

    scorecard = read_cache("scorecard", cache_dir)
    if not scorecard.empty:
        scorecard_by_soc = aggregate_scorecard_by_soc(scorecard, load_soc_to_cip())
        enriched_careers, applied["scorecard_rows_matched"] = _overlay_by_key(
            enriched_careers, scorecard_by_soc, "soc_code", CAREER_OVERLAY_COLUMNS, "scorecard"
        )
    else:
        applied["scorecard_rows_matched"] = 0

    census = read_cache("census", cache_dir)
    if not census.empty and "state_name" in census.columns:
        census_overlay = census.copy()
        if "median_household_income" in census_overlay.columns:
            income = pd.to_numeric(census_overlay["median_household_income"], errors="coerce")
            census_overlay["wage_index"] = income / income.median()
        if "labor_force_participation" in census_overlay.columns:
            census_overlay["opportunity_index"] = pd.to_numeric(
                census_overlay["labor_force_participation"], errors="coerce"
            )
        enriched_states, applied["census_rows_matched"] = _overlay_by_key(
            enriched_states, census_overlay, "state_name", STATE_OVERLAY_COLUMNS, "census"
        )
    else:
        applied["census_rows_matched"] = 0

    bea = read_cache("bea", cache_dir)
    if not bea.empty and "state_name" in bea.columns:
        enriched_states, applied["bea_rows_matched"] = _overlay_by_key(
            enriched_states, bea, "state_name", {"regional_price_parity"}, "bea"
        )
    else:
        applied["bea_rows_matched"] = 0

    career_source_hits = sum(1 for key in ["onet_rows_matched", "scorecard_rows_matched"] if applied[key] > 0)
    if career_source_hits:
        enriched_careers["confidence"] = (enriched_careers["confidence"] + career_source_hits * 3).clip(0, 100)
        enriched_careers["source_coverage"] = (enriched_careers["source_coverage"] + career_source_hits * 4).clip(0, 100)

    metadata = {
        "enrichment_applied": any(value > 0 for value in applied.values()),
        **applied,
        "cache_status": cache_status_rows(cache_dir),
    }
    return EnrichmentResult(enriched_careers, enriched_states, metadata)

