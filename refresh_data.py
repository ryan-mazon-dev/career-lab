from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from career_fit_lab.adapters import (
    fetch_bea_dataset_list,
    fetch_bea_regional_price_parities,
    fetch_bls_timeseries,
    fetch_census_acs_profile,
    fetch_college_scorecard_programs,
    fetch_onet_occupation,
    source_status_rows,
)
from career_fit_lab.data_loader import load_seed_bundle
from career_fit_lab.enrichment import (
    aggregate_scorecard_by_soc,
    cache_status_rows,
    load_soc_to_cip,
    normalize_bea_rpp,
    normalize_census_state_context,
    normalize_scorecard_programs,
    update_refresh_log,
    write_cache,
)
from career_fit_lab.settings import ApiSettings, ensure_env_file


OFFICIAL_SOURCES = ("onet", "scorecard", "census", "bea", "bls")


def print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _extract_named_scores(items: Any) -> dict[str, float]:
    scores: dict[str, float] = {}
    if isinstance(items, dict):
        iterable = items.values()
    elif isinstance(items, list):
        iterable = items
    else:
        iterable = []
    for item in iterable:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("title") or item.get("element_name") or "").lower()
        value = item.get("score") or item.get("value") or item.get("data_value")
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        scores[name] = numeric
    return scores


def normalize_onet_occupation(soc_code: str, payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary", payload)
    work_context = _extract_named_scores(summary.get("work_context") or payload.get("work_context"))
    skills = _extract_named_scores(summary.get("skills") or payload.get("skills"))
    interests = _extract_named_scores(summary.get("interests") or payload.get("interests"))
    work_styles = _extract_named_scores(summary.get("work_styles") or payload.get("work_styles"))

    analytical = max(
        skills.get("critical thinking", 0),
        skills.get("complex problem solving", 0),
        skills.get("mathematics", 0),
        skills.get("systems analysis", 0),
    )
    creativity = max(work_styles.get("innovation", 0), interests.get("artistic", 0))
    social = max(skills.get("social perceptiveness", 0), skills.get("speaking", 0), interests.get("social", 0))
    physical = max(
        work_context.get("spend time standing", 0),
        work_context.get("physical proximity", 0),
        work_context.get("exposed to hazardous conditions", 0),
    )
    stress = max(work_context.get("stress tolerance", 0), work_styles.get("stress tolerance", 0))

    def scale(value: float, fallback: float) -> float:
        if not value:
            return fallback
        if value <= 7:
            return min(100.0, value / 7.0 * 100.0)
        return min(100.0, value)

    return {
        "soc_code": soc_code,
        "onet_soc_code": payload.get("code") or summary.get("code"),
        "onet_title": payload.get("title") or summary.get("title"),
        "analytical_depth": round(scale(analytical, 0), 1) if analytical else None,
        "creativity": round(scale(creativity, 0), 1) if creativity else None,
        "social_intensity": round(scale(social, 0), 1) if social else None,
        "physical_demands": round(scale(physical, 0), 1) if physical else None,
        "stress": round(scale(stress, 0), 1) if stress else None,
        "source": "onet",
    }


def flatten_bls_timeseries(payload: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for series in payload.get("Results", {}).get("series", []):
        series_id = series.get("seriesID", "")
        for point in series.get("data", []):
            rows.append(
                {
                    "series_id": series_id,
                    "year": point.get("year"),
                    "period": point.get("period"),
                    "period_name": point.get("periodName"),
                    "value": point.get("value"),
                    "latest": point.get("latest"),
                }
            )
    return pd.DataFrame(rows)


def refresh_onet(settings: ApiSettings, dry_run: bool, limit: int) -> dict[str, Any]:
    settings.require_source("onet")
    careers = load_seed_bundle().careers.head(limit)
    rows = []
    for career in careers.to_dict("records"):
        payload = fetch_onet_occupation(career["soc_code"], settings=settings)
        rows.append(normalize_onet_occupation(career["soc_code"], payload))
        if dry_run:
            break
    frame = pd.DataFrame(rows)
    if not dry_run:
        write_cache("onet", frame)
    return {"source": "onet", "rows": len(frame), "dry_run": dry_run}


def refresh_scorecard(settings: ApiSettings, dry_run: bool, limit: int) -> dict[str, Any]:
    settings.require_source("scorecard")
    crosswalk = load_soc_to_cip()
    cip_codes = sorted(crosswalk["cip_code"].astype(str).unique().tolist())[:limit]
    payload = fetch_college_scorecard_programs(
        cip_codes=cip_codes,
        per_page=5 if dry_run else 100,
        page=0,
        settings=settings,
    )
    frame = normalize_scorecard_programs(payload)
    if not dry_run:
        write_cache("scorecard", frame)
    return {
        "source": "scorecard",
        "rows": len(frame),
        "matched_soc_rows": len(aggregate_scorecard_by_soc(frame, crosswalk)) if not frame.empty else 0,
        "dry_run": dry_run,
    }


def refresh_census(settings: ApiSettings, dry_run: bool) -> dict[str, Any]:
    payload = fetch_census_acs_profile(
        ["DP03_0062E", "DP04_0134E", "DP03_0002PE", "DP02_0068PE"],
        year=2024,
        settings=settings,
    )
    frame = normalize_census_state_context(payload)
    if dry_run:
        frame = frame.head(5)
    else:
        write_cache("census", frame)
    return {"source": "census", "rows": len(frame), "dry_run": dry_run}


def refresh_bea(settings: ApiSettings, dry_run: bool) -> dict[str, Any]:
    settings.require_source("bea")
    payload = fetch_bea_dataset_list(settings=settings) if dry_run else fetch_bea_regional_price_parities(settings=settings)
    frame = pd.DataFrame([payload]) if dry_run else normalize_bea_rpp(payload)
    if not dry_run:
        write_cache("bea", frame)
    return {"source": "bea", "rows": len(frame), "dry_run": dry_run}


def refresh_bls(settings: ApiSettings, dry_run: bool) -> dict[str, Any]:
    payload = fetch_bls_timeseries(["LNS14000000"], 2024, 2025, settings=settings)
    frame = flatten_bls_timeseries(payload)
    if not dry_run:
        write_cache("bls", frame)
    return {"source": "bls", "rows": len(frame), "dry_run": dry_run}


def refresh_source(source: str, settings: ApiSettings, dry_run: bool, limit: int) -> dict[str, Any]:
    try:
        if source == "onet":
            return refresh_onet(settings, dry_run, limit)
        if source == "scorecard":
            return refresh_scorecard(settings, dry_run, limit)
        if source == "census":
            return refresh_census(settings, dry_run)
        if source == "bea":
            return refresh_bea(settings, dry_run)
        if source == "bls":
            return refresh_bls(settings, dry_run)
        raise ValueError(f"Unknown source: {source}")
    except Exception as exc:
        if not dry_run:
            update_refresh_log(source, 0, "error", str(exc))
        return {"source": source, "rows": 0, "status": "error", "error": str(exc), "dry_run": dry_run}


def status_payload(settings: ApiSettings) -> dict[str, Any]:
    return {
        "credentials": settings.status_rows(),
        "sources": source_status_rows(settings),
        "caches": cache_status_rows(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh Career Fit Lab official data caches.")
    parser.add_argument("--status", action="store_true", help="Print credential and cache status.")
    parser.add_argument("--init-env", action="store_true", help="Create .env placeholders if missing.")
    parser.add_argument("--source", choices=OFFICIAL_SOURCES)
    parser.add_argument("--all-official", action="store_true", help="Refresh all official-source caches.")
    parser.add_argument("--dry-run", action="store_true", help="Fetch one small sample and do not write caches.")
    parser.add_argument("--limit", type=int, default=5, help="Maximum O*NET occupations or CIP groups to fetch.")
    args = parser.parse_args()

    created_env = ensure_env_file() if args.init_env else False
    settings = ApiSettings.from_env()

    if args.status or (not args.source and not args.all_official):
        payload = status_payload(settings)
        payload["env_created"] = created_env
        print_json(payload)
        return 0

    sources = OFFICIAL_SOURCES if args.all_official else (args.source,)
    results = [refresh_source(source, settings, args.dry_run, args.limit) for source in sources if source]
    print_json({"results": results})
    return 1 if any(result.get("status") == "error" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())

