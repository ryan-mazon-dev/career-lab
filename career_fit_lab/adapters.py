from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

from career_fit_lab.settings import ApiSettings


@dataclass(frozen=True)
class SourceAdapter:
    name: str
    purpose: str
    url: str
    env_vars: tuple[str, ...] = ()
    refresh_mode: str = "manual"
    optional_env: bool = False
    deferred: bool = False

    def configured(self, settings: ApiSettings | None = None) -> bool:
        settings = settings or ApiSettings.from_env()
        if not self.env_vars:
            return True
        if self.optional_env:
            return True
        return all(settings.has(key) for key in self.env_vars)


OFFICIAL_SOURCES: tuple[SourceAdapter, ...] = (
    SourceAdapter(
        name="BLS OEWS",
        purpose="Occupation wages and employment by SOC code",
        url="https://www.bls.gov/oes/tables.htm",
        refresh_mode="download tables",
    ),
    SourceAdapter(
        name="BLS Employment Projections",
        purpose="Projected growth openings education and training",
        url="https://www.bls.gov/emp/data/occupational-data.htm",
        refresh_mode="download matrix",
    ),
    SourceAdapter(
        name="BLS Public Data API",
        purpose="Optional live time series for labor signals",
        url="https://api.bls.gov/publicAPI/v2/timeseries/data/",
        env_vars=("BLS_API_KEY",),
        refresh_mode="api",
        optional_env=True,
    ),
    SourceAdapter(
        name="O*NET Web Services",
        purpose="Skills tasks interests and work context",
        url="https://api-v2.onetcenter.org/",
        env_vars=("ONET_API_KEY",),
        refresh_mode="api",
    ),
    SourceAdapter(
        name="College Scorecard",
        purpose="Programs costs graduation and education economics",
        url="https://api.data.gov/ed/collegescorecard/v1/schools",
        env_vars=("COLLEGE_SCORECARD_API_KEY",),
        refresh_mode="api",
    ),
    SourceAdapter(
        name="Census ACS",
        purpose="Metro and state social economic context",
        url="https://api.census.gov/data.html",
        env_vars=("CENSUS_API_KEY",),
        refresh_mode="api",
        optional_env=True,
    ),
    SourceAdapter(
        name="BEA Regional Price Parities",
        purpose="Cost-of-living adjustment by state and metro",
        url="https://apps.bea.gov/api/data/",
        env_vars=("BEA_API_KEY",),
        refresh_mode="api",
    ),
    SourceAdapter(
        name="USAJobs",
        purpose="Optional public-sector live demand signal",
        url="https://developer.usajobs.gov/API-Reference",
        env_vars=("USAJOBS_EMAIL", "USAJOBS_API_KEY"),
        refresh_mode="deferred",
        deferred=True,
    ),
    SourceAdapter(
        name="Adzuna",
        purpose="Optional private job posting demand signal",
        url="https://developer.adzuna.com/",
        env_vars=("ADZUNA_APP_ID", "ADZUNA_APP_KEY"),
        refresh_mode="deferred",
        deferred=True,
    ),
)


ONET_BASE_URL = "https://api-v2.onetcenter.org"
COLLEGE_SCORECARD_URL = "https://api.data.gov/ed/collegescorecard/v1/schools"
BEA_URL = "https://apps.bea.gov/api/data/"
BLS_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"


def source_status_rows(settings: ApiSettings | None = None) -> list[dict[str, str]]:
    settings = settings or ApiSettings.from_env()
    rows = []
    for source in OFFICIAL_SOURCES:
        if not source.env_vars:
            status = "ready"
        elif source.deferred:
            status = "deferred configured" if source.configured(settings) else "deferred"
        elif source.optional_env:
            status = "configured" if any(settings.has(key) for key in source.env_vars) else "optional"
        elif source.configured(settings):
            status = "configured"
        else:
            status = "needs env vars"
        rows.append(
            {
                "source": source.name,
                "purpose": source.purpose,
                "refresh": source.refresh_mode,
                "status": status,
                "url": source.url,
                "env_vars": ", ".join(source.env_vars) if source.env_vars else "none",
                "redacted_values": ", ".join(settings.redacted(key) for key in source.env_vars),
            }
        )
    return rows


def _request_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    if json_body is None:
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
    else:
        response = requests.post(url, json=json_body, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.json()


def to_onet_soc_code(soc_code: str) -> str:
    code = str(soc_code).strip()
    if "." not in code:
        return f"{code}.00"
    return code


def fetch_bls_timeseries(
    series_ids: list[str],
    start_year: int,
    end_year: int,
    settings: ApiSettings | None = None,
) -> dict[str, Any]:
    settings = settings or ApiSettings.from_env()
    body: dict[str, Any] = {
        "seriesid": series_ids,
        "startyear": str(start_year),
        "endyear": str(end_year),
    }
    api_key = settings.get("BLS_API_KEY")
    if api_key:
        body["registrationkey"] = api_key
    return _request_json(BLS_URL, json_body=body, headers={"Content-Type": "application/json"})


def fetch_onet_occupation(
    soc_code: str,
    settings: ApiSettings | None = None,
) -> dict[str, Any]:
    settings = settings or ApiSettings.from_env()
    settings.require_source("onet")
    onet_soc = to_onet_soc_code(soc_code)
    url = f"{ONET_BASE_URL}/online/occupations/{onet_soc}/summary/"
    return _request_json(
        url,
        headers={"Accept": "application/json", "X-API-Key": settings.get("ONET_API_KEY")},
    )


def fetch_onet_report_section(
    soc_code: str,
    section: str,
    report_type: str = "summary",
    settings: ApiSettings | None = None,
) -> dict[str, Any]:
    settings = settings or ApiSettings.from_env()
    settings.require_source("onet")
    onet_soc = to_onet_soc_code(soc_code)
    safe_section = section.strip().strip("/")
    safe_report_type = report_type.strip().strip("/")
    url = f"{ONET_BASE_URL}/online/occupations/{onet_soc}/{safe_report_type}/{safe_section}"
    return _request_json(
        url,
        headers={"Accept": "application/json", "X-API-Key": settings.get("ONET_API_KEY")},
    )


def fetch_college_scorecard_programs(
    fields: list[str] | None = None,
    per_page: int = 100,
    page: int = 0,
    cip_codes: list[str] | None = None,
    settings: ApiSettings | None = None,
) -> dict[str, Any]:
    settings = settings or ApiSettings.from_env()
    settings.require_source("scorecard")
    params = {
        "api_key": settings.get("COLLEGE_SCORECARD_API_KEY"),
        "per_page": per_page,
        "page": page,
        "keys_nested": "true",
        "fields": ",".join(
            fields
            or [
                "id",
                "school.name",
                "school.state",
                "latest.cost.tuition.in_state",
                "latest.cost.tuition.out_of_state",
                "latest.completion.completion_rate_4yr_150nt",
                "latest.completion.rate",
                "latest.aid.median_debt.completers.overall",
                "latest.programs.cip_4_digit",
            ]
        ),
    }
    if cip_codes:
        params["latest.programs.cip_4_digit.code"] = ",".join(cip_codes)
    return _request_json(COLLEGE_SCORECARD_URL, params=params)


def fetch_census_acs_profile(
    variables: list[str],
    year: int = 2024,
    geography: str = "state:*",
    settings: ApiSettings | None = None,
) -> list[list[str]]:
    settings = settings or ApiSettings.from_env()
    params = {"get": ",".join(["NAME", *variables]), "for": geography}
    api_key = settings.get("CENSUS_API_KEY")
    if api_key:
        params["key"] = api_key
    url = f"https://api.census.gov/data/{year}/acs/acs5/profile"
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_bea_dataset_list(settings: ApiSettings | None = None) -> dict[str, Any]:
    settings = settings or ApiSettings.from_env()
    settings.require_source("bea")
    return _request_json(
        BEA_URL,
        params={
            "UserID": settings.get("BEA_API_KEY"),
            "method": "GETDATASETLIST",
            "ResultFormat": "JSON",
        },
    )


def fetch_bea_regional_price_parities(
    year: int = 2024,
    settings: ApiSettings | None = None,
) -> dict[str, Any]:
    settings = settings or ApiSettings.from_env()
    settings.require_source("bea")
    params = {
        "UserID": settings.get("BEA_API_KEY"),
        "method": "GetData",
        "datasetname": "Regional",
        "TableName": "SARPP",
        "LineCode": 1,
        "GeoFips": "STATE",
        "Year": year,
        "ResultFormat": "JSON",
    }
    return _request_json(BEA_URL, params=params)


def flatten_college_scorecard_programs(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for school in payload.get("results", []):
        school_id = school.get("id")
        school_obj = school.get("school", {})
        latest = school.get("latest", {})
        cost = latest.get("cost", {})
        aid = latest.get("aid", {})
        completion = latest.get("completion", {})
        programs = latest.get("programs", {}).get("cip_4_digit", [])
        if isinstance(programs, dict):
            programs = [programs]
        for program in programs or []:
            earnings = program.get("earnings", {})
            debt = program.get("debt", {})
            rows.append(
                {
                    "cip_code": str(program.get("code", "")).strip(),
                    "cip_title": program.get("title", ""),
                    "credential_level": program.get("credential", {}).get("level")
                    or program.get("credential_level"),
                    "school_id": school_id,
                    "school_name": school_obj.get("name", ""),
                    "school_state": school_obj.get("state", ""),
                    "tuition_in_state": cost.get("tuition", {}).get("in_state"),
                    "tuition_out_of_state": cost.get("tuition", {}).get("out_of_state"),
                    "median_debt": aid.get("median_debt", {}).get("completers", {}).get("overall")
                    or debt.get("median_debt"),
                    "completion_rate": completion.get("rate")
                    or completion.get("completion_rate_4yr_150nt"),
                    "program_earnings": earnings.get("median_earnings"),
                }
            )
    return rows
