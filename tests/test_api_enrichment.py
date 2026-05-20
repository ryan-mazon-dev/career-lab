from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd

from career_fit_lab import adapters
from career_fit_lab.data_loader import load_seed_bundle
from career_fit_lab.enrichment import apply_cached_enrichment, write_cache
from career_fit_lab.settings import ApiSettings, redact_secret


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_redaction_does_not_expose_full_secret():
    assert redact_secret("") == ""
    assert redact_secret("short") == "***"
    assert redact_secret("abc123456789") == "abc...6789"


def test_onet_v2_uses_api_key_header(monkeypatch):
    calls = {}
    monkeypatch.setenv("ONET_API_KEY", "super-secret-onet-key")

    def fake_get(url, params=None, headers=None, timeout=30):
        calls["url"] = url
        calls["params"] = params
        calls["headers"] = headers
        return FakeResponse({"code": "15-2051.00", "title": "Data Scientists"})

    monkeypatch.setattr(adapters.requests, "get", fake_get)
    payload = adapters.fetch_onet_occupation("15-2051", settings=ApiSettings.from_env())

    assert payload["code"] == "15-2051.00"
    assert calls["url"].endswith("/online/occupations/15-2051.00/summary/")
    assert calls["headers"]["X-API-Key"] == "super-secret-onet-key"
    assert not calls["params"]


def test_scorecard_uses_key_fields_and_nested_params(monkeypatch):
    calls = {}
    monkeypatch.setenv("COLLEGE_SCORECARD_API_KEY", "scorecard-key")

    def fake_get(url, params=None, headers=None, timeout=30):
        calls["url"] = url
        calls["params"] = params
        return FakeResponse({"results": [], "metadata": {"total": 0}})

    monkeypatch.setattr(adapters.requests, "get", fake_get)
    adapters.fetch_college_scorecard_programs(
        cip_codes=["30.70"],
        per_page=10,
        settings=ApiSettings.from_env(),
    )

    assert calls["url"].endswith("/v1/schools")
    assert calls["params"]["api_key"] == "scorecard-key"
    assert calls["params"]["per_page"] == 10
    assert calls["params"]["keys_nested"] == "true"
    assert "latest.programs.cip_4_digit" in calls["params"]["fields"]
    assert calls["params"]["latest.programs.cip_4_digit.code"] == "30.70"


def test_census_works_without_api_key(monkeypatch):
    calls = {}
    monkeypatch.delenv("CENSUS_API_KEY", raising=False)

    def fake_get(url, params=None, headers=None, timeout=30):
        calls["params"] = params
        return FakeResponse([["NAME", "DP03_0062E", "state"], ["North Carolina", "62000", "37"]])

    monkeypatch.setattr(adapters.requests, "get", fake_get)
    payload = adapters.fetch_census_acs_profile(["DP03_0062E"], settings=ApiSettings.from_env())

    assert payload[1][0] == "North Carolina"
    assert "key" not in calls["params"]


def test_bea_uses_userid_parameter(monkeypatch):
    calls = {}
    monkeypatch.setenv("BEA_API_KEY", "bea-key")

    def fake_get(url, params=None, headers=None, timeout=30):
        calls["params"] = params
        return FakeResponse({"BEAAPI": {"Results": {"Data": []}}})

    monkeypatch.setattr(adapters.requests, "get", fake_get)
    adapters.fetch_bea_regional_price_parities(settings=ApiSettings.from_env())

    assert calls["params"]["UserID"] == "bea-key"
    assert calls["params"]["datasetname"] == "Regional"
    assert calls["params"]["TableName"] == "SARPP"


def test_cached_enrichment_overlays_known_fields(tmp_path):
    bundle = load_seed_bundle()
    write_cache(
        "onet",
        pd.DataFrame(
            [
                {
                    "soc_code": "15-2051",
                    "analytical_depth": 99,
                    "creativity": 77,
                }
            ]
        ),
        cache_dir=tmp_path,
    )
    write_cache(
        "scorecard",
        pd.DataFrame(
            [
                {
                    "cip_code": "30.70",
                    "cip_title": "Data Science",
                    "tuition_in_state": 12000,
                    "median_debt": 20000,
                    "completion_rate": 0.8,
                }
            ]
        ),
        cache_dir=tmp_path,
    )

    result = apply_cached_enrichment(bundle.careers, bundle.state_context, cache_dir=tmp_path)
    data_scientist = result.careers[result.careers["soc_code"] == "15-2051"].iloc[0]

    assert data_scientist["analytical_depth"] == 99
    assert data_scientist["training_cost"] == 53000
    assert data_scientist["credential_risk"] == 20
    assert result.metadata["enrichment_applied"] is True


def test_refresh_cli_status_and_missing_key_are_redacted():
    env = os.environ.copy()
    env.pop("ONET_API_KEY", None)
    status = subprocess.run(
        [sys.executable, "refresh_data.py", "--status"],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "ONET_API_KEY" in status.stdout
    assert "super-secret" not in status.stdout

    dry_run = subprocess.run(
        [sys.executable, "refresh_data.py", "--source", "onet", "--dry-run"],
        cwd=os.getcwd(),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert dry_run.returncode == 1
    assert "ONET_API_KEY" in dry_run.stdout
    assert "super-secret" not in dry_run.stdout

