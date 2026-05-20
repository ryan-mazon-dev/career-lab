from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"


@dataclass(frozen=True)
class CredentialSpec:
    key: str
    label: str
    required_for: tuple[str, ...] = ()
    optional: bool = False
    deferred: bool = False


OFFICIAL_CREDENTIALS: tuple[CredentialSpec, ...] = (
    CredentialSpec("ONET_API_KEY", "O*NET Web Services v2", ("onet",)),
    CredentialSpec("COLLEGE_SCORECARD_API_KEY", "College Scorecard", ("scorecard",)),
    CredentialSpec("BEA_API_KEY", "BEA Regional Price Parities", ("bea",)),
    CredentialSpec("CENSUS_API_KEY", "Census ACS", ("census",), optional=True),
    CredentialSpec("BLS_API_KEY", "BLS Public Data API", ("bls",), optional=True),
)

DEFERRED_CREDENTIALS: tuple[CredentialSpec, ...] = (
    CredentialSpec("USAJOBS_EMAIL", "USAJobs user-agent email", ("usajobs",), deferred=True),
    CredentialSpec("USAJOBS_API_KEY", "USAJobs API key", ("usajobs",), deferred=True),
    CredentialSpec("ADZUNA_APP_ID", "Adzuna app id", ("adzuna",), deferred=True),
    CredentialSpec("ADZUNA_APP_KEY", "Adzuna app key", ("adzuna",), deferred=True),
)

ALL_CREDENTIALS = OFFICIAL_CREDENTIALS + DEFERRED_CREDENTIALS


def redact_secret(value: str | None) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "***"
    return f"{value[:3]}...{value[-4:]}"


@dataclass(frozen=True)
class ApiSettings:
    values: dict[str, str]
    env_path: Path = ENV_PATH

    @classmethod
    def from_env(cls, env_path: Path = ENV_PATH) -> "ApiSettings":
        load_dotenv(env_path, override=False)
        values = {spec.key: os.getenv(spec.key, "").strip() for spec in ALL_CREDENTIALS}
        return cls(values=values, env_path=env_path)

    def get(self, key: str) -> str:
        return self.values.get(key, "")

    def has(self, key: str) -> bool:
        return bool(self.get(key))

    def has_source(self, source: str) -> bool:
        required = [spec.key for spec in OFFICIAL_CREDENTIALS if source in spec.required_for and not spec.optional]
        return all(self.has(key) for key in required)

    def missing_for(self, source: str) -> list[str]:
        return [
            spec.key
            for spec in OFFICIAL_CREDENTIALS
            if source in spec.required_for and not spec.optional and not self.has(spec.key)
        ]

    def require_source(self, source: str) -> None:
        missing = self.missing_for(source)
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(f"Missing required environment variable(s) for {source}: {joined}")

    def redacted(self, key: str) -> str:
        return redact_secret(self.get(key))

    def status_rows(self, specs: Iterable[CredentialSpec] = ALL_CREDENTIALS) -> list[dict[str, str]]:
        rows = []
        for spec in specs:
            configured = self.has(spec.key)
            if spec.deferred:
                status = "deferred" if not configured else "configured"
            elif spec.optional:
                status = "optional configured" if configured else "optional"
            else:
                status = "configured" if configured else "missing"
            rows.append(
                {
                    "key": spec.key,
                    "label": spec.label,
                    "status": status,
                    "value": self.redacted(spec.key),
                }
            )
        return rows


def dotenv_template() -> str:
    lines = [
        "# Career Fit Lab local API credentials.",
        "# Fill values locally; .env is ignored by git.",
        "# O*NET Web Services v2 uses an X-API-Key header.",
        "ONET_API_KEY=",
        "COLLEGE_SCORECARD_API_KEY=",
        "BEA_API_KEY=",
        "",
        "# Optional official APIs.",
        "CENSUS_API_KEY=",
        "BLS_API_KEY=",
        "",
        "# Deferred live-demand adapters.",
        "USAJOBS_EMAIL=",
        "USAJOBS_API_KEY=",
        "ADZUNA_APP_ID=",
        "ADZUNA_APP_KEY=",
        "",
    ]
    return "\n".join(lines)


def ensure_env_file(env_path: Path = ENV_PATH) -> bool:
    if env_path.exists():
        return False
    env_path.write_text(dotenv_template())
    return True

