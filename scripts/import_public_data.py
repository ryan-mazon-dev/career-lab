from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from career_fit_lab.adapters import (
    fetch_bea_regional_price_parities,
    fetch_bls_timeseries,
    fetch_census_acs_profile,
    fetch_college_scorecard_programs,
    fetch_onet_occupation,
    source_status_rows,
)
from career_fit_lab.settings import ApiSettings


def main() -> None:
    parser = argparse.ArgumentParser(description="Exercise Career Fit Lab public-data adapters.")
    parser.add_argument(
        "--source",
        choices=["status", "bls", "onet", "scorecard", "census", "bea"],
        default="status",
    )
    parser.add_argument("--soc-code", default="15-2051")
    parser.add_argument("--series-id", default="LNS14000000")
    parser.add_argument("--year", type=int, default=date.today().year - 1)
    args = parser.parse_args()
    settings = ApiSettings.from_env()

    if args.source == "status":
        payload = source_status_rows(settings)
    elif args.source == "bls":
        payload = fetch_bls_timeseries([args.series_id], args.year - 2, args.year, settings=settings)
    elif args.source == "onet":
        payload = fetch_onet_occupation(args.soc_code, settings=settings)
    elif args.source == "scorecard":
        payload = fetch_college_scorecard_programs(per_page=5, settings=settings)
    elif args.source == "census":
        payload = fetch_census_acs_profile(["DP03_0062E"], year=args.year, settings=settings)
    else:
        payload = fetch_bea_regional_price_parities(year=args.year, settings=settings)

    print(json.dumps(payload, indent=2)[:8000])


if __name__ == "__main__":
    main()
