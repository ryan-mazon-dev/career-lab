# Career Fit Lab

A local decision lab for comparing U.S. careers with both labor-market data and personal-fit preferences. It runs as a Streamlit app and uses a seed SOC/O*NET-style cache so the dashboard works immediately, then exposes adapters for official data refreshes.

## What It Does

- Ranks careers with a hybrid score across personal fit, compensation, outlook, education ROI, location fit, live demand, and confidence.
- Lets you tune personal targets and importance for autonomy, creativity, analytical depth, social intensity, stress, work-life balance, learning appetite, physical demands, environment, and mission alignment.
- Applies hard constraints before ranking, including salary, education time, training cost, stress, physical demands, remote fit, and location scope.
- Maps custom job-title searches to the nearest standardized career rows.
- Visualizes tradeoffs through an opportunity frontier, career similarity map, score decomposition, location heatmap, education ROI chart, sensitivity analysis, and Pareto explorer.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app is local-first. No API keys are required for the seed dashboard.

## Optional Live Data Keys

Copy `.env.example` to `.env`, or use the already-created local `.env`, and fill any keys you want to use. Do not commit `.env`.

```bash
python refresh_data.py --status
```

Official enrichment keys:

- `ONET_API_KEY`: required for O*NET Web Services v2 enrichment. Requests use the `X-API-Key` header.
- `COLLEGE_SCORECARD_API_KEY`: required for College Scorecard institution/program economics.
- `BEA_API_KEY`: required for BEA Regional Price Parities.
- `CENSUS_API_KEY`: optional for Census ACS; small keyless requests can work, but a key is better for refreshes.
- `BLS_API_KEY`: optional for BLS Public Data API time-series calls.

Deferred live-demand keys:

- `USAJOBS_EMAIL`, `USAJOBS_API_KEY`
- `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`

The app includes adapters for:

- BLS OEWS and Employment Projections source pages
- BLS Public Data API
- O*NET Web Services
- College Scorecard
- Census ACS
- BEA Regional Price Parities
- USAJobs and Adzuna as optional live-demand signals

Adapter smoke checks:

```bash
python refresh_data.py --status
python refresh_data.py --source onet --dry-run
python refresh_data.py --source scorecard --dry-run
python refresh_data.py --source census --dry-run
python refresh_data.py --source bea --dry-run
python refresh_data.py --all-official
```

Refreshes write normalized cache tables to `data/cache/`, which is ignored by git. The app loads seed data first, then overlays cached official data when present.

## Project Structure

- `app.py`: Streamlit dashboard and visualizations.
- `career_fit_lab/scoring.py`: scoring, constraints, location model, search, embeddings, sensitivity, and Pareto logic.
- `career_fit_lab/data_loader.py`: seed-data validation and DuckDB table creation.
- `career_fit_lab/adapters.py`: official data-source API clients.
- `career_fit_lab/enrichment.py`: cache normalization, cache status, and seed-plus-enrichment merge logic.
- `career_fit_lab/settings.py`: `.env` loading, credential validation, and secret redaction.
- `refresh_data.py`: official-source refresh CLI.
- `data/seed_careers.csv`: starter occupation cache.
- `data/state_context.csv`: starter state context for location scoring.
- `data/soc_to_cip.csv`: starter SOC-to-CIP crosswalk for education economics matching.
- `tests/test_scoring.py`: unit tests for scoring, filtering, location adjustment, search, and sensitivity.
- `tests/test_api_enrichment.py`: mocked adapter, cache, redaction, and CLI tests.

## Data Note

The bundled career rows are a starter analytical cache with SOC-style occupations and plausible current labor-market values. Treat them as a working scaffold. For high-stakes decisions, refresh the cache from official BLS, O*NET, College Scorecard, Census, and BEA sources and preserve source timestamps.
