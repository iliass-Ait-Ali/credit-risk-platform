# Contributing

The supported code is V2: `src/credit_risk/`, `api/`, `database/`, `app/`,
`scripts/`, and `tests/`. `legacy_v0/` is immutable historical evidence.

## Local checks

```bash
uv sync --all-extras
uv run ruff check src/credit_risk api database scripts tests
uv run mypy
uv run pytest tests/unit tests/integration -m "not slow"
uv run pytest --cov --cov-report=term-missing
```

Run the supported demo with `docker compose up --build`. All decision inputs
must be synthetic. Never commit raw Home Credit files, generated feature stores,
credentials, local databases, MLflow state, or applicant data.

## Full-data workflow

```bash
uv run python scripts/download_data.py
uv run python scripts/run_pipeline.py
uv run python scripts/model_selection.py
```

Downloading requires Kaggle credentials and fails with setup instructions when
they are absent. The historical test partition is a reporting holdout, not a
pristine lockbox: earlier development already exposed its results.

Every change must retain the phrases **simulation only** and **probability of
payment difficulty**. This repository does not claim regulatory approval,
fairness certification, production readiness, or real financial impact.
