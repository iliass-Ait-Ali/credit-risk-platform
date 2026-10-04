# Phase 28 - runtime image for the API.
#
# The image ships the *code and artefacts*, never the raw data: data/raw is
# 2.5 GB of Kaggle CSV that has no business inside a container, and the feature
# store is rebuilt or mounted rather than baked in.

FROM python:3.13-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    CREDIT_RISK_ROOT=/app

WORKDIR /app

# Build tools are needed for LightGBM/XGBoost wheels on slim, then discarded.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --upgrade pip && python -m pip install -e ".[explain]" \
    && python -m pip install "fastapi>=0.115" "uvicorn[standard]>=0.30"

COPY api ./api
COPY configs ./configs
COPY scripts ./scripts

# Run as a non-root user: the container loads joblib artefacts, which execute
# code on load, so it should never have more privilege than it needs.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/artifacts /app/reports /app/data \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
