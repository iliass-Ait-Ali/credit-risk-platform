FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    CREDIT_RISK_ROOT=/app

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.30 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
# Install exactly the versions in uv.lock, so the image matches the tested environment.
RUN uv sync --frozen --no-dev --no-editable --extra serving --extra postgres --extra explain
ENV PATH="/app/.venv/bin:$PATH"

COPY api ./api
COPY app ./app
COPY database ./database
COPY scripts ./scripts
COPY configs ./configs
COPY model_cards ./model_cards
COPY reports ./reports
COPY artifacts ./artifacts
COPY data/demo ./data/demo
COPY alembic.ini ./alembic.ini

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS http://localhost:8000/ready || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
