# Five-minute V2 quickstart

This is a local, governance-aware educational prototype. It scores only the
versioned synthetic applicants shipped with the repository.

## Docker (recommended)

```bash
cp .env.example .env
docker compose up --build
```

Open <http://localhost:8501>. API documentation is available at
<http://localhost:8000/docs>. Verify readiness with `curl
http://localhost:8000/ready`.

The first dashboard example is preloaded. Score it, inspect its reason codes,
submit a simulated human review, and open the audit view. Postgres retains the
audit record across container restarts.

## Local development

```bash
uv sync --all-extras
uv run uvicorn api.main:app --reload
uv run streamlit run app/dashboard.py
```

The local fallback database is SQLite. Set `DATABASE_URL` explicitly for any
shared or containerized run. V0 commands are intentionally excluded; see
`LEGACY_V0.md` for the read-only archive.

## Deploying

See [DEPLOY.md](DEPLOY.md) for the production stack (TLS reverse proxy, basic auth,
Postgres on an internal network) on a single small server.
