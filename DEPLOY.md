# Deployment guide

**Scope.** This deploys the *simulation-only demonstration*. It scores the three versioned synthetic
applicants and any payload a visitor submits; it must never be fed real applicant data and must
never be used for a real credit decision. The dashboard keeps the "simulation only" banner.

## What gets deployed

One small server running Docker Compose (`docker-compose.prod.yml`):

```
Internet ──443──► Caddy (TLS, basic auth) ──► /api/*  ► FastAPI  ─┐
                                          └─► /*      ► Streamlit ├─► Postgres 16 (audit trail)
                                                                  ┘   (internal network only)
```

Why this target: it is the stack that is already built, tested and run in CI, so nothing differs
between "works locally" and "works in production". Only Caddy publishes ports (80/443); the
database and the services are not reachable from outside. There is no demo default password:
Compose refuses to start until every secret is set.

Verified on 2026-10-05 on a local Docker host (TLS with a self-signed certificate): unauthenticated
requests get 401; `/healthz` answers 200 without credentials; HTTP redirects to HTTPS; the API
docs work under `/api/docs`; the Streamlit websocket upgrades through the proxy; the scripted smoke
test passes (score, explain, counterfactual, review, audit, registry, dashboard). **Not verified:**
a real domain with a Let's Encrypt certificate, because that needs a public server.

## Sizing

Measured at idle: API ≈ 230 MB, dashboard ≈ 70 MB, Postgres ≈ 60 MB, Caddy ≈ 17 MB (≈ 380 MB total).
Building the image needs more headroom than running it. Use **2 GB RAM, 1–2 vCPU, 20 GB disk**
(Ubuntu 22.04/24.04 LTS). Any VPS provider works; nothing here is provider-specific.

## Steps (about 20 minutes)

1. **Create the server** and point a DNS `A` record for your domain (e.g. `risk-demo.example.org`)
   at its public IP. Open ports 80 and 443 in the provider firewall; keep 22 for SSH only.
2. **Install Docker** on the server (<https://docs.docker.com/engine/install/ubuntu/>).
3. **Get the code.** The repository is private, so use a read-only deploy key or a fine-grained
   token:
   ```bash
   git clone https://github.com/iliass-Ait-Ali/credit-risk-platform.git
   cd credit-risk-platform
   git checkout v1.0.1        # or main
   ```
4. **Create the secrets file** (never commit it; `.env.production` is gitignored):
   ```bash
   cp .env.production.example .env.production
   # database password
   openssl rand -base64 24            # paste into POSTGRES_PASSWORD
   # basic-auth hash for the dashboard and API
   docker run --rm caddy:2-alpine caddy hash-password --plaintext 'choose-a-strong-password'
   # paste the result into BASIC_AUTH_HASH, wrapped in single quotes
   # set SITE_ADDRESS to your domain, BASIC_AUTH_USER to a username
   ```
5. **Start it:**
   ```bash
   docker compose --env-file .env.production -f docker-compose.prod.yml up -d --build
   docker compose --env-file .env.production -f docker-compose.prod.yml ps
   ```
   The first start builds the image (a few minutes), runs the Alembic migration, seeds the model
   and policy registry, then brings up the API, dashboard and proxy. Caddy obtains the
   certificate automatically once DNS resolves.
6. **Verify:**
   ```bash
   curl -s https://YOUR-DOMAIN/healthz                                  # ok
   python scripts/docker_smoke.py --base-url https://YOUR-DOMAIN \
       --user YOUR-USER --password 'YOUR-PASSWORD'                      # smoke test passed
   ```
   Then open `https://YOUR-DOMAIN/`, sign in, score the preloaded example, open the audit view.

## Public demo (recruiter-facing, code stays private)

The authenticated stack above is for reviewers. For a link anyone can open, use the single-container
demo image (`Dockerfile.demo`, `scripts/start_demo.sh`):

- Dashboard on `$PORT` (the only public port); the API listens on `127.0.0.1` inside the container and is
  never published. SQLite audit database, recreated on every start, so visitors cannot accumulate state.
- Image is 1.7 GB (training-only libraries are not installed). Verified 2026-10-05: healthy, dashboard 200,
  API unreachable from the host, scripted smoke test passes inside the container, audit resets on restart.
- `render.yaml` is a Render Blueprint for the free plan (builds from the private repository; sleeps after
  ~15 minutes idle, first request then takes about a minute). **Not deployed yet** - it needs your Render
  account: New > Blueprint > pick the repository.
- The same image runs on any container host (`docker run -p 8501:8501 credit-risk-demo`), including the VPS.

## Operating it

| Task | Command |
| --- | --- |
| Logs | `docker compose --env-file .env.production -f docker-compose.prod.yml logs -f api` |
| Update to a new release | `git pull && docker compose --env-file .env.production -f docker-compose.prod.yml up -d --build` |
| Backup the audit trail | `docker compose --env-file .env.production -f docker-compose.prod.yml exec -T postgres pg_dump -U creditrisk creditrisk > backup-$(date +%F).sql` |
| Restore | `docker compose ... exec -T postgres psql -U creditrisk creditrisk < backup.sql` |
| Stop (keep data) | `docker compose --env-file .env.production -f docker-compose.prod.yml down` |
| Stop and delete data | add `-v` (this deletes the audit database) |
| Uptime monitoring | poll `https://YOUR-DOMAIN/healthz` (no credentials needed) |

## Security notes

- Basic auth protects both the dashboard and the API, because `/review` and `/predict` write to the
  audit database. Share the credentials only with reviewers. If you later want a public read-only
  demo, put it on a separate instance rather than removing the auth here.
- Rotate `POSTGRES_PASSWORD` by changing it and recreating the `postgres` volume (this loses the
  demo audit rows, which is acceptable for a demonstration).
- The image runs as a non-root user; model artefacts are hash-checked at startup and the service
  refuses to start on a mismatch. `joblib` artefacts execute code on load, so deploy only artefacts
  built from this repository.
- There is no retention policy for audit rows (see `KNOWN_LIMITATIONS.md`).
- Keep `SITE_ADDRESS=localhost` for local experiments; Caddy then serves a self-signed certificate.

## Alternatives not prepared here

A managed container platform (one service each for the API and dashboard plus a managed Postgres)
would also work from the same image; it needs a platform account and per-service configuration, and
free tiers sleep or expire, so it was not chosen as the default. Hosting the dashboard alone
requires the API to be reachable elsewhere.
