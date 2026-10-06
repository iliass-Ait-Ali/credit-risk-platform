#!/bin/bash
# Single-container public demo: the API listens on 127.0.0.1 only (never published),
# the Streamlit dashboard listens on $PORT (the one port a host exposes). The audit
# database is SQLite and is recreated on every start, so state is disposable.
set -euo pipefail

cd "${CREDIT_RISK_ROOT:-/app}"
PORT="${PORT:-8501}"
export CREDIT_RISK_API="http://127.0.0.1:8000"

rm -f artifacts/platform.db
alembic upgrade head
python scripts/init_runtime_database.py

uvicorn api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Wait until the API can actually score before the dashboard accepts visitors.
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8000/ready > /dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS http://127.0.0.1:8000/ready > /dev/null || { echo "API did not become ready" >&2; exit 1; }

streamlit run app/dashboard.py \
  --server.port="${PORT}" --server.address=0.0.0.0 --server.headless=true \
  --browser.gatherUsageStats=false &
DASH_PID=$!

trap 'kill "$API_PID" "$DASH_PID" 2>/dev/null || true' TERM INT
# Exit as soon as either process dies so the host restarts the container.
wait -n "$API_PID" "$DASH_PID"
status=$?
kill "$API_PID" "$DASH_PID" 2>/dev/null || true
exit "$status"
