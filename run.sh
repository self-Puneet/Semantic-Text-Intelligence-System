#!/usr/bin/env bash
# Local dev launcher: assumes PostgreSQL+pgvector is running and role/db `sti` exists (see docs/07_deployment.md).
set -euo pipefail
cd "$(dirname "$0")"
export STI_DATABASE_URL="${STI_DATABASE_URL:-postgresql://sti:sti_dev_pw@localhost/sti}"
[ -d frontend/dist ] || (cd frontend && npm ci && npm run build)
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
