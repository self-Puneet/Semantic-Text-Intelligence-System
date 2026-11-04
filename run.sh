#!/usr/bin/env bash
# Starts the platform. Two modes:
#
#   ./run.sh            production-style: builds the React dashboard
#                        (frontend/) into frontend/dist and serves it from
#                        the same FastAPI process as the API, all on one
#                        port. One process, one URL.
#
#   ./run.sh --dev       development: starts the FastAPI backend on :8000
#                        AND the Vite dev server on :5173 (hot reload,
#                        proxies API calls back to :8000). Open :5173.
#
# Usage:
#   ./run.sh                  # build + start on port 8000, open the browser
#   ./run.sh --dev            # hot-reload dev mode on :8000 (API) + :5173 (UI)
#   ./run.sh --port 8080      # different backend port
#   ./run.sh --skip-demo      # boot empty (fast, no model needed)
#   ./run.sh --rebuild-demo   # ignore any cached data/demo_system.pkl and rebuild
#   ./run.sh --no-open        # don't auto-open a browser
#   ./run.sh --no-reload      # disable uvicorn's --reload (steady demo run)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PORT=8000
OPEN_BROWSER=1
RELOAD=1
SKIP_DEMO=0
REBUILD_DEMO=0
DEV_MODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dev) DEV_MODE=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --skip-demo) SKIP_DEMO=1; shift ;;
    --rebuild-demo) REBUILD_DEMO=1; shift ;;
    --no-open) OPEN_BROWSER=0; shift ;;
    --no-reload) RELOAD=0; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

# --- Python backend: venv + deps -------------------------------------------
if [[ ! -d .venv ]]; then
  echo "No .venv found -- creating one and installing dependencies (one-time, a few minutes)..."
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip -q
  pip install -r requirements.txt
else
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

# --- Frontend: node deps, and a production build when not in --dev --------
if [[ ! -d frontend/node_modules ]]; then
  echo "Installing frontend dependencies (one-time)..."
  (cd frontend && npm install)
fi

if [[ "$DEV_MODE" == "0" ]]; then
  echo "Building the dashboard (frontend/dist)..."
  (cd frontend && npm run build)
fi

if [[ "$SKIP_DEMO" == "1" ]]; then
  export STI_SKIP_DEMO_DATA=1
  echo "Booting empty (STI_SKIP_DEMO_DATA=1) -- no demo data, fast start."
elif [[ "$REBUILD_DEMO" == "1" ]]; then
  export STI_REBUILD_DEMO=1
  echo "Rebuilding the 2-tenant demo from scratch (STI_REBUILD_DEMO=1) -- real embedding-model inference over ~2000 documents, a few minutes."
elif [[ -f data/demo_system.pkl ]]; then
  echo "Found data/demo_system.pkl -- the 2-tenant demo will load from cache in under a second."
else
  echo "No data/demo_system.pkl yet -- the 2-tenant demo will be built now (real embedding-model inference over ~2000 documents, a few minutes) and cached for next time."
fi

BACKEND_URL="http://127.0.0.1:${PORT}"
DASHBOARD_URL="${BACKEND_URL}/ui/"
FRONTEND_DEV_URL="http://127.0.0.1:5173/"

if [[ "$DEV_MODE" == "1" ]]; then
  echo "Dev mode: backend on ${BACKEND_URL}, dashboard (hot reload) on ${FRONTEND_DEV_URL}"
else
  echo "Starting backend + dashboard on ${DASHBOARD_URL} (API docs at ${BACKEND_URL}/docs)"
fi

cleanup() {
  if [[ -n "${FRONTEND_PID:-}" ]]; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  # `npm run dev` interposes npm (and on some platforms a shell) between
  # FRONTEND_PID and the actual Vite process, so killing FRONTEND_PID alone
  # doesn't reliably reach it -- match on the exact invocation as a
  # guaranteed fallback net (observed: the npm wrapper exits but Vite
  # itself survived as an orphan without this).
  pkill -f "vite --port 5173" 2>/dev/null || true
  if [[ -n "${BACKEND_PID:-}" ]]; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
# EXIT alone only fires on normal shell exit. A plain `kill` on this
# script's PID (SIGTERM) or Ctrl+C (SIGINT) while bash is blocked in a
# *foreground* command doesn't reach that command and bash defers the trap
# until it exits -- which, for a server, is never. Backgrounding uvicorn
# below and `wait`-ing on it instead sidesteps that: `wait` is itself
# interruptible, so the trap runs immediately and can kill both children.
trap cleanup EXIT INT TERM

if [[ "$DEV_MODE" == "1" ]]; then
  (cd frontend && npm run dev -- --port 5173) &
  FRONTEND_PID=$!
fi

if [[ "$OPEN_BROWSER" == "1" ]]; then
  (
    for _ in $(seq 1 60); do
      if curl -s -o /dev/null --max-time 1 "${BACKEND_URL}/health"; then
        break
      fi
      sleep 1
    done
    OPEN_URL="$DASHBOARD_URL"
    if [[ "$DEV_MODE" == "1" ]]; then
      OPEN_URL="$FRONTEND_DEV_URL"
      sleep 1  # give the Vite dev server a moment to come up too
    fi
    if command -v open >/dev/null 2>&1; then
      open "$OPEN_URL"            # macOS
    elif command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$OPEN_URL"        # Linux
    fi
  ) &
fi

RELOAD_FLAG=""
if [[ "$RELOAD" == "1" ]]; then
  RELOAD_FLAG="--reload"
fi

uvicorn api.main:app --host 0.0.0.0 --port "$PORT" $RELOAD_FLAG &
BACKEND_PID=$!
wait "$BACKEND_PID"
