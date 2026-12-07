#!/usr/bin/env bash
# One-shot installer for an Ubuntu 22.04 / 24.04 / 26.04 VM (run as root or a sudo-capable user).
#   curl -fsSL https://raw.githubusercontent.com/self-Puneet/Semantic-Text-Intelligence-System/claude/postgres-jwt-demo/deploy/deploy.sh | REMOVE_OLD=1 bash
# or, from a checkout:   bash deploy/deploy.sh
#
# What it does (idempotent -- safe to re-run to update):
#   0. (only with REMOVE_OLD=1) backs up and removes the previous deployment in /home/ubuntu/sti (PM2 + nginx site "scip")
#   1. installs PostgreSQL (newest of 18/17/16 the distro offers; PGDG repo as fallback) + pgvector, nginx, Python tooling
#   2. creates the `sti` database / role (random password kept in /etc/sti.env, root-only)
#   3. clones/updates the repo into /opt/sti, builds the venv (Python 3.13 via uv if the system Python is newer), installs requirements
#   4. restores the demo database from deploy/sti_demo.dump if present, otherwise seeds it
#   5. installs a systemd unit (uvicorn on 127.0.0.1:8000) and an nginx reverse proxy on :80
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/self-Puneet/Semantic-Text-Intelligence-System.git}"
BRANCH="${BRANCH:-claude/postgres-jwt-demo}"
APP_DIR="${APP_DIR:-/opt/sti}"
APP_USER="${APP_USER:-sti}"
OLD_DIR="${OLD_DIR:-/home/ubuntu/sti}"
ENV_FILE=/etc/sti.env
export DEBIAN_FRONTEND=noninteractive
# a fresh VM often runs unattended-upgrades for minutes: wait for the apt/dpkg lock instead of failing
APT_OPTS="-o DPkg::Lock::Timeout=900"

# `sudo -u <user> ...` is used throughout, also when we are root (a plain empty prefix would break those calls)
if ! command -v sudo >/dev/null 2>&1; then
  [ "$(id -u)" -eq 0 ] && apt-get install -y sudo >/dev/null || { echo "sudo is required"; exit 1; }
fi
SUDO="sudo"

log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }

if [ "${REMOVE_OLD:-0}" = "1" ]; then
  log "0/6 removing the previous deployment (backup first)"
  if [ -d "$OLD_DIR" ]; then
    BK="/root/old_deployment_backup_$(date +%Y%m%d%H%M%S).tgz"
    $SUDO tar czf "$BK" --exclude='.venv' --exclude='node_modules' --exclude='.cache' --exclude='__pycache__' \
      -C "$(dirname "$OLD_DIR")" "$(basename "$OLD_DIR")"
    echo "backup written: $BK ($(du -h "$BK" | cut -f1)); delete it whenever you like"
  fi
  if id ubuntu >/dev/null 2>&1 && command -v pm2 >/dev/null 2>&1; then
    $SUDO -u ubuntu env PM2_HOME=/home/ubuntu/.pm2 pm2 delete all >/dev/null 2>&1 || true
    $SUDO -u ubuntu env PM2_HOME=/home/ubuntu/.pm2 pm2 save --force >/dev/null 2>&1 || true
  fi
  $SUDO systemctl disable --now pm2-ubuntu >/dev/null 2>&1 || true
  $SUDO pkill -u ubuntu -f "uvicorn api.main:app" >/dev/null 2>&1 || true
  command -v pm2 >/dev/null 2>&1 && pm2 kill >/dev/null 2>&1 || true
  # unlink every other nginx site (files stay in sites-available, so this is reversible)
  for f in /etc/nginx/sites-enabled/*; do [ -e "$f" ] && [ "$(basename "$f")" != "sti" ] && $SUDO rm -f "$f"; done
  $SUDO rm -rf "$OLD_DIR"
  echo "old deployment removed"
fi

log "1/6 system packages"
$SUDO apt-get $APT_OPTS update -y
$SUDO apt-get $APT_OPTS install -y --no-install-recommends ca-certificates curl gnupg lsb-release git rsync nginx \
  python3 python3-venv python3-dev build-essential libgomp1

pick_pg_version() {  # newest PostgreSQL major (18/17/16) for which both the server and pgvector packages exist
  for v in 18 17 16; do
    if apt-cache show "postgresql-$v" >/dev/null 2>&1 && apt-cache show "postgresql-$v-pgvector" >/dev/null 2>&1; then echo "$v"; return 0; fi
  done
  return 1
}
PGV="$(pick_pg_version || true)"
if [ -z "$PGV" ]; then
  echo "no suitable PostgreSQL in the distro repositories; adding the PGDG repository"
  $SUDO install -d /usr/share/postgresql-common/pgdg
  $SUDO curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc
  echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" | $SUDO tee /etc/apt/sources.list.d/pgdg.list >/dev/null
  $SUDO apt-get $APT_OPTS update -y
  PGV="$(pick_pg_version || true)"
fi
[ -n "$PGV" ] || { echo "could not find a PostgreSQL + pgvector package for this Ubuntu release"; exit 1; }
echo "using PostgreSQL $PGV"
$SUDO apt-get $APT_OPTS install -y "postgresql-$PGV" "postgresql-$PGV-pgvector"
$SUDO systemctl enable --now postgresql

log "2/6 database"
if [ ! -f "$ENV_FILE" ]; then
  DB_PW="$(head -c 24 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 24)"
  JWT="$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 64)"
  $SUDO tee "$ENV_FILE" >/dev/null <<ENV
STI_DATABASE_URL=postgresql://sti:${DB_PW}@127.0.0.1/sti
STI_JWT_SECRET=${JWT}
STI_DEFAULT_TENANT=nexio-hub
STI_DEMO_MODE=1
STI_DEMO_PASSWORD=demo1234
HF_HOME=${APP_DIR}/.cache/hf
FASTEMBED_CACHE_PATH=${APP_DIR}/.cache/fastembed
ENV
  $SUDO chmod 600 "$ENV_FILE"
  $SUDO -u postgres psql -v ON_ERROR_STOP=1 <<SQL
DO \$\$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='sti') THEN CREATE ROLE sti LOGIN PASSWORD '${DB_PW}'; ELSE ALTER ROLE sti PASSWORD '${DB_PW}'; END IF; END \$\$;
SQL
fi
$SUDO -u postgres psql -tc "SELECT 1 FROM pg_database WHERE datname='sti'" | grep -q 1 || $SUDO -u postgres createdb -O sti sti
$SUDO -u postgres psql -d sti -c "CREATE EXTENSION IF NOT EXISTS vector"
# modest tuning for a small VM (3-4 GB RAM)
$SUDO -u postgres psql -c "ALTER SYSTEM SET shared_buffers='512MB'" -c "ALTER SYSTEM SET maintenance_work_mem='512MB'" -c "ALTER SYSTEM SET effective_cache_size='2GB'" >/dev/null
$SUDO systemctl restart postgresql

log "3/6 application code"
id "$APP_USER" >/dev/null 2>&1 || $SUDO useradd --system --create-home --shell /usr/sbin/nologin "$APP_USER"
$SUDO mkdir -p "$APP_DIR" && $SUDO chown "$APP_USER":"$APP_USER" "$APP_DIR"
if [ -d "$APP_DIR/.git" ]; then
  $SUDO -u "$APP_USER" git -C "$APP_DIR" fetch --depth 1 origin "$BRANCH" && $SUDO -u "$APP_USER" git -C "$APP_DIR" checkout -q -B "$BRANCH" FETCH_HEAD && $SUDO -u "$APP_USER" git -C "$APP_DIR" reset -q --hard FETCH_HEAD
elif [ "${USE_LOCAL:-0}" = "1" ] && [ -f "$(dirname "$0")/../requirements.txt" ]; then
  $SUDO rsync -a --exclude .git --exclude node_modules "$(dirname "$0")/../" "$APP_DIR/" && $SUDO chown -R "$APP_USER":"$APP_USER" "$APP_DIR"
else
  TMP="$($SUDO mktemp -d)"; $SUDO chown "$APP_USER":"$APP_USER" "$TMP"
  $SUDO -u "$APP_USER" git clone --branch "$BRANCH" --depth 1 "$REPO_URL" "$TMP/src"
  $SUDO rsync -a "$TMP/src/" "$APP_DIR/" && $SUDO rm -rf "$TMP"
  $SUDO chown -R "$APP_USER":"$APP_USER" "$APP_DIR"
fi

log "4/6 python environment (first run downloads ~1 GB of wheels + 2 small ONNX models)"
PYV="$(python3 -c 'import sys; print("%d%02d" % sys.version_info[:2])')"
USE_UV=0
if [ "$PYV" -gt 313 ]; then
  # numpy / onnxruntime / hnswlib / hdbscan wheels are not reliably published for Python newer than 3.13: use a 3.13 interpreter
  echo "system Python is newer than 3.13; using uv to provide Python 3.13"
  if [ ! -x /usr/local/bin/uv ]; then
    $SUDO python3 -m venv /opt/uvtool && $SUDO /opt/uvtool/bin/pip install -q uv && $SUDO ln -sf /opt/uvtool/bin/uv /usr/local/bin/uv
  fi
  USE_UV=1
fi
if [ "$USE_UV" = "1" ]; then
  $SUDO -u "$APP_USER" bash -c "export HOME=/home/$APP_USER; cd $APP_DIR && { [ -x .venv/bin/python ] || uv venv --python 3.13 .venv; } && uv pip install -q --python .venv/bin/python -r requirements.txt"
else
  $SUDO -u "$APP_USER" bash -c "export HOME=/home/$APP_USER; cd $APP_DIR && { [ -x .venv/bin/python ] || python3 -m venv .venv; } && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt"
fi
$SUDO -u "$APP_USER" mkdir -p "$APP_DIR/.cache"

log "5/6 data"
N_DOCS="$($SUDO -u postgres psql -d sti -tAc "SELECT count(*) FROM documents" 2>/dev/null || echo 0)"
N_DOCS="${N_DOCS:-0}"
if [ "$N_DOCS" -lt 100 ]; then
  if [ -f "$APP_DIR/deploy/sti_demo.dump" ]; then
    echo "restoring demo database from dump"
    $SUDO -u postgres pg_restore --clean --if-exists --no-owner --role=sti -d sti "$APP_DIR/deploy/sti_demo.dump" || true
    $SUDO -u postgres psql -d sti -c "GRANT ALL ON ALL TABLES IN SCHEMA public TO sti; GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO sti;" >/dev/null
  else
    echo "seeding demo database from data/demo (about 10 min)"
    $SUDO -u "$APP_USER" bash -c "set -a; . $ENV_FILE; set +a; cd $APP_DIR && .venv/bin/python scripts/seed_db.py --reset"
  fi
fi
echo "documents in database: $($SUDO -u postgres psql -d sti -tAc 'SELECT count(*) FROM documents')"

log "6/6 services"
if ss -ltn 2>/dev/null | grep -q '127.0.0.1:8000' && ! systemctl is-active --quiet sti; then
  echo "WARNING: something else is already listening on port 8000 (an old deployment?). Re-run with REMOVE_OLD=1, or stop it first."
fi
$SUDO tee /etc/systemd/system/sti.service >/dev/null <<UNIT
[Unit]
Description=Semantic Text Intelligence API
After=network.target postgresql.service
Requires=postgresql.service

[Service]
User=$APP_USER
WorkingDirectory=$APP_DIR
EnvironmentFile=$ENV_FILE
ExecStart=$APP_DIR/.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
Restart=always
RestartSec=3
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
UNIT
$SUDO tee /etc/nginx/sites-available/sti >/dev/null <<'NGINX'
server {
    listen 80 default_server;
    listen [::]:80 default_server;
    server_name _;
    client_max_body_size 8m;
    # the previous deployment lived under /ui/: keep that link working
    location = /ui { return 302 /; }
    location /ui/ { return 302 /; }
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 180s;
    }
}
NGINX
$SUDO ln -sf /etc/nginx/sites-available/sti /etc/nginx/sites-enabled/sti
$SUDO rm -f /etc/nginx/sites-enabled/default
if ! $SUDO nginx -t 2>/tmp/nginx_test.out; then
  cat /tmp/nginx_test.out
  echo "nginx config test failed (probably another site also claims default_server on port 80). Re-run with REMOVE_OLD=1."
  exit 1
fi
$SUDO systemctl reload nginx || $SUDO systemctl restart nginx
$SUDO systemctl daemon-reload
$SUDO systemctl enable sti >/dev/null
$SUDO systemctl restart sti

echo "waiting for the API to load the index into RAM..."
for i in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo; curl -s http://127.0.0.1:8000/api/health; echo
    IP="$(curl -s --max-time 3 https://checkip.amazonaws.com || hostname -I | awk '{print $1}')"
    log "READY  ->  http://${IP}/    (demo logins on the sign-in page; password: demo1234)"
    exit 0
  fi
  sleep 2
done
echo "API did not come up; check: sudo journalctl -u sti -n 80 --no-pager"; exit 1
