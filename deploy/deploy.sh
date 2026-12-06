#!/usr/bin/env bash
# One-shot installer for an Ubuntu 22.04/24.04 VM (run as a sudo-capable user, e.g. `ubuntu`).
#   curl -fsSL https://raw.githubusercontent.com/self-Puneet/Semantic-Text-Intelligence-System/claude/postgres-jwt-demo/deploy/deploy.sh | bash
# or, from a checkout:   bash deploy/deploy.sh
#
# What it does (idempotent -- safe to re-run to update):
#   1. installs PostgreSQL + pgvector, nginx, Python venv tooling
#   2. creates the `sti` database / role (random password kept in /etc/sti.env, root-only)
#   3. clones/updates the repo into /opt/sti, builds the venv, installs requirements
#   4. restores the demo database from deploy/sti_demo.dump if present, otherwise seeds it
#   5. installs a systemd unit (uvicorn on 127.0.0.1:8000) and an nginx reverse proxy on :80
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/self-Puneet/Semantic-Text-Intelligence-System.git}"
BRANCH="${BRANCH:-claude/postgres-jwt-demo}"
APP_DIR="${APP_DIR:-/opt/sti}"
APP_USER="${APP_USER:-sti}"
ENV_FILE=/etc/sti.env
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }

log "1/6 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends ca-certificates curl gnupg lsb-release git nginx \
  python3 python3-venv python3-dev build-essential libgomp1
if ! apt-cache policy | grep -q apt.postgresql.org; then
  $SUDO install -d /usr/share/postgresql-common/pgdg
  $SUDO curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc https://www.postgresql.org/media/keys/ACCC4CF8.asc
  echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" | $SUDO tee /etc/apt/sources.list.d/pgdg.list >/dev/null
  $SUDO apt-get update -y
fi
$SUDO apt-get install -y postgresql-16 postgresql-16-pgvector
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
# modest tuning for a small VM
$SUDO -u postgres psql -c "ALTER SYSTEM SET shared_buffers='512MB'" -c "ALTER SYSTEM SET maintenance_work_mem='512MB'" -c "ALTER SYSTEM SET effective_cache_size='2GB'" >/dev/null
$SUDO systemctl restart postgresql

log "3/6 application code"
id "$APP_USER" >/dev/null 2>&1 || $SUDO useradd --system --create-home --shell /usr/sbin/nologin "$APP_USER"
$SUDO mkdir -p "$APP_DIR" && $SUDO chown "$APP_USER":"$APP_USER" "$APP_DIR"
if [ -d "$APP_DIR/.git" ]; then
  $SUDO -u "$APP_USER" git -C "$APP_DIR" fetch origin "$BRANCH" && $SUDO -u "$APP_USER" git -C "$APP_DIR" checkout -q "$BRANCH" && $SUDO -u "$APP_USER" git -C "$APP_DIR" reset --hard "origin/$BRANCH"
elif [ -f "$(dirname "$0")/../requirements.txt" ] && [ "${USE_LOCAL:-0}" = "1" ]; then
  $SUDO rsync -a --exclude .git --exclude node_modules "$(dirname "$0")/../" "$APP_DIR/" && $SUDO chown -R "$APP_USER":"$APP_USER" "$APP_DIR"
else
  $SUDO -u "$APP_USER" git clone --branch "$BRANCH" --depth 1 "$REPO_URL" "$APP_DIR.tmp" && $SUDO rsync -a "$APP_DIR.tmp/" "$APP_DIR/" && $SUDO rm -rf "$APP_DIR.tmp"
  $SUDO chown -R "$APP_USER":"$APP_USER" "$APP_DIR"
fi

log "4/6 python environment (first run downloads ~1 GB of wheels + 2 small ONNX models)"
$SUDO -u "$APP_USER" bash -c "cd $APP_DIR && python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt"
$SUDO -u "$APP_USER" mkdir -p "$APP_DIR/.cache"

log "5/6 data"
set -a; . <($SUDO cat "$ENV_FILE"); set +a
N_DOCS="$($SUDO -u postgres psql -d sti -tAc "SELECT count(*) FROM documents" 2>/dev/null || echo 0)"
if [ "${N_DOCS:-0}" -lt 100 ]; then
  if [ -f "$APP_DIR/deploy/sti_demo.dump" ]; then
    echo "restoring demo database from dump"
    $SUDO -u postgres pg_restore --clean --if-exists --no-owner --role=sti -d sti "$APP_DIR/deploy/sti_demo.dump" || true
    $SUDO -u postgres psql -d sti -c "GRANT ALL ON ALL TABLES IN SCHEMA public TO sti; GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO sti;" >/dev/null
  else
    echo "seeding demo database from data/demo (about 10 min)"
    $SUDO -u "$APP_USER" bash -c "set -a; . $ENV_FILE; set +a; cd $APP_DIR && .venv/bin/python scripts/seed_db.py --reset"
  fi
fi

log "6/6 services"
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
    server_name _;
    client_max_body_size 8m;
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
$SUDO nginx -t && $SUDO systemctl reload nginx
$SUDO systemctl daemon-reload
$SUDO systemctl enable sti >/dev/null
$SUDO systemctl restart sti

echo "waiting for the API to load the index into RAM..."
for i in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo; curl -s http://127.0.0.1:8000/api/health; echo
    IP="$(curl -s --max-time 3 https://checkip.amazonaws.com || hostname -I | awk '{print $1}')"
    log "READY  ->  http://${IP}/    (demo logins on the sign-in page; password: demo1234)"
    echo "Make sure the VM's firewall / security group allows inbound TCP 80."
    exit 0
  fi
  sleep 2
done
echo "API did not come up; check: sudo journalctl -u sti -n 80 --no-pager"; exit 1
