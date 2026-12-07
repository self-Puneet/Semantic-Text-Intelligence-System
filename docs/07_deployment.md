# 07 — Deployment (PostgreSQL + API + UI on one VM)

## Target
Ubuntu 22.04 / 24.04 VM, ≥ 2 vCPU / 4 GB RAM (the cross-encoder + embedder need ≈ 1.2 GB; seeding peaks at ≈ 3 GB), 15 GB disk.
Inbound **TCP 80** must be open in the cloud firewall / security group.

```
Browser ──80──▶ nginx ──127.0.0.1:8000──▶ uvicorn (FastAPI, 1 worker, serves API + built React UI)
                                              │  psycopg pool
                                              ▼
                                   PostgreSQL 16 + pgvector  (system of record)
```
The single uvicorn worker holds the derived in-RAM structures (HNSW graph, BM25 postings, profile cache) for write-through
consistency; at this scale one worker handles dozens of requests per second. Scaling out = read replicas + the pgvector
backend (`dense_backend="pgvector"`), see doc 04.

## One-command install (run **on the VM**)

```bash
curl -fsSL https://raw.githubusercontent.com/self-Puneet/Semantic-Text-Intelligence-System/claude/postgres-jwt-demo/deploy/deploy.sh | bash
```
or from a checkout: `bash deploy/deploy.sh`. It is idempotent (re-run to update). It:
1. installs PostgreSQL 16 + `postgresql-16-pgvector`, nginx, Python venv tools (adds the PGDG apt repo on 22.04);
2. creates role/database `sti` with a random password and a random JWT secret, written to `/etc/sti.env` (mode 600);
3. clones the branch to `/opt/sti`, builds `/opt/sti/.venv`, installs `requirements.txt` (ONNX models are downloaded on first use);
4. restores `deploy/sti_demo.dump` if present, otherwise seeds from `data/demo` (`scripts/seed_db.py`, ≈ 6–10 min);
5. installs `sti.service` (systemd, auto-restart) and an nginx site proxying `:80` → `:8000`;
6. waits for `/api/health` and prints the URL.

Then open `http://<vm-ip>/` and click a demo account (password `demo1234`).

## What could and could not be done from the build sandbox (read this first)

The VM at the address supplied with the task (user `ubuntu`) was **not reachable from the sandbox in which this work was built**: all three
supplied private keys were tried and the connection was refused at TCP port 22 for each, so **nothing has been deployed from here and
no key was verified to work** (the cause — security group, network egress policy or a different key — could not be determined from
the sandbox). The deployment is therefore delivered as an idempotent installer plus a pre-built database dump, to be run once on the VM:

1. open **TCP 80** (and 22 for yourself) in the VM's security group;
2. on the VM run the one-liner above (it clones this branch, installs PostgreSQL 16 + pgvector, restores `deploy/sti_demo.dump`
   — 1,164 documents, 18,978 sentences, 13 users, topics, 570 events — and starts the service);
3. open `http://<vm-ip>/`. Nothing in this repository contains a private key (`*.pem` is git-ignored).

The dump contains the bcrypt hashes of the demo password `demo1234`. **Change it (or disable `STI_DEMO_MODE`) before exposing the VM
publicly**: with `STI_DEMO_MODE=1` the sign-in page lists all demo accounts, and `/etc/sti.env` holds a random JWT secret generated at install time.

## Operations
| Task | Command |
|---|---|
| status / logs | `systemctl status sti` · `journalctl -u sti -f` |
| restart | `sudo systemctl restart sti` (index rebuilt from Postgres in ≈ 2 s) |
| psql | `sudo -u postgres psql sti` — tables: tenants, users, refresh_tokens, documents, chunks, sentences, topics, topic_assignments, events, user_profiles, user_interests, search_log, analysis_results |
| reset demo data | `cd /opt/sti && sudo -u sti bash -c 'set -a; . /etc/sti.env; .venv/bin/python scripts/seed_db.py --reset'` |
| backup | `sudo -u postgres pg_dump -Fc sti > sti.dump` |
| update code | `bash /opt/sti/deploy/deploy.sh` |
| rotate JWT secret | edit `STI_JWT_SECRET` in `/etc/sti.env`, `systemctl restart sti` (all sessions end) |
| hide demo chips | `STI_DEMO_MODE=0` in `/etc/sti.env` |

## Verifying
```bash
curl -s localhost/api/health                       # boot stats per tenant
TOKEN=$(curl -s localhost/api/auth/login -H 'content-type: application/json' -d '{"username":"alice","password":"demo1234"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
curl -s "localhost/api/search?q=quantum+error+correction" -H "authorization: Bearer $TOKEN" | head -c 600
```

## Local development
```bash
sudo apt-get install postgresql postgresql-16-pgvector        # then create role/db sti (see deploy.sh)
pip install -r requirements.txt
python scripts/seed_db.py --reset
uvicorn api.main:app --port 8000                              # API + built UI at http://localhost:8000
cd frontend && npm ci && npm run dev                          # hot-reload UI on :5173 (proxies /api)
pytest                                                        # unit tests + API tests (API tests skip without Postgres)
```
