# 08 — HTTP API reference

Base URL: `http://<host>/` — all endpoints live under `/api`. Interactive Swagger UI: `/docs`.
JSON in / JSON out. **Every endpoint except `/api/health`, `/api/auth/*` and `/api/auth/demo-accounts` needs
`Authorization: Bearer <access_token>`.** The tenant and the user are read from the token — they are never sent by the client.

## Authentication (JWT)

| | |
|---|---|
| Algorithm | HS256, secret from env `STI_JWT_SECRET` (set once per deployment; tokens die if it changes) |
| Access token | 30 min (`STI_ACCESS_TTL`), stateless. Claims: `sub` user id, `tid` tenant id, `role` (`admin`/`member`), `usr` username, `typ=access`, `iat`, `exp`, `jti` |
| Refresh token | 7 days (`STI_REFRESH_TTL`), `typ=refresh`, its `jti` is stored in Postgres (`refresh_tokens`). **Rotating**: every refresh revokes the old token and returns a new pair; logout revokes. |
| Passwords | bcrypt (cost 10) in `users.password_hash`; login does the same work for unknown users (no username oracle); both failure modes return the same `401` |
| Tenant isolation | the token's `tid` is the only tenant any query sees; the in-RAM indexes are per tenant |
| Roles | `admin`: delete documents, remove demo samples, refit topics, list users. `member`: everything else |

The SPA keeps `{access, refresh}` in `localStorage`, retries once through `/auth/refresh` on a 401, and signs out if that fails.

### `POST /api/auth/login`
`{"username": "alice", "password": "demo1234", "tenant": "nexio-hub"?}` → `200 {access_token, refresh_token, token_type, expires_in, user:{user_id, username, display_name, role, persona, tenant_id}}` · `401 {"detail":"Incorrect username or password"}`
(`tenant` defaults to `STI_DEFAULT_TENANT`.)

### `POST /api/auth/refresh`   `{"refresh_token": "..."}` → new token pair (old refresh token is revoked) · `401` if revoked/expired/reused
### `POST /api/auth/logout`    `{"refresh_token": "..."}` → `{ok:true}`
### `GET  /api/auth/me`        → user + `profile` (interest vectors count, top topics, viewed/saved/hidden counts)
### `GET  /api/auth/demo-accounts` (public, only when `STI_DEMO_MODE=1`) → `{enabled, password, accounts:[{username, display_name, role, persona}]}`
### `GET  /api/health` (public) → `{status, boot:{tenant:{documents, chunks, topics, seconds}}, tenants}`

## Search and feed

### `GET /api/search?q=…&top_k=10&personalize=true&rerank=true&topic_id=…`
`q` 1–500 chars. Returns
```json
{ "results": [ { "document_id", "chunk_id", "score", "title", "evidence", "evidence_sentence", "section",
                 "scores": {"semantic","lexical","rerank","freshness","topic_match","user"},
                 "topics": [{"topic_id","label","weight"}], "metadata": {"source", …}, "created_at", "is_outlier" } ],
  "timings": {"embed_query","retrieve","rerank","total"},      // ms
  "query_topics": [{"topic_id","label","weight"}], "query_confidence",
  "confidence": {"level": "ok|low", "reason": "", "top_cosine": 0.71, "top_rerank": 0.93, "topic_kappa": 0.54},
  "reranked": true,
  "profile": "personal_search_rerank", "personalized": true }
```
`confidence.level = "low"` means the library holds nothing closely about the query (best cosine < 0.39) or the query does not look English;
results are still returned, the UI shows a "Weak match" banner. A blank / whitespace-only `q` returns `422 {"detail": "Query is empty"}`.
`personalize` is silently ignored for users with no interest vectors (cold start). Every search is written to `search_log` and, for the
signed-in user, recorded as a `search_query` event.

### `GET /api/feed?top_k=10` → `{results:[…, "reason"], cold_start, profile}`
No query: interest vectors → dense search → fusion → blend → seen-penalty → MMR → document-level topic quota → one exploration slot. Hidden, saved, self-authored and outlier items are excluded.

### `POST /api/events`  `{"document_id", "event_type": view|click|long_dwell|like|save|share|hide|not_interested|quick_bounce}`
Appended to the `events` table, applied to the in-RAM profile and persisted to `user_profiles` / `user_interests`. `404` unknown document, `422` bad type.
### `DELETE /api/me/history` — right to be forgotten: deletes the caller's events and profile.

## Documents

### `POST /api/documents`  `{"title": "", "text": "…"}` (≤ 400k chars)
→ `200 {status: accepted|updated|duplicate, document_id, n_chunks, n_sentences, n_tokens, topics:[…], is_outlier, topic_confidence, duplicate_of, duplicate_score, warnings:[…], similar_to:[…], seconds, timings}`
or `422 {detail, code}` with `code ∈ empty | too_short | unsupported_language | invalid`.
### `POST /api/documents/upload` — multipart `file` (.txt/.md/.html, ≤ 2 MB) + optional `title`; same response.
### `GET /api/documents?offset=0&limit=20&q=` → `{total, items:[{document_id, title, created_at, source, topics, is_outlier, n_chunks}]}` (newest first; `q` = title substring)
### `GET /api/documents/{id}` → full text, topics (soft), N_eff, per-chunk sections/previews, engagement, quality, `related[]`
### `DELETE /api/documents/{id}` (admin) → `{deleted, promoted_duplicate}` — removes Postgres rows (cascade), the HNSW/BM25 entries and, if it was the canonical copy of near-duplicates, promotes one of them.

## Demo helpers (the “un-entered data”)

### `GET  /api/demo/samples` → 88 held-out items `{id, kind, title, expect, preview, chars, ingested, document_id}`
### `POST /api/demo/samples/{id}/ingest` → same shape as ingest, or `{status:"rejected", code, message, expect}` (200) for inputs that are *supposed* to be rejected
### `POST /api/demo/samples/{id}/remove` (admin) — delete a previously ingested sample so it can be demoed again.

## Topics and insights

### `GET /api/topics` → `{themes:[{theme_id,label,keywords,n_documents,topics:[{topic_id,label,keywords,n_documents}]}]}`
### `GET /api/topics/{topic_id}/documents?limit=20` → ranked documents of a topic or theme (topic_page blend)
### `GET /api/insights/overview` → `{stats, boot, refit, users?}` (users only for admins)
### `GET /api/insights/analysis` / `GET /api/insights/analysis/{name}` — stored evaluation (`evaluation`) and scaling (`scaling`) results
### `POST /api/admin/refit` (admin) → `{started}`; runs topic discovery in a background thread (≈1–2 min for the demo tenant), keeps topic ids stable by centroid matching, re-assigns every unit and rebuilds user profiles from the event log.

## Errors
`401` missing/invalid/expired token (`WWW-Authenticate: Bearer`) · `403` admin only · `404` unknown id · `422` validation (`code` for ingest rejections).

## Environment variables
`STI_DATABASE_URL`, `STI_JWT_SECRET`, `STI_DEFAULT_TENANT` (nexio-hub), `STI_DEMO_MODE` (1), `STI_DEMO_PASSWORD` (demo1234), `STI_ACCESS_TTL`, `STI_REFRESH_TTL`.
