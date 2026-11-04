# Dashboard (frontend)

React + TypeScript + Tailwind, built with Vite. See the [project README](../README.md#running-the-api--dashboard) for how to run this -- in short, `../run.sh --dev` for hot-reload development, or `../run.sh` to build and have the FastAPI backend serve it.

```
src/
  api.ts             typed fetch client for the backend (api/main.py)
  types.ts           mirrors api/schemas.py
  App.tsx            top-level state: selected tenant/user, layout
  components/
    ui.tsx             shared primitives (Button, Card, Badge, Input, ...)
    Header.tsx, TenantList.tsx, UserList.tsx, IngestDrawer.tsx
    FeedPanel.tsx, SearchPanel.tsx, EventsPanel.tsx
    DocumentsPanel.tsx, TopicsPanel.tsx, ResultCard.tsx
```

In dev (`npm run dev`), `vite.config.ts` proxies API paths to the backend
on `:8000` so the app can always use relative URLs. In production
(`npm run build`), those same relative URLs resolve against whatever
origin serves the built app -- the backend, at `/ui/` (set via `base` in
`vite.config.ts`).
