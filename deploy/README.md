# Deploy (planned)

Each service keeps its own `Dockerfile` next to its code; this folder wires them together.

```
deploy/
├── docker-compose.yml       # dev: db + backend (api) + worker + frontend
├── docker-compose.prod.yml  # prod overrides
├── nginx/                   # reverse proxy: serves the frontend build, /api -> backend
├── env/                     # .env.example per environment (no secrets in git)
└── k8s/ or terraform/       # only when needed
```
