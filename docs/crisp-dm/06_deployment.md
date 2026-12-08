# Phase 6 — Deployment

**Owner:** Part A (CRISP-DM linkage); web app, Docker, CI & cloud pipeline by Part D.

## 6.1 Production Architecture
- **Artifact handoff:** Training exports a self-contained run folder (`embeddings.npz`, `ids.npz`, `seen.npz`, `archetypes.npz`, `archetypes.json`, `items.parquet`, `config.yaml`, `metrics.json`) with **no PyTorch or GPU requirement at serving time**.
- **REST API & Web App:** FastAPI serves recommendations, archetype profiles, live remixing, similar games, and new-user `POST /recommend` fold-in (using Part B's fold-in function), backed by a public web frontend featuring Recommend ("build my library"), Archetype Explorer, Remix Sliders, Metrics Dashboard, Design Choices, and CRISP-DM documentation.
- **Cloud Pipeline & MLOps:** Automated cloud stages (`prepare` → `compare` on GPU → evaluation plots → quality gate beating Item-kNN → model registration), Docker + `docker-compose` + `Makefile`, and GitHub Actions CI running pytest on every pull request.

## 6.2 Monitoring & Retraining Plan
- **Service health:** `/health` endpoint checks loaded user/item/archetype counts; latency tracked per request.
- **Quality & drift monitoring:** Track recommendation coverage, popularity shift, and user feedback / remix interactions over time.
- **Retraining trigger:** Re-run the cloud pipeline when new Steam catalogue releases accumulate or when offline validation nDCG@20 / coverage degrades below the Phase 1 gate (beating Item-kNN).
