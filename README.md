# Firetail

A monorepo for whiskey analytics — flavor scoring and ML-powered recommendations.

## Services

| Service | Port | Purpose |
|---------|------|---------|
| `nova` | 8000 | Whiskey recommendation engine (cosine similarity + XGBoost models) |
| `flavor_scoring` | 8001 | Converts tasting notes (nose / palate / finish) into 6-dimensional flavor profiles |

Nova calls `flavor_scoring` when given a tasting note to score before recommending.

## Repository layout

```
firetail/
├── packages/
│   └── common/               # Shared Python package (firetail-common)
│       └── firetail_common/
│           ├── models.py     # Pydantic models shared by both services
│           └── logging.py    # Structured logging helper
├── projects/
│   ├── nova/                 # Recommendation service (port 8000)
│   │   ├── app.py
│   │   ├── test_recommender.py
│   │   ├── whisky_recommender.ipynb
│   │   └── Dockerfile
│   └── flavor_scoring/       # Flavor scoring service (port 8001)
│       ├── app.py
│       ├── flavor_scorer.py
│       ├── test_flavor_scorer.py
│       ├── flavor.csv
│       └── Dockerfile
├── k8s/                      # Kubernetes manifests
├── cloudbuild.yaml           # GCP Cloud Build CI/CD pipeline
├── docker-compose.yml        # Local orchestration
├── pyproject.toml            # Ruff / mypy / pytest config
├── requirements-dev.txt      # Dev tooling (pre-commit, ruff, mypy, pytest)
├── Makefile                  # Developer commands
└── .pre-commit-config.yaml   # Pre-commit hooks
```

## Getting started

**Prerequisites**: Python 3.12+, Docker & Docker Compose

### Local development (without Docker)

```bash
make install   # install all deps + pre-commit hooks
make test      # run all tests
make lint      # ruff + mypy
```

Run individual services:

```bash
# flavor_scoring
cd projects/flavor_scoring
uvicorn app:app --reload --port 8001

# nova (in a separate terminal)
cd projects/nova
FLAVOR_SCORING_URL=http://localhost:8001 uvicorn app:app --reload --port 8000
```

### Docker Compose

```bash
make build   # build images
make run     # start all services (nova waits for flavor_scoring to be healthy)
```

### Useful make targets

| Target | Description |
|--------|-------------|
| `make install` | Install all deps + pre-commit hooks |
| `make test` | Run all tests |
| `make test-nova` | Tests for nova only |
| `make test-flavor_scoring` | Tests for flavor_scoring only |
| `make lint` | ruff + mypy |
| `make format` | Auto-format with ruff |
| `make build` | Build Docker images |
| `make run` | Start all services via Docker Compose |
| `make clean` | Remove `__pycache__` and `.pytest_cache` |

## API reference

### flavor_scoring (port 8001)

```
GET  /health
POST /score
  Body: { "nose": "...", "palate": "...", "finish": "..." }
  Returns: { "sweet": float, "sour": float, "salt": float,
             "bitter": float, "umami": float, "oleo": float }
```

### nova (port 8000)

```
GET  /health
GET  /recommend?whisky=<name>&n=<int>
  Returns whiskeys most similar to the given whisky by flavor profile.

POST /recommend
  Body (option A — tasting note):
    { "tasting_note": { "nose": "...", "palate": "...", "finish": "..." }, "n": 5 }
  Body (option B — direct scores):
    { "flavor_scores": { "sweet": 45, "sour": 8, ... }, "n": 5 }
  Returns: { "whisky": null, "recommendations": [...] }
```

## Deployment

### Kubernetes (GKE)

Copy `.env.example` to `.env` and fill in GCP values, then:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/serviceaccount.yaml
kubectl apply -f k8s/flavor_scoring/
kubectl apply -f k8s/nova/
```

### Cloud Build

Push to the connected repository branch to trigger the pipeline defined in `cloudbuild.yaml`. It runs tests in parallel, then builds and pushes images to Artifact Registry, then deploys to GKE.

## License

[Add license here]
