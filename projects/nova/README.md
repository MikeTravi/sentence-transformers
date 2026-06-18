# Nova — Whisky Recommendation Service

Nova is a FastAPI service that recommends whiskies using a combination of pgvector cosine similarity search and three ML models (content-based, collaborative filtering, hybrid). It runs on port **8000** and depends on a PostgreSQL database and the `flavor_scoring` service.

---

## Requirements

- Python 3.12+
- PostgreSQL 16 with the `pgvector` extension (provided by `pgvector/pgvector:pg16` in Docker)
- `flavor_scoring` service reachable at `FLAVOR_SCORING_URL`

---

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `DATABASE_URL` | Yes | — | PostgreSQL connection string |
| `FLAVOR_SCORING_URL` | No | `http://localhost:8001` | URL of the flavor scoring service |
| `API_KEY` | No | — | If set, all routes except `/health` require `X-API-Key: <value>`. Leave blank to disable auth in local dev. |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated CORS origins. Set to your frontend URL in production. |
| `MODELS_DIR` | No | `models` | Path to the directory containing the pre-trained `.pkl` model files. |

Copy `.env.example` to `.env` and fill in values before running locally.

---

## Running locally (without Docker)

```bash
# From repo root — install all packages
make install

# Run migrations against your local DB
make migrate

# Start the service
cd projects/nova
DATABASE_URL=postgresql://firetail:firetail@localhost:5432/firetail uvicorn app:app --reload --port 8000
```

---

## Running with Docker Compose

From the repo root this starts the DB, runs migrations, and then brings up both services:

```bash
make build   # build images
make run     # docker compose up (db → migrate → nova + flavor_scoring)
```

Nova will not start until migrations have completed successfully.

---

## Database migrations

Migrations live in `migrations/` and are run by `migrate.py` using asyncpg. The runner tracks applied files in a `schema_migrations` table and is safe to run multiple times.

```bash
make migrate
```

| File | What it does |
|---|---|
| `000_create_schema.sql` | Creates the base `whiskies` table |
| `001_add_flavor_vec.sql` | Adds the `flavor_vec` column and HNSW index via pgvector |
| `002_add_ratings.sql` | Creates the `ratings` table for user feedback |

To add a new migration, create a file named `NNN_description.sql` in the `migrations/` directory. It will be picked up and run in filename order on the next `make migrate`.

---

## Authentication

All routes except `/health` are protected by an API key when `API_KEY` is set.

Pass the key in the `X-API-Key` header:

```bash
curl http://localhost:8000/recommend?whisky=Lagavulin \
  -H "X-API-Key: your-secret-key"
```

A missing or wrong key returns `401`. When `API_KEY` is not set the check is skipped entirely — useful for local development.

---

## API reference

### `GET /health`
Always returns `{"status": "ok"}`. No auth required. Used by Docker healthchecks.

---

### `GET /recommend`
Vector similarity search. Returns whiskies most similar to a given whisky by flavor profile.

| Param | Type | Default | Description |
|---|---|---|---|
| `whisky` | string | — | Name of the reference whisky (case-insensitive). Omit to list all. |
| `n` | int | 5 | Number of results (1–50). |

```bash
GET /recommend?whisky=Lagavulin+16&n=5
```

```json
{
  "whisky": "Lagavulin 16",
  "n": 5,
  "recommendations": [
    {
      "whisky": "Ardbeg Uigeadail",
      "score": 0.9721,
      "flavor_profile": { "sweet": 12.1, "sour": 3.4, "salt": 8.9, "bitter": 5.2, "umami": 6.1, "oleo": 4.3 }
    }
  ]
}
```

---

### `POST /recommend`
Recommend by flavor profile or tasting note. Calls `flavor_scoring` internally when a tasting note is provided.

**Option A — direct flavor scores:**
```json
{
  "flavor_scores": { "sweet": 10.0, "sour": 2.0, "salt": 8.0, "bitter": 4.0, "umami": 5.0, "oleo": 3.0 },
  "n": 5
}
```

**Option B — tasting note (text):**
```json
{
  "tasting_note": { "nose": "smoky, peaty", "palate": "vanilla, oak", "finish": "long, dry" },
  "n": 5
}
```

```json
{
  "whisky": null,
  "recommendations": [
    { "whisky": "Lagavulin 16", "score": 0.9512, "flavor_profile": { ... } }
  ]
}
```

---

### `GET /recommend/content-based`
TF-IDF similarity over tasting notes text. Returns whiskies with similar note vocabulary.

| Param | Type | Default | Description |
|---|---|---|---|
| `whisky` | string | — | Name of the reference whisky. |
| `n` | int | 5 | Number of results (1–50). |

```json
{
  "whisky": "Macallan 18",
  "recommendations": [
    { "whisky": "Glenfarclas 15", "similarity_score": 0.87, "notes": "sherry oak vanilla dried fruit" }
  ]
}
```

Returns `503` if ML models are not loaded.

---

### `GET /recommend/collab`
Collaborative filtering via NMF matrix factorization. Personalised to a known user's rating history.

For users not present in the training data the response falls back to a general whisky list with `cold_start: true`.

| Param | Type | Default | Description |
|---|---|---|---|
| `user` | string | — | User identifier. |
| `n` | int | 5 | Number of results (1–50). |

```json
{
  "user": "User_1",
  "cold_start": false,
  "recommendations": [
    { "whisky": "Glenfiddich 12", "predicted_rating": 4.2 }
  ]
}
```

---

### `GET /recommend/hybrid`
Weighted combination of collaborative and content-based signals (`alpha=0.8` content, `0.2` collab by default). Falls back to a general list with `cold_start: true` for unknown users.

| Param | Type | Default | Description |
|---|---|---|---|
| `user` | string | — | User identifier. |
| `n` | int | 5 | Number of results (1–50). |

```json
{
  "user": "User_1",
  "cold_start": false,
  "recommendations": [
    { "whisky": "Oban 14", "hybrid_score": 3.91 }
  ]
}
```

---

### `POST /ratings`
Store or update a user rating. Ratings are persisted to the `ratings` table and used when retraining the collaborative and hybrid models offline.

```json
{ "user": "User_1", "whisky": "Lagavulin 16", "rating": 5 }
```

Returns `201` on success. Submitting a rating for a whisky the user has already rated updates the existing record.

> **Note:** Submitting a rating does not immediately affect recommendations. The collab and hybrid models must be retrained and redeployed to reflect new ratings. Run `make train-models` to retrain.

---

## ML models

Pre-trained model files are stored in `models/` and loaded at startup. If the directory is missing or any file fails to load, the service starts normally but the `/recommend/content-based`, `/recommend/collab`, and `/recommend/hybrid` routes return `503`.

| File | Model | Algorithm |
|---|---|---|
| `content_model.pkl` | `ContentBasedRecommender` | TF-IDF + cosine similarity on tasting notes |
| `collab_model.pkl` | `CollaborativeFilteringRecommender` | Non-negative Matrix Factorization (NMF) |
| `hybrid_model.pkl` | `HybridRecommender` | Weighted combination of content + collab |

To retrain all models from the repo root:

```bash
make train-models
```

---

## Project structure

```
projects/nova/
├── app.py               — FastAPI application, routes, auth
├── whisky_service.py    — DB queries (asyncpg)
├── utils.py             — Shared flavor profile helpers
├── migrate.py           — Migration runner
├── migrations/
│   ├── 000_create_schema.sql
│   ├── 001_add_flavor_vec.sql
│   └── 002_add_ratings.sql
├── models/              — Pre-trained .pkl files
├── Dockerfile
└── requirements.txt
```
