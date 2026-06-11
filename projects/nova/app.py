import os
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import httpx
import pgvector.asyncpg
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from firetail_common.logging import get_logger
from firetail_common.models import FlavorProfile, RecommendRequest, RecommendResponse
from whisky_service import WhiskyService
from ml_models.train import load_models

FLAVOR_SCORING_URL = os.getenv("FLAVOR_SCORING_URL", "http://localhost:8001")
MODELS_DIR = os.getenv("MODELS_DIR", "models")

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is required")
    pool = await asyncpg.create_pool(database_url, min_size=2, max_size=10)
    await pgvector.asyncpg.register_vector(pool)
    app.state.pool = pool
    app.state.whisky_service = WhiskyService(pool)
    logger.info("DB pool ready")
    
    # Load ML models if available
    models_path = Path(MODELS_DIR)
    if models_path.exists():
        try:
            content_model, collab_model, hybrid_model = load_models(MODELS_DIR)
            app.state.content_model = content_model
            app.state.collab_model = collab_model
            app.state.hybrid_model = hybrid_model
            logger.info("ML models loaded from %s", MODELS_DIR)
        except Exception as e:
            logger.warning("Failed to load ML models: %s", e)
            app.state.content_model = None
            app.state.collab_model = None
            app.state.hybrid_model = None
    else:
        logger.info("Models directory not found at %s", MODELS_DIR)
        app.state.content_model = None
        app.state.collab_model = None
        app.state.hybrid_model = None
    
    yield
    await pool.close()
    logger.info("DB pool closed")


app = FastAPI(title="Nova Whisky Recommender", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend")
async def recommend(request: Request, whisky: str | None = None, n: int = 5):
    service: WhiskyService = request.app.state.whisky_service

    if whisky:
        flavor_vec = await service.get_flavor_vector(whisky)
        if flavor_vec is None:
            raise HTTPException(status_code=404, detail=f"Whisky '{whisky}' not found")
        recs = await service.query_similar(flavor_vec, exclude_name=whisky, limit=n)
    else:
        recs = await service.list_all_whiskies(limit=n)

    logger.info("GET /recommend whisky=%s n=%d results=%d", whisky, n, len(recs))
    return {"whisky": whisky, "n": n, "recommendations": [r.model_dump() for r in recs]}


@app.post("/recommend", response_model=RecommendResponse)
async def recommend_by_profile(request: Request, req: RecommendRequest) -> RecommendResponse:
    service: WhiskyService = request.app.state.whisky_service

    if req.tasting_note:
        async with httpx.AsyncClient() as client:
            try:
                resp = await client.post(
                    f"{FLAVOR_SCORING_URL}/score",
                    json=req.tasting_note.model_dump(),
                    timeout=10.0,
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                logger.error("flavor_scoring call failed: %s", exc)
                raise HTTPException(status_code=502, detail="flavor_scoring service unavailable")
        query_vec = service.profile_to_vec(FlavorProfile(**resp.json()))
    elif req.flavor_scores:
        query_vec = service.profile_to_vec(req.flavor_scores)
    else:
        raise HTTPException(status_code=422, detail="Provide tasting_note or flavor_scores")

    recs = await service.query_similar(query_vec, exclude_name=None, limit=req.n)
    logger.info("POST /recommend n=%d results=%d", req.n, len(recs))
    return RecommendResponse(whisky=None, recommendations=recs)


@app.get("/recommend/content-based")
def recommend_content_based(request: Request, whisky: str, n: int = 5):
    """Content-based recommendations using ML model (tasting notes similarity)"""
    content_model = request.app.state.content_model
    if not content_model:
        raise HTTPException(status_code=503, detail="ML models not loaded")
    
    try:
        recommendations = content_model.recommend(whisky, n_recommendations=n)
        logger.info("GET /recommend/content-based whisky=%s n=%d", whisky, n)
        return {"whisky": whisky, "recommendations": recommendations.to_dict('records')}
    except IndexError:
        raise HTTPException(status_code=404, detail=f"Whisky '{whisky}' not found")
