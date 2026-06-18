import os
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import httpx
import pgvector.asyncpg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from firetail_common.logging import get_logger
from firetail_common.models import (
    FlavorProfile,
    RatingRequest,
    RecommendRequest,
    RecommendResponse,
)
from utils import profile_to_vec
from whisky_service import WhiskyService
from ml_models.train import load_models

FLAVOR_SCORING_URL = os.getenv("FLAVOR_SCORING_URL", "http://localhost:8001")
MODELS_DIR = os.getenv("MODELS_DIR", "models")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
API_KEY = os.getenv("API_KEY")

logger = get_logger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(key: str | None = Security(_api_key_header)) -> None:
    """Reject requests with a wrong or missing key. No-op when API_KEY is not configured."""
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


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
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# All routes except /health require a valid API key.
router = APIRouter(dependencies=[Depends(verify_api_key)])


@app.get("/health")
def health():
    return {"status": "ok"}


@router.get("/recommend")
async def recommend(
    request: Request,
    whisky: str | None = None,
    n: int = Query(5, ge=1, le=50),
):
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


@router.post("/recommend", response_model=RecommendResponse)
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
        query_vec = profile_to_vec(FlavorProfile(**resp.json()))
    elif req.flavor_scores:
        query_vec = profile_to_vec(req.flavor_scores)
    else:
        raise HTTPException(status_code=422, detail="Provide tasting_note or flavor_scores")

    recs = await service.query_similar(query_vec, exclude_name=None, limit=req.n)
    logger.info("POST /recommend n=%d results=%d", req.n, len(recs))
    return RecommendResponse(whisky=None, recommendations=recs)


@router.get("/recommend/content-based")
def recommend_content_based(
    request: Request,
    whisky: str,
    n: int = Query(5, ge=1, le=50),
):
    content_model = request.app.state.content_model
    if not content_model:
        raise HTTPException(status_code=503, detail="ML models not loaded")

    try:
        recommendations = content_model.recommend(whisky, n_recommendations=n)
        logger.info("GET /recommend/content-based whisky=%s n=%d", whisky, n)
        return {"whisky": whisky, "recommendations": recommendations.to_dict("records")}
    except IndexError:
        raise HTTPException(status_code=404, detail=f"Whisky '{whisky}' not found")


@router.get("/recommend/collab")
async def recommend_collab(
    request: Request,
    user: str,
    n: int = Query(5, ge=1, le=50),
):
    collab_model = request.app.state.collab_model
    if not collab_model:
        raise HTTPException(status_code=503, detail="ML models not loaded")

    try:
        recs = collab_model.recommend_for_user(user, n_recommendations=n)
        logger.info("GET /recommend/collab user=%s n=%d", user, n)
        return {"user": user, "cold_start": False, "recommendations": recs.to_dict("records")}
    except KeyError:
        service: WhiskyService = request.app.state.whisky_service
        fallback = await service.list_all_whiskies(limit=n)
        logger.info("GET /recommend/collab user=%s cold_start=True n=%d", user, n)
        return {
            "user": user,
            "cold_start": True,
            "recommendations": [{"whisky": r.whisky, "predicted_rating": 0.0} for r in fallback],
        }


@router.get("/recommend/hybrid")
async def recommend_hybrid(
    request: Request,
    user: str,
    n: int = Query(5, ge=1, le=50),
):
    hybrid_model = request.app.state.hybrid_model
    if not hybrid_model:
        raise HTTPException(status_code=503, detail="ML models not loaded")

    try:
        recs = hybrid_model.recommend_for_user(user, n_recommendations=n)
        logger.info("GET /recommend/hybrid user=%s n=%d", user, n)
        return {"user": user, "cold_start": False, "recommendations": recs.to_dict("records")}
    except KeyError:
        service: WhiskyService = request.app.state.whisky_service
        fallback = await service.list_all_whiskies(limit=n)
        logger.info("GET /recommend/hybrid user=%s cold_start=True n=%d", user, n)
        return {
            "user": user,
            "cold_start": True,
            "recommendations": [{"whisky": r.whisky, "hybrid_score": 0.0} for r in fallback],
        }


@router.post("/ratings", status_code=201)
async def submit_rating(request: Request, req: RatingRequest):
    service: WhiskyService = request.app.state.whisky_service
    await service.add_rating(req.user, req.whisky, req.rating)
    logger.info("POST /ratings user=%s whisky=%s rating=%d", req.user, req.whisky, req.rating)
    return {"status": "ok"}


app.include_router(router)
