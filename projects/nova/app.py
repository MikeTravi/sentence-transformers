import os
from contextlib import asynccontextmanager

import asyncpg
import httpx
import numpy as np
import pgvector.asyncpg
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from firetail_common.logging import get_logger
from firetail_common.models import (
    FlavorProfile,
    RecommendRequest,
    RecommendResponse,
    WhiskyRecommendation,
)

FLAVOR_SCORING_URL = os.getenv("FLAVOR_SCORING_URL", "http://localhost:8001")

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is required")
    pool = await asyncpg.create_pool(database_url, min_size=2, max_size=10)
    await pgvector.asyncpg.register_vector(pool)
    app.state.pool = pool
    logger.info("DB pool ready")
    yield
    await pool.close()
    logger.info("DB pool closed")


app = FastAPI(title="Nova Whisky Recommender", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _profile_to_vec(fp: FlavorProfile) -> np.ndarray:
    return np.array([fp.sweet, fp.sour, fp.salt, fp.bitter, fp.umami, fp.oleo])


def _row_to_recommendation(row: asyncpg.Record) -> WhiskyRecommendation:
    return WhiskyRecommendation(
        whisky=row["name"],
        score=round(float(row["score"]), 4),
        flavor_profile=FlavorProfile(
            sweet=row["sweet"],
            sour=row["sour"],
            salt=row["salt"],
            bitter=row["bitter"],
            umami=row["umami"],
            oleo=row["oleo"],
        ),
    )


async def _query_similar(
    pool: asyncpg.Pool,
    query_vec: np.ndarray,
    exclude_name: str | None,
    n: int,
) -> list[WhiskyRecommendation]:
    rows = await pool.fetch(
        """
        SELECT name, sweet, sour, salt, bitter, umami, oleo,
               1 - (flavor_vec <=> $1) AS score
        FROM whiskies
        WHERE flavor_vec IS NOT NULL
          AND ($2::text IS NULL OR name NOT ILIKE $2)
        ORDER BY flavor_vec <=> $1
        LIMIT $3
        """,
        query_vec,
        exclude_name,
        n,
    )
    return [_row_to_recommendation(r) for r in rows]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend")
async def recommend(request: Request, whisky: str | None = None, n: int = 5):
    pool: asyncpg.Pool = request.app.state.pool

    if whisky:
        row = await pool.fetchrow(
            "SELECT flavor_vec FROM whiskies WHERE name ILIKE $1", whisky
        )
        if not row or row["flavor_vec"] is None:
            raise HTTPException(status_code=404, detail=f"Whisky '{whisky}' not found")
        recs = await _query_similar(pool, np.array(row["flavor_vec"]), exclude_name=whisky, n=n)
    else:
        rows = await pool.fetch(
            "SELECT name, sweet, sour, salt, bitter, umami, oleo, 1.0::float AS score "
            "FROM whiskies ORDER BY name LIMIT $1",
            n,
        )
        recs = [_row_to_recommendation(r) for r in rows]

    logger.info("GET /recommend whisky=%s n=%d results=%d", whisky, n, len(recs))
    return {"whisky": whisky, "n": n, "recommendations": [r.model_dump() for r in recs]}


@app.post("/recommend", response_model=RecommendResponse)
async def recommend_by_profile(request: Request, req: RecommendRequest) -> RecommendResponse:
    pool: asyncpg.Pool = request.app.state.pool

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
        query_vec = _profile_to_vec(FlavorProfile(**resp.json()))
    elif req.flavor_scores:
        query_vec = _profile_to_vec(req.flavor_scores)
    else:
        raise HTTPException(status_code=422, detail="Provide tasting_note or flavor_scores")

    recs = await _query_similar(pool, query_vec, exclude_name=None, n=req.n)
    logger.info("POST /recommend n=%d results=%d", req.n, len(recs))
    return RecommendResponse(whisky=None, recommendations=recs)
