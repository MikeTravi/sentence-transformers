import os

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException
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

app = FastAPI(title="Nova Whisky Recommender", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Whisky catalog: [sweet, sour, salt, bitter, umami, oleo]
WHISKY_CATALOG: dict[str, list[float]] = {
    "Glenfiddich 12": [45, 8, 3, 12, 18, 4],
    "Macallan 12": [50, 5, 3, 10, 20, 2],
    "Balvenie DoubleWood": [48, 6, 4, 10, 20, 2],
    "Glenlivet 12": [42, 12, 3, 10, 18, 5],
    "Lagavulin 16": [20, 5, 35, 50, 8, 12],
    "Laphroaig 10": [15, 8, 40, 55, 5, 15],
    "Ardbeg 10": [18, 10, 35, 52, 6, 14],
    "Bowmore 12": [25, 8, 30, 40, 10, 12],
    "Oban 14": [35, 8, 20, 25, 15, 10],
    "Dalmore 12": [52, 6, 5, 15, 22, 3],
    "Springbank 10": [35, 12, 22, 30, 15, 8],
    "Jameson": [38, 8, 3, 8, 15, 3],
    "Maker's Mark": [55, 5, 2, 10, 15, 2],
    "Buffalo Trace": [50, 6, 3, 12, 18, 2],
    "Yamazaki 12": [48, 7, 4, 12, 20, 3],
    "Hibiki Harmony": [45, 8, 4, 10, 18, 3],
}


def _profile_to_list(fp: FlavorProfile) -> list[float]:
    return [fp.sweet, fp.sour, fp.salt, fp.bitter, fp.umami, fp.oleo]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def _top_n(query: list[float], exclude: str | None, n: int) -> list[WhiskyRecommendation]:
    scored = [
        (name, _cosine_similarity(query, profile))
        for name, profile in WHISKY_CATALOG.items()
        if name != exclude
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [
        WhiskyRecommendation(
            whisky=name,
            score=round(score, 4),
            flavor_profile=FlavorProfile(
                sweet=WHISKY_CATALOG[name][0],
                sour=WHISKY_CATALOG[name][1],
                salt=WHISKY_CATALOG[name][2],
                bitter=WHISKY_CATALOG[name][3],
                umami=WHISKY_CATALOG[name][4],
                oleo=WHISKY_CATALOG[name][5],
            ),
        )
        for name, score in scored[:n]
    ]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend")
def recommend(whisky: str | None = None, n: int = 5):
    if whisky and whisky in WHISKY_CATALOG:
        recs = _top_n(WHISKY_CATALOG[whisky], exclude=whisky, n=n)
    else:
        recs = [
            WhiskyRecommendation(
                whisky=name,
                score=1.0,
                flavor_profile=FlavorProfile(
                    sweet=p[0], sour=p[1], salt=p[2], bitter=p[3], umami=p[4], oleo=p[5]
                ),
            )
            for name, p in list(WHISKY_CATALOG.items())[:n]
        ]
    logger.info("GET /recommend whisky=%s n=%d results=%d", whisky, n, len(recs))
    return {"whisky": whisky, "n": n, "recommendations": [r.model_dump() for r in recs]}


@app.post("/recommend", response_model=RecommendResponse)
async def recommend_by_profile(req: RecommendRequest) -> RecommendResponse:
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
        query = _profile_to_list(FlavorProfile(**resp.json()))
    elif req.flavor_scores:
        query = _profile_to_list(req.flavor_scores)
    else:
        raise HTTPException(status_code=422, detail="Provide tasting_note or flavor_scores")

    recs = _top_n(query, exclude=None, n=req.n)
    logger.info("POST /recommend n=%d results=%d", req.n, len(recs))
    return RecommendResponse(whisky=None, recommendations=recs)
