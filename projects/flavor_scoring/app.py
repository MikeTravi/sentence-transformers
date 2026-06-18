import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from flavor_scorer import FlavorScorer
from firetail_common.logging import get_logger
from firetail_common.models import FlavorProfile, TastingNote

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
logger = get_logger(__name__)


def load_flavor_data():
    """Load and cache flavor data from CSV."""
    flavor_df = pd.read_csv(os.path.join(DATA_DIR, "flavor.csv"))
    return flavor_df.iloc[:, 1:8]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize app state with cached data and scorer instance."""
    try:
        app.state.flavor_df = load_flavor_data()
        app.state.scorer = FlavorScorer()
        logger.info("Flavor data loaded and scorer initialized")
    except Exception as e:
        logger.error("Failed to initialize flavor data: %s", e)
        raise
    yield
    logger.info("Flavor scoring service shutdown")


app = FastAPI(title="Flavor Scoring Service", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=FlavorProfile)
def score(tasting_note: TastingNote) -> FlavorProfile:
    """Score tasting note and return flavor profile."""
    try:
        flavor_df = app.state.flavor_df
        scorer = app.state.scorer
        note = tasting_note.model_dump()

        result = scorer.calculate_tasting_score_from_dict(note, flavor_df)
        profile = FlavorProfile(
            sweet=round(float(result[0]), 3),
            sour=round(float(result[1]), 3),
            salt=round(float(result[2]), 3),
            bitter=round(float(result[3]), 3),
            umami=round(float(result[4]), 3),
            oleo=round(float(result[5]), 3),
        )
        logger.info(
            "POST /score sweet=%.3f sour=%.3f salt=%.3f bitter=%.3f umami=%.3f oleo=%.3f",
            profile.sweet,
            profile.sour,
            profile.salt,
            profile.bitter,
            profile.umami,
            profile.oleo,
        )
        return profile
    except Exception as e:
        logger.error("score failed: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
