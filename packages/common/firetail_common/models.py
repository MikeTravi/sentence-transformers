from __future__ import annotations

from pydantic import BaseModel, Field


class TastingNote(BaseModel):
    nose: str
    palate: str
    finish: str


class FlavorProfile(BaseModel):
    sweet: float = Field(ge=0)
    sour: float = Field(ge=0)
    salt: float = Field(ge=0)
    bitter: float = Field(ge=0)
    umami: float = Field(ge=0)
    oleo: float = Field(ge=0)


class WhiskyRecommendation(BaseModel):
    whisky: str
    score: float = Field(ge=0, le=1)
    flavor_profile: FlavorProfile | None = None


class RatingRequest(BaseModel):
    user: str
    whisky: str
    rating: int = Field(ge=1, le=5)


class RecommendRequest(BaseModel):
    tasting_note: TastingNote | None = None
    flavor_scores: FlavorProfile | None = None
    n: int = Field(default=5, ge=1, le=50)


class RecommendResponse(BaseModel):
    whisky: str | None
    recommendations: list[WhiskyRecommendation]
