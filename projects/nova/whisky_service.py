"""Whisky recommendation service with database operations."""

import asyncpg
import numpy as np
from firetail_common.models import FlavorProfile, WhiskyRecommendation


class WhiskyService:
    """Service for whisky recommendations using vector similarity search."""

    def __init__(self, pool: asyncpg.Pool):
        """Initialize with database connection pool.

        Args:
            pool: asyncpg connection pool
        """
        self.pool = pool

    @staticmethod
    def _row_to_recommendation(row: asyncpg.Record) -> WhiskyRecommendation:
        """Convert database row to recommendation object."""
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

    async def get_flavor_vector(self, whisky_name: str) -> np.ndarray | None:
        """Get flavor vector for a specific whisky.

        Args:
            whisky_name: Name of the whisky

        Returns:
            Flavor vector or None if not found
        """
        row = await self.pool.fetchrow(
            "SELECT flavor_vec FROM whiskies WHERE name ILIKE $1", whisky_name
        )
        return np.array(row["flavor_vec"]) if row and row["flavor_vec"] else None

    async def query_similar(
        self,
        query_vec: np.ndarray,
        exclude_name: str | None = None,
        limit: int = 5,
    ) -> list[WhiskyRecommendation]:
        """Query similar whiskies using vector similarity.

        Args:
            query_vec: Query flavor vector
            exclude_name: Whisky name to exclude from results
            limit: Maximum number of results

        Returns:
            List of similar whisky recommendations
        """
        rows = await self.pool.fetch(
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
            limit,
        )
        return [self._row_to_recommendation(r) for r in rows]

    async def add_rating(self, user: str, whisky: str, rating: int) -> None:
        """Insert or update a user rating for a whisky.

        Args:
            user: User identifier
            whisky: Whisky name
            rating: Rating value 1-5
        """
        await self.pool.execute(
            """
            INSERT INTO ratings ("user", whisky, rating)
            VALUES ($1, $2, $3)
            ON CONFLICT ("user", whisky) DO UPDATE SET rating = EXCLUDED.rating, updated_at = NOW()
            """,
            user,
            whisky,
            rating,
        )

    async def list_all_whiskies(self, limit: int = 5) -> list[WhiskyRecommendation]:
        """Get all whiskies with default score.

        Args:
            limit: Maximum number of results

        Returns:
            List of whiskies
        """
        rows = await self.pool.fetch(
            """
            SELECT name, sweet, sour, salt, bitter, umami, oleo, 1.0::float AS score
            FROM whiskies
            ORDER BY name
            LIMIT $1
            """,
            limit,
        )
        return [self._row_to_recommendation(r) for r in rows]
