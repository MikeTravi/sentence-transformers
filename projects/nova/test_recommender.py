import os
import sys
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import app  # noqa: E402

SAMPLE_VEC = np.array([45.0, 8.0, 3.0, 12.0, 18.0, 4.0])

SAMPLE_ROWS = [
    {
        "name": "Macallan 12",
        "sweet": 50.0,
        "sour": 5.0,
        "salt": 3.0,
        "bitter": 10.0,
        "umami": 20.0,
        "oleo": 2.0,
        "score": 0.98,
    }
]


def _make_mock_pool():
    pool = AsyncMock()
    pool.fetchrow = AsyncMock(return_value={"flavor_vec": SAMPLE_VEC})
    pool.fetch = AsyncMock(return_value=SAMPLE_ROWS)
    pool.close = AsyncMock()
    return pool


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://test/test")
    mock_pool = _make_mock_pool()
    with (
        patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)),
        patch("pgvector.asyncpg.register_vector", new=AsyncMock()),
    ):
        with TestClient(app) as c:
            yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_recommend_defaults(client):
    response = client.get("/recommend")
    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
    assert data["n"] == 5


def test_recommend_with_params(client):
    response = client.get("/recommend?whisky=Glenfiddich&n=3")
    assert response.status_code == 200
    data = response.json()
    assert data["whisky"] == "Glenfiddich"
    assert data["n"] == 3
