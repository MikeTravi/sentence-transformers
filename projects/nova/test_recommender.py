from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_recommend_defaults():
    response = client.get("/recommend")
    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
    assert data["n"] == 5


def test_recommend_with_params():
    response = client.get("/recommend?whisky=Glenfiddich&n=3")
    assert response.status_code == 200
    data = response.json()
    assert data["whisky"] == "Glenfiddich"
    assert data["n"] == 3
