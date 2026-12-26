"""Endpoint tests for the FastAPI backend using a lightweight fixture."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app, get_explainer, get_recommender
from src.engine.explainer import AnimeExplainer
from tests.test_recommender import _make_engine


def test_api_endpoints(tmp_path: Path) -> None:
    engine = _make_engine()
    explainer = AnimeExplainer(provider="none", cache_path=tmp_path / "cache.json")

    app.dependency_overrides[get_recommender] = lambda: engine
    app.dependency_overrides[get_explainer] = lambda: explainer

    try:
        client = TestClient(app)

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["anime_count"] == 4

        search_resp = client.get("/search", params={"q": "Death", "limit": 5})
        assert search_resp.status_code == 200
        assert len(search_resp.json()["results"]) >= 1

        rec_resp = client.get(
            "/recommend",
            params={"title": "Death Note", "top_k": 3, "exclude_franchise": True},
        )
        assert rec_resp.status_code == 200
        rec_data = rec_resp.json()
        assert rec_data["matched"]["title"] == "Death Note"
        assert rec_data["results"][0]["title"] == "Code Geass"
        assert rec_data["results"][0]["explanation"]

        missing_resp = client.get("/recommend", params={"title": "zzzzqqqqnonexistent"})
        assert missing_resp.status_code == 404
    finally:
        app.dependency_overrides.clear()
