"""Inbox API used when a phone comes back into range."""

from pathlib import Path

from fastapi.testclient import TestClient

from cropadv.api import build_app


def test_case_round_trip(tmp_path: Path):
    app = build_app(queue_path=tmp_path / "inbox.sqlite", web_dir=tmp_path / "missing-web")
    client = TestClient(app)
    health = client.get("/v1/health")
    assert health.status_code == 200
    created = client.post(
        "/v1/cases",
        json={"label": "leaf_rust", "confidence": 0.41, "reasons": ["low_confidence"], "note": "south block"},
    )
    assert created.status_code == 200
    case_id = created.json()["id"]
    listed = client.get("/v1/cases", params={"status": "pending"})
    assert listed.json()["cases"][0]["note"] == "south block"
    acked = client.post(f"/v1/cases/{case_id}/ack")
    assert acked.json()["status"] == "synced"
    assert client.get("/v1/cases", params={"status": "pending"}).json()["cases"] == []


def test_search_finds_rust(tmp_path: Path):
    app = build_app(queue_path=tmp_path / "inbox.sqlite", web_dir=tmp_path / "missing-web")
    client = TestClient(app)
    hits = client.get("/v1/search", params={"q": "orange powder underside"}).json()["hits"]
    assert hits[0]["id"] == "leaf_rust"
