"""
Unit tests for the demo Flask application.
These run inside the CI/CD pipeline and their pass/fail counts
are captured as features for the ML model.
"""
import json
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


# ── Health & Root ─────────────────────────────────────────────────────────────

def test_index_returns_200(client):
    resp = client.get("/")
    assert resp.status_code == 200


def test_index_contains_service_key(client):
    resp = client.get("/")
    data = json.loads(resp.data)
    assert "service" in data
    assert data["service"] == "devops-ai-demo"


def test_health_returns_healthy(client):
    resp = client.get("/health")
    data = json.loads(resp.data)
    assert data["status"] == "healthy"


# ── Compute endpoint ──────────────────────────────────────────────────────────

def test_compute_default(client):
    resp = client.post("/compute", json={"n": 5})
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "result" in data


def test_compute_n1(client):
    resp = client.post("/compute", json={"n": 1})
    data = json.loads(resp.data)
    assert data["result"] == "1"


def test_compute_n3(client):
    resp = client.post("/compute", json={"n": 3})
    # 1! + 2! + 3! = 1 + 2 + 6 = 9
    data = json.loads(resp.data)
    assert data["result"] == "9"


# ── Items endpoint ────────────────────────────────────────────────────────────

def test_get_items_returns_list(client):
    resp = client.get("/items")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert "items" in data
    assert isinstance(data["items"], list)


def test_get_items_count(client):
    resp = client.get("/items")
    data = json.loads(resp.data)
    assert data["count"] == 5


def test_get_single_item_valid(client):
    resp = client.get("/items/1")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["id"] == 1


def test_get_single_item_invalid(client):
    resp = client.get("/items/9999")
    assert resp.status_code == 404


def test_get_item_value_calculation(client):
    resp = client.get("/items/2")
    data = json.loads(resp.data)
    assert abs(data["value"] - 6.28) < 0.01
