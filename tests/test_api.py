import pytest
from fastapi.testclient import TestClient

from ticketrouter.api import app
from ticketrouter.ner import extract

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_ner():
    labels = {e["label"] for e in extract("ORD-12345 cost Rs 500, mail a@b.com")}
    assert labels == {"ORDER_ID", "AMOUNT", "EMAIL"}

def test_route(client):
    r = client.post("/v1/tickets/route", json={"text": "URGENT, our business is stopped! I cannot log in."})
    assert r.status_code == 200 and r.json()["escalate"] and r.json()["queue"] == "human-triage"

def test_validation(client):
    assert client.post("/v1/tickets/route", json={"text": "  "}).status_code == 422

def test_auth(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "s3cret")
    assert client.post("/v1/tickets/route", json={"text": "hello there"}).status_code == 401
