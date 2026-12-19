"""API smoke tests against a quick results directory."""
import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(quick_results, monkeypatch_module):
    d, _ = quick_results
    monkeypatch_module.setenv("MEDFED_RESULTS_DIR", str(d))
    from api.main import app
    return TestClient(app)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health_and_results(client):
    assert client.get("/health").json()["status"] == "ok"
    names = client.get("/results").json()["results"]
    assert "e4_attack_matrix" in names
    assert "matrix" in client.get("/results/e4_attack_matrix").json()
    assert client.get("/results/nope").status_code == 404
    assert client.get("/results/..%2Fsecret").status_code in (400, 404)


def test_run_attack_trust_flags_attacker(client):
    r = client.post("/run/attack", json={"attack": "poison", "defense": "trust", "rounds": 6})
    assert r.status_code == 200
    body = r.json()
    assert len(body["curve"]) == 6
    assert body["trust_last_round"]["MediPlus"]["action"] in ("flag", "quarantine")


def test_run_attack_validation(client):
    assert client.post("/run/attack", json={"attack": "bogus"}).status_code == 422
    assert client.post("/run/attack", json={"rounds": 1000}).status_code == 422


def test_ledger_and_projection(client):
    led = client.get("/ledger").json()
    assert set(led["hospitals"]) == {"CityCare", "RuralHealth", "HeartFirst", "MediPlus"}
    pr = client.post("/ledger/project", json={"hospital": 1, "sigma": 0.5, "rounds": 50}).json()
    assert pr["would_exceed"] is True and pr["projected_epsilon"] > pr["current_epsilon"]


def test_passport_verify_and_tamper(client):
    body = client.get("/passport").json()
    assert body["verification"] == {"signature_valid": True, "artifact_matches": True}
    p = json.loads(json.dumps(body["passport"]))
    p["approval_status"] = "approved"
    assert client.post("/passport/verify", json=p).json()["signature_valid"] is False
