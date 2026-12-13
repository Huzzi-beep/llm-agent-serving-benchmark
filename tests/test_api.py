import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.server import CASES, app  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_chat_escalates_fraud_report():
    case = next(c for c in CASES if c.category == "unauthorised" and c.style == "plain")
    r = client.post("/chat", json={"customer_id": case.customer_id, "message": case.message})
    assert r.status_code == 200
    assert r.json()["decision"] == "escalate"


def test_unknown_customer_is_404():
    assert client.post("/chat", json={"customer_id": "NOPE", "message": "hi"}).status_code == 404
