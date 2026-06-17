from __future__ import annotations

from fastapi.testclient import TestClient

from docextract.api import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_extract_endpoint():
    resp = client.post("/extract", json={"text": "Email: jo@acme.test\nCompany: Acme"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["record"]["email"]["value"] == "jo@acme.test"
    assert body["status"] in {"accepted", "needs_review"}


def test_batch_splits_accepted_and_review():
    docs = [
        "Name: A B\nCompany: C\nRole: R\nEmail: a@b.test\nPhone: +44 20 7946 0321\nquote please",
        "just a vague note with nothing useful",
    ]
    resp = client.post("/extract/batch", json={"documents": docs})
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total"] == 2
    assert body["summary"]["accepted"] + body["summary"]["needs_review"] == 2


def test_oversize_text_rejected():
    resp = client.post("/extract", json={"text": "x" * 20_001})
    assert resp.status_code == 422  # exceeds MAX_TEXT


def test_empty_text_rejected():
    resp = client.post("/extract", json={"text": ""})
    assert resp.status_code == 422


class _Raises:
    name = "boom"

    def extract(self, **_):
        raise RuntimeError("provider down")


def test_provider_failure_returns_503(monkeypatch):
    monkeypatch.setattr("docextract.api._provider", _Raises())
    resp = client.post("/extract", json={"text": "anything"})
    assert resp.status_code == 503
    assert "traceback" not in resp.text.lower()  # no stack leak


def test_batch_isolates_failures(monkeypatch):
    class _FailSecond:
        name = "flaky"

        def __init__(self):
            self.n = 0

        def extract(self, **_):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("boom")
            return {"email": {"value": "a@b.test", "confidence": 0.95}}

    monkeypatch.setattr("docextract.api._provider", _FailSecond())
    resp = client.post("/extract/batch", json={"documents": ["a@b.test", "x", "c@d.test"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total"] == 3
    assert body["summary"]["failed"] == 1  # one bad doc isolated
    assert body["summary"]["accepted"] + body["summary"]["needs_review"] == 2  # rest still processed


def test_batch_oversize_doc_rejected():
    resp = client.post("/extract/batch", json={"documents": ["x" * 20_001]})
    assert resp.status_code == 422
