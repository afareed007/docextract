from __future__ import annotations

from docextract.agent import extract_record
from docextract.config import Settings
from docextract.providers import MockProvider
from docextract.schema import Lead, record_confidence

SETTINGS = Settings()


def test_returns_valid_schema():
    text = "Name: Jo Bloggs\nCompany: Acme\nEmail: jo@acme.test"
    result = extract_record(text, MockProvider(), SETTINGS)
    # record must validate against the schema
    Lead.model_validate(result["record"])
    assert result["record"]["email"]["value"] == "jo@acme.test"
    assert 0.0 <= result["confidence"] <= 1.0


def test_rich_doc_is_accepted():
    text = (
        "Name: Sarah Whitfield\nCompany: Northwind Ltd\nRole: Head of Data\n"
        "Email: sarah@northwind.test\nPhone: +44 20 7946 0321\n"
        "We'd like a quote."
    )
    result = extract_record(text, MockProvider(), SETTINGS)
    assert result["status"] == "accepted"
    assert result["confidence"] >= SETTINGS.confidence_threshold


def test_sparse_doc_routes_to_needs_review():
    result = extract_record("reach me at dana@acme.test", MockProvider(), SETTINGS)
    assert result["status"] == "needs_review"  # only one field → low confidence


def test_malformed_email_is_validated_not_trusted():
    class BadEmailProvider:
        name = "bad"

        def extract(self, **_):
            return {
                "full_name": {"value": "X", "confidence": 0.9},
                "email": {"value": "not-an-email", "confidence": 0.95},
            }

    result = extract_record("anything", BadEmailProvider(), SETTINGS)
    assert "email failed format validation" in result["notes"]
    assert result["record"]["email"]["confidence"] <= 0.3


def test_bounded_reask_on_invalid_then_valid():
    class FlakyProvider:
        name = "flaky"

        def __init__(self):
            self.calls = 0

        def extract(self, **_):
            self.calls += 1
            if self.calls == 1:
                return {"email": {"value": 123}}  # invalid: value must be str|null
            return {"email": {"value": "ok@x.test", "confidence": 0.95}}

    provider = FlakyProvider()
    result = extract_record("x", provider, SETTINGS)
    assert provider.calls == 2  # re-asked exactly once
    assert result["attempts"] == 2
    assert result["record"]["email"]["value"] == "ok@x.test"


def test_reask_is_bounded_and_fails_closed():
    class AlwaysInvalid:
        name = "bad"

        def __init__(self):
            self.calls = 0

        def extract(self, **_):
            self.calls += 1
            return {"email": {"value": 123}}  # always invalid

    provider = AlwaysInvalid()
    result = extract_record("x", provider, Settings(max_attempts=2))
    assert provider.calls == 2  # never exceeds the cap
    assert result["status"] == "needs_review"
    assert result["record"] is None
    assert result["errors"]


def test_record_confidence_bounds():
    assert record_confidence(Lead()) == 0.0
