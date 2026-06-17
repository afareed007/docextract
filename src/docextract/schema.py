"""The extraction target schema and field-level validation.

Every field carries a confidence (0..1) alongside its value — that is what the
human-review gate keys off. `apply_field_validation` is where structured output
is *checked*, not trusted: a malformed email/phone has its confidence knocked
down and a note recorded, rather than being silently accepted.

The schema is intentionally swappable — replace `Lead` with any BaseModel of
`ConfidenceField`s and the agent, API and eval keep working.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


class ConfidenceField(BaseModel):
    value: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class Lead(BaseModel):
    full_name: ConfidenceField = Field(default_factory=ConfidenceField)
    company: ConfidenceField = Field(default_factory=ConfidenceField)
    role: ConfidenceField = Field(default_factory=ConfidenceField)
    email: ConfidenceField = Field(default_factory=ConfidenceField)
    phone: ConfidenceField = Field(default_factory=ConfidenceField)
    intent: ConfidenceField = Field(default_factory=ConfidenceField)
    source_quote: ConfidenceField = Field(default_factory=ConfidenceField)


# Fields that count toward record confidence (source_quote is provenance, not content).
CONTENT_FIELDS = ("full_name", "company", "role", "email", "phone", "intent")
ALL_FIELDS = CONTENT_FIELDS + ("source_quote",)


def lead_schema_json() -> dict:
    """JSON Schema handed to the model as the structured-output contract."""
    return Lead.model_json_schema()


def apply_field_validation(lead: Lead) -> list[str]:
    """Validate format-bearing fields; downgrade confidence on failure.

    Returns human-readable notes. Mutates the lead's confidences in place.
    """
    notes: list[str] = []
    if lead.email.value and not EMAIL_RE.fullmatch(lead.email.value.strip()):
        lead.email.confidence = min(lead.email.confidence, 0.3)
        notes.append("email failed format validation")
    if lead.phone.value:
        digits = re.sub(r"\D", "", lead.phone.value)
        if len(digits) < 7:
            lead.phone.confidence = min(lead.phone.confidence, 0.3)
            notes.append("phone failed format validation")
    return notes


def record_confidence(lead: Lead) -> float:
    """Mean confidence across content fields (excludes source_quote)."""
    vals = [getattr(lead, f).confidence for f in CONTENT_FIELDS]
    return sum(vals) / len(vals) if vals else 0.0
