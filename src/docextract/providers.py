"""LLM provider abstraction.

`MockProvider` is a deterministic, offline extractor (regex + label parsing).
It is the default, so the whole system — tests, eval, API — runs with no API
key and no network. `AnthropicProvider` does the real extraction via
tool-forced structured output and is selected with DOCEXTRACT_PROVIDER=anthropic.

Keeping the model behind this seam is what makes the system testable and the
eval harness meaningful.
"""
from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from .config import Settings
from .schema import EMAIL_RE, PHONE_RE


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def extract(self, *, system: str, user: str, schema_json: dict, max_tokens: int) -> dict:
        """Return a dict shaped like the schema (field -> {value, confidence})."""
        ...


_INTENT_TABLE = [
    ("hiring", ["hiring", "vacancy", "recruit", "join our team", "candidate"]),
    ("purchase", ["quote", "pricing", "purchase", "demo", "interested in your", "buy"]),
    ("partnership", ["partner", "collaborat", "integration"]),
    ("support", ["issue", "bug", "not working", "need help"]),
]


def _intent(text: str) -> tuple[str | None, float]:
    low = text.lower()
    for label, keywords in _INTENT_TABLE:
        if any(k in low for k in keywords):
            return label, 0.7
    return None, 0.0


def _label(text: str, *keys: str) -> tuple[str | None, float]:
    for key in keys:
        m = re.search(rf"(?im)^\s*{re.escape(key)}\s*[:\-]\s*(.+)$", text)
        if m:
            return m.group(1).strip(), 0.9
    return None, 0.0


class MockProvider:
    """Deterministic offline extractor — regex + simple label parsing."""

    name = "mock"

    def extract(self, *, system: str, user: str, schema_json: dict, max_tokens: int) -> dict:
        text = user
        email = EMAIL_RE.search(text)
        phone = PHONE_RE.search(text)
        email_v = email.group(0) if email else None
        phone_v = phone.group(0).strip() if phone else None
        name_v, name_c = _label(text, "name", "full name", "contact")
        comp_v, comp_c = _label(text, "company", "organisation", "organization", "firm")
        role_v, role_c = _label(text, "role", "title", "position", "job title")
        intent_v, intent_c = _intent(text)
        return {
            "full_name": {"value": name_v, "confidence": name_c},
            "company": {"value": comp_v, "confidence": comp_c},
            "role": {"value": role_v, "confidence": role_c},
            "email": {"value": email_v, "confidence": 0.95 if email_v else 0.0},
            "phone": {"value": phone_v, "confidence": 0.9 if phone_v else 0.0},
            "intent": {"value": intent_v, "confidence": intent_c},
            "source_quote": {"value": text.strip()[:140], "confidence": 0.8},
        }


class AnthropicProvider:
    """Real extraction via Anthropic tool-forced structured output (lazy import)."""

    name = "anthropic"

    def __init__(self, model: str) -> None:
        import anthropic  # lazy: optional dependency

        self._client = anthropic.Anthropic()
        self._model = model

    def extract(self, *, system: str, user: str, schema_json: dict, max_tokens: int) -> dict:
        tool = {
            "name": "emit_record",
            "description": "Return the extracted record with per-field confidence.",
            "input_schema": schema_json,
        }
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": "emit_record"},
            messages=[{"role": "user", "content": user}],
        )
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use" and block.name == "emit_record":
                return dict(block.input)
        raise ValueError("model did not return the emit_record tool call")


def get_provider(settings: Settings) -> LLMProvider:
    if settings.provider == "anthropic":
        return AnthropicProvider(settings.model)
    return MockProvider()
