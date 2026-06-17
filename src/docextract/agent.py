"""The extraction agent as a LangGraph state machine.

    extract → validate → (route)
                          ├─ retry → extract   (bounded by max_attempts)
                          └─ gate → END

This is the production loop, not a one-shot call: invalid model output is
re-asked a bounded number of times, every field is validated, and the final
record is routed to `accepted` or `needs_review` by its confidence. Retries
and the token ceiling are the runaway-cost guardrails.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from .config import Settings
from .providers import LLMProvider
from .schema import (
    Lead,
    apply_field_validation,
    lead_schema_json,
    record_confidence,
)

SYSTEM = (
    "You extract structured records from messy, unstructured text. "
    "For every field return an object {value, confidence} where confidence is 0..1. "
    "Use null for value when the field is genuinely absent — never guess."
)


class State(TypedDict, total=False):
    text: str
    attempts: int
    raw: dict
    lead: Lead | None
    errors: list[str]
    notes: list[str]
    confidence: float
    status: str


def build_graph(provider: LLMProvider, settings: Settings):
    def extract(state: State) -> State:
        raw = provider.extract(
            system=SYSTEM,
            user=state["text"],
            schema_json=lead_schema_json(),
            max_tokens=settings.max_tokens,
        )
        return {"raw": raw, "attempts": state.get("attempts", 0) + 1}

    def validate(state: State) -> State:
        try:
            lead = Lead.model_validate(state.get("raw", {}))
        except ValidationError as exc:
            return {"lead": None, "errors": [str(exc)]}
        notes = apply_field_validation(lead)
        return {
            "lead": lead,
            "errors": [],
            "notes": notes,
            "confidence": record_confidence(lead),
        }

    def gate(state: State) -> State:
        ok = state.get("lead") is not None and state.get("confidence", 0.0) >= settings.confidence_threshold
        return {"status": "accepted" if ok else "needs_review"}

    def route(state: State) -> str:
        if state.get("errors") and state.get("attempts", 0) < settings.max_attempts:
            return "retry"
        return "gate"

    graph = StateGraph(State)
    graph.add_node("extract", extract)
    graph.add_node("validate", validate)
    graph.add_node("gate", gate)
    graph.set_entry_point("extract")
    graph.add_edge("extract", "validate")
    graph.add_conditional_edges("validate", route, {"retry": "extract", "gate": "gate"})
    graph.add_edge("gate", END)
    return graph.compile()


def extract_record(text: str, provider: LLMProvider, settings: Settings) -> dict:
    """Run the agent over one document and return a plain-dict result."""
    final: State = build_graph(provider, settings).invoke({"text": text, "attempts": 0})
    lead = final.get("lead")
    return {
        "status": final.get("status", "needs_review"),
        "confidence": round(final.get("confidence", 0.0), 3),
        "record": lead.model_dump() if lead else None,
        "notes": final.get("notes", []),
        "errors": final.get("errors", []),
        "attempts": final.get("attempts", 0),
    }
