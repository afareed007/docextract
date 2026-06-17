"""Runtime settings — every guardrail is configurable from the environment.

The defaults are deliberately safe: the offline `mock` provider, a bounded
re-ask, a per-call token ceiling, and a confidence threshold for the
human-review gate.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    provider: str = "mock"            # "mock" | "anthropic"
    model: str = "claude-haiku-4-5-20251001"
    max_attempts: int = 2             # bounded re-ask on invalid output (>=1)
    max_tokens: int = 4000            # cost ceiling per model call
    confidence_threshold: float = 0.7  # below this → human-review gate


def get_settings() -> Settings:
    return Settings(
        provider=os.getenv("DOCEXTRACT_PROVIDER", "mock"),
        model=os.getenv("DOCEXTRACT_MODEL", "claude-haiku-4-5-20251001"),
        max_attempts=max(1, int(os.getenv("DOCEXTRACT_MAX_ATTEMPTS", "2"))),
        max_tokens=int(os.getenv("DOCEXTRACT_MAX_TOKENS", "4000")),
        confidence_threshold=float(os.getenv("DOCEXTRACT_CONFIDENCE_THRESHOLD", "0.7")),
    )
