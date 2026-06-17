"""Optional Langfuse tracing — a no-op unless LANGFUSE_PUBLIC_KEY is set.

Observability is opt-in and never a hard dependency: if Langfuse is not
installed or not configured, `trace()` is a transparent context manager.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def trace(name: str, **metadata) -> Iterator[object | None]:
    client = None
    if os.getenv("LANGFUSE_PUBLIC_KEY"):
        try:
            from langfuse import Langfuse  # lazy: optional dependency

            client = Langfuse()
        except Exception:  # tracing must never break extraction
            client = None

    span = client.trace(name=name, metadata=metadata) if client else None
    try:
        yield span
    finally:
        if client:
            client.flush()
