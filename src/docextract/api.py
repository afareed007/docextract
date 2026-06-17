"""FastAPI surface.

The batch endpoint is the product shape: documents go in, and come back split
into `accepted`, `needs_review` (the human-in-the-loop gate, made explicit), and
`failed` (one bad/triggering document never voids the rest of the batch).
Input size is bounded per document (abuse guardrail); provider failures return a
clean 503 rather than leaking a stack trace.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import extract_record
from .config import get_settings
from .providers import get_provider
from .tracing import trace

logger = logging.getLogger("docextract")

MAX_TEXT = 20_000
MAX_BATCH = 50

Document = Annotated[str, Field(min_length=1, max_length=MAX_TEXT)]

app = FastAPI(title="docextract", version="0.1.0")
_settings = get_settings()
_provider = get_provider(_settings)


class ExtractIn(BaseModel):
    text: Document


class BatchIn(BaseModel):
    documents: list[Document] = Field(..., min_length=1, max_length=MAX_BATCH)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "provider": _provider.name,
        "confidence_threshold": _settings.confidence_threshold,
    }


@app.post("/extract")
def extract(body: ExtractIn) -> dict:
    try:
        with trace("extract", provider=_provider.name):
            return extract_record(body.text, _provider, _settings)
    except Exception:
        logger.exception("extraction failed")
        raise HTTPException(status_code=503, detail="extraction provider unavailable") from None


@app.post("/extract/batch")
def extract_batch(body: BatchIn) -> dict:
    accepted: list[dict] = []
    needs_review: list[dict] = []
    failed: list[dict] = []
    with trace("extract_batch", provider=_provider.name, count=len(body.documents)):
        for index, doc in enumerate(body.documents):
            try:
                result = extract_record(doc, _provider, _settings)
            except Exception:
                logger.exception("extraction failed for document %d", index)
                failed.append({"index": index, "error": "extraction failed"})
                continue
            (accepted if result["status"] == "accepted" else needs_review).append(result)
    return {
        "accepted": accepted,
        "needs_review": needs_review,
        "failed": failed,
        "summary": {
            "total": len(body.documents),
            "accepted": len(accepted),
            "needs_review": len(needs_review),
            "failed": len(failed),
        },
    }
