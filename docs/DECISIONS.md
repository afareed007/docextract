# Decision log — docextract

Architecture decisions for docextract, an open reference for production-grade
structured extraction with an LLM.

## v0.1 — initial design

- **Task**: unstructured document → structured records (over alternatives like
  ticket triage or release-note drafting). It's the cleanest showcase of
  structured output + validation + eval, and broadly useful.
- **Stack**: FastAPI + LangGraph + Pydantic. LangGraph gives an explicit,
  inspectable agent loop (extract → validate → re-ask → gate) rather than a
  one-shot call.
- **Provider seam + offline mock**: a deterministic `MockProvider` (regex + label
  parsing) is the default, so tests, eval, and CI run with no API key and no
  network. `AnthropicProvider` is the real path. This is what makes the eval
  harness meaningful and the repo runnable by anyone.
- **Guardrails are the point**: bounded re-ask (fails closed at the cap), a
  per-call token ceiling, per-field confidence, a human-review gate for
  low-confidence records, and input-size limits on the API.
- **Eval-in-CI**: field-level precision/recall/F1 over golden documents; CI fails
  below the F1 threshold.
- **Tracing**: Langfuse, optional and a no-op unless configured — never a hard
  dependency.

### Known shortcuts (honest)
- `build_graph` is compiled per call in `extract_record` — fine at this scale;
  compile-once is a later optimisation.
- `MockProvider` is a simple regex/label extractor, not an LLM — it exists to make
  the pipeline deterministic offline. With the unlabelled-prose golden document
  (`eval/golden/05_prose.json`) it scores ~0.94, not 1.0, so the eval threshold
  (F1 0.85) has real headroom and catches genuine extraction regressions.
- The default schema is `Lead`; swapping schemas is documented but only one ships.

## v0.1 — review hardening

- Made the eval load-bearing: added an unlabelled-prose golden document and raised
  the F1 threshold to 0.85, so the gate actually catches regressions.
- Set the default model to a current id (`claude-haiku-4-5-20251001`) — a
  cost-aware default; Sonnet/Opus are swappable via `DOCEXTRACT_MODEL`.
- API hardening: provider exceptions on `/extract` return a clean 503 (logged
  server-side, no stack leak); `/extract/batch` isolates per-document failures
  into a `failed` bucket so one bad document never voids the batch; per-document
  size bounds are enforced (422), with no silent truncation.
- Removed `langchain-core` as a direct dependency (it is transitive via langgraph).
