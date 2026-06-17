# docextract

**Turn messy text into validated, structured records — with the production layer that demos skip.**

Most "AI extraction" demos are a prompt and a happy path. `docextract` is the
other 90%: a [LangGraph](https://langchain-ai.github.io/langgraph/) agent behind
a FastAPI service that validates every field, re-asks the model when output is
malformed (bounded), routes low-confidence records to a **human-review gate**
instead of trusting them, and is guarded by an **eval harness that fails CI on
regression**.

> Built as a reference for *production* AI engineering, not a notebook demo.

## The production checklist (what this actually demonstrates)

| | Capability | Where |
|---|---|---|
| ✅ | **Agentic loop** — extract → validate → re-ask → gate | `agent.py` (LangGraph `StateGraph`) |
| ✅ | **Structured output**, validated not trusted (Pydantic; malformed email/phone is caught) | `schema.py` |
| ✅ | **Bounded re-ask** on invalid output (fails closed at the cap) | `agent.py` |
| ✅ | **Per-field confidence + human-review gate** for low-confidence records | `schema.py`, `api.py` |
| ✅ | **Cost guardrails** — per-call token ceiling + attempt cap | `config.py` |
| ✅ | **Provider seam** — deterministic offline `mock` + real `anthropic` (swappable) | `providers.py` |
| ✅ | **Eval harness** — golden docs, field-level P/R/F1, **fails CI under threshold** | `eval/` |
| ✅ | **Tracing** — optional Langfuse, no-op if unconfigured | `tracing.py` |
| ✅ | **Tested + CI** — pytest + ruff + eval on every push | `tests/`, `.github/` |

## Quickstart

```bash
pip install -e ".[dev]"     # core deps; runs fully offline on the mock provider
pytest -q                   # unit + API tests
python eval/run_eval.py     # field-level eval against golden docs
uvicorn docextract.api:app  # then POST /extract or /extract/batch
```

```bash
curl -s localhost:8000/extract -H 'content-type: application/json' \
  -d '{"text":"Name: Sarah Whitfield\nCompany: Northwind Ltd\nEmail: sarah@northwind.test\nWe'\''d like a quote."}'
```

Returns the record, its confidence, validation notes, and `status`
(`accepted` / `needs_review`).

## Real model

```bash
pip install -e ".[anthropic]"
export DOCEXTRACT_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-...
```

The schema (`Lead`) is swappable — replace it with any Pydantic model of
`ConfidenceField`s and the agent, API, and eval keep working.

## Configuration

All guardrails are environment-driven — see `.env.example`
(`DOCEXTRACT_MAX_ATTEMPTS`, `DOCEXTRACT_MAX_TOKENS`, `DOCEXTRACT_CONFIDENCE_THRESHOLD`).

## License

MIT.
